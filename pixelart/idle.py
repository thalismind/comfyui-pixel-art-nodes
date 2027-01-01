"""Idle animation: a 2-4 frame loop from one 32x32 sprite (breathing, blinking, flickering flame, bubbling potion,
swaying plant) that keeps the sprite's identity.

Each loop is a deterministic, artist-style motion plus a model edit confined to the part that should move; every
frame is then snapped to the base sprite's own colours, so nothing flickers. Research (Solstice d62-1211 Regular,
30 Heun steps, CFG 4, 12 subjects x 2 seeds, judged by eye):

    body    [base, base, squash, squash + blink]: rows above 45% of the height from the feet move 1 px down (the
            classic 1 px idle squash), with a light repair of the seam band (re-noise from t = repair). The blink is
            FlowEdit toward the prompt with its eyes closed (n_max 0.8), de-boiled (changes under RGB L1 60 or in
            blobs under 3 px reverted) and kept to the top 60% of the sprite; when that changes nothing, eyes found
            as small contrasting blobs are closed by hand. Guidance-distilled (Guidance / Turbo) models run the blink
            FlowEdit at guidance max(guidance, 8) and close by hand any found eye the FlowEdit left open (fewer than
            half its pixels changed): at the node's guidance 4 the Turbo students often closed one eye or none.
    float   [base, base, up, up + blink]: the whole sprite 1 px up (ghosts, fairies, anything flying).
    flame   base + 3 frames: only the flame pixels (bright saturated reds, oranges and yellows) are re-noised from
            t = 0.7 with a different noise per frame on a small closed noise loop (spread 0.8 rad); the rest is
            frozen RePaint-style (re-noised with the frame's noise at every step, pasted back exactly at the end).
    liquid  base + 3 frames: the interior (2 px in from the outline, below the top 35%) re-noised from t = 0.6
            with "..., bubbling".
    sway    [base, left, base, right]: rows above 60% of the height shift 1 px, then a light repair at t = 0.25.

Whole-sprite re-noise with a new noise per frame only boils (scattered pixels change everywhere), prompt deltas by
SDEdit never reshape a silhouette at t <= 0.5, and an animation LoRA would need frame data the training set does not
have, so neither is used.

Model space as in training: RGB in [-1, 1] and alpha +-1, with transparent pixels RGB 0 (mid grey) and alpha -1.
Black there is off-distribution and img2img then sprinkles black specks over the background.
"""

import math
import re

import numpy as np
import torch
from scipy import ndimage

from . import edit
from . import palette as pal
from .sampling import native_step

MODES = ("auto", "body", "float", "flame", "liquid", "sway")
WORDS = [
    ("flame", r"\b(torch|candle|campfire|bonfire|fire|flame|flames|brazier|lantern|fireplace|burning)\b"),
    ("liquid", r"\b(potion|bottle|flask|vial|cauldron|beaker|jar of)\b"),
    ("sway", r"\b(plant|tree|flower|flowers|grass|fern|bush|cactus|sapling|vine|vines|reeds?|sunflower)\b"),
    ("float", r"\b(ghost|fairy|bat|floating|flying|hovering|wisp|spirit|jellyfish|balloon)\b"),
]


def pick_mode(prompt):
    """Mode from the prompt's words; anything unknown breathes (body). There is no colour rule: an orange fox has
    as many "flame" pixels as a torch."""
    text = (prompt or "").lower()
    for mode, pattern in WORDS:
        if re.search(pattern, text):
            return mode
    return "body"


_EYES = re.compile(r"\b(?:(?:two|big|small|round|glowing|bright|dark|black|white|red|blue|green|yellow|orange|"
                   r"purple|pink|golden|silver|grey|gray|brown|amber)\s+){0,3}eyes\b")
_VIEW = re.compile(r",\s*(front|side|back|three-quarter|top-down)\b")


def closed_prompt_for(prompt):
    """'black cat with yellow eyes, sitting, front view' -> 'black cat with closed eyes, sitting, front view';
    without an eye phrase, ', eyes closed' goes before the view tag (or at the end)."""
    if _EYES.search(prompt):
        return _EYES.sub("closed eyes", prompt, count=1)
    m = _VIEW.search(prompt)
    return prompt[:m.start()] + ", eyes closed" + prompt[m.start():] if m else prompt + ", eyes closed"


# ---------------------------------------------------------------- sprite <-> model space

def to_model(rgba, device="cpu"):
    """uint8 [32, 32, 4] or [B, 32, 32, 4] -> model space [B, 4, 32, 32]; transparent pixels RGB 0, alpha -1."""
    arr = np.asarray(rgba)
    if arr.ndim == 3:
        arr = arr[None]
    opaque = arr[..., 3:4] > 127
    rgb = np.where(opaque, arr[..., :3].astype(np.float32) / 127.5 - 1, 0.0).astype(np.float32)
    alpha = np.where(opaque, 1.0, -1.0).astype(np.float32)
    x = np.concatenate([rgb, alpha], -1).transpose(0, 3, 1, 2)
    return torch.from_numpy(np.ascontiguousarray(x)).to(device)


def to_rgba(x):
    """Model space [B, 4, 32, 32] -> uint8 [B, 32, 32, 4] with binary alpha (transparent pixels black)."""
    x = x.detach().float().clamp(-1, 1).cpu()
    rgb = ((x[:, :3] + 1) * 127.5).round().clamp(0, 255)
    opaque = (x[:, 3] > 0).float()
    rgba = torch.cat([rgb * opaque[:, None], opaque[:, None] * 255], 1)
    return rgba.permute(0, 2, 3, 1).to(torch.uint8).numpy()


# ---------------------------------------------------------------- noise and the masked sampler

def seeded_noise(seed, n, device):
    """Row i: seed + i's [1, 4, 32, 32] noise."""
    return torch.cat([torch.randn((1, 4, 32, 32), generator=torch.Generator(device=device).manual_seed(seed + i),
                                  device=device) for i in range(n)])


def loop_noise(base, seed, frames, spread, device):
    """Noise for each frame on a small closed circle around `base` (unit variance kept):
    n_f = cos(s) base + sin(s) (cos(2 pi f / F) a + sin(2 pi f / F) b). s = 0 gives every frame the same noise,
    s = pi / 2 independent loop noise."""
    a, b = seeded_noise(seed + 1000, 1, device), seeded_noise(seed + 2000, 1, device)
    out = []
    for f in range(frames):
        th = 2 * math.pi * f / frames
        out.append(math.cos(spread) * base + math.sin(spread) * (math.cos(th) * a + math.sin(th) * b))
    return torch.cat(out)


@torch.inference_mode()
def masked_sample(backend, cond, uncond, noise, x_init, t_start, keep=None, steps=30, guidance=4.0, sampler="heun",
                  interrupt=lambda: None):
    """img2img from t_start to 0 in round(steps * t_start) equal steps.

    x_init [B, 4, 32, 32] is noised to (1 - t) x_init + t noise. keep [B, 1, 32, 32] in [0, 1]: 1 = frozen to x_init
    (re-noised with the same noise after every step, RePaint-style, and pasted back exactly at the end). A
    self-conditioning model's first input is x_init. CFG on t <= 0.75 for Regular models."""
    n_rows = noise.shape[0]
    cond = tuple(c.expand(n_rows, *c.shape[1:]) for c in cond)
    uncond = tuple(c.expand(n_rows, *c.shape[1:]) for c in uncond)
    n = max(1, round(steps * t_start))
    grid = torch.linspace(t_start, 0, n + 1).tolist()
    x = (1 - t_start) * x_init + t_start * noise
    state = {"sc": x_init if backend.self_cond else None}

    def velocity(x, t):
        interrupt()
        v = backend.call(x, t, cond, guidance, state["sc"])
        if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
            vu = backend.call(x, t, uncond, guidance, state["sc"])
            v = vu + guidance * (v - vu)
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    def blend(x, t):
        return keep * ((1 - t) * x_init + t * noise) + (1 - keep) * x

    # Legacy repairs only mask the completed step. FireFlow also masks the midpoint.
    mask_mid = keep is not None and sampler == "fireflow"
    midpoint = None
    for t0, t1 in zip(grid, grid[1:]):
        x, midpoint = native_step(sampler, velocity, x, t0, t1, midpoint, last=t1 == 0,
                                  blend=blend if mask_mid else None)
        if keep is not None and not mask_mid:
            x = blend(x, t1)
    if keep is not None:
        x = keep * x_init + (1 - keep) * x
    return x.clamp(-1, 1)


# ---------------------------------------------------------------- masks and geometric edits

def bbox(rgba):
    ys, xs = np.nonzero(rgba[..., 3] > 127)
    if len(ys) == 0:
        return 0, 0, 31, 31
    return ys.min(), xs.min(), ys.max(), xs.max()


def split_row(base, frac):
    """The row splitting the moving upper part from the planted lower part: frac of the bbox height from the bottom."""
    y0, _, y1, _ = bbox(base)
    return int(round(y1 + 1 - frac * (y1 + 1 - y0)))


def shift_rows(rgba, split, dy):
    """Rows above `split` move by dy (+1 = down): the moved part is drawn over the fixed part, so one row is lost
    (the 1 px idle squash). Up: the row above the split repeats to close the gap."""
    out = np.zeros_like(rgba)
    out[split:] = rgba[split:]
    if dy < 0:
        out[split + dy:split] = rgba[split - 1:split]
    moved = np.zeros_like(rgba)
    lo, hi = max(dy, 0), min(split + dy, rgba.shape[0])
    moved[lo:hi] = rgba[lo - dy:hi - dy]
    return np.where(moved[..., 3:4] > 127, moved, out)


def shift_all(rgba, dy, dx=0):
    h, w = rgba.shape[:2]
    out = np.zeros_like(rgba)
    out[max(dy, 0):h + min(dy, 0), max(dx, 0):w + min(dx, 0)] = \
        rgba[max(-dy, 0):h + min(-dy, 0), max(-dx, 0):w + min(-dx, 0)]
    return out


def dilate(mask, r=1):
    m = mask.copy()
    for _ in range(r):
        n = m.copy()
        n[1:] |= m[:-1]
        n[:-1] |= m[1:]
        n[:, 1:] |= m[:, :-1]
        n[:, :-1] |= m[:, 1:]
        m = n
    return m


def erode(mask, r=1):
    return ~dilate(~mask, r)


def components(mask):
    """4-connected components of a bool [H, W], in raster order of their first pixel: [(ys, xs), ...]."""
    labels, count = ndimage.label(mask)
    return [np.nonzero(labels == k) for k in range(1, count + 1)]


def flame_mask(rgba, r=1):
    """Flame pixels: bright strongly saturated reds and oranges, bright yellows and pale yellow-whites (only in blobs
    that also hold a red, orange or yellow pixel), plus the darker red outline pixels touching them; specks under
    3 px dropped; grown 2 rows upward and dilated by r, into the background too, so the flame can grow. Tan logs,
    wooden handles and cream wax stay out."""
    rgb = rgba[..., :3].astype(np.float32) / 255
    r_, g_, b_ = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    mx, mn = rgb.max(-1), rgb.min(-1)
    sat = (mx - mn) / np.maximum(mx, 1e-3)
    opaque = rgba[..., 3] > 127
    hot = (r_ >= 0.8) & (b_ < 0.6 * r_) & (sat > 0.7) & (g_ <= r_ + 0.02)
    yellow = (r_ > 0.9) & (g_ > 0.6) & (b_ < 0.6 * g_) & (sat > 0.45) & (g_ <= r_ + 0.02)
    pale = (mn > 0.75) & (r_ > 0.95) & (b_ < r_ - 0.08)
    strong = (hot | yellow) & opaque
    core = (strong | pale) & opaque
    for ys, xs in components(core):
        if len(ys) < 3 or not strong[ys, xs].any():
            core[ys, xs] = False
    reds = (r_ > 0.45) & (g_ < 0.5 * r_) & (b_ < 0.5 * r_) & opaque
    m = core | (reds & dilate(core, 1))
    if not r:
        return m
    up = m.copy()
    up[:-1] |= m[1:]
    up[:-2] |= m[2:]
    return dilate(up, r)


def interior_mask(rgba, r=2):
    """Opaque pixels at least r pixels from the background."""
    return erode(rgba[..., 3] > 127, r)


def liquid_mask(rgba, r=2, top=0.35):
    """The interior below the top `top` of the bounding box, so corks, necks and lids stay."""
    m = interior_mask(rgba, r)
    y0, _, y1, _ = bbox(rgba)
    m[:y0 + int(round((y1 - y0 + 1) * top))] = False
    return m


def _lum(rgb):
    return (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]) / 255


def _mask_of(ys, xs, shape=(32, 32)):
    m = np.zeros(shape, bool)
    m[ys, xs] = True
    return m


def find_eyes(rgba, head_frac=0.6, max_px=6, contrast=0.25):
    """Eye candidates: small (1..max_px) blobs clearly darker (black eyes) or brighter (yellow eyes in black fur)
    than their opaque 5x5 surroundings, with a contrasting ring and no transparent neighbour, in the top head_frac of
    the bounding box. Returns a pair at a similar height (dark pairs first), else one dark blob, else []. Each eye is
    (ys, xs, sign), sign -1 dark, +1 bright."""
    h, w = rgba.shape[:2]
    opaque = rgba[..., 3] > 127
    lum = _lum(rgba[..., :3].astype(np.float32))
    y0, _, y1, _ = bbox(rgba)
    inner = erode(opaque, 1)
    pad = np.pad(np.where(opaque, lum, 0), 2)
    cnt = np.pad(opaque.astype(np.float32), 2)
    acc = np.zeros_like(lum)
    n = np.zeros_like(lum)
    for dy in range(5):
        for dx in range(5):
            acc += pad[dy:dy + h, dx:dx + w]
            n += cnt[dy:dy + h, dx:dx + w]
    local = acc / np.maximum(n, 1)
    rows = np.zeros_like(inner)
    rows[y0:y0 + max(3, int(round((y1 - y0 + 1) * head_frac)))] = True
    for sign in (-1, 1):
        cand = inner & rows & ((lum < local - contrast) if sign < 0 else (lum > local + contrast))
        good = []
        for ys, xs in components(cand):
            if not 1 <= len(ys) <= max_px:
                continue
            blob = _mask_of(ys, xs, (h, w))
            ring = dilate(blob, 1) & ~blob
            if (ring & ~opaque).any():
                continue
            if (sign * (lum[ys, xs].mean() - lum[ring]) > contrast * 0.6).mean() < 0.6:
                continue
            good.append((ys, xs, sign))
        pair = _eye_pair(good)
        if pair and (sign < 0 or len(pair) == 2):   # one bright blob alone is more likely a highlight
            return pair
    return []


def _eye_pair(good):
    if len(good) >= 2:
        best, score = None, 1e9
        for i in range(len(good)):
            for j in range(i + 1, len(good)):
                a, b = good[i], good[j]
                dyc = abs(a[0].mean() - b[0].mean())
                dxc = abs(a[1].mean() - b[1].mean())
                if dyc <= 1.5 and 2 <= dxc <= 12:
                    sc = dyc + abs(len(a[0]) - len(b[0])) * 0.3
                    if sc < score:
                        best, score = [a, b], sc
        if best:
            return best
    return good[:1] if len(good) == 1 else []


def close_eyes(rgba, eyes):
    """Each eye takes the colour of the pixels just above it. Dark eyes keep their bottom row as the closed lid line;
    bright and 1 px high eyes get a lid line half way between the lid colour and the eye colour."""
    out = rgba.copy()
    for ys, xs, sign in eyes:
        bright = sign > 0
        bottom = ys.max()
        for y, x in zip(ys, xs):
            if y == bottom and ys.min() != bottom and not bright:
                continue
            src = None
            for k in range(1, 4):
                yy = ys.min() - k
                if yy >= 0 and rgba[yy, x, 3] > 127 and not ((ys == yy) & (xs == x)).any():
                    src = rgba[yy, x]
                    break
            if src is None:
                src = rgba[y, min(rgba.shape[1] - 1, xs.max() + 1)]
            if y == bottom and (bright or ys.min() == bottom):
                src = ((src.astype(np.int32) + rgba[y, x].astype(np.int32)) // 2).astype(np.uint8)
                src[3] = 255
            out[y, x] = src
    return out


def deboil(frame, base, thresh=60, min_blob=3):
    """Revert boil: pixels that differ from the base only slightly (RGB L1 <= thresh) or in changed blobs smaller
    than min_blob go back to the base; alpha flips always count as changes."""
    d = np.abs(frame.astype(np.int32) - base.astype(np.int32))
    changed = (d[..., :3].sum(-1) > thresh) | (d[..., 3] > 127)
    keep = np.zeros_like(changed)
    for ys, xs in components(changed):
        if len(ys) >= min_blob:
            keep[ys, xs] = True
    return np.where(keep[..., None], frame, base)


def snap_to_sprite(frames, base):
    """Palette lock: every opaque pixel of uint8 frames [F, H, W, 4] -> the nearest of the base sprite's own opaque
    colours (OKLab, colour axes weighted 2x as in palette.py). Alpha kept."""
    colours = np.unique(base[..., :3][base[..., 3] > 127].reshape(-1, 3), axis=0)
    if not len(colours):
        return frames.copy()
    weight = torch.tensor([1.0, 2.0, 2.0], dtype=torch.float64)
    p = pal.oklab(torch.from_numpy(colours).double() / 255) * weight
    q = pal.oklab(torch.from_numpy(frames[..., :3].reshape(-1, 3)).double() / 255) * weight
    idx = ((q[:, None] - p[None]) ** 2).sum(-1).argmin(1).numpy()
    rgb = colours[idx].reshape(frames.shape[:-1] + (3,))
    out = frames.copy()
    out[..., :3] = np.where(frames[..., 3:4] > 127, rgb, 0)
    return out


# ---------------------------------------------------------------- the animation

class Context:
    """What the methods share: backend, encode(prompt) -> (condition, uncondition) on the backend's device,
    steps, guidance, native sampler and an interrupt check."""

    def __init__(self, backend, encode, steps, guidance, sampler, interrupt=lambda: None):
        self.backend, self.encode, self.steps, self.guidance = backend, encode, steps, guidance
        self.sampler, self.interrupt = sampler, interrupt
        self.device = backend.device

    def img2img(self, base, prompt, t, noise, keep=None):
        """Re-noise uint8 `base` to t with per-frame noise [F, ...] and denoise under `prompt`; keep [32, 32] float
        (1 = frozen) for every frame. Returns F uint8 frames."""
        rows = noise.shape[0]
        x = to_model(base, self.device).expand(rows, -1, -1, -1).contiguous()
        if keep is not None:
            keep = torch.as_tensor(np.asarray(keep, np.float32), device=self.device)
            keep = keep.reshape(1, 1, *keep.shape[-2:]).expand(rows, -1, -1, -1).contiguous()
        cond, uncond = self.encode(prompt)
        out = masked_sample(self.backend, cond, uncond, noise, x, t, keep, self.steps, self.guidance, self.sampler,
                            self.interrupt)
        return list(to_rgba(out))

    def repair(self, frame, prompt, t, seed, keep=None):
        return self.img2img(frame, prompt, t, seeded_noise(seed, 1, self.device), keep)[0]

    def flowedit(self, base, source, target, seed, n_max=0.8, n_avg=2, guidance=None):
        """edit.py's FlowEdit from the base toward `target` (source = the sprite's prompt); one uint8 frame.
        guidance None: the context's."""
        src, uncond = self.encode(source)
        tgt, _ = self.encode(target)
        guidance = self.guidance if guidance is None else guidance
        x = edit.sample(self.backend, to_model(base, self.device), tgt, uncond, self.steps, guidance, seed,
                        "flowedit", source=src, interrupt=self.interrupt, n_max=n_max, n_avg=n_avg)
        return to_rgba(x)[0]

    def masked_renoise(self, base, prompt, seed, mask, t, spread, frames=4):
        """Only `mask` (bool, True = may change) re-noised; frames differ by loop noise; frame 0 is the base."""
        noise = loop_noise(seeded_noise(seed + 77, 1, self.device), seed, frames, spread, self.device)
        out = self.img2img(base, prompt, t, noise, keep=(~mask).astype(np.float32))
        out[0] = base
        return out


BLINK_GUIDANCE = 8.0   # the blink FlowEdit's guidance floor on guidance-distilled models (blink_guidance auto)


def blink_settings(backend, guidance, blink_guidance=0.0, blink_check="auto"):
    """(FlowEdit guidance, check) for the blink. blink_guidance <= 0 is auto: max(guidance, 8) on guidance-distilled
    (Guidance / Turbo) models, `guidance` on Regular models. blink_check auto is on for guidance-distilled models."""
    guided = bool(getattr(backend, "guided", False))
    if blink_guidance <= 0:
        blink_guidance = max(guidance, BLINK_GUIDANCE) if guided else guidance
    if blink_check not in ("auto", "on", "off"):
        raise ValueError("blink_check must be auto, on or off")
    return float(blink_guidance), blink_check == "on" or (blink_check == "auto" and guided)


def open_eyes(frame, base, eyes):
    """The eyes (find_eyes' blobs) that `frame` left open: fewer than half of the eye's pixels differ from the base."""
    changed = (frame != base).any(-1)
    return [e for e in eyes if 2 * int(changed[e[0], e[1]].sum()) < len(e[0])]


def closed_frame(ctx, base, prompt, seed, closed_prompt, n_max=0.8, head_frac=0.6, guidance=None, check=False):
    """Blink frame: FlowEdit (at `guidance`, None = the context's) toward the closed-eyes prompt, de-boiled, changes
    kept in the top head_frac of the sprite; else the eyes closed by hand (find_eyes / close_eyes); None when
    neither changes anything. check: also close by hand the found eyes the FlowEdit left open."""
    if closed_prompt and prompt:
        d = deboil(ctx.flowedit(base, prompt, closed_prompt, seed + 77, n_max, guidance=guidance), base)
        y0, _, y1, _ = bbox(base)
        head = np.zeros(base.shape[:2] + (1,), bool)
        head[y0:y0 + max(3, int(round((y1 - y0 + 1) * head_frac)))] = True
        out = np.where(head, d, base)
        if (out != base).any():
            if check:
                left = open_eyes(out, base, find_eyes(base))
                if left:
                    out = close_eyes(out, left)
            return out
    eyes = find_eyes(base)
    return close_eyes(base, eyes) if eyes else None


def _band_keep(frame, split):
    band = np.zeros(frame.shape[:2], bool)
    band[max(split - 3, 0):split + 3] = True
    return (~(band & dilate(frame[..., 3] > 127, 1))).astype(np.float32)


def animate(ctx, base, prompt, mode="auto", seed=0, frames=4, repair=0.2, flame_strength=0.7, liquid_strength=0.6,
            noise_spread=0.8, blink=True, blink_strength=0.8, blink_prompt=None, liquid_prompt=None, accent_prompt=None,
            motion_mask=None, palette_lock=True, blink_guidance=None, blink_check=False):
    """base: uint8 RGBA [32, 32, 4]. Returns (list of `frames` uint8 RGBA frames, the mode used).

    motion_mask (bool [32, 32], True = moves) replaces the automatic flame / liquid mask. accent_prompt: a whole-sprite
    prompt for a secondary pulse ("... holding a wooden staff with a glowing tip ..."): FlowEdit toward it,
    de-boiled, laid over frames 2-3 (moved with the bob or squash). blink_guidance (None = ctx.guidance) and
    blink_check: closed_frame's guidance and check (blink_settings picks them per model)."""
    if mode == "auto":
        mode = pick_mode(prompt)
    if mode not in MODES:
        raise ValueError(f"mode must be one of {', '.join(MODES)}")
    if blink and not blink_prompt and prompt:
        blink_prompt = closed_prompt_for(prompt)
    split = None
    if mode in ("body", "float"):
        closed = closed_frame(ctx, base, prompt, seed, blink_prompt, blink_strength, guidance=blink_guidance,
                              check=blink_check) if blink else None
        if mode == "body":
            split = split_row(base, 0.45)
            moved = shift_rows(base, split, 1)
            closed_moved = shift_rows(closed, split, 1) if closed is not None else moved
        else:
            moved = shift_all(base, -1)
            closed_moved = shift_all(closed, -1) if closed is not None else moved
        out = [base, base, moved, closed_moved]
        if mode == "body" and repair > 0:
            out[2:] = [ctx.repair(f, prompt, repair, seed, _band_keep(f, split)) for f in out[2:]]
    elif mode == "flame":
        m = flame_mask(base, 1) if motion_mask is None else motion_mask
        if not m.any():
            m = interior_mask(base, 1)
        out = ctx.masked_renoise(base, prompt, seed, m, flame_strength, noise_spread)
    elif mode == "liquid":
        m = liquid_mask(base) if motion_mask is None else motion_mask
        if m.any():
            out = ctx.masked_renoise(base, liquid_prompt or prompt + ", bubbling", seed, m, liquid_strength,
                                     noise_spread)
        else:
            out = [base] * 4
    else:  # sway
        split = split_row(base, 0.6)
        out = []
        for dx in (-1, 1):
            sheared = base.copy()
            sheared[:split] = shift_all(base, 0, dx)[:split]
            out.append(ctx.repair(sheared, prompt, 0.25, seed) if repair > 0 else sheared)
        out = [base, out[0], base, out[1]]
    if accent_prompt and prompt:
        accent = deboil(ctx.flowedit(base, prompt, accent_prompt, seed + 77, 0.8), base)
        changed = (accent != base).any(-1)
        mark = np.concatenate([accent[..., :3], (changed * 255).astype(np.uint8)[..., None]], -1)
        for i in (1, 2):
            if mode == "float" and i == 2:   # frame 3 is the raised frame: the accent moves with it
                layer, m = shift_all(accent, -1), shift_all(mark, -1)[..., 3] > 127
            elif mode == "body" and i == 2:  # frame 3 is the squash frame
                layer, m = shift_rows(accent, split, 1), shift_rows(mark, split, 1)[..., 3] > 127
            else:
                layer, m = accent, changed
            out[i] = np.where(m[..., None], layer, out[i])
    if palette_lock:
        out = list(snap_to_sprite(np.stack(out), base))
    if frames == 2:
        out = [out[0], out[-1]]
    elif frames == 3:
        out = [out[0], out[2], out[3]]
    return out, mode
