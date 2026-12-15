"""Walk cycles: a 4, 6 or 8 frame walk (or a slime hop) from one 32x32 sprite that keeps the sprite's identity.

The motion is drawn the way a pixel artist would draw it, and the model only cleans the legs:

    side    the leg region (the bottom 30% of the sprite, 28% for four-legged animals) is split into a back and a
            front half per leg group and sheared apart into an inverted V for the contact poses (a sprite drawn
            mid-stride is the contact already, and is squeezed together for the passing poses instead); the upper
            body rises 1 px on the passing poses (and drops 1 px on the 6 and 8 frame "down" in-betweens). The second
            half of the cycle draws the other leg in front. Four-legged animals get one group per leg pair.
    front,  [stand, left foot raised 1 px, stand, right foot raised 1 px], the classic RPG step; 6 and 8 frames hold
    back    the raised foot with the body 1 px up.
    hop     slimes and other legless blobs: squash, stretch 2 px up, airborne 4 px up, stretch 1 px up.

Then the leg pixels only (rows below the split, within the feet's columns, everything else frozen exactly) are
redrawn from t = repair under the sprite's prompt, every frame from the same noise, with reference attention to the
base sprite (turnaround.py) for t <= window_end, and every frame is snapped to the base sprite's own colours.
method "redraw" (side view) instead inpaints the leg region from noise `candidates` times and lays the candidates on
the cycle by stride.

Research (Solstice d62-1211 Regular, 30 Heun steps, guidance 4, 8 subjects x 2 seeds, by eye): pose words ("left leg
forward", "legs together") with the same seed and reference attention, and per-frame leg inpainting with pose words
from shared noise, both leave the legs where the seed put them; img2img at t <= 0.5 never reshapes legs. Leg redraws
from different noise do give real strides (redraw), but each frame's legs are drawn anew, so the loop changes more.
The procedural shear with a light leg-only repair keeps every pixel above the hips exactly and reads as a walk.
"""

import re

import numpy as np
import torch

from . import equip
from . import idle
from . import turnaround as ta

VIEWS = ("auto", "side", "front", "back")
KINDS = ("auto", "biped", "quadruped", "hop")
METHODS = ("shear", "redraw")
FRAMES = (4, 6, 8)

# (stride: 1 = contact, 0 = passing; body dy, -1 = up; the other leg in front)
SIDE_PHASES = {
    4: [(1, 0, False), (0, -1, False), (1, 0, True), (0, -1, True)],
    6: [(1, 0, False), (0.5, 1, False), (0, -1, False), (1, 0, True), (0.5, 1, True), (0, -1, True)],
    8: [(1, 0, False), (0.5, 1, False), (0, -1, False), (0.5, 0, False),
        (1, 0, True), (0.5, 1, True), (0, -1, True), (0.5, 0, True)],
}
# (raised foot: None, "left" or "right"; body dy)
FRONT_PHASES = {
    4: [(None, 0), ("left", 0), (None, 0), ("right", 0)],
    6: [(None, 0), ("left", 0), ("left", -1), (None, 0), ("right", 0), ("right", -1)],
    8: [(None, 0), ("left", 0), ("left", -1), ("left", 0), (None, 0), ("right", 0), ("right", -1), ("right", 0)],
}
HOP = [(0.8, 1.15, 0), (1.15, 0.9, 2), (1.0, 1.0, 4), (1.08, 0.95, 1)]
HOP8 = [(1.0, 1.0, 0), (0.8, 1.15, 0), (1.15, 0.9, 2), (1.05, 0.95, 3), (1.0, 1.0, 4), (1.05, 0.95, 3),
        (1.1, 0.92, 1), (0.9, 1.1, 0)]

_QUAD = re.compile(r"\b(cat|kitten|dog|puppy|wolf|fox|horse|pony|deer|cow|pig|sheep|goat|bear|lion|tiger|rabbit|"
                   r"bunny|rat|mouse|boar|elk|moose|camel|donkey|hound|panther|leopard|cheetah|lizard|turtle|"
                   r"tortoise|dinosaur|raptor|dragon|crocodile|alligator|unicorn)\b")
_HOP = re.compile(r"\b(slime|blob|jelly|ooze|puddle|gel)\b")
_VIEW = re.compile(r"\b(front|back|side)\s+view\b")


def pick_kind(prompt):
    text = (prompt or "").lower()
    if _HOP.search(text):
        return "hop"
    if _QUAD.search(text) and not re.search(r"\b(man|woman|warrior|knight|girl|boy|person|humanoid)\b", text):
        return "quadruped"
    return "biped"


def pick_view(prompt):
    m = _VIEW.search((prompt or "").lower())
    return m.group(1) if m else "side"


# ---------------------------------------------------------------- geometry (uint8 RGBA [32, 32, 4])

def leg_split(base, kind):
    return idle.split_row(base, 0.28 if kind == "quadruped" else 0.3)


def foot_runs(base, split, rows=2, gap=1):
    """Column runs of opaque pixels in the bottom `rows` rows of the sprite (at or below split), merged across gaps
    of up to `gap` px: [(x0, x1), ...] left to right."""
    y1 = idle.bbox(base)[2]
    feet = (base[max(split, y1 + 1 - rows):y1 + 1, :, 3] > 127).any(0)
    runs, start, last = [], None, -10
    for x in np.nonzero(feet)[0]:
        if start is None:
            start = x
        elif x - last > gap + 1:
            runs.append((int(start), int(last)))
            start = x
        last = x
    if start is not None:
        runs.append((int(start), int(last)))
    return runs


def leg_groups(base, split, kind):
    """(groups, apart): one leg group for a biped (all feet), two for a quadruped (the runs left and right of the
    box centre: hind and fore legs); apart = the sprite is drawn mid-stride (feet already separate)."""
    runs = foot_runs(base, split)
    if not runs:
        return [], False
    if kind != "quadruped":
        return [(runs[0][0], runs[-1][1])], len(runs) >= 2
    if len(runs) <= 2:
        return runs, False
    _, x0, _, x1 = idle.bbox(base)
    c = (x0 + x1) / 2
    left = [r for r in runs if (r[0] + r[1]) / 2 < c] or runs[:1]
    right = [r for r in runs if (r[0] + r[1]) / 2 >= c] or runs[-1:]
    return [(left[0][0], left[-1][1]), (right[0][0], right[-1][1])], True


def spread(base, split, amp, groups, facing=1, swap=False):
    """Legs apart: in each group the half left of its centre moves left and the right half right by
    round(amp * depth) px (depth 0 at the hip row, 1 at the feet), an inverted V; amp < 0 squeezes them together.
    The half on the facing side is drawn on top, or the other half with swap (the other leg in front)."""
    out = base.copy()
    out[split:] = 0
    if not groups:
        return base.copy()
    y1 = idle.bbox(base)[2]
    span = max(1, y1 + 1 - split)
    centres = np.array([(a + b) / 2 for a, b in groups])
    ys, xs = np.nonzero(base[split:, :, 3] > 127)
    ys = ys + split
    nearest = np.argmin(np.abs(xs[:, None] - centres[None]), 1)
    side = np.where(xs < centres[nearest], -1, 1)
    for s in sorted((-1, 1), key=lambda s: (s == facing) != swap):   # the back half first
        sel = side == s
        shift = np.round(amp * (ys[sel] - split + 1) / span).astype(int) * s
        nx = xs[sel] + shift
        ok = (nx >= 0) & (nx < base.shape[1])
        out[ys[sel][ok], nx[ok]] = base[ys[sel][ok], xs[sel][ok]]
    return out


def lift(base, split, x0, x1, dy=1):
    """The leg pixels in columns x0..x1 below the split move up dy px (that foot leaves the ground)."""
    out = base.copy()
    region = np.zeros_like(base)
    region[split:, x0:x1 + 1] = base[split:, x0:x1 + 1]
    out[split:, x0:x1 + 1] = 0
    moved = np.zeros_like(base)
    moved[split:-dy] = region[split + dy:]
    return np.where(moved[..., 3:4] > 127, moved, out)


def _resize_index(n, m):
    """Source indices for resizing n rows (or columns) to m: rows are repeated or dropped evenly inside the middle
    40 %, so the outline at both ends stays one pixel thick."""
    idx = list(range(n))
    lo, hi = int(n * 0.3), max(int(n * 0.3) + 1, int(np.ceil(n * 0.7)))
    k = abs(m - n)
    spots = np.linspace(lo, hi - 1, k + 2)[1:-1].round().astype(int) if k else []
    if m > n:
        for s in sorted(spots, reverse=True):
            idx.insert(s, idx[s])
    else:
        for s in sorted(set(spots), reverse=True):
            del idx[s]
        while len(idx) > m:
            del idx[len(idx) // 2]
    return np.array(idx[:m])


def rescale(base, sy, sx, up=0):
    """Squash or stretch the sprite's box by (sy, sx), anchored at the bottom centre, raised `up` px (less when the
    top would leave the canvas). Middle rows and columns are repeated or dropped, so outlines keep their width."""
    y0, x0, y1, x1 = idle.bbox(base)
    crop = base[y0:y1 + 1, x0:x1 + 1]
    h, w = crop.shape[:2]
    nh, nw = max(1, int(round(h * sy))), max(1, int(round(w * sx)))
    nh, nw = min(nh, base.shape[0]), min(nw, base.shape[1])
    small = crop[_resize_index(h, nh)][:, _resize_index(w, nw)]
    out = np.zeros_like(base)
    left = min(max(int(round((x0 + x1 + 1) / 2 - nw / 2)), 0), base.shape[1] - nw)
    bottom = min(y1 + 1, max(nh, y1 + 1 - up))
    out[bottom - nh:bottom, left:left + nw] = small
    return out


def side_frames(base, kind, frames=4, amp=0, facing=1):
    split = leg_split(base, kind)
    groups, apart = leg_groups(base, split, kind)
    y1 = idle.bbox(base)[2]
    amp = amp or max(1, round((y1 + 1 - split) / 3))
    out = []
    for stride, dy, swap in SIDE_PHASES[frames]:
        offset = -amp * (1 - stride) if apart else amp * stride
        f = spread(base, split, int(round(offset)), groups, facing, swap)
        out.append(idle.shift_rows(f, split, dy) if dy else f)
    return out, split, groups


def front_frames(base, kind, frames=4):
    split = leg_split(base, kind)
    runs = foot_runs(base, split)
    if len(runs) >= 2:
        left, right = runs[0], runs[-1]
    else:
        _, x0, _, x1 = idle.bbox(base)
        x0, x1 = runs[0] if runs else (x0, x1)
        c = (x0 + x1) // 2
        left, right = (x0, c), (c + 1, x1)
    out = []
    for foot, dy in FRONT_PHASES[frames]:
        f = base if foot is None else lift(base, split, *(left if foot == "left" else right), 1)
        out.append(idle.shift_rows(f, split, dy) if dy else f)
    return out, split, [(left[0], right[1])]


def hop_frames(base, frames=4):
    phases = HOP8 if frames == 8 else HOP if frames == 4 else [HOP8[i] for i in (0, 1, 2, 4, 6, 7)]
    return [rescale(base, sy, sx, up) for sy, sx, up in phases]


def legs_keep(frame, split, groups, pad=2):
    """Keep mask (1 = frozen): only rows >= split - 1 within the leg groups' columns +- pad, next to the sprite,
    are free; the hand and weapon beside the legs, the cape and everything above the hips stay exactly."""
    free = np.zeros(frame.shape[:2], bool)
    for x0, x1 in groups:
        free[max(split - 1, 0):, max(x0 - pad, 0):min(x1 + pad + 1, frame.shape[1])] = True
    free &= idle.dilate(frame[..., 3] > 127, 1)
    return (~free).astype(np.float32)


def stride(frame, split, rows=4):
    """Stride score: transparent pixels between the leftmost and rightmost opaque pixel of each of the bottom `rows`
    rows (legs apart leave a gap between the feet, legs together none)."""
    y1 = idle.bbox(frame)[2]
    score = 0
    for r in range(max(split, y1 + 1 - rows), y1 + 1):
        xs = np.nonzero(frame[r, :, 3] > 127)[0]
        if len(xs):
            score += int(xs.max() - xs.min() + 1 - len(xs))
    return score


def pieces(frame):
    return sum(1 for ys, _ in idle.components(frame[..., 3] > 127) if len(ys) >= 2)


def pick_strides(cands, base, split, frames):
    """Order candidate leg redraws by stride (widest first; ones that break the sprite into more pieces than the
    base last) and lay them on the side phases: stride 1 -> the widest, 0 -> the narrowest; the second half of the
    cycle takes the neighbouring candidate, so the two steps differ. Passing frames rise 1 px, "down" frames drop."""
    n_base = pieces(base)
    order = sorted(range(len(cands)), key=lambda i: (pieces(cands[i]) > n_base, -stride(cands[i], split)))
    good = [i for i in order if pieces(cands[i]) <= n_base] or order
    out = []
    for s, dy, second in SIDE_PHASES[frames]:
        k = int(round((1 - s) * (len(good) - 1)))
        if second and s > 0:
            k = min(k + 1, len(good) - 1)
        f = cands[good[k]]
        out.append(idle.shift_rows(f, split, dy) if dy else f)
    return out


# ---------------------------------------------------------------- the cycle

class _Ref:
    """A backend whose call adds reference attention to the base sprite (turnaround.reference_call)."""

    def __init__(self, backend, call):
        self.call, self.device = call, backend.device
        self.guided, self.self_cond, self.model = backend.guided, backend.self_cond, backend.model


def _reference(ctx, base, prompt, seed, window_end):
    if window_end <= 0:
        return ctx.backend
    call = ta.reference_call(ctx.backend, idle.to_model(base, ctx.device), ctx.encode(prompt)[0],
                             ta.noise(seed + ta.REF_SEED_OFFSET, ctx.device), (0.0, window_end))
    return _Ref(ctx.backend, call)


def walk(ctx, base, prompt, view="auto", kind="auto", frames=4, seed=0, method="shear", repair=0.35,
         window_end=0.6, amp=0, candidates=12, facing="right", palette_lock=True):
    """base: uint8 RGBA [32, 32, 4]; ctx: an idle.Context (backend, encode, steps, guidance, sampler, interrupt).
    method "shear" (procedural legs + light repair) or "redraw" (side view: `candidates` leg redraws, laid out by
    stride). Returns (frames, info) with `frames` uint8 RGBA arrays and info "view, kind, method"."""
    if frames not in FRAMES:
        raise ValueError(f"frames must be one of {', '.join(map(str, FRAMES))}")
    kind = pick_kind(prompt) if kind == "auto" else kind
    view = pick_view(prompt) if view == "auto" else view
    if kind not in KINDS[1:] or view not in VIEWS[1:]:
        raise ValueError(f"view must be one of {', '.join(VIEWS)} and kind one of {', '.join(KINDS)}")
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if method == "redraw" and (view != "side" or kind == "hop" or not prompt):
        method = "shear"   # redraw picks strides; front views and hops have none, and it needs the prompt
    if method == "redraw":
        split = leg_split(base, kind)
        groups, _ = leg_groups(base, split, kind)
        if not groups:
            groups = [idle.bbox(base)[1::2]]
        keep = torch.from_numpy(legs_keep(base, split, groups))[None, None].to(ctx.device)
        known = idle.to_model(base, ctx.device).expand(candidates, -1, -1, -1)
        cond, uncond = ctx.encode(prompt)
        x = equip.inpaint(_reference(ctx, base, prompt, seed, window_end), known, keep, cond, uncond, ctx.steps,
                          ctx.guidance, seed, ctx.sampler, resample=2, interrupt=ctx.interrupt)
        out = pick_strides(list(idle.to_rgba(x)), base, split, frames)
        if palette_lock:
            out = list(idle.snap_to_sprite(np.stack(out), base))
        return out, f"{view}, {kind}, {method}"
    if kind == "hop":
        out = hop_frames(base, frames)
        keeps = [np.zeros(base.shape[:2], np.float32)] * frames   # a slime has no legs: light whole-sprite repair
        t = min(repair, 0.25)
    else:
        if view == "side":
            out, split, groups = side_frames(base, kind, frames, amp, 1 if facing == "right" else -1)
        else:
            out, split, groups = front_frames(base, kind, frames)
        keeps = [legs_keep(f, split, groups) for f in out]
        t = repair
    if t > 0 and prompt:
        backend = _reference(ctx, base, prompt, seed, window_end)
        x = idle.to_model(np.stack(out), ctx.device)
        keep = torch.from_numpy(np.stack(keeps)[:, None]).to(ctx.device)
        noise = idle.seeded_noise(seed, 1, ctx.device).expand(len(out), -1, -1, -1)
        cond, uncond = ctx.encode(prompt)
        x = idle.masked_sample(backend, cond, uncond, noise, x, t, keep, ctx.steps, ctx.guidance, ctx.sampler,
                               ctx.interrupt)
        out = list(idle.to_rgba(x))
    if palette_lock:
        out = list(idle.snap_to_sprite(np.stack(out), base))
    return out, f"{view}, {kind}, {method}"
