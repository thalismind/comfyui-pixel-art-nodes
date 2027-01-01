"""Equipment swap and item extraction on 32x32 sprites: masked inpainting, text-query masks and paper-doll layers.

inpaint: known-region replacement (blended sampling) with RePaint resampling. After every update (each step and the
predictor) the kept pixels are put back on their own flow path, (1 - t) x_known + t eps with the run's noise,
and the self-conditioning estimate holds them as they are; the last step ends at t = 0, so every pixel outside the
mask is the input exactly. RePaint (Lugmayr et al. 2022): after a step t0 -> t1 the canvas is pushed back up to t0
with the forward transition of the flow path and the step redone, `resample` times, which blends the seam.
strength < 1 starts the masked region from the input noised to t = strength (SDEdit inside the mask), which keeps its
shape and shading; keep_silhouette keeps the alpha channel everywhere (recolours).

item_mask (DiffEdit, Couairon et al. 2022): the sprite is noised to t in {0.4, 0.5, 0.6}, the model's x0 estimates
under the sprite's own caption and under the query caption (the same caption with only the item changed or left
out) are compared, and |difference| is averaged over noise draws, blurred 3x3, normalised to its maximum and
thresholded. Specks are dropped, holes filled, the mask grown by a pixel (the item's outline) and cut to the
silhouette grown by `reach` pixels (so a taller hat may extend past the old one). colour narrows it to pixels of a
colour word (recolours).

extract: the item's pixels are cut out and centred; its box (grown by `pad`) minus the cut pixels is redrawn with the
item prompt, which completes the parts the character hid; the cut pixels are kept exactly, and the palette lock uses
the item's own colours, so the item matches the character's.

Research and settings: equipment-swap research of 2026-12-15 (Solstice d62-1211 teacher, 30 Heun steps).
"""

import math

import torch
import torch.nn.functional as F

from .sampling import native_step

SIZE = 32
TRANSPARENT = (0.0, 0.0, 0.0, -1.0)


def time_grid(steps, strength=1.0):
    full = torch.linspace(1, 0, steps + 1).tolist()
    if strength >= 1.0:
        return full
    kept = [t for t in full if t <= strength + 1e-9]
    if abs(kept[0] - strength) > 1e-6:
        kept = [float(strength)] + kept
    return kept


def renoise_up(x, t_from, t_to, z):
    """Forward transition of the flow path from t_from up to t_to >= t_from (a RePaint jump)."""
    a = (1 - t_to) / max(1 - t_from, 1e-8)
    sigma = math.sqrt(max(t_to**2 - (a * t_from) ** 2, 0.0))
    return a * x + sigma * z


def noise(seed, batch, device):
    """Row i from Generator(seed + i), as the samplers draw it."""
    rows = []
    for i in range(batch):
        g = torch.Generator(device=device).manual_seed(seed + i)
        rows.append(torch.randn((1, 4, SIZE, SIZE), generator=g, device=device))
    return torch.cat(rows)


def _expand(condition, n):
    return tuple(c.expand(n, *c.shape[1:]) if c.shape[0] == 1 else c for c in condition)


def guided(backend, x, t, cond, uncond, guidance, sc=None):
    v = backend.call(x, t, cond, guidance, sc)
    if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
        vu = backend.call(x, t, uncond, guidance, sc)
        v = vu + guidance * (v - vu)
    return v


def clean(x):
    """Binary alpha, RGB zeroed under transparent pixels."""
    x = x.clamp(-1, 1)
    opaque = (x[:, 3:] > 0).float()
    return torch.cat([x[:, :3] * opaque, opaque * 2 - 1], 1)


@torch.inference_mode()
def inpaint(backend, known, keep, cond, uncond, steps, guidance, seed, sampler="heun", resample=3, strength=1.0,
            x0_hook=None, finish=None, callback=None, interrupt=lambda: None):
    """known [B, 4, 32, 32] model space; keep [B or 1, 1 or 4, 32, 32], 1 = kept exactly, 0 = redrawn."""
    dev = backend.device
    known = known.to(dev).float()
    n = known.shape[0]
    keep = keep.to(dev).float().expand(n, 4, -1, -1)
    cond, uncond = _expand(cond, n), _expand(uncond, n)
    eps = noise(seed, n, dev)
    gen = torch.Generator(device=dev).manual_seed(seed + 1_000_003)
    grid = time_grid(steps, strength)
    state = {"sc": None}

    def blend(x, t):
        return keep * ((1 - t) * known + t * eps) + (1 - keep) * x

    def velocity(x, t):
        interrupt()
        v = guided(backend, x, t, cond, uncond, guidance, state["sc"])
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = keep * known + (1 - keep) * (x - t * v).clamp(-1, 1)
        return v

    x = blend((1 - grid[0]) * known + grid[0] * eps, grid[0])
    midpoint = None
    for i, (t0, t1) in enumerate(zip(grid, grid[1:])):
        last = t1 == 0
        x, midpoint = native_step(sampler, velocity, x, t0, t1, midpoint, last=last, blend=blend)
        if resample and not last:
            for _ in range(resample):
                x = renoise_up(x, t1, t0, torch.randn(x.shape, generator=gen, device=dev))
                # A RePaint jump changes the trajectory: bootstrap from the new state.
                if sampler == "fireflow":
                    x = blend(x, t0)
                x, midpoint = native_step(sampler, velocity, x, t0, t1, None, last=last, blend=blend)
        if callback:
            callback(i + 1, x)
    if finish is not None:
        x = finish(x)
    return clean(keep * known + (1 - keep) * x)


# --- masks ----------------------------------------------------------------------------------------------------------


@torch.inference_mode()
def diffedit(backend, x0, ref, query, uncond, guidance, seed, draws=8, ts=(0.4, 0.5, 0.6), interrupt=lambda: None):
    """[B, 1, 32, 32] in [0, 1]: mean |x0(query) - x0(ref)| over draws x ts on matched noisy sprites, max-normalised."""
    dev = backend.device
    x0 = x0.to(dev).float()
    n = x0.shape[0]
    ref, query, uncond = _expand(ref, n), _expand(query, n), _expand(uncond, n)
    g = torch.Generator(device=dev).manual_seed(seed + 7_777)
    acc = torch.zeros((n, 1, SIZE, SIZE), device=dev)
    for t in ts:
        for _ in range(draws):
            interrupt()
            xt = (1 - t) * x0 + t * torch.randn(x0.shape, generator=g, device=dev)
            d = guided(backend, xt, t, query, uncond, guidance) - guided(backend, xt, t, ref, uncond, guidance)
            acc += (t * d).abs().sum(1, keepdim=True)
    return normalise(acc)


def normalise(m):
    return m / m.flatten(1).max(1).values.clamp(min=1e-8)[:, None, None, None]


def blur3(m):
    k = torch.tensor([[1.0, 2.0, 1.0], [2.0, 4.0, 2.0], [1.0, 2.0, 1.0]], device=m.device) / 16
    return F.conv2d(F.pad(m, (1, 1, 1, 1), mode="replicate"), k[None, None])


def grow(mask, n):
    """Dilate (n > 0) or erode (n < 0) a [B, C, H, W] 0/1 mask by |n| pixels (8-neighbourhood)."""
    if n == 0:
        return mask
    k = 2 * abs(n) + 1
    if n > 0:
        return F.max_pool2d(mask, k, 1, abs(n))
    return 1 - F.max_pool2d(1 - mask, k, 1, abs(n))


def components(mask):
    """4-connected components of a [H, W] bool tensor, largest first: lists of (y, x)."""
    m = mask.bool().cpu().tolist()
    h, w = len(m), len(m[0])
    seen = [[False] * w for _ in range(h)]
    out = []
    for y in range(h):
        for x in range(w):
            if not m[y][x] or seen[y][x]:
                continue
            stack, comp = [(y, x)], []
            seen[y][x] = True
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < h and 0 <= nx < w and m[ny][nx] and not seen[ny][nx]:
                        seen[ny][nx] = True
                        stack.append((ny, nx))
            out.append(comp)
    return sorted(out, key=len, reverse=True)


def despeckle(mask, min_frac=0.25, min_px=3):
    """Keep components of at least min_px pixels and min_frac of the largest; fill enclosed holes."""
    out = torch.zeros_like(mask)
    for b in range(mask.shape[0]):
        comps = components(mask[b, 0] > 0.5)
        for k, comp in enumerate(comps):
            if k == 0 or len(comp) >= max(min_px, min_frac * len(comps[0])):
                for y, x in comp:
                    out[b, 0, y, x] = 1
        for comp in components(out[b, 0] < 0.5):
            if not any(y in (0, SIZE - 1) or x in (0, SIZE - 1) for y, x in comp):
                for y, x in comp:
                    out[b, 0, y, x] = 1
    return out


def map_to_mask(m, threshold=0.5, grow_px=1, silhouette=None, reach=4, room=0):
    """A relevance map [B, 1, 32, 32] -> a 0/1 edit mask (1 = redraw). room: the transparent pixels within `room` px
    of the mask join it, so a new item can take another shape (an axe head beside a blade, a tall hat above a helmet)
    without the body being redrawn."""
    mask = despeckle((normalise(blur3(m)) >= threshold).float())
    mask = grow(mask, grow_px)
    if silhouette is not None:
        mask = mask * grow(silhouette.float(), reach)
        if room:
            mask = torch.maximum(mask, grow(mask, room) * (1 - silhouette.float()))
    return mask


COLOURS = {  # OKLab hue anchors in degrees (chromatic) or a lightness band (neutral)
    "red": ("hue", 25), "orange": ("hue", 55), "brown": ("hue", 60), "gold": ("hue", 85), "yellow": ("hue", 100),
    "green": ("hue", 140), "teal": ("hue", 190), "blue": ("hue", 255), "purple": ("hue", 305),
    "pink": ("hue", 350), "white": ("light", (0.85, 1.01)), "black": ("light", (-0.01, 0.3)),
    "grey": ("light", (0.35, 0.8)),
}


def oklab(rgb):
    """sRGB [..., 3] in [0, 1] -> OKLab [..., 3]."""
    c = torch.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
    r, g, b = c.unbind(-1)
    lms = torch.stack(
        [0.4122214708 * r + 0.5363325363 * g + 0.0514459929 * b,
         0.2119034982 * r + 0.6806995451 * g + 0.1073969566 * b,
         0.0883024619 * r + 0.2817188376 * g + 0.6299787005 * b], -1
    ).clamp(min=0) ** (1 / 3)
    l_, m_, s_ = lms.unbind(-1)
    return torch.stack(
        [0.2104542553 * l_ + 0.7936177850 * m_ - 0.0040720468 * s_,
         1.9779984951 * l_ - 2.4285922050 * m_ + 0.4505937099 * s_,
         0.0259040371 * l_ + 0.7827717662 * m_ - 0.8086757660 * s_], -1
    )


def colour_mask(x, colour, hue_tol=35.0, min_chroma=0.05, neutral_chroma=0.06):
    """Opaque pixels of a colour word, [B, 1, 32, 32] 0/1 (OKLab hue, or lightness for white / black / grey)."""
    kind, value = COLOURS[colour]
    lab = oklab(((x[:, :3].float() + 1) / 2).clamp(0, 1).permute(0, 2, 3, 1))
    light, chroma = lab[..., 0], lab[..., 1:].norm(dim=-1)
    if kind == "hue":
        hue = torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1])) % 360
        hit = (((hue - value + 180) % 360 - 180).abs() <= hue_tol) & (chroma >= min_chroma)
    else:
        hit = (light >= value[0]) & (light <= value[1]) & (chroma < neutral_chroma)
    return (hit & (x[:, 3] > 0)).float()[:, None]


# --- layers ---------------------------------------------------------------------------------------------------------


def bbox(mask):
    ys, xs = torch.nonzero(mask > 0.5, as_tuple=True)
    if len(ys) == 0:
        return None
    return int(ys.min()), int(ys.max()) + 1, int(xs.min()), int(xs.max()) + 1


def shift(x, dy, dx, fill):
    b, c, h, w = x.shape
    out = torch.as_tensor(fill, dtype=x.dtype, device=x.device).reshape(1, -1, 1, 1).expand(b, c, h, w).clone()
    sy0, sy1, sx0, sx1 = max(0, -dy), min(h, h - dy), max(0, -dx), min(w, w - dx)
    if sy1 > sy0 and sx1 > sx0:
        out[:, :, sy0 + dy : sy1 + dy, sx0 + dx : sx1 + dx] = x[:, :, sy0:sy1, sx0:sx1]
    return out


def cut(x, mask):
    """The masked opaque pixels of x on a transparent canvas."""
    m = mask.float().to(x.device) * (x[:, 3:] > 0).float()
    return m * x + (1 - m) * torch.tensor(TRANSPARENT, device=x.device).reshape(1, 4, 1, 1)


def centre_offset(mask):
    box = bbox(mask[0, 0])
    if box is None:
        return 0, 0
    y0, y1, x0, x1 = box
    return (SIZE - (y1 - y0)) // 2 - y0, (SIZE - (x1 - x0)) // 2 - x0


def palette_of(x, mask=None, limit=16):
    """The opaque colours of x[0] (inside mask), most used first: [K, 3] sRGB in [0, 1]."""
    px = ((x[0, :3].float() + 1) * 127.5).round().clamp(0, 255).permute(1, 2, 0).reshape(-1, 3)
    sel = x[0, 3].reshape(-1) > 0
    if mask is not None:
        sel = sel & (mask[0, 0].reshape(-1).to(sel.device) > 0.5)
    colours, counts = torch.unique(px[sel].cpu().long(), dim=0, return_counts=True)
    return colours[counts.argsort(descending=True)[:limit]].float() / 255


def extract_setup(x, mask, pad=3, centre=True):
    """One sprite [1, 4, 32, 32] and its item mask -> (layer, keep, (dy, dx)): the cut item (centred), the keep mask
    for inpaint (the cut pixels and everything outside the grown box kept), and the offset applied."""
    layer = cut(x, mask)
    m = (layer[:, 3:] > 0).float()
    dy, dx = centre_offset(m) if centre else (0, 0)
    layer, m = shift(layer, dy, dx, TRANSPARENT), shift(m, dy, dx, (0.0,))
    region = torch.zeros_like(m)
    box = bbox(m[0, 0])
    if box is not None:
        y0, y1, x0, x1 = box
        region[..., max(0, y0 - pad) : min(SIZE, y1 + pad), max(0, x0 - pad) : min(SIZE, x1 + pad)] = 1
    return layer, 1 - region * (1 - m), (dy, dx)


def composite(base, layer, behind=False):
    """Paper-doll layering: the layer's opaque pixels over base (front) or only where base is transparent (behind)."""
    lo = (layer[:, 3:] > 0).float()
    if behind:
        lo = lo * (base[:, 3:] <= 0).float()
    return lo * layer + (1 - lo) * base
