"""Sampler guides: x0 hooks (structure, shading, symmetry) and autoguidance, chained as one PIXEL_GUIDE value.

Every hook edits the guided x0 estimate (x - t v) of each evaluation inside a t window, like palette guidance
(palette.py); the sampler recomputes the velocity and the self-conditioning input from the edited estimate. Written
from the papers and the Solstice inference research of 2026-12-12 (structure guide, symmetry guide, autoguidance
after Karras et al. 2024, "Guiding a Diffusion Model with a Bad Version of Itself").

Structure guide, on a weight lam(t) that is `strength` at t = 1 and ramps to 0 at t_end (or stays constant to t_end
with exact=True):
    silhouette M in {0, 1}:  alpha <- a + lam ((2M - 1) - a), RGB outside M pulled toward 0 with the same weight
    layout C (RGBA, whole canvas): the k x k block means of x0 move toward C's, x0 <- x0 + lam (P(C) - P(x0)), where
        P is the exact block-mean projection (P(P(x)) = P(x)), so detail below the block size is untouched
    source sprite S (optional): on the 1 px inner edge of M where S is opaque and dark, RGB <- RGB + lam (S - RGB),
        which keeps the finished sprite's own outline while the prompt refills the inside. Edge pixels that are not
        dark (art without an outline) are left to the model: held, they would leave a rim of the old colour
Shading guide (recolour; after Geng, Park and Owens 2024, "Factorized Diffusion": hold one component of a picture and
let the prompt draw the rest), for t >= t_end, with y(.) the mean of R, G and B in [0, 1]:
    g = mean of y(x0) over the source's silhouette / mean of y(S), in [0.4, 3] (1 with match_brightness off)
    RGB <- RGB + strength (clip(g y(S)) - y(x0)) on every channel;  alpha <- S's;  RGB outside the silhouette <- 0
Symmetry guide: x0 <- x0 + s ((x0 + mirror(x0)) / 2 - x0) inside [t_start, t_end]; at s = 1 the estimate is exactly
mirror-symmetric.
"""

from dataclasses import dataclass

import torch
import torch.nn.functional as F

SIZE = 32
DARK = 0.25  # an edge pixel is outline below this mean of R, G and B (99% of the edge of Solstice's own sprites)


@dataclass(frozen=True)
class X0Guide:
    """An x0 hook with a name for the report: hook(x0 [B, 4, H, W] model space, t) -> x0."""

    kind: str
    hook: object
    silhouette: object = None  # [32, 32] bool, structure guides only (the reranker's mask IoU)


@dataclass(frozen=True)
class Autoguide:
    """v += scale (v_c - v_c,weak) for t_start <= t <= t_end. weak: a PIXEL_MODEL spec, or None for the same model
    with its looped core run once."""

    weak: object
    scale: float
    t_start: float
    t_end: float
    kind: str = "autoguidance"


def chain(guides, item):
    return (*(guides or ()), item)


def x0_hook(guides, *extra):
    """One hook running every X0Guide of the chain in order, then the extra hooks (e.g. the palette guide)."""
    hooks = [g.hook for g in (guides or ()) if isinstance(g, X0Guide)] + [h for h in extra if h is not None]
    if not hooks:
        return None
    if len(hooks) == 1:
        return hooks[0]

    def hook(x0, t):
        for h in hooks:
            x0 = h(x0, t)
        return x0

    return hook


def autoguidance(guides):
    """The last Autoguide of the chain, or None."""
    found = [g for g in (guides or ()) if isinstance(g, Autoguide)]
    return found[-1] if found else None


def silhouette(guides):
    found = [g.silhouette for g in (guides or ()) if isinstance(g, X0Guide) and g.silhouette is not None]
    return found[-1] if found else None


def symmetric(guides):
    return any(isinstance(g, X0Guide) and g.kind == "symmetry" for g in (guides or ()))


def weight(t, t_lo, t_hi, strength, ramp):
    """0 outside [t_lo, t_hi]; inside, `strength`, or with ramp strength (t - t_lo) / (t_hi - t_lo), which falls to
    0 at t_lo (the guide lets go as the sprite settles)."""
    if t < t_lo - 1e-6 or t > t_hi + 1e-6:
        return 0.0
    if not ramp or t_hi <= t_lo:
        return strength
    return strength * (t - t_lo) / (t_hi - t_lo)


# --- symmetry -------------------------------------------------------------------------------------------------


def mirror(x, axis="horizontal"):
    """Exact flip about the canvas centre: horizontal mirrors left and right (a vertical mirror line), vertical
    mirrors top and bottom."""
    return torch.flip(x, [-1 if axis == "horizontal" else -2])


def symmetry_hook(strength=1.0, t_start=0.5, t_end=1.0, axis="horizontal"):
    def hook(x0, t):
        s = weight(t, t_start, t_end, strength, False)
        if not s:
            return x0
        mean = (x0 + mirror(x0, axis)) / 2  # a + b == b + a in floating point: exactly symmetric
        return mean if s == 1 else x0 + s * (mean - x0)

    return hook


# --- structure ------------------------------------------------------------------------------------------------


def block_project(x, k):
    """k x k block means repeated: an exact projection. x [B, C, H, W] with H, W divisible by k."""
    return F.interpolate(F.avg_pool2d(x, k), scale_factor=k, mode="nearest")


def fill_closed(lines):
    """A closed outline drawing -> its filled silhouette: every pixel the border cannot reach through 4-connected
    non-line pixels, plus the lines. An 8-connected (diagonal) line still closes a shape. lines [H, W] bool."""
    lines = lines.bool()
    outside = torch.zeros_like(lines)
    free = ~lines
    outside[0], outside[-1], outside[:, 0], outside[:, -1] = free[0], free[-1], free[:, 0], free[:, -1]
    while True:
        grown = outside.clone()
        grown[1:] |= outside[:-1]
        grown[:-1] |= outside[1:]
        grown[:, 1:] |= outside[:, :-1]
        grown[:, :-1] |= outside[:, 1:]
        grown &= free
        if torch.equal(grown, outside):
            return ~outside
        outside = grown


def preset(name):
    """Hand-drawn style silhouettes from the research (bool [32, 32])."""
    yy, xx = torch.meshgrid(torch.arange(SIZE, dtype=torch.float32), torch.arange(SIZE, dtype=torch.float32),
                            indexing="ij")
    dx = (xx - 15.5).abs()
    if name == "circle":
        return (yy - 16) ** 2 + (xx - 15.5) ** 2 <= 11**2
    if name == "shield":
        top = (dx <= 10) & (yy >= 5) & (yy <= 16)
        return top | ((yy > 16) & (yy <= 28) & (dx <= 10 * (28 - yy) / 12))
    if name == "tall bar":
        return (dx <= 5) & (yy >= 3) & (yy <= 29)
    if name == "wide bar":
        return ((yy - 15.5).abs() <= 5) & (xx >= 3) & (xx <= 28)
    raise ValueError(f"unknown shape preset {name!r}")


PRESETS = ("circle", "shield", "tall bar", "wide bar")


def to_canvas(mask, lines=False):
    """A ComfyUI MASK [H, W] or [B, H, W] (first one) at any size -> bool [32, 32]: area mean > 0.5, or with lines
    any set pixel in the cell (so a thin outline drawn on a larger canvas survives)."""
    m = mask.float()
    m = m.reshape(-1, *m.shape[-2:])[:1, None]
    if tuple(m.shape[-2:]) != (SIZE, SIZE):
        m = F.adaptive_max_pool2d(m, SIZE) if lines else F.interpolate(m, size=(SIZE, SIZE), mode="area")
    return m[0, 0] > 0.5


def layout_target(image, mask=None):
    """A layout IMAGE [B, H, W, 3|4] (first one) + optional Load Image MASK (1 = transparent) -> model-space
    [1, 4, 32, 32]: transparent pixels are alpha -1 with RGB 0, so empty areas are guided too."""
    x = image[:1].float().clamp(0, 1)
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        alpha = 1 - mask.float().reshape(-1, *mask.shape[-2:])[:1, ..., None]
    else:
        alpha = torch.ones_like(x[..., :1])
    rgba = torch.cat([x[..., :3], alpha], -1).permute(0, 3, 1, 2)
    if tuple(rgba.shape[-2:]) != (SIZE, SIZE):
        rgba = F.interpolate(rgba, size=(SIZE, SIZE), mode="area")
    opaque = (rgba[:, 3:] > 0.5).float()
    return torch.cat([(rgba[:, :3] * 2 - 1) * opaque, opaque * 2 - 1], 1)


def inner_edge(silhouette):
    """The silhouette's pixels with an empty pixel (or the canvas border) above, below, left or right. bool [H, W]."""
    p = F.pad(silhouette.bool(), (1, 1, 1, 1))
    return p[1:-1, 1:-1] & ~(p[:-2, 1:-1] & p[2:, 1:-1] & p[1:-1, :-2] & p[1:-1, 2:])


def model_space(rgba):
    """RGBA [32, 32, 4] in 0..1 with binary alpha -> [1, 4, 32, 32] in -1..1, RGB 0 where transparent."""
    x = rgba.permute(2, 0, 1)[None].float()
    return torch.cat([(x[:, :3] * 2 - 1) * x[:, 3:], x[:, 3:] * 2 - 1], 1)


def shading_hook(source, strength=0.7, t_end=0.2, match_brightness=True):
    """source: model-space [1, 4, 32, 32] (see model_space). The silhouette is held whatever the strength."""
    m = (source[:, 3:] > 0).float()
    y = (source[:, :3].mean(1, keepdim=True) + 1) / 2 * m
    mean = y.sum() / m.sum().clamp(min=1)

    def hook(x0, t):
        if t < t_end - 1e-6:
            return x0
        mm, target = m.to(x0), y.to(x0)
        own = x0[:, :3].mean(1, keepdim=True)
        if match_brightness:
            want = ((own.clamp(-1, 1) + 1) / 2 * mm).sum((1, 2, 3), keepdim=True) / mm.sum().clamp(min=1)
            target = target * (want / mean.to(x0).clamp(min=0.02)).clamp(0.4, 3.0)
        rgb = (x0[:, :3] + strength * (target.clamp(0, 1) * 2 - 1 - own)) * mm
        return torch.cat([rgb, (mm * 2 - 1).expand_as(own)], 1)

    return hook


def structure_hook(silhouette=None, layout=None, strength=1.0, t_end=0.2, exact=False, layout_strength=1.0,
                   block=4, clear_rgb=True, source=None):
    """silhouette bool [32, 32] or None; layout model-space [1, 4, 32, 32] or None (see layout_target); source
    model-space [1, 4, 32, 32] or None: its dark outline is held on the silhouette's 1 px inner edge."""
    ramp = not exact
    m = None if silhouette is None else silhouette.float()[None, None]
    edge = None
    if m is not None and source is not None:
        dark = (source[:, 3:] > 0) & ((source[:, :3].mean(1, keepdim=True) + 1) / 2 < DARK)
        edge = (inner_edge(silhouette) & dark).float()
    lay = None if layout is None else block_project(layout, block)

    def hook(x0, t):
        out = x0
        if m is not None:
            lam = weight(t, t_end, 1.0, strength, ramp)
            if lam:
                mm = m.to(x0)
                a = out[:, 3:4] + lam * ((2 * mm - 1) - out[:, 3:4])
                rgb = out[:, :3] - lam * (1 - mm) * out[:, :3] if clear_rgb else out[:, :3]
                if edge is not None:
                    rgb = rgb + lam * edge.to(x0) * (source[:, :3].to(x0) - rgb)
                out = torch.cat([rgb, a], 1)
        if lay is not None:
            lam = weight(t, t_end, 1.0, layout_strength, ramp)
            if lam:
                out = out + lam * (lay.to(x0) - block_project(out, block))
        return out

    return hook
