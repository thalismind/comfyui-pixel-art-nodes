"""Palettes: sprites drawn in a fixed set of colours.

A palette is a list of RGB colours plus how to apply it. snap: every opaque pixel of the finished sprite takes its
nearest palette colour. guide: during sampling the model's x0 estimate (x - t v) is pulled toward its nearest palette
colours with weight `strength` for t <= `t_max`, and the velocity is recomputed from the pulled estimate, so the
remaining steps draw in the palette's colours (flat fills, fewer stray off-palette pixels than a snap alone).
guide+snap (the default, as in the research runs): both. Alpha is never changed. Nearest colour is measured in OKLab with the two colour axes counted twice (the
default: reds stay red, greens stay green) or in plain RGB.
"""

from dataclasses import dataclass

import numpy as np
import torch

PRESETS = {
    "PICO-8": "000000 1D2B53 7E2553 008751 AB5236 5F574F C2C3C7 FFF1E8 FF004D FFA300 FFEC27 00E436 29ADFF 83769C "
    "FF77A8 FFCCAA",
    "NES": "7C7C7C 0000FC 0000BC 4428BC 940084 A80020 A81000 881400 503000 007800 006800 005800 004058 000000 BCBCBC "
    "0078F8 0058F8 6844FC D800CC E40058 F83800 E45C10 AC7C00 00B800 00A800 00A844 008888 F8F8F8 3CBCFC 6888FC "
    "9878F8 F878F8 F85898 F87858 FCA044 F8B800 B8F818 58D854 58F898 00E8D8 787878 A4E4FC B8B8F8 D8B8F8 F8B8F8 "
    "F8A4C0 F0D0B0 FCE0A8 F8D878 D8F878 B8F8B8 B8F8D8 00FCFC",
    "Game Boy": "0F380F 306230 8BAC0F 9BBC0F",
}
MODES = ("guide+snap", "guide", "snap")
DISTANCES = ("oklab", "rgb")


@dataclass(frozen=True)
class Palette:
    colors: tuple  # ((r, g, b), ...) in 0-255
    mode: str = "guide+snap"
    strength: float = 1.0
    t_max: float = 0.3
    distance: str = "oklab"


def parse_hex(text):
    """"#rrggbb, rrggbb ..." (commas, spaces or new lines) -> ((r, g, b), ...)."""
    out = []
    for token in text.replace(",", " ").split():
        h = token.strip().lstrip("#")
        if len(h) != 6:
            raise ValueError(f"not an #rrggbb colour: {token!r}")
        out.append(tuple(int(h[i : i + 2], 16) for i in (0, 2, 4)))
    if not out:
        raise ValueError("the palette has no colours")
    return tuple(dict.fromkeys(out))


METHODS = ("most_common", "median_cut", "k_means", "octree")
SORTS = ("frequency", "luminance")


def pixels(image, mask=None, alpha_threshold=0.5, ignore_background=False):
    """IMAGE [B, H, W, 3 or 4] (first image) -> uint8 [N, 3] of its opaque pixels. Alpha comes from a 4th channel or
    from `mask` (Load Image's MASK, 1 = transparent). ignore_background drops the most common colour on the image's
    border (for RGB images drawn on a flat background)."""
    x = image[0].float().clamp(0, 1)
    rgb = (x[..., :3] * 255).round().to(torch.uint8).numpy()
    if x.shape[-1] == 4:
        alpha = x[..., 3].numpy()
    elif mask is not None:
        alpha = 1 - mask[0].float().numpy()
    else:
        alpha = np.ones(rgb.shape[:2], np.float32)
    keep = alpha >= alpha_threshold
    if ignore_background:
        border = np.concatenate([rgb[0], rgb[-1], rgb[:, 0], rgb[:, -1]])
        bkeep = np.concatenate([keep[0], keep[-1], keep[:, 0], keep[:, -1]])
        if bkeep.any():
            cols, counts = np.unique(border[bkeep], axis=0, return_counts=True)
            keep &= ~(rgb == cols[counts.argmax()]).all(-1)
    out = rgb[keep]
    if not len(out):
        raise ValueError("the reference image has no opaque pixels")
    return out


def quantize_bits(px, bits):
    """Keep `bits` bits per channel (centre of each bucket), merging near-identical shades. 0 or 8: unchanged."""
    if not bits or bits >= 8:
        return px
    step = 1 << (8 - bits)
    return ((px.astype(np.int32) // step) * step + step // 2).clip(0, 255).astype(np.uint8)


def _space(rgb_u8, distance):
    t = torch.from_numpy(np.asarray(rgb_u8, np.float32) / 255)
    if distance == "oklab":
        return (oklab(t) * t.new_tensor([1.0, 2.0, 2.0])).numpy()
    return t.numpy()


def _k_means(cols, counts, k, distance, iters=12):
    """Weighted k-means on the unique colours in the distance space, started from the k most common (no randomness)."""
    pts = _space(cols, distance)
    order = np.argsort(-counts, kind="stable")
    centres = pts[order[:k]].copy()
    for _ in range(iters):
        label = ((pts[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
        for j in range(len(centres)):
            m = label == j
            if m.any():
                centres[j] = (pts[m] * counts[m, None]).sum(0) / counts[m].sum()
    label = ((pts[:, None] - centres[None]) ** 2).sum(-1).argmin(1)
    out, weight = [], []
    for j in range(len(centres)):  # each cluster is represented by its most common member colour (a real colour)
        m = np.flatnonzero(label == j)
        if len(m):
            out.append(cols[m[counts[m].argmax()]])
            weight.append(counts[m].sum())
    return np.array(out), np.array(weight)


def _pil(px, k, method):
    from PIL import Image

    strip = Image.fromarray(np.ascontiguousarray(px[None]), "RGB")
    q = strip.quantize(colors=k, method=Image.Quantize.MEDIANCUT if method == "median_cut" else Image.Quantize.FASTOCTREE)
    idx = np.asarray(q).reshape(-1)
    pal = np.array(q.getpalette()[: 3 * 256]).reshape(-1, 3)
    used, counts = np.unique(idx, return_counts=True)
    return pal[used].astype(np.uint8), counts


def merge_close(cols, counts, threshold, distance):
    """Merge entries closer than `threshold` (OKLab distance with doubled colour axes, or RGB in [0, 1]); the more
    common colour of a pair survives and takes the other's count."""
    if threshold <= 0 or len(cols) < 2:
        return cols, counts
    order = np.argsort(-counts, kind="stable")
    cols, counts = cols[order], counts[order].astype(np.int64)
    pts = _space(cols, distance)
    keep, total = [], []
    for i in range(len(cols)):
        for j, k in enumerate(keep):
            if np.sqrt(((pts[i] - pts[k]) ** 2).sum()) < threshold:
                total[j] += counts[i]
                break
        else:
            keep.append(i)
            total.append(counts[i])
    return cols[keep], np.array(total)


def reduce(px, max_colors=8, method="most_common", bits=5, merge=0.03, min_share=0.0, sort="frequency",
           keep_darkest=False, distance="oklab"):
    """Opaque pixels uint8 [N, 3] -> (colours ((r, g, b), ...), counts): pre-quantise to `bits` per channel, drop
    colours under `min_share` of the pixels, pick at most `max_colors` by `method`, merge entries closer than `merge`,
    optionally make sure the darkest colour (the outline) is kept, then sort."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    px = quantize_bits(np.asarray(px, np.uint8).reshape(-1, 3), bits)
    cols, counts = np.unique(px, axis=0, return_counts=True)
    darkest = cols[_space(cols, "oklab")[:, 0].argmin()]
    if min_share > 0:
        keep = counts >= min_share * counts.sum()
        if keep.any():
            px = px[np.isin(px.view([("", px.dtype)] * 3).ravel(), cols[keep].view([("", cols.dtype)] * 3).ravel())]
            cols, counts = cols[keep], counts[keep]
    k = max_colors if max_colors > 0 else len(cols)
    if len(cols) <= k or method == "most_common":
        order = np.argsort(-counts, kind="stable")[:k]
        cols, counts = cols[order], counts[order]
    elif method == "k_means":
        cols, counts = _k_means(cols, counts, k, distance)
    else:
        cols, counts = _pil(px, k, method)
    cols, counts = merge_close(cols, counts, merge, distance)
    if keep_darkest and not (cols == darkest).all(-1).any():
        if len(cols) >= k:
            last = counts.argmin()
            cols, counts = np.delete(cols, last, 0), np.delete(counts, last)
        cols, counts = np.vstack([cols, darkest[None]]), np.append(counts, 0)
    if sort == "luminance":
        order = np.argsort(_space(cols, "oklab")[:, 0], kind="stable")
    else:
        order = np.argsort(-counts, kind="stable")
    return tuple(tuple(int(v) for v in c) for c in cols[order]), counts[order]


def fit(colors, px, max_colors, distance="oklab"):
    """A preset or custom palette cut down to the `max_colors` entries the image's pixels use most (each pixel counted
    for its nearest entry)."""
    pal = np.array(colors, np.uint8)
    d = ((_space(np.asarray(px, np.uint8), distance)[:, None] - _space(pal, distance)[None]) ** 2).sum(-1)
    counts = np.bincount(d.argmin(1), minlength=len(pal))
    order = [i for i in np.argsort(-counts, kind="stable") if counts[i] > 0][: max_colors or len(pal)]
    return tuple(colors[i] for i in order)


def swatch(colors, block=24, per_row=16, gap=2):
    """A ComfyUI IMAGE [1, H, W, 3] (float 0-1) of square colour blocks in palette order, `per_row` to a row, on a
    dark grey ground with `gap` pixels between blocks: plugs into Preview Image or Save Image."""
    n = len(colors)
    cols = min(n, per_row)
    rows = (n + per_row - 1) // per_row
    img = torch.full((gap + rows * (block + gap), gap + cols * (block + gap), 3), 0.2)
    for i, c in enumerate(colors):
        y, x = gap + (i // per_row) * (block + gap), gap + (i % per_row) * (block + gap)
        img[y : y + block, x : x + block] = torch.tensor(c, dtype=torch.float32) / 255
    return img[None]


def to_hex(colors):
    return ", ".join("#%02x%02x%02x" % c for c in colors)


def oklab(rgb):
    """[..., 3] sRGB in [0, 1] -> OKLab."""
    c = rgb.clamp(0, 1)
    c = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    m1 = rgb.new_tensor(
        [[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
         [0.0883024619, 0.2817188376, 0.6299787005]]
    )
    m2 = rgb.new_tensor(
        [[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
         [0.0259040371, 0.7827717662, -0.8086757660]]
    )
    return ((c @ m1.T).clamp(min=0) ** (1 / 3)) @ m2.T


def nearest(x, palette):
    """x [B, 4, H, W] in model space -> x with each pixel's RGB replaced by its nearest palette colour (alpha kept)."""
    pal = torch.tensor(palette.colors, dtype=torch.float32, device=x.device) / 255  # [K, 3] in [0, 1]
    rgb = ((x[:, :3].float().permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)  # [B, H, W, 3]
    if palette.distance == "oklab":
        w = rgb.new_tensor([1.0, 2.0, 2.0])
        d = (((oklab(rgb)[..., None, :] - oklab(pal)) * w) ** 2).sum(-1)
    else:
        d = ((rgb[..., None, :] - pal) ** 2).sum(-1)
    snapped = (pal[d.argmin(-1)] * 2 - 1).permute(0, 3, 1, 2).to(x.dtype)
    return torch.cat([snapped, x[:, 3:]], 1)


def quantize(x, palette):
    """Opaque pixels of x [B, 4, H, W] (model space) take their nearest colour; transparent ones are unchanged."""
    return torch.where(x[:, 3:] > 0, nearest(x, palette), x)


def snap(x, palette):
    """The finished sprite: quantized when the palette's mode snaps (snap, guide+snap), else unchanged."""
    if palette is None or "snap" not in palette.mode:
        return x
    return quantize(x, palette)


def snap_image(image, palette, mask=None):
    """A ComfyUI IMAGE [B, H, W, 3 or 4] in the palette (always quantized). Alpha from a 4th channel or `mask`
    (1 = transparent) decides which pixels are opaque; the alpha channel itself is kept."""
    x = image.float().clamp(0, 1)
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        alpha = 1 - mask.float().reshape(-1, *x.shape[1:3], 1).expand(x.shape[0], -1, -1, -1)
    else:
        alpha = torch.ones_like(x[..., :1])
    model = torch.cat([x[..., :3] * 2 - 1, (alpha >= 0.5).float() * 2 - 1], -1).permute(0, 3, 1, 2)
    rgb = ((quantize(model, palette)[:, :3].permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)
    return torch.cat([rgb, x[..., 3:]], -1) if x.shape[-1] == 4 else rgb


def guide(palette):
    """An x0 hook for sampling.sample: x0 -> x0 + strength (quantize(x0) - x0) for t <= t_max (guide modes)."""
    if palette is None or "guide" not in palette.mode or palette.strength == 0:
        return None

    def hook(x0, t):
        if t > palette.t_max + 1e-6:
            return x0
        return x0 + palette.strength * (quantize(x0.clamp(-1, 1), palette) - x0)

    return hook
