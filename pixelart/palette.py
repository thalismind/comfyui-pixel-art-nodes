"""Palettes: sprites drawn in a fixed set of colours.

A palette is a list of RGB colours plus how to apply it. Alpha is never changed.

- guide+snap (default, palette lock): during sampling the model's x0 estimate (x - t v) is pulled toward each pixel's
  nearest palette colour and the velocity is recomputed from the pulled estimate, so the remaining steps draw in the
  palette (flat fills, fewer stray pixels than a snap alone); then every opaque pixel is snapped exactly. The pull
  starts at t = t_max and, with schedule=ramp (default), rises linearly to `strength` at t = 0; schedule=flat pulls
  with `strength` throughout. t_max 0.5 + ramp keeps the drawing and the prompt's colours (palette-lock research,
  2026-12-15); earlier or flat pulls from 0.5 recolour the subject (red dragons turn brown) or redraw it.
- guide: the same pull, no snap.
- snap: the finished sprite's opaque pixels take their nearest colour (optionally with ordered dithering).
- scheme: the palette's colours give 2-4 hues; while sampling each coloured pixel's OKLab hue is turned toward the
  nearest scheme hue (lightness and chroma kept, greys untouched), then turned the whole way at the end. No snap.

Nearest colour: match=colour uses OKLab with the two colour axes counted twice (reds stay red, greens stay green) or
plain RGB (distance=rgb); match=tone stretches each sprite's lightness over the palette's lightness range and matches
on lightness alone (Game Boy greens, two-colour sets); match=auto picks tone for two-colour and single-hue palettes.
sprite_colors > 0 keeps only the entries each sprite uses most; outline > 0 makes opaque pixels darker than that OKLab
lightness black (outlines in palettes with no black).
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
    "Endesga 32": "BE4A2F D77643 EAD4AA E4A672 B86F50 733E39 3E2731 A22633 E43B44 F77622 FEAE34 FEE761 63C74D 3E8948 "
    "265C42 193C3E 124E89 0099DB 2CE8F5 FFFFFF C0CBDC 8B9BB4 5A6988 3A4466 262B44 181425 FF0044 68386C B55088 "
    "F6757A E8B796 C28569",
}
MODES = ("guide+snap", "guide", "snap", "scheme")
DISTANCES = ("oklab", "rgb")
MATCHES = ("auto", "colour", "tone")
SCHEDULES = ("ramp", "flat")
NEUTRAL_CHROMA = 0.04   # pixels (and scheme colours) under this OKLab chroma count as greys
BAYER4 = torch.tensor([[0, 8, 2, 10], [12, 4, 14, 6], [3, 11, 1, 9], [15, 7, 13, 5]], dtype=torch.float32) / 16 - 15 / 32


@dataclass(frozen=True)
class Palette:
    colors: tuple  # ((r, g, b), ...) in 0-255
    mode: str = "guide+snap"
    strength: float = 1.0
    t_max: float = 0.5
    distance: str = "oklab"
    schedule: str = "ramp"
    match: str = "auto"
    sprite_colors: int = 0
    outline: float = 0.0
    dither: float = 0.0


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


def from_oklab(lab):
    """OKLab [..., 3] -> sRGB [..., 3] in [0, 1] (clipped)."""
    m2 = lab.new_tensor([[1.0, 0.3963377774, 0.2158037573], [1.0, -0.1055613458, -0.0638541728],
                         [1.0, -0.0894841775, -1.2914855480]])
    m1 = lab.new_tensor([[4.0767416621, -3.3077115913, 0.2309699292], [-1.2684380046, 2.6097574011, -0.3413193965],
                         [-0.0041960863, -0.7034186147, 1.7076147010]])
    lin = (((lab @ m2.T) ** 3) @ m1.T).clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=0.0031308) ** (1 / 2.4) - 0.055).clamp(0, 1)


def _rgb(x):
    """Model space x [B, 4, H, W] -> sRGB [B, H, W, 3] in [0, 1]."""
    return ((x[:, :3].float().permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)


def _model(rgb, x):
    return torch.cat([(rgb * 2 - 1).permute(0, 3, 1, 2).to(x.dtype), x[:, 3:]], 1)


def _colours(palette, device):
    return torch.tensor(palette.colors, dtype=torch.float32, device=device) / 255  # [K, 3] in [0, 1]


def tone_palette(colors):
    """True for palettes better matched by tone than by colour: two colours, or every coloured entry within 50
    degrees of hue (Game Boy greens, sepia ramps)."""
    if len(colors) <= 2:
        return True
    lab = oklab(torch.tensor(colors, dtype=torch.float32) / 255)
    hue = torch.atan2(lab[:, 2], lab[:, 1])[lab[:, 1:].norm(dim=-1) > NEUTRAL_CHROMA]
    if len(hue) < 2:
        return True
    diff = torch.remainder(hue[:, None] - hue[None] + torch.pi, 2 * torch.pi) - torch.pi
    return bool(diff.abs().max() < torch.pi * 50 / 180)


def _match(palette):
    if palette.match == "auto":
        return "tone" if tone_palette(palette.colors) else "colour"
    return palette.match


def assign(x, palette, allowed=None, dither=0.0):
    """x [B, 4, H, W] -> long [B, H, W]: each pixel's nearest palette entry (see the module docstring for match and
    distance). allowed: bool [B, K] limiting each sprite to some entries. dither: ordered 4x4 Bayer offsets of this
    size in OKLab lightness added before matching."""
    pal = _colours(palette, x.device)
    rgb = _rgb(x)
    if _match(palette) == "tone":
        q, p = oklab(rgb)[..., 0], oklab(pal)[:, 0]
        for i in range(len(q)):   # each sprite's opaque 2nd-98th percentile lightness -> the palette's range
            m = x[i, 3] > 0
            vals = q[i][m] if m.any() else q[i].reshape(-1)
            lo, hi = torch.quantile(vals, 0.02), torch.quantile(vals, 0.98)
            q[i] = (q[i] - lo) / (hi - lo).clamp(min=1e-3) * (p.max() - p.min()) + p.min()
        q, p = q[..., None], p[:, None]
    elif palette.distance == "oklab":
        w = rgb.new_tensor([1.0, 2.0, 2.0])
        q, p = oklab(rgb) * w, oklab(pal) * w
    else:
        q, p = rgb, pal
    if dither:
        h, w_ = q.shape[1:3]
        bayer = BAYER4.to(q.device).repeat((h + 3) // 4, (w_ + 3) // 4)[:h, :w_]
        q = q.clone()
        if _match(palette) == "colour" and palette.distance == "rgb":
            q += bayer[..., None] * dither
        else:
            q[..., 0] += bayer * dither   # OKLab lightness
    d = ((q[..., None, :] - p) ** 2).sum(-1)    # [B, H, W, K]
    if allowed is not None:
        d = d + (~allowed.to(d.device))[:, None, None, :] * 1e4
    return d.argmin(-1)


def nearest(x, palette, allowed=None, dither=0.0):
    """x [B, 4, H, W] in model space -> x with each pixel's RGB replaced by its nearest palette colour (alpha kept)."""
    return _model(_colours(palette, x.device)[assign(x, palette, allowed, dither)], x)


def limit(x, palette, k):
    """bool [B, K]: for each sprite the k palette entries its opaque pixels use most."""
    n = len(palette.colors)
    idx = assign(x, palette)
    counts = torch.stack([torch.bincount(i[m], minlength=n) for i, m in zip(idx, x[:, 3] > 0)])
    top = torch.sort(counts, dim=1, descending=True, stable=True).indices[:, :k]
    return torch.zeros(len(x), n, dtype=torch.bool, device=x.device).scatter_(1, top, True)


def _dark(x, threshold):
    return (oklab(_rgb(x))[..., 0] < threshold)[:, None] & (x[:, 3:] > 0)


def quantize(x, palette, allowed=None, dither=0.0):
    """Opaque pixels of x [B, 4, H, W] (model space) take their nearest colour; transparent ones are unchanged.
    sprite_colors and outline of the palette apply (allowed: precomputed sprite_colors entries)."""
    if allowed is None and 0 < palette.sprite_colors < len(palette.colors):
        allowed = limit(x, palette, palette.sprite_colors)
    out = torch.where(x[:, 3:] > 0, nearest(x, palette, allowed, dither), x)
    if palette.outline:
        out = torch.where(_dark(x, palette.outline), torch.cat([-torch.ones_like(x[:, :3]), x[:, 3:]], 1), out)
    return out


def scheme_shift(x, palette, amount):
    """Turn each coloured pixel's OKLab hue toward the nearest scheme hue (the palette's coloured entries) by `amount`
    (0-1), keeping lightness and chroma; greys stay grey."""
    lab = oklab(_rgb(x))
    target = oklab(_colours(palette, x.device))
    target = target[target[:, 1:].norm(dim=-1) > NEUTRAL_CHROMA]
    if not len(target):
        return x
    hue = torch.atan2(lab[..., 2], lab[..., 1])
    chroma = lab[..., 1:].norm(dim=-1)
    diff = torch.remainder(torch.atan2(target[:, 2], target[:, 1]) - hue[..., None] + torch.pi, 2 * torch.pi) - torch.pi
    turn = diff.gather(-1, diff.abs().argmin(-1, keepdim=True))[..., 0] * amount * (chroma > NEUTRAL_CHROMA)
    new = hue + turn
    out = _model(from_oklab(torch.stack([lab[..., 0], chroma * torch.cos(new), chroma * torch.sin(new)], -1)), x)
    return torch.where(x[:, 3:] > 0, out, x)


def snap(x, palette):
    """The finished sprite: quantized when the palette's mode snaps (snap, guide+snap), hues turned all the way for
    scheme, else unchanged."""
    if palette is None:
        return x
    if palette.mode == "scheme":
        return scheme_shift(x, palette, 1.0)
    if "snap" not in palette.mode:
        return x
    return quantize(x, palette, dither=palette.dither if palette.mode == "snap" else 0.0)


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
    rgb = ((quantize(model, palette, dither=palette.dither)[:, :3].permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)
    return torch.cat([rgb, x[..., 3:]], -1) if x.shape[-1] == 4 else rgb


def weight(palette, t):
    """The pull's weight at t: 0 above t_max; ramp rises linearly to strength at t = 0, flat is strength."""
    if t > palette.t_max + 1e-6:
        return 0.0
    if palette.schedule == "ramp" and palette.mode != "scheme":
        return palette.strength * min(1.0, (palette.t_max - t) / max(palette.t_max, 1e-6))
    return palette.strength


def guide(palette):
    """An x0 hook for sampling.sample: x0 -> x0 + w(t) (quantize(x0) - x0) (guide modes), or the hue turn (scheme)."""
    if palette is None or palette.mode == "snap" or palette.strength == 0:
        return None
    state = {}

    def hook(x0, t):
        w = weight(palette, t)
        if not w:
            return x0
        x0 = x0.clamp(-1, 1)
        if palette.mode == "scheme":
            return scheme_shift(x0, palette, w)
        if 0 < palette.sprite_colors < len(palette.colors) and "allowed" not in state:
            state["allowed"] = limit(x0, palette, palette.sprite_colors)
        return x0 + w * (quantize(x0, palette, state.get("allowed")) - x0)

    return hook
