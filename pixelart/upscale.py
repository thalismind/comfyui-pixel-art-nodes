"""Pixel Art Upscale: six pixel-art scalers, written for this pack from the published descriptions of each method.

- nearest: every pixel becomes a block. Any whole number.
- Scale2x (the same rules as EPX) and Scale3x: Andrea Mazzoleni's rule tables, https://www.scale2x.it/algorithm. EPX
  is Eric Johnston's. 4x is Scale2x run twice.
- MMPX: Morgan McGuire and Mara Gagiu, "MMPX Style-Preserving Pixel Art Magnification", Journal of Computer Graphics
  Techniques 10(2), 2021, section 4. 4x is MMPX run twice.
- xBR: Hyllian, "xBR algorithm tutorial", https://forums.libretro.com/t/xbr-algorithm-tutorial/123.
- thin lines: this pack's own. Scale2x or Scale3x, then dark lines are thinned back to 1 px.

Every scaler works on whole numbers: one int32 per pixel, 0xRRGGBB for an opaque pixel and CLEAR for a transparent one,
so all transparent pixels are one colour. The rules compare one image, `k`, and copy pixels of others, `images` or `c`:
`similar` makes a `k` in which near-equal colours are equal, while the picture keeps its own colours. The rules are
written once against `xp`, which is numpy or torch, and nothing is computed in floating point, so both give the same
pixels. NumPy is faster for a few sprites and PyTorch for large batches or pictures: see TORCH_FROM.
"""

from fractions import Fraction
from functools import lru_cache
from math import lcm

import numpy as np
import torch

from .composite import to_rgba

CLEAR = 1 << 24
THIN = "thin lines (Scale2x / Scale3x)"
METHODS = ("nearest", "Scale2x", "Scale3x", "MMPX", "xBR", THIN)
SCALES = {"Scale2x": (2, 4), "Scale3x": (3,), "MMPX": (2, 4), "xBR": (2, 3, 4), THIN: (2, 3)}
MAX_SCALE = 32
TORCH_FROM = 48 * 32 * 32  # source pixels (48 sprites) from which PyTorch runs instead of NumPy


def check(method, scale):
    """Stop with an error that names the allowed sizes."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if method == "nearest":
        if not 1 <= scale <= MAX_SCALE:
            raise ValueError(f"nearest takes a scale from 1 to {MAX_SCALE}, not {scale}")
    elif scale not in SCALES[method]:
        sizes = " or ".join(f"{s}x" for s in SCALES[method])
        others = ", ".join(m for m in METHODS if m == "nearest" or scale in SCALES[m])
        raise ValueError(f"{method} scales by {sizes}, not {scale}x. For {scale}x use: {others}")


# --- shared helpers; c is always [B, H, W] ---

def _index(xp, values, like):
    return np.asarray(values) if xp is np else torch.as_tensor(values, device=like.device)


def _pad(xp, c, r, outside=None):
    """r more pixels on every side: the nearest edge pixel, or `outside` ([B] bool) images get CLEAR there."""
    h, w = c.shape[1:]
    rows, cols = np.arange(-r, h + r), np.arange(-r, w + r)
    out = c[:, _index(xp, rows.clip(0, h - 1), c)][:, :, _index(xp, cols.clip(0, w - 1), c)]
    if outside is not None:
        ring = ((rows < 0) | (rows >= h))[:, None] | ((cols < 0) | (cols >= w))[None]
        out = xp.where(_index(xp, ring, c)[None] & outside[:, None, None], CLEAR, out)
    return out


def _window(p, r, h, w):
    """at(dx, dy): the neighbour that far right and down of every pixel, from an image padded by r."""
    return lambda dx, dy: p[:, r + dy : r + dy + h, r + dx : r + dx + w]


def _blocks(xp, cells, s):
    """s*s images [B, H, W], in reading order inside each pixel's block -> [B, H*s, W*s]."""
    n, h, w = cells[0].shape
    return xp.stack(cells, -1).reshape(n, h, w, s, s).swapaxes(2, 3).reshape(n, h * s, w * s)


def _number(mask):
    return mask.astype(np.int32) if isinstance(mask, np.ndarray) else mask.int()


def _channels(c):
    return (c >> 16) & 255, (c >> 8) & 255, c & 255


def _luma(c):
    """1000 x the usual brightness (0.299 R + 0.587 G + 0.114 B)."""
    r, g, b = _channels(c)
    return 299 * r + 587 * g + 114 * b


# The quarter turns and the mirrored quarter turns of (x, y), as 2x2 matrices
TURNS = ((1, 0, 0, 1), (0, -1, 1, 0), (-1, 0, 0, -1), (0, 1, -1, 0))
MIRRORS = tuple((-a, b, -c, d) for a, b, c, d in TURNS)


def _turned(at, m):
    return lambda x, y: at(m[0] * x + m[1] * y, m[2] * x + m[3] * y)


def _cell(m, s, x, y):
    """The index of the block's cell (x, y) after a turn about the block's centre."""
    x, y = 2 * x - s + 1, 2 * y - s + 1
    x, y = m[0] * x + m[1] * y, m[2] * x + m[3] * y
    return (y + s - 1) // 2 * s + (x + s - 1) // 2


# --- the scalers ---

def nearest(xp, c, s):
    return _blocks(xp, [c] * (s * s), s)


def scale2x(xp, k, images):
    """Each corner takes its two neighbours' colour when those agree and the opposite pairs differ."""
    n, h, w = k.shape
    at = _window(_pad(xp, k, 1), 1, h, w)
    up, left, right, down = at(0, -1), at(-1, 0), at(1, 0), at(0, 1)
    free = (up != down) & (left != right)
    ul, ur, dl, dr = free & (left == up), free & (up == right), free & (left == down), free & (down == right)
    out = []
    for v in images:
        take = _window(_pad(xp, v, 1), 1, h, w)
        vleft, vright = take(-1, 0), take(1, 0)
        out.append(_blocks(xp, [xp.where(ul, vleft, v), xp.where(ur, vright, v),
                                xp.where(dl, vleft, v), xp.where(dr, vright, v)], 2))
    return out


def scale3x(xp, k, images):
    """Scale2x's corner rule for the four corners; an edge cell follows a corner beside it when the centre pixel differs
    from the diagonal pixel on its other side."""
    n, h, w = k.shape
    at = _window(_pad(xp, k, 1), 1, h, w)
    up, left, right, down = at(0, -1), at(-1, 0), at(1, 0), at(0, 1)
    free = (up != down) & (left != right)
    ul, ur, dl, dr = free & (left == up), free & (up == right), free & (left == down), free & (down == right)
    a, c, g, i = k != at(-1, -1), k != at(1, -1), k != at(-1, 1), k != at(1, 1)
    top, west, east, base = (ul & c) | (ur & a), (ul & g) | (dl & a), (ur & i) | (dr & c), (dl & i) | (dr & g)
    out = []
    for v in images:
        take = _window(_pad(xp, v, 1), 1, h, w)
        vup, vleft, vright, vdown = take(0, -1), take(-1, 0), take(1, 0), take(0, 1)
        out.append(_blocks(xp, [xp.where(ul, vleft, v), xp.where(top, vup, v), xp.where(ur, vright, v),
                                xp.where(west, vleft, v), v, xp.where(east, vright, v),
                                xp.where(dl, vleft, v), xp.where(base, vdown, v), xp.where(dr, vright, v)], 3))
    return out


def mmpx(xp, k, images):
    """The paper gives one rule of each kind and says the others are its rotations (and, for 2:1 edges, reflections).
    Pixel names as in the paper: A-I are the 3x3 neighbours in reading order, P Q R S the pixels two steps up, left,
    right and down; J K L M are the four output pixels. Outside a sprite with transparency everything is transparent, as
    the paper recommends; outside an opaque picture the edge pixels repeat."""
    n, h, w = k.shape
    clear = (k == CLEAR).reshape(n, -1).any(-1)
    p = _pad(xp, k, 3, clear)
    # the paper's tie-break takes the darker, more opaque side as the drawing; transparent is always background
    r, g, b = _channels(p)
    bright = xp.where(p == CLEAR, 1 << 20, r + g + b)
    colour, light = _window(p, 3, h, w), _window(bright, 3, h, w)
    E, El = k, light(0, 0)
    takes = [_window(_pad(xp, v, 1, clear), 1, h, w) for v in images]
    outs = [[v] * 4 for v in images]

    def write(rule, m, x, y, *cells):
        """Where the rule matches, those output pixels take the colour of the neighbour at (x, y)."""
        for take, out in zip(takes, outs):
            for cell in cells:
                out[_cell(m, 2, *cell)] = xp.where(rule, _turned(take, m)(x, y), out[_cell(m, 2, *cell)])

    for m in TURNS:  # 1:1 edges
        at, lum = _turned(colour, m), _turned(light, m)
        A, B, C, D = at(-1, -1), at(0, -1), at(1, -1), at(-1, 0)
        F, G, H = at(1, 0), at(-1, 1), at(0, 1)
        Dl = lum(-1, 0)
        rule = ((D == B) & (D != H) & (D != F) & ((El >= Dl) | (E == A)) & ((E == A) | (E == C) | (E == G))
                & ((El < Dl) | (A != D) | (E != at(0, -2)) | (E != at(-2, 0))))
        write(rule, m, -1, 0, (0, 0))
    for m in TURNS:  # intersections
        at = _turned(colour, m)
        F = at(1, 0)
        rule = ((E != F) & (E == at(1, -1)) & (E == at(1, 1)) & (E == at(-1, 0)) & (E == at(-2, 0))
                & (F == at(0, -1)) & (F == at(0, 1)) & (F != at(3, 0)))
        write(rule, m, 1, 0, (1, 0), (1, 1))
    for m in TURNS:  # triangle tips
        at, lum = _turned(colour, m), _turned(light, m)
        rule = ((lum(0, -1) < El) & (E == at(-1, 1)) & (E == at(0, 1)) & (E == at(1, 1)) & (E == at(0, 2))
                & (E != at(-1, -1)) & (E != at(-1, 0)) & (E != at(1, -1)) & (E != at(1, 0)))
        write(rule, m, 0, -1, (0, 0), (1, 0))
    before = [list(out) for out in outs]  # 2:1 edges copy what the rules above wrote, all at once
    for m in TURNS + MIRRORS:
        at = _turned(colour, m)
        H = at(0, 1)
        rule = ((H != at(0, -1)) & (H != at(-1, -1)) & (H != E) & (H != at(1, -1)) & (H == at(-1, 1)) & (H == at(1, 0))
                & (H == at(2, 0)) & (H != at(-1, 0)) & (H != at(2, -1)))
        to, source = _cell(m, 2, 0, 1), _cell(m, 2, 1, 1)
        for out, was in zip(outs, before):
            out[to] = xp.where(rule, was[source], out[to])
    return [_blocks(xp, out, 2) for out in outs]


# --- xBR ---

FAR = 48 * 255000 + 13 * 127500  # opaque to transparent: at least as far as any two colours


def _distance(xp, a, b):
    """The tutorial's colour distance, 48 Y + 7 U + 6 V of the channel differences, times 1000."""
    (r1, g1, b1), (r2, g2, b2) = _channels(a), _channels(b)
    r, g, b_ = abs(r1 - r2), abs(g1 - g2), abs(b1 - b2)
    d = (48 * (299 * r + 587 * g + 114 * b_) + 7 * abs(500 * b_ - 169 * r - 331 * g) + 6 * abs(500 * r - 419 * g - 81 * b_))
    ca, cb = a == CLEAR, b == CLEAR
    return xp.where(ca & cb, 0, xp.where(ca | cb, FAR, d))


def _clip(polygon, a, b, d):
    """The part of a convex polygon with a x + b y >= d."""
    out = []
    for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]):
        s0, s1 = a * x0 + b * y0 - d, a * x1 + b * y1 - d
        if s0 >= 0:
            out.append((x0, y0))
        if s0 * s1 < 0:
            t = s0 / (s0 - s1)
            out.append((x0 + t * (x1 - x0), y0 + t * (y1 - y0)))
    return out


def _area(polygon):
    return abs(sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(polygon, polygon[1:] + polygon[:1]))) * Fraction(1, 2)


@lru_cache(None)
def coverage(s):
    """How much of each output pixel lies below the tutorial's lines, for the down-right corner of a pixel: rows are no
    edge, level 1 (45 degrees), level 2 left, level 2 up, both level 2 regions together. Whole numbers out of the second
    value returned."""
    half = Fraction(1, 2)
    diagonal, left, up = (1, 1, 3 * half), (half, 1, Fraction(1)), (1, half, Fraction(1))
    rows = [[Fraction(0)] * (s * s) for _ in range(5)]
    for k in range(s * s):
        x, y, u = Fraction(k % s, s), Fraction(k // s, s), Fraction(1, s)
        cell = [(x, y), (x + u, y), (x + u, y + u), (x, y + u)]
        area = lambda *lines: _area(cut(cell, lines)) * s * s  # noqa: E731
        rows[1][k], rows[2][k], rows[3][k] = area(diagonal), area(left), area(up)
        rows[4][k] = area(left) + area(up) - area(left, up)
    whole = lcm(*(v.denominator for row in rows for v in row))
    return [[int(v * whole) for v in row] for row in rows], whole


def cut(polygon, lines):
    for line in lines:
        polygon = _clip(polygon, *line)
    return polygon


def xbr(xp, k, c, s):
    """-> (weights, colours): for each of the four corners the weight of its new colour in every output pixel, as
    [B, H*s, W*s], and that colour. Corner names as in the tutorial, for the down-right corner."""
    n, h, w = c.shape
    colour, value = _window(_pad(xp, k, 2), 2, h, w), _window(_pad(xp, c, 1), 1, h, w)
    table, _ = coverage(s)
    d = lambda a, b: _distance(xp, a, b)  # noqa: E731
    out = []
    for m in TURNS:
        at, take = _turned(colour, m), _turned(value, m)
        E, B, C, D, F, G, H, I = k, at(0, -1), at(1, -1), at(-1, 0), at(1, 0), at(-1, 1), at(0, 1), at(1, 1)
        F4, I4, H5, I5 = at(2, 0), at(2, 1), at(0, 2), at(1, 2)
        along = d(E, C) + d(E, G) + d(I, F4) + d(I, H5) + 4 * d(H, F)
        across = d(H, D) + d(H, I5) + d(F, I4) + d(F, B) + 4 * d(E, I)
        edge = along < across
        left, up = F == G, H == C
        level = xp.where(left & up, 4, xp.where(left, 2, xp.where(up, 3, 1)))
        level = xp.where(edge, level, 0)
        new = xp.where(d(E, F) <= d(E, H), take(1, 0), take(0, 1))
        cells = [None] * (s * s)
        for j in range(s * s):
            weight = _index(xp, np.array([row[j] for row in table], np.int32), c)
            cells[_cell(m, s, j % s, j // s)] = weight[level]
        out.append((_blocks(xp, cells, s), nearest(xp, new, s)))
    return out


def xbr_blend(xp, k, c, s, hard_alpha=True):
    """xBR's blended picture -> (colours, alpha 0-255). Colours are averaged over the opaque part of each output pixel
    only, so transparent pixels never tint an edge. Where the regions of two corners overlap, both weights count and the
    sum is scaled back to one."""
    parts = xbr(xp, k, c, s)
    whole = coverage(s)[1]
    taken = sum(w for w, _ in parts)
    total = xp.where(taken > whole, taken, whole)
    own = nearest(xp, c, s)
    parts = parts + [(total - taken, own)]
    parts = [(xp.where(p == CLEAR, 0, w), p) for w, p in parts]
    solid = sum(w for w, _ in parts)
    safe = xp.where(solid > 0, solid, 1)
    channel = [sum(w * _channels(p)[j] for w, p in parts) for j in range(3)]
    r, g, b = [(2 * v + safe) // (2 * safe) for v in channel]
    if hard_alpha:  # more than half covered is opaque; exactly half keeps what the source pixel was
        opaque = (2 * solid > total) | ((2 * solid == total) & (own != CLEAR))
        alpha = xp.where(opaque, 255, 0)
    else:
        alpha = (510 * solid + total) // (2 * total)
    return xp.where(alpha > 0, (r << 16) | (g << 8) | b, CLEAR), alpha


def snap(xp, out, c):
    """Every opaque pixel of `out` to the nearest colour of its own source sprite, by xBR's colour distance."""
    done = []
    for image, source in zip(out, c):
        palette, colours = xp.unique(source[source != CLEAR]), xp.unique(image[image != CLEAR])
        if len(palette) and len(colours):
            near = palette[_distance(xp, colours[None], palette[:, None]).argmin(0)]
            image = xp.where(image == CLEAR, CLEAR, near[xp.searchsorted(colours, image).clip(0, len(colours) - 1)])
        done.append(image)
    return xp.stack(done)


# --- thin lines ---

NEAR_BLACK = 50000   # brightness (0-255000) under which a pixel is dark wherever it is
CONTRAST = 40000     # or this much darker than the mean of the opaque pixels around it
AROUND = ((1, 0), (1, -1), (0, -1), (-1, -1), (-1, 0), (-1, 1), (0, 1), (1, 1))  # counter-clockwise from the right


def _false_pad(xp, m, r):
    n, h, w = m.shape
    p = xp.zeros((n, h + 2 * r, w + 2 * r), dtype=m.dtype, **({} if xp is np else {"device": m.device}))
    p[:, r : r + h, r : r + w] = m
    return _window(p, r, h, w)


def lines(xp, c):
    """[B, H, W] sprites -> (dark, line). Dark pixels are near-black or clearly darker than their surroundings. A dark
    pixel is part of a line when it is on the sprite's edge, or in a row of 3 dark pixels in some direction, and is not
    in a dark 2x2 block: fills stay solid and short marks such as eyes keep their size."""
    solid = c != CLEAR
    at = _false_pad(xp, solid, 1)
    luma = xp.where(solid, _luma(c), 0)
    lum = _false_pad(xp, luma, 1)
    count = sum(_number(at(x, y)) for x in (-1, 0, 1) for y in (-1, 0, 1))
    around = sum(lum(x, y) for x in (-1, 0, 1) for y in (-1, 0, 1))
    dark = solid & ((luma < NEAR_BLACK) | (luma * count < around - CONTRAST * count))
    d = _false_pad(xp, dark, 1)
    block = xp.zeros_like(dark)
    for x in (-1, 1):
        for y in (-1, 1):
            block = block | (d(x, 0) & d(0, y) & d(x, y))
    thin = dark & ~block
    t = _false_pad(xp, thin, 2)
    row = ~(at(-1, 0) & at(1, 0) & at(0, -1) & at(0, 1))  # the sprite's edge
    for x, y in ((1, 0), (0, 1), (1, 1), (1, -1)):
        row = row | (t(-x, -y) & t(x, y)) | (t(x, y) & t(2 * x, 2 * y)) | (t(-x, -y) & t(-2 * x, -2 * y))
    return dark, thin & row


def thin_lines(xp, k, c, s):
    """Scale2x or Scale3x, then peel the scaled lines from both sides until 1 px is left. A pixel is only removed when
    the dark pixels around it stay connected without it. Pixels next to transparency are never removed, so an outline
    keeps its outer pixel and the silhouette is the scaler's. Removed pixels take the colour beside them."""
    dark, line = lines(xp, c)
    up, dark, line = (scale2x if s == 2 else scale3x)(xp, k, [c, dark, line])
    solid = _false_pad(xp, up != CLEAR, 1)
    may_go = line & solid(-1, 0) & solid(1, 0) & solid(0, -1) & solid(0, 1)
    kept = dark
    for _ in range(2 * s):
        start = kept
        for side in (2, 6, 4, 0):  # from above, below, the left, the right
            at = _false_pad(xp, kept, 1)
            n = [at(x, y) for x, y in AROUND]
            # the number of separate dark groups around the pixel (diagonal steps count as connected)
            groups = sum(_number(~n[k] & (n[k + 1] | n[(k + 2) % 8])) for k in (0, 2, 4, 6))
            kept = kept & ~(may_go & ~n[side] & (groups == 1) & (sum(_number(v) for v in n) > 1))
        if bool((kept == start).all()):
            break
    freed = dark & ~kept
    known = (up != CLEAR) & ~dark
    out = up
    while bool(freed.any()):
        at, of = _false_pad(xp, known, 1), _false_pad(xp, xp.where(known, out, CLEAR), 1)
        sides = [(at(x, y), of(x, y)) for x, y in ((0, -1), (-1, 0), (1, 0), (0, 1))]
        best, colour = xp.zeros_like(out), out
        for has, value in sides:  # the most common colour beside it, the lighter one of a tie
            votes = sum(_number(h & (v == value)) for h, v in sides)
            score = xp.where(has, (votes << 18) + _luma(value), 0)
            colour, best = xp.where(score > best, value, colour), xp.where(score > best, score, best)
        now = freed & (at(0, -1) | at(-1, 0) | at(1, 0) | at(0, 1))
        if not bool(now.any()):
            break  # nothing lighter to take: the pixel stays dark
        out, known, freed = xp.where(now, colour, out), known | now, freed & ~now
    return out


# --- images in, images out ---

def similar(c, radius=8):
    """[B, H, W] numpy colours -> the colours the rules compare: in each sprite, a colour within `radius` RGB levels of a
    more common one stands for that one (the radius of the head samplers' colour merge)."""
    out = c.copy()
    for image in out:
        colours, where, counts = np.unique(image, return_inverse=True, return_counts=True)
        rgb = np.stack(_channels(colours), -1)
        rgb[colours == CLEAR] = 1 << 12  # transparent stays its own colour
        stands, left = colours.copy(), np.argsort(-counts, kind="stable")
        while len(left):
            near = ((rgb[left] - rgb[left[0]]) ** 2).sum(-1) <= radius * radius
            stands[left[near]] = colours[left[0]]
            left = left[~near]
        image[...] = stands[where.reshape(image.shape)]
    return out


def scale_codes(xp, k, c, method, scale, hard_alpha=True, snap_palette=False):
    """[B, H, W] int32 images, the colours to compare and the colours to draw -> (colours, alpha or None when it follows
    from the colours)."""
    if method == "nearest":
        return nearest(xp, c, scale), None
    if method == "xBR":
        out, alpha = xbr_blend(xp, k, c, scale, hard_alpha)
        return (snap(xp, out, c) if snap_palette else out), alpha
    if method == THIN:
        return thin_lines(xp, k, c, scale), None
    step = {"Scale2x": scale2x, "Scale3x": scale3x, "MMPX": mmpx}[method]
    if scale == 4:
        k, c = step(xp, k, [k, c])
    return step(xp, k, [c])[0], None


def encode(rgba):
    """[B, H, W, 4] floats with alpha 0 or 1 -> int32 colours."""
    x = (rgba * 255).round().int()
    return torch.where(x[..., 3] > 0, (x[..., 0] << 16) | (x[..., 1] << 8) | x[..., 2], CLEAR)


def decode(c, alpha=None):
    solid = c != CLEAR
    alpha = solid * 255 if alpha is None else alpha
    rgb = [torch.where(solid, v, 0) for v in _channels(c)]
    return torch.stack([*rgb, alpha], -1).float() / 255


def upscale(image, method="Scale2x", scale=2, match_similar=True, hard_alpha=True, snap_palette=False, mask=None):
    """A ComfyUI IMAGE [B, H, W, 3 or 4] (+ MASK, 1 = transparent, for RGB) -> [B, H*scale, W*scale, 4]."""
    check(method, scale)
    c = encode(to_rgba(image, mask))
    k = torch.from_numpy(similar(c.numpy())) if match_similar and method != "nearest" else c
    if c.numel() >= TORCH_FROM:
        out, alpha = scale_codes(torch, k, c, method, scale, hard_alpha, snap_palette)
    else:
        out, alpha = scale_codes(np, k.numpy(), c.numpy(), method, scale, hard_alpha, snap_palette)
        out, alpha = torch.from_numpy(out), None if alpha is None else torch.from_numpy(alpha)
    return decode(out, alpha)


class Upscale:
    CATEGORY = "Pixel Art"
    FUNCTION = "upscale"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "transparency")
    DESCRIPTION = (
        "Enlarge finished pixel art with a pixel-art scaler, without a model. nearest makes every pixel a block (any "
        "whole number). Scale2x, Scale3x and MMPX round stair-steps with the sprite's own colours. xBR also blends "
        "along edges, which adds colours. thin lines is Scale2x or Scale3x with dark lines thinned back to 1 px, so "
        "a 32x32 sprite becomes 64x64 or 96x96 with a 1 px outline. Sizes: Scale2x and MMPX 2 or 4, Scale3x 3, xBR "
        "2, 3 or 4, thin lines 2 or 3. Give it the sprite at its own size, not an enlarged copy."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "Sprites of any size at one pixel per pixel: RGBA, or RGB with the mask "
                                    "input. Alpha is cut at 0.5"}),
                "method": (list(METHODS), {"default": "Scale2x", "tooltip": "nearest: blocks. Scale2x (EPX) and "
                           "Scale3x: round corners and diagonals. MMPX: smooths diagonals and keeps square corners. "
                           "xBR: smooth, blended edges. thin lines: Scale2x or Scale3x, then lines back to 1 px"}),
                "scale": ("INT", {"default": 2, "min": 1, "max": MAX_SCALE, "tooltip": "nearest: any; Scale2x and "
                                  "MMPX: 2 or 4; Scale3x: 3; xBR: 2, 3 or 4; thin lines: 2 or 3"}),
                "match_similar": ("BOOLEAN", {"default": True, "tooltip": "Treat colours within 8 RGB levels of a more "
                                  "common colour as that colour when comparing pixels. Sampler sprites have hundreds "
                                  "of almost equal shades, and the rules look for equal ones. The output keeps the "
                                  "original colours. Off: only exactly equal colours match"}),
                "hard_alpha": ("BOOLEAN", {"default": True, "tooltip": "xBR only. On: every pixel is opaque or "
                                           "transparent. Off: blended edges are partly transparent"}),
                "snap_palette": ("BOOLEAN", {"default": False, "tooltip": "xBR only. Turn every blended colour into "
                                             "the nearest colour of the source sprite, so no colour is added"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's MASK for an RGB sprite (1 = transparent). Ignored for RGBA "
                                  "sprites"}),
            },
        }

    def upscale(self, image, method, scale, match_similar, hard_alpha, snap_palette, mask=None):
        out = upscale(image, method, scale, match_similar, hard_alpha, snap_palette, mask)
        return out, 1 - out[..., 3]
