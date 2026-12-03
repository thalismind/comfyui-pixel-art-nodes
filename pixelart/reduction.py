"""Sprite reduction and outline kernels adapted from pixel-art-training 35c535b."""

from numbers import Integral
import numpy as np
from scipy import ndimage

K4 = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool)
TOL = 45.0


def repair(a, diag=False):
    a = a.copy()
    m = a[..., 3] > 0
    if m.sum() < 20:
        return a, 0, 0
    outside = np.pad(~m, 1, constant_values=True)
    # "next to a transparent pixel": 4-neighbours, or all 8 when diag (diagonal touches at outline steps count too)
    edge = (
        m
        & ndimage.binary_dilation(outside, np.ones((3, 3), bool) if diag else K4)[
            1:-1, 1:-1
        ]
    )
    rgb = a[..., :3].astype(float)
    lum = rgb @ [0.299, 0.587, 0.114]
    cand = edge & (lum < 80)
    if cand.sum() < 5:
        return a, 0, 0
    cols, counts = np.unique(a[cand][:, :3], axis=0, return_counts=True)
    oc = cols[counts.argmax()].astype(float)
    ol = m & (np.linalg.norm(rgb - oc, axis=-1) <= TOL)
    # step 1 (user 2026-12-02: "look for any pixel that is next to a transparent pixel and not black, then decide if it
    # should be"): in an outlined sprite (most edge pixels already outline-ish) every edge pixel along the body is
    # outline; a pixel on a 1 px protrusion (whisker, sparkle, tail tip: no interior 4-neighbour) keeps its colour
    inner0 = m & ~edge
    has_inner = ndimage.binary_dilation(inner0, K4) & edge
    outlined = (ol & edge).sum() >= 0.75 * edge.sum()
    gap = edge & ~ol & has_inner if outlined else np.zeros_like(m)
    a[gap, :3] = oc.astype(np.uint8)
    ol = ol | gap
    ole = ol & edge
    # doubles
    inner = m & ~edge
    dbl = np.zeros_like(m)
    fix = np.zeros(a.shape[:2] + (3,), np.uint8)
    H, W = m.shape
    for y, x in zip(*np.nonzero(inner & ol)):
        if any(
            0 <= y + dy < H
            and 0 <= x + dx < W
            and inner[y + dy, x + dx]
            and ol[y + dy, x + dx]
            for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1))
        ):
            continue  # part of an inner line or a dark region: leave it
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            y1, x1, y2, x2 = y + dy, x + dx, y - dy, x - dx
            if not (0 <= y1 < H and 0 <= x1 < W and 0 <= y2 < H and 0 <= x2 < W):
                continue
            if ole[y1, x1] and inner[y2, x2] and not ol[y2, x2]:
                dbl[y, x] = True
                fix[y, x] = a[y2, x2, :3]
                break
    a[dbl, :3] = fix[dbl]
    return a, int(gap.sum()), int(dbl.sum())


def _line(x, opaque):
    return ((x[..., :3].astype(float) @ [0.299, 0.587, 0.114]) < 70) & opaque


def reduce4(x, f=4, line_frac=0.5):
    """Outline-aware, opacity-aware f x f box reduction with the offset that splits the fewest outline blocks."""
    opaque = x[..., 3] > 127
    line = _line(x, opaque)
    H, W = opaque.shape

    def blocks(m, oy, ox):
        p = np.zeros((H + 2 * f, W + 2 * f) + m.shape[2:], m.dtype)
        p[f - oy : f - oy + H, f - ox : f - ox + W] = m
        h, w = (p.shape[0] // f) * f, (p.shape[1] // f) * f
        return (
            p[:h, :w]
            .reshape(h // f, f, w // f, f, *m.shape[2:])
            .swapaxes(1, 2)
            .reshape(h // f, w // f, f * f, *m.shape[2:])
        )

    best = None
    for oy in range(f):
        for ox in range(f):
            lb, ab = blocks(line, oy, ox).mean(-1), blocks(opaque, oy, ox).mean(-1)
            split = np.minimum(lb, 1 - lb).sum() + 0.5 * np.minimum(ab, 1 - ab).sum()
            if best is None or split < best[0]:
                best = (split, oy, ox)
    _, oy, ox = best
    blobs = small_dark_features(x, line, opaque, f)
    feat = np.zeros_like(line)
    for b in blobs:
        feat |= b["mask"]
    C, A, L = (
        blocks(x[..., :3].astype(float), oy, ox),
        blocks(opaque, oy, ox),
        blocks(line & ~feat, oy, ox),
    )
    F = blocks(feat, oy, ox)
    out = np.zeros(A.shape[:2] + (4,), np.uint8)
    cover = A.mean(-1) >= 0.5
    for i, j in zip(*np.nonzero(cover)):
        a, l = A[i, j], L[i, j]
        if l.sum() >= line_frac * a.sum() and l.any():
            px = C[i, j][l]
            out[i, j, :3] = px[(px @ [0.299, 0.587, 0.114]).argmin()]
        else:
            rest = a & ~l & ~F[i, j]
            out[i, j, :3] = np.round(C[i, j][rest if rest.any() else a].mean(0))
        out[i, j, 3] = 255
    stamp_features(out, blobs, f, oy, ox)
    return out


def small_dark_features(x, line, opaque, f):
    """Eyes and similar: small dark components inside the sprite (not joined to the outline that touches
    transparency), at most 3 x 3 art pixels. Each gets its own reduced size (round half up), and blobs at about the
    same height with similar sizes (a pair of eyes) get the same size and row."""
    outside = ndimage.binary_dilation(~opaque, iterations=1)
    lab, n = ndimage.label(line, structure=np.ones((3, 3)))
    blobs = []
    for k, sl in enumerate(ndimage.find_objects(lab), 1):
        m = lab[sl] == k
        if (outside[sl] & m).any():
            continue
        h, w = m.shape
        if h > 3 * f or w > 3 * f or m.sum() < f * f / 2:
            continue
        if (
            ndimage.binary_fill_holes(m).sum() > 1.15 * m.sum()
        ):  # a ring (glasses, goggles), not an eye
            continue
        mask = np.zeros_like(line)
        mask[sl] = m
        ys, xs = np.nonzero(mask)
        blobs.append(
            {
                "mask": mask,
                "cy": ys.mean(),
                "cx": xs.mean(),
                "hr": h / f,
                "wr": w / f,
                "h": max(1, int(np.floor(h / f + 0.5))),
                "w": max(1, int(np.floor(w / f + 0.5))),
                "colour": x[mask][
                    (x[mask][:, :3].astype(float) @ [0.299, 0.587, 0.114]).argmin(), :3
                ],
            }
        )
    # pairs: same height within one art pixel, sizes within one art pixel
    used = set()
    for i, a in enumerate(blobs):
        for j, b in enumerate(blobs):
            if j <= i or i in used or j in used:
                continue
            if (
                abs(a["cy"] - b["cy"]) <= f
                and abs(a["h"] - b["h"]) <= 1
                and abs(a["w"] - b["w"]) <= 1
                and abs(a["cx"] - b["cx"]) <= 8 * f
            ):
                # a pair of eyes (user 2026-12-02): typically 1x2 at 32 px, 1x1 or 2x2 rarely - 1x1 only when the
                # source blobs are small both ways, 2x2 only when they are large both ways
                hr, wr = (a["hr"] + b["hr"]) / 2, (a["wr"] + b["wr"]) / 2
                w, h = (
                    (1, 1)
                    if hr < 1.2 and wr < 1.2
                    else (2, 2)
                    if hr > 1.75 and wr > 1.75
                    else (1, 2)
                )
                cy = (a["cy"] + b["cy"]) / 2
                for o in (a, b):
                    o["h"], o["w"], o["cy"] = h, w, cy
                used |= {i, j}
    return blobs


def stamp_features(out, blobs, f, oy, ox):
    """Draw each feature at its reduced size, centred on its reduced position (same grid offset as the box)."""
    for b in blobs:
        cy, cx = (b["cy"] + 0.5 + f - oy) / f, (b["cx"] + 0.5 + f - ox) / f
        y0, x0 = (
            int(np.floor(cy - b["h"] / 2 + 0.5)),
            int(np.floor(cx - b["w"] / 2 + 0.5)),
        )
        y0, x0 = max(0, y0), max(0, x0)
        region = out[y0 : y0 + b["h"], x0 : x0 + b["w"]]
        region[region[..., 3] > 0, :3] = b["colour"]


def _image_grid(image, grid_scale):
    image = np.asarray(image)
    if image.dtype != np.uint8 or image.ndim != 3 or image.shape[2] not in (3, 4):
        raise ValueError("Image must be an HxWx3 or HxWx4 uint8 array")
    if (
        isinstance(grid_scale, bool)
        or not isinstance(grid_scale, Integral)
        or grid_scale < 1
    ):
        raise ValueError("Grid scale must be a positive integer")
    s = int(grid_scale)
    h, w = image.shape[:2]
    if h == 0 or w == 0 or h % s or w % s:
        raise ValueError("Nonempty image dimensions must be divisible by grid scale")
    return image, s


def grid_vote(image: np.ndarray, grid_scale: int) -> np.ndarray:
    """Vote one existing color per cell, at reduced resolution.

    Adapted from pixelgen.importer.shrink's NumPy bincount voting, without its
    global palette reduction or outline redraw. RGB(A) tuples vote as units.
    Ties prefer the center sample if it is a tied winner; otherwise the first
    winning source color in row-major order. No cross-cell merging or blending.
    """
    image, s = _image_grid(image, grid_scale)
    h, w, channels = image.shape
    blocks = image.reshape(h // s, s, w // s, s, channels).transpose(0, 2, 1, 3, 4)
    blocks = blocks.reshape(h // s, w // s, s * s, channels)
    # Exact fixed point: already-uniform cells need no per-cell histogram work.
    if np.all(blocks == blocks[:, :, :1, :]):
        return blocks[:, :, 0, :].copy()
    representatives = np.empty((h // s, w // s, channels), dtype=np.uint8)
    center = (s // 2) * s + s // 2
    for y in range(h // s):
        for x in range(w // s):
            block = blocks[y, x]
            colors, first, index = np.unique(
                block, axis=0, return_index=True, return_inverse=True
            )
            votes = np.bincount(index, minlength=len(colors))
            winners = np.flatnonzero(votes == votes.max())
            winner = (
                index[center]
                if index[center] in winners
                else winners[first[winners].argmin()]
            )
            representatives[y, x] = colors[winner]
    return representatives
