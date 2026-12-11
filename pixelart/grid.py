"""Region grids: a canvas of 32x32 cells with one prompt per cell, joined MultiDiffusion style.

grid: the canvas is `columns` x `rows` cells of 32x32 pixels. Every model evaluation runs on 32x32 windows: one per
cell with that cell's condition, and seam windows on a 16 pixel grid that straddle the cell borders. A seam window's
condition is the mean of the cell conditions weighted by how much of each cell it covers (seams="blend"), or the
global prompt (seams="global"). The windows are tapered (sin^2 in each direction), so a cell's own window decides its
center and the seam windows its borders and corners; seam_weight scales the seam windows against the cell windows
everywhere they overlap. Each pixel's velocity is the weighted mean of its windows' velocities. seams="none" leaves
the cells as separate sprites. Conditions are mixed as Prompt Blend mixes them (blend.mix).
"""

import torch

from .blend import mix

CELL = 32
STRIDE = CELL // 2
SEAMS = ("blend", "global", "none")


def offsets(size):
    return list(range(0, size - CELL + 1, STRIDE))


def layout(columns, rows, seams):
    """[(y, x, weights)] for every window: the cells in reading order (weights one-hot), then the seam windows,
    whose weights are their share of each cell (None for seams="global")."""
    if seams not in SEAMS:
        raise ValueError(f"seams must be one of {', '.join(SEAMS)}")
    n = columns * rows
    out = [(r * CELL, c * CELL, [float(k == r * columns + c) for k in range(n)]) for r in range(rows) for c in range(columns)]
    if seams == "none":
        return out
    cells = {(y, x) for y, x, _ in out}
    for y in offsets(rows * CELL):
        for x in offsets(columns * CELL):
            if (y, x) in cells:
                continue
            share = None
            if seams == "blend":
                share = [
                    max(0, min(y + CELL, (r + 1) * CELL) - max(y, r * CELL))
                    * max(0, min(x + CELL, (c + 1) * CELL) - max(x, c * CELL))
                    / CELL**2
                    for r in range(rows)
                    for c in range(columns)
                ]
            out.append((y, x, share))
    return out


def window_conditions(windows, cells, glob):
    """One condition per window of `layout`, batched."""
    rows = [glob if w is None else mix(cells, w) for _, _, w in windows]
    return tuple(torch.cat([c[j] for c in rows]) for j in range(3))


def taper(device):
    i = torch.arange(CELL, dtype=torch.float32, device=device)
    p = torch.sin(torch.pi * (i + 0.5) / CELL) ** 2
    return p[:, None] * p[None, :]


def grid_call(backend, windows, cells, seam_weight=1.0):
    """backend.call over the canvas: `condition` holds one condition per window, as `layout` orders them."""

    def call(x, t, condition, guidance, sc=None):
        crops = [x[:, :, y : y + CELL, q : q + CELL] for y, q, _ in windows]
        scs = None if sc is None else torch.cat([sc[:, :, y : y + CELL, q : q + CELL] for y, q, _ in windows])
        v = backend.call(torch.cat(crops), t, condition, guidance, scs)
        wt = taper(x.device).to(v.dtype)
        acc = torch.zeros_like(x, dtype=v.dtype)
        total = torch.zeros_like(x[:, :1], dtype=v.dtype)
        for k, (y, q, _) in enumerate(windows):
            w = wt if k < cells else wt * seam_weight
            acc[:, :, y : y + CELL, q : q + CELL] += v[k : k + 1] * w
            total[:, :, y : y + CELL, q : q + CELL] += w
        return acc / total

    return call
