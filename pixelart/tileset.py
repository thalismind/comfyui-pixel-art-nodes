"""Joint sampling of a 16-tile corner Wang tileset on one 128x128 sheet, MultiDiffusion style.

Tiles follow the Solstice Tileset LoRA's numbering: corner bits top-left = 1, top-right = 2, bottom-right = 4,
bottom-left = 8, a set bit meaning the first material. VERTICES below gives the corner material at every
vertex of a 4x4 grid of tiles that wraps around at the edges; every tile appears in it exactly once, so the
sheet is a legal map and every seam on it is a legal joint.

Each model evaluation runs on 32 windows of 32x32 pixels: the 16 tiles, and 16 windows shifted by half a tile
diagonally, each centered on a vertex. Each quarter of a corner Wang tile shows its corner's material, so a
shifted window shows one material in all four quarters: it is the full tile of its vertex's material and is
prompted as one. Every pixel lies in one window of each kind, and the sheet's velocity is their mean.

To make any legal map seamless, not only the sheet, pixels within `seam` of a tile edge are tied: all copies of
the same edge type (the materials at its two ends) share one value, and so do all corners of the same material.
"""

import torch

TILE = 32
GRID = 4
SIZE = TILE * GRID
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")

# Corner material at each vertex (row, column) of the wrap-around grid; 1 = the first material.
VERTICES = (
    (1, 1, 1, 0),
    (1, 1, 0, 1),
    (0, 1, 0, 0),
    (1, 0, 0, 0),
)


def vertex(r, c):
    return VERTICES[r % GRID][c % GRID]


def tile_index(tl, tr, br, bl):
    return tl + 2 * tr + 4 * br + 8 * bl


def corners(index):
    """(top-left, top-right, bottom-right, bottom-left) materials of a tile, 1 = the first material."""
    return tuple((index >> bit) & 1 for bit in range(4))


def prompt(index, first, second):
    """The LoRA's prompt for a tile, as in the model card and examples/tileset.json."""
    flags = corners(index)
    if all(flags) or not any(flags):
        return f"tileset, all {first if flags[0] else second}"
    a = " and ".join(name for name, f in zip(CORNERS, flags) if f)
    b = " and ".join(name for name, f in zip(CORNERS, flags) if not f)
    return f"tileset, {first} {a}, {second} {b}"


def sheet_tiles():
    """Tile index at each (row, column) of the sheet."""
    return [
        [tile_index(vertex(r, c), vertex(r, c + 1), vertex(r + 1, c + 1), vertex(r + 1, c)) for c in range(GRID)]
        for r in range(GRID)
    ]


def windows():
    """Tile index prompted for each window: the 16 tiles, then the 16 shifted windows, row-major.

    Shifted window (r, c) has its top-left at (32 r + 16, 32 c + 16) and is centered on vertex (r + 1, c + 1).
    """
    aligned = [i for row in sheet_tiles() for i in row]
    shifted = [15 * vertex(r + 1, c + 1) for r in range(GRID) for c in range(GRID)]
    return aligned + shifted


def split(x, shift):
    """(1, C, 128, 128) sheet -> (16, C, 32, 32) windows whose top-left corners are offset by `shift`."""
    x = torch.roll(x, (-shift, -shift), (2, 3))
    c = x.shape[1]
    return x.reshape(c, GRID, TILE, GRID, TILE).permute(1, 3, 0, 2, 4).reshape(GRID * GRID, c, TILE, TILE)


def join(w, shift):
    """Inverse of split."""
    c = w.shape[1]
    x = w.reshape(GRID, GRID, c, TILE, TILE).permute(2, 0, 3, 1, 4).reshape(1, c, SIZE, SIZE)
    return torch.roll(x, (shift, shift), (2, 3))


def seam_classes(seam):
    """(128 * 128,) class id for each sheet pixel: -1 for untied pixels, else pixels sharing an id are tied."""
    ids = torch.full((SIZE * SIZE,), -1, dtype=torch.long)
    if seam <= 0:
        return ids
    if seam > TILE // 2:
        raise ValueError(f"seam must be at most {TILE // 2} pixels")
    keys = {}

    def near(p):  # the nearest grid line
        return (p + TILE // 2) // TILE

    for y in range(SIZE):
        for x in range(SIZE):
            a, b = y % TILE, x % TILE
            dy = a if a < seam else a - TILE if a >= TILE - seam else None
            dx = b if b < seam else b - TILE if b >= TILE - seam else None
            if dy is not None and dx is not None:  # a corner: its vertex's material decides it
                key = ("corner", vertex(near(y), near(x)), dy, dx)
            elif dx is not None:  # a vertical edge: the materials at its two ends
                col, row = near(x), y // TILE
                key = ("vertical", vertex(row, col), vertex(row + 1, col), a, dx)
            elif dy is not None:  # a horizontal edge
                row, col = near(y), x // TILE
                key = ("horizontal", vertex(row, col), vertex(row, col + 1), b, dy)
            else:
                continue
            ids[y * SIZE + x] = keys.setdefault(key, len(keys))
    return ids


class Tie:
    """Average (or copy) values over each seam class of a (1, C, 128, 128) sheet."""

    def __init__(self, seam, device):
        ids = seam_classes(seam).to(device)
        self.mask = ids >= 0
        self.ids = ids[self.mask]
        self.n = int(self.ids.max()) + 1 if self.ids.numel() else 0
        if self.n:
            counts = torch.zeros(self.n, device=device).index_add_(0, self.ids, torch.ones_like(self.ids, dtype=torch.float))
            self.counts = counts[:, None]
            # The first pixel of each class, to tie noise without shrinking its variance.
            first = torch.full((self.n,), self.ids.numel(), dtype=torch.long, device=device)
            order = torch.arange(self.ids.numel(), device=device)
            self.first = first.scatter_reduce(0, self.ids, order, "amin")

    def _apply(self, x, values):
        flat = x.reshape(x.shape[1], -1).clone()
        flat[:, self.mask] = values(flat[:, self.mask].T).T
        return flat.reshape(x.shape)

    def mean(self, x):
        if not self.n:
            return x

        def values(v):
            sums = torch.zeros(self.n, v.shape[1], dtype=v.dtype, device=v.device).index_add_(0, self.ids, v)
            return (sums / self.counts.to(v.dtype))[self.ids]

        return self._apply(x, values)

    def copy(self, x):
        if not self.n:
            return x
        return self._apply(x, lambda v: v[self.first][self.ids])


def sheet_call(backend, tie):
    """backend.call over the sheet: `condition` holds one condition per window, as `windows()` orders them."""
    half = TILE // 2

    def call(x, t, condition, guidance, sc=None):
        parts = []
        for shift, conds in ((0, condition[: GRID * GRID]), (half, condition[GRID * GRID :])):
            xs = split(x, shift)
            scs = None if sc is None else split(sc, shift)
            v = torch.cat(
                [
                    backend.call(xs[i : i + 1], t, cond, guidance, None if scs is None else scs[i : i + 1])
                    for i, cond in enumerate(conds)
                ]
            )
            parts.append(join(v, shift))
        return tie.mean((parts[0] + parts[1]) / 2)

    return call


def cut(x):
    """(1, C, 128, 128) sheet -> (16, C, 32, 32) tiles in index order."""
    tiles = split(x, 0)
    order = [i for row in sheet_tiles() for i in row]
    return tiles[[order.index(i) for i in range(GRID * GRID)]]
