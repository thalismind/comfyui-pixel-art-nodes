"""16-tile corner Wang tilesets for the Solstice Tileset LoRA, three ways.

Tiles follow the LoRA's numbering: tile N has the first (upper) material in the corners of N's bits, top-left = 1,
top-right = 2, bottom-right = 4, bottom-left = 8; tile 0 is all the second (lower) material, tile 15 all the first.

sheet: the 16 tiles are sampled together on one 128x128 sheet, MultiDiffusion style. VERTICES gives the corner
material at every vertex of a 4x4 grid of tiles that wraps around at the edges; every tile appears in it exactly
once, so the sheet is a legal map and every seam on it a legal joint. Each model evaluation runs on 32 windows of
32x32 pixels: the 16 tiles with their own prompts, and 16 windows shifted half a tile diagonally, centered on the
vertices, each with the "all <material>" prompt of its vertex's material (a region prompt: the middle of such a
window is that material; with the empty prompt the model draws a small sprite on every tile corner). The windows
are tapered (sin^2 in each direction) so a tile's own window decides its interior and the shifted windows its seams
and corners; each pixel's velocity is the weighted mean of its two windows. Every tile starts from the same 32x32
noise, as in plain mode and as the LoRA's training sets share one fill per material, so a material comes out alike
in every tile. Pixels within `seam` of a tile edge are tied: every copy of the same edge type (the materials at its
two ends) shares one value, and so does every corner of the same material, so any legal map joins, not only the
sheet.

compose and plain: a port of make_tileset.py from ThalisAI/solstice-tileset-lora (v3, commit ac48247), with the same
constants, noise and random rolls, kept in step with the release's tileset.py and generate.py --tileset: a seed gives
the same tiles there and here. One change from make_tileset.py: each tile prompt carries "pixel art, 32px, " once, as
the LoRA was trained (make_tileset.py prefixes it twice). plain samples the 16 tiles as one batch from one noise
sample. compose also makes tile0 and tile15 periodic and ties the other tiles to them while sampling, then rebuilds
the mixed tiles from tile0 / tile15 pixels; a set that fails the upper-share check is redrawn with the next seed.
"""

import numpy as np
import torch

TILE = 32
GRID = 4
SIZE = TILE * GRID
CORNERS = ("top-left", "top-right", "bottom-right", "bottom-left")
MODES = ("sheet", "compose", "plain")
# The pixel art integrators by make_tileset.py's names for them.
NATIVE_NAMES = {"pixel_art_euler": "euler", "pixel_art_heun": "heun"}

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
    """The caption the LoRA was trained on for a tile; ClipEncode adds the "pixel art, 32px, " prefix."""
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
    """Tile index prompted for each window: the 16 tiles, row-major, then the 16 shifted windows. Shifted window
    (r, c) has its top-left at (32 r + 16, 32 c + 16) and its center on vertex (r + 1, c + 1); it takes the prompt
    of tile 15 ("all <first>") or tile 0 ("all <second>"), whichever is that vertex's material."""
    shifted = [15 if vertex(r + 1, c + 1) else 0 for r in range(GRID) for c in range(GRID)]
    return [i for row in sheet_tiles() for i in row] + shifted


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


def cut(x):
    """(1, C, 128, 128) sheet -> (16, C, 32, 32) tiles in index order."""
    order = [i for row in sheet_tiles() for i in row]
    return split(x, 0)[[order.index(i) for i in range(GRID * GRID)]]


def uncut(tiles):
    """Inverse of cut: tiles in index order -> the sheet."""
    return join(tiles[[i for row in sheet_tiles() for i in row]], 0)


def tile_noise(x):
    """(1, C, 128, 128) noise -> its top-left 32x32 repeated over the sheet: every tile starts from the same noise."""
    return x[:, :, :TILE, :TILE].repeat(1, 1, GRID, GRID)


def taper(device):
    """(1, 1, 128, 128) weights of the tile windows and of the shifted windows; they sum to 1 at every pixel."""
    i = torch.arange(TILE, dtype=torch.float32, device=device)
    p = torch.sin(torch.pi * (i + 0.5) / TILE) ** 2
    aligned = (p[:, None] * p[None, :]).repeat(GRID, GRID)
    shifted = torch.roll(aligned, (TILE // 2, TILE // 2), (0, 1))
    total = aligned + shifted
    return (aligned / total)[None, None], (shifted / total)[None, None]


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
    """Average (or copy) values over each seam class of a (1, C, 128, 128) sheet. Sums run over a fixed table of
    each class's pixels, not index_add_, whose CUDA atomics add in a different order every run."""

    def __init__(self, seam, device):
        ids = seam_classes(seam)
        self.mask = (ids >= 0).to(device)
        ids = ids[ids >= 0]
        self.n = int(ids.max()) + 1 if ids.numel() else 0
        if self.n:
            counts = torch.bincount(ids, minlength=self.n)
            order = torch.argsort(ids, stable=True)
            rank = torch.arange(ids.numel()) - (torch.cumsum(counts, 0) - counts)[ids[order]]
            # members[k] lists class k's pixels in sheet order, padded with an index of an appended zero
            members = torch.full((self.n, int(counts.max())), ids.numel(), dtype=torch.long)
            members[ids[order], rank] = order
            self.ids = ids.to(device)
            self.members = members.to(device)
            self.counts = counts.float().to(device)[:, None]
            self.first = self.members[:, 0]  # the first pixel of each class, to tie noise without shrinking it

    def _apply(self, x, values):
        flat = x.reshape(x.shape[1], -1).clone()
        flat[:, self.mask] = values(flat[:, self.mask].T).T
        return flat.reshape(x.shape)

    def mean(self, x):
        if not self.n:
            return x

        def values(v):
            sums = torch.cat([v, v.new_zeros(1, v.shape[1])])[self.members].sum(1)
            return (sums / self.counts.to(v.dtype))[self.ids]

        return self._apply(x, values)

    def copy(self, x):
        if not self.n:
            return x
        return self._apply(x, lambda v: v[self.first][self.ids])


def batch(conditions):
    """Per-row (tokens, mask, pool) conditions -> one batched condition."""
    return tuple(torch.cat([c[j] for c in conditions]) for j in range(3))


def sheet_call(backend, tie):
    """backend.call over the sheet: `condition` holds one condition per window, as `windows()` orders them."""
    half = TILE // 2

    def call(x, t, condition, guidance, sc=None):
        n = GRID * GRID
        xs = torch.cat([split(x, 0), split(x, half)])
        scs = None if sc is None else torch.cat([split(sc, 0), split(sc, half)])
        v = backend.call(xs, t, batch(condition), guidance, scs)
        wa, ws = taper(x.device)
        return tie.mean(join(v[:n], 0) * wa.to(v.dtype) + join(v[n:], half) * ws.to(v.dtype))

    return call


# ---- compose and plain: make_tileset.py (ThalisAI/solstice-tileset-lora @ ac48247) ----

STUB = 3  # edge band, px
SHADOW = 0.62  # shadow shade of the lower material
SNAP_FROM = 0.7  # compose: tie the mixed tiles to tile0 / tile15 from this t down
SNAP_RATIO = 0.5  # compose: a pixel snaps to a material when its distance is under this share of the other's
SHARE_TOLERANCE = 0.2  # compose: a set whose upper share is further than this from 50% is redrawn


def edge_bands():
    """Per tile: (upper, lower, shadow) boolean masks of the STUB px band along its edges. Each edge's band is the
    upper material from the corner to the midpoint where that corner is upper, else the lower material, straight
    across, so tiles that share an edge configuration have identical bands and the boundary meets the edge at the
    same pixel."""
    half = np.arange(32) >= 16
    out = []
    for i in range(16):
        tl, tr, br, bl = [(i >> k) & 1 for k in range(4)]
        band = np.zeros((32, 32), bool)
        band[:STUB] = band[-STUB:] = True
        band[:, :STUB] = band[:, -STUB:] = True
        m = np.zeros((32, 32), bool)
        m[:STUB, :] = np.where(half, tr, tl)[None].astype(bool)
        m[-STUB:, :] = np.where(half, br, bl)[None].astype(bool)
        m[:, :STUB] = np.where(half, bl, tl)[:, None].astype(bool)
        m[:, -STUB:] = np.where(half, br, tr)[:, None].astype(bool)
        sh = band & ~m & _near(m)
        out.append((band & m, band & ~m & ~sh, sh))
    return out


def _near(m):
    """Pixels with an upper neighbour (4-neighbourhood); beyond the tile edge the edge pixel repeats, which the edge
    bands make equal to the neighbouring tile."""
    p = np.pad(m, 1, mode="edge")
    return p[:-2, 1:-1] | p[2:, 1:-1] | p[1:-1, :-2] | p[1:-1, 2:]


def _box3(d):
    p = np.pad(d, 1, mode="edge").astype(float)
    return sum(p[y : y + 32, x : x + 32] for y in range(3) for x in range(3))


def compose(tiles):
    """tiles: [16, 32, 32, 4] uint8 -> the mixed tiles rebuilt from tile15 / tile0 pixels along the layout the
    model drew, with a 1 px shadow on the lower side of the boundary. No colours are blended."""
    up, lo = tiles[15], tiles[0]
    pal_u = np.unique(up[..., :3].reshape(-1, 3), axis=0).astype(np.int32)
    pal_l = np.unique(lo[..., :3].reshape(-1, 3), axis=0).astype(np.int32)
    out = tiles.copy()
    for k in range(1, 15):
        px = tiles[k][..., :3].reshape(-1, 1, 3).astype(np.int32)
        du = np.abs(px - pal_u[None]).sum(-1).min(1).reshape(32, 32)
        dl = np.abs(px - pal_l[None]).sum(-1).min(1).reshape(32, 32)
        upper = _box3(du) < _box3(dl)
        for _ in range(2):  # two 3x3 majority passes clear single-pixel speckle
            upper = _box3(upper) >= 5
        U, L, S = BANDS[k]
        upper = np.where(U | L | S, U, upper)
        t = np.where(upper[..., None], up, lo).copy()
        sh = _near(upper) & ~upper
        t[sh, :3] = (t[sh, :3].astype(float) * SHADOW).astype(np.uint8)
        out[k] = t
    return out


BANDS = edge_bands()


def upper_share(tiles):
    """Share of the 14 mixed tiles' pixels taken from tile15. The layout is half upper by design, so a share far
    from 50% means tile0 or tile15 came out unlike the material in the other tiles."""
    return float(np.mean([(tiles[k][..., :3] == tiles[15][..., :3]).all(-1).mean() for k in range(1, 15)]))


def sample_set(backend, conds, unconds, steps, guidance, seed, sampler, mode, callback=None, interrupt=lambda: None):
    """All 16 tiles in one batch from one noise sample. Returns x [16, 4, 32, 32]. `sampler` is euler or heun."""
    if sampler not in NATIVE_NAMES.values():
        raise ValueError(f"{mode} mode does not support {sampler}; use euler or heun")
    dev = backend.device
    g = torch.Generator(device=dev).manual_seed(seed)
    x = torch.randn((1, 4, 32, 32), generator=g, device=dev).expand(16, 4, 32, 32).clone()
    cond, uncond = batch(conds), batch(unconds)
    if mode == "compose":  # tile0 and tile15 once more, for the shifted view
        cond2 = tuple(torch.cat([c, c[[0, 15]]]) for c in cond)
        uncond2 = tuple(torch.cat([c, c[[0, 15]]]) for c in uncond)
        bu = torch.tensor(np.stack([b[0] for b in BANDS]), device=dev)[:, None]
        bl = torch.tensor(np.stack([b[1] for b in BANDS]), device=dev)[:, None]
        bs = torch.tensor(np.stack([b[2] for b in BANDS]), device=dev)[:, None]
        rgb = torch.tensor([1, 1, 1, 0], device=dev, dtype=torch.bool)[None, :, None, None]
    rng = np.random.default_rng(seed + 1000)
    schedule = torch.linspace(1, 0, steps + 1).tolist()
    state = {"sc": None}

    def velocity(x, t):
        interrupt()
        if mode == "compose":
            dy, dx = (int(v) for v in rng.integers(1, 32, 2))

            def roll(z):
                return torch.roll(z, (dy, dx), (-2, -1))

            xs = torch.cat([x, roll(x[[0, 15]])])
            sc = None if state["sc"] is None else torch.cat([state["sc"], roll(state["sc"][[0, 15]])])
            c, u = cond2, uncond2
        else:
            xs, sc, c, u = x, state["sc"], cond, uncond
        v = backend.call(xs, t, c, guidance, sc)
        if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
            vu = backend.call(xs, t, u, guidance, sc)
            v = vu + guidance * (v - vu)
        if mode == "compose":
            v, vr = v[:16].clone(), torch.roll(v[16:], (-dy, -dx), (-2, -1))
            v[[0, 15]] = 0.5 * (v[[0, 15]] + vr)
            if t > 0:  # tie the mixed tiles to tile0 / tile15 through their x0 estimates, same noise estimate
                x0 = x - t * v
                eps = x + (1 - t) * v
                up, lo = x0[15:16], x0[0:1]
                if t <= SNAP_FROM:

                    def pool(d):
                        return torch.nn.functional.avg_pool2d(d[:, None], 3, 1, 1, count_include_pad=False)[:, 0]

                    du = pool((x0[:, :3] - up[:, :3].mean((2, 3), keepdim=True)).abs().sum(1))
                    dl = pool((x0[:, :3] - lo[:, :3].mean((2, 3), keepdim=True)).abs().sum(1))
                    x0 = torch.where(
                        (du < SNAP_RATIO * dl)[:, None], up, torch.where((dl < SNAP_RATIO * du)[:, None], lo, x0)
                    )
                shade = torch.where(rgb, (lo + 1) * SHADOW - 1, lo)
                x0 = torch.where(bu, up, torch.where(bl, lo, torch.where(bs, shade, x0)))
                x0[0], x0[15] = (x - t * v)[0], (x - t * v)[15]
                v = eps - x0
        if backend.self_cond:
            state["sc"] = (x - t * v).clamp(-1, 1)
        return v

    for i, (t0, t1) in enumerate(zip(schedule, schedule[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
        if callback:
            callback(i + 1, x)
    return x
