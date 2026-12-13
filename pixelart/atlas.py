"""Sprite atlases: pack a batch into one sheet on a grid, and split a sheet back into the batch.

Cells are laid out in reading order (left to right, then top to bottom). Each cell is the sprite plus `padding`
transparent pixels on every side; `extrude` repeats the sprite's edge pixels into the padding (up to the padding),
which stops neighbouring sprites bleeding in when a game engine filters the atlas. Splitting with the same cell size,
padding and columns returns the input exactly.
"""

import json
import math

import torch
import torch.nn.functional as F


def pack(images, columns=0, padding=1, extrude=0):
    """images [N, H, W, C] -> (sheet [1, rows (H + 2p), cols (W + 2p), C], frames JSON string)."""
    n, h, w, c = images.shape
    cols = columns or math.ceil(math.sqrt(n))
    rows = math.ceil(n / cols)
    ch, cw = h + 2 * padding, w + 2 * padding
    sheet = images.new_zeros((rows * ch, cols * cw, c))
    e = min(extrude, padding)
    frames = []
    for i in range(n):
        r, k = divmod(i, cols)
        y, x = r * ch + padding, k * cw + padding
        if e:
            grown = F.pad(images[i].permute(2, 0, 1)[None], (e, e, e, e), mode="replicate")[0].permute(1, 2, 0)
            sheet[y - e : y + h + e, x - e : x + w + e] = grown
        sheet[y : y + h, x : x + w] = images[i]
        frames.append(dict(index=i, x=x, y=y, w=w, h=h))
    meta = dict(size=[cols * cw, rows * ch], columns=cols, rows=rows, padding=padding, extrude=e, frames=frames)
    return sheet[None], json.dumps(meta)


def split(sheet, cell_width=32, cell_height=32, padding=1, columns=0, count=0):
    """The first sheet of [B, H, W, C] -> [N, cell_height, cell_width, C]. columns 0 = as many as fit across;
    count 0 = every full cell."""
    s = sheet[0]
    ch, cw = cell_height + 2 * padding, cell_width + 2 * padding
    cols = columns or s.shape[1] // cw
    rows = s.shape[0] // ch
    if cols < 1 or rows < 1 or cols * cw > s.shape[1]:
        raise ValueError(f"a {s.shape[1]}x{s.shape[0]} sheet holds no {cols or 1} column(s) of {cw}x{ch} cells")
    total = cols * rows
    count = count or total
    if count > total:
        raise ValueError(f"count {count} is more than the {total} cells on the sheet")
    out = []
    for i in range(count):
        r, k = divmod(i, cols)
        y, x = r * ch + padding, k * cw + padding
        out.append(s[y : y + cell_height, x : x + cell_width])
    return torch.stack(out)
