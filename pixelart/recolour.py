"""Recolour one colour cluster of a sprite (a palette swap) in OKLab.

The cluster is every opaque pixel whose OKLab chroma is above MIN_CHROMA and whose hue lies within `tolerance`
degrees of the source hue. Its hue rotates by `hue_shift` and its chroma scales by `chroma_scale`; lightness is
kept, so every shading step keeps its rank. Every other pixel is returned bit for bit unchanged (in the research
test, 0 pixels changed outside the cluster in 32 of 32 swaps).

The source hue comes from a picked colour, from the k-th most common coloured (non-grey) colour of the sprite, or
from the dominant hue (the fullest of 36 hue bins). Greys (black, white, steel) have no hue to rotate: pick a
coloured source.
"""

import math

import torch

from .palette import oklab

MIN_CHROMA = 0.04
SOURCES = ("colour", "most common", "dominant hue")

_M1 = [[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
       [0.0883024619, 0.2817188376, 0.6299787005]]
_M2 = [[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
       [0.0259040371, 0.7827717662, -0.8086757660]]


def oklab_to_rgb(lab):
    """[..., 3] OKLab -> sRGB in [0, 1] (clipped)."""
    m2i = torch.linalg.inv(lab.new_tensor(_M2, dtype=torch.float64)).to(lab.dtype)
    m1i = torch.linalg.inv(lab.new_tensor(_M1, dtype=torch.float64)).to(lab.dtype)
    c = ((lab @ m2i.T) ** 3 @ m1i.T).clamp(0, 1)
    return torch.where(c <= 0.0031308, c * 12.92, 1.055 * c.clamp(min=1e-12) ** (1 / 2.4) - 0.055).clamp(0, 1)


def int_to_rgb(value):
    return ((value >> 16) & 255, (value >> 8) & 255, value & 255)


def hue_of(rgb_u8):
    """(hue in degrees, chroma) of one (r, g, b) colour."""
    lab = oklab(torch.tensor(rgb_u8, dtype=torch.float32) / 255)
    return math.degrees(math.atan2(float(lab[2]), float(lab[1]))), float(torch.hypot(lab[1], lab[2]))


def _grey_error(rgb):
    return ValueError("source colour #%02x%02x%02x is grey (no hue to rotate); pick a coloured pixel" % tuple(rgb))


def _has_colour(rgb, opaque):
    lab = oklab(rgb.float() / 255)
    return bool((opaque & (torch.hypot(lab[..., 1], lab[..., 2]) > MIN_CHROMA)).any())


def source_hue(rgb, opaque, source, colour=0, k=1):
    """The source hue in degrees for one image. rgb [H, W, 3] uint8 tensor, opaque [H, W] bool."""
    if source == "colour":
        hue, chroma = hue_of(int_to_rgb(colour))
        if chroma <= MIN_CHROMA:
            raise _grey_error(int_to_rgb(colour))
        return hue
    lab = oklab(rgb.float() / 255)
    chroma = torch.hypot(lab[..., 1], lab[..., 2])
    coloured = opaque & (chroma > MIN_CHROMA)
    if not coloured.any():
        raise ValueError("the sprite has no coloured (non-grey) pixels to recolour")
    if source == "most common":
        cols, counts = torch.unique(rgb[coloured].int(), dim=0, return_counts=True)
        if k > len(cols):
            raise ValueError(f"k = {k}, but the sprite has only {len(cols)} coloured colours")
        order = torch.argsort(-counts, stable=True)
        return hue_of(tuple(int(v) for v in cols[order[k - 1]]))[0]
    hue = torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1]))[coloured]
    hist = torch.histc(hue, bins=36, min=-180, max=180)
    return -180 + 10 * int(hist.argmax()) + 5


def recolour(image, source="dominant hue", colour=0, k=1, tolerance=40.0, hue_shift=120.0, chroma_scale=1.0,
             mask=None, skip_grey=False):
    """image [B, H, W, 3|4] floats in [0, 1]; mask: Load Image's MASK (1 = transparent) for RGB images.
    skip_grey: with source most common / dominant hue, return sprites with no coloured pixels unchanged instead of
    raising. Returns (recoloured image, selected [B, H, W] float: 1 where recoloured)."""
    x = image.float()
    out, sel_all = x.clone(), torch.zeros(x.shape[:3])
    for i in range(x.shape[0]):
        u8 = (x[i, ..., :3].clamp(0, 1) * 255).round().to(torch.uint8)
        if x.shape[-1] == 4:
            opaque = x[i, ..., 3] >= 0.5
        elif mask is not None:
            m = mask.float().reshape(-1, *x.shape[1:3])
            opaque = m[min(i, len(m) - 1)] < 0.5
        else:
            opaque = torch.ones(x.shape[1:3], dtype=torch.bool)
        if skip_grey and source != "colour" and not _has_colour(u8, opaque):
            continue
        hue0 = source_hue(u8, opaque, source, colour, k)
        lab = oklab(u8.float() / 255)
        chroma = torch.hypot(lab[..., 1], lab[..., 2])
        hue = torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1]))
        dh = (hue - hue0 + 180) % 360 - 180
        sel = opaque & (chroma > MIN_CHROMA) & (dh.abs() <= tolerance)
        nh = torch.deg2rad(hue + hue_shift)
        nc = chroma * chroma_scale
        new = oklab_to_rgb(torch.stack([lab[..., 0], nc * torch.cos(nh), nc * torch.sin(nh)], -1))
        new = (new * 255).round() / 255
        out[i, ..., :3] = torch.where(sel[..., None], new, x[i, ..., :3])
        sel_all[i] = sel.float()
    return out, sel_all
