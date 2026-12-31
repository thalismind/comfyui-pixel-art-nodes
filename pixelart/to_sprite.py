"""Picture or doodle -> the 32x32 sprite grid that Pixel Art Edit (sdedit) and the source guides start from."""

import math

import numpy as np
import torch
from torch.nn import functional as F

from .experimental import _rgba


def to_grid(pixels, cells=28, alpha_cut=0.5):
    """One RGBA picture [H, W, 4] in 0..1 -> a 32x32 RGBA array in 0..1.

    A picture up to 32x32 is used pixel for pixel, centred. A larger one is cropped to its visible part and
    box-averaged so its long side spans `cells` pixels (a margin like the training sprites), centred. The colour of a
    cell is the alpha-weighted mean of what it covers; a cell is opaque when more than `alpha_cut` of it is covered
    (binary alpha). Transparent pixels come out black."""
    t = torch.from_numpy(np.ascontiguousarray(pixels, np.float32)).permute(2, 0, 1)
    big = max(t.shape[1:]) > 32
    visible = (t[3] > 0).nonzero()
    if big and len(visible):
        (y0, x0), (y1, x1) = visible.min(0).values.tolist(), (visible.max(0).values + 1).tolist()
        t = t[:, y0:y1, x0:x1]
    if big:
        scale = cells / max(t.shape[1:])
        h, w = max(1, round(t.shape[1] * scale)), max(1, round(t.shape[2] * scale))
        premultiplied = torch.cat([t[:3] * t[3:], t[3:]])[None]
        small = F.interpolate(premultiplied, size=(h, w), mode="area")[0]
        cover = small[3]
        rgb = torch.where(cover > 0, small[:3] / cover.clamp(min=1e-6), torch.zeros_like(small[:3]))
    else:
        h, w = t.shape[1:]
        rgb, cover = t[:3], t[3]
    opaque = (cover > alpha_cut).float()
    out = torch.zeros(4, 32, 32)
    top, left = (32 - h) // 2, (32 - w) // 2
    out[:3, top:top + h, left:left + w] = rgb * opaque
    out[3, top:top + h, left:left + w] = opaque
    return out.permute(1, 2, 0).numpy()


def unscale(pixels):
    """Pixel art saved enlarged by a whole number (8x, 16x) -> its own pixels. pixels [H, W, 4]; anything else, a
    photo or a smoothly resized picture, comes back as it is."""
    p = np.where(pixels[..., 3:] > 0, pixels, 0)
    rows = np.flatnonzero((p[1:] != p[:-1]).any((1, 2))) + 1
    cols = np.flatnonzero((p[:, 1:] != p[:, :-1]).any((0, 2))) + 1
    k = math.gcd(*p.shape[:2], *rows.tolist(), *cols.tolist())
    return pixels[::k, ::k]


def source_sprite(image, mask=None, who="This node", shrink=True):
    """A finished sprite as the user has it (IMAGE, first of a batch, with Load Image's MASK for RGB) -> RGBA
    [32, 32, 4] in 0..1 with binary alpha. An enlarged sprite is read at its own size, and up to 32x32 (or up to 32x32
    of visible pixels on a larger canvas) every pixel is kept; only a larger one is shrunk, as Image To Sprite Grid
    does (shrink=False: an error). A picture with nothing transparent or nothing visible is an error: its silhouette
    would be useless."""
    pixels = _rgba(image[:1], mask if image.shape[-1] == 3 else None)[0]
    visible = pixels[..., 3] > 0.5
    if visible.all():
        raise ValueError(
            f"{who}: the source picture has no transparent pixels, so its shape can't be read. Remove the background "
            "first (Connected Corner Chroma Key removes a plain one), or, with Load Image, connect its MASK output "
            "too. If the sprite really fills the whole picture, add a transparent margin.")
    if not visible.any():
        raise ValueError(f"{who}: the source picture is completely transparent. If you connected a mask, it may be "
                         "inverted: 1 means transparent, as in Load Image's MASK output.")
    if max(pixels.shape[:2]) > 32:
        pixels = unscale(pixels)
    if max(pixels.shape[:2]) > 32:
        ys, xs = np.nonzero(pixels[..., 3] > 0.5)
        crop = pixels[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
        if max(crop.shape[:2]) <= 32:
            pixels = crop
        elif not shrink:
            raise ValueError(f"{who} enlarges a 32x32 sprite, but this picture is {pixels.shape[1]}x{pixels.shape[0]} "
                             "pixels. Connect a Pixel Art Sampler's sprite or a 32x32 PNG (one saved enlarged by a whole "
                             "number also works), or shrink the picture with Pixel Art Image To Sprite Grid first.")
    out = torch.from_numpy(to_grid(pixels))
    if not (out[..., 3] > 0).any():
        raise ValueError(f"{who}: the source picture is too thin to keep any pixels at 32x32")
    return out


class ImageToSprite:
    CATEGORY = "Pixel Art"
    FUNCTION = "convert"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "Put a picture, doodle or photo on the 32x32 sprite grid for Pixel Art Edit (mode sdedit, strength 0.7): "
        "image to image from your drawing. Cut the subject out first (a transparent background, or the mask input: "
        "Connected Corner Chroma Key removes white paper); the picture is cropped to what is visible, shrunk with a "
        "box filter so its long side spans `cells` pixels and centred. A picture up to 32x32 is used pixel for pixel. "
        "An opaque picture becomes a filled rectangle."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "RGBA cut-out, or RGB with the mask input"}),
                "cells": ("INT", {"default": 28, "min": 4, "max": 32,
                                  "tooltip": "How many of the 32 cells the picture's long side spans (28 leaves "
                                  "the margin the training sprites have)"}),
                "alpha_cut": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.99, "step": 0.05,
                                        "tooltip": "A cell is opaque when more than this share of it is covered"}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."})},
        }

    def convert(self, image, cells, alpha_cut, mask=None):
        pixels = _rgba(image, mask if image.shape[-1] == 3 else None)
        out = torch.from_numpy(np.stack([to_grid(p, cells, alpha_cut) for p in pixels]))
        return out, 1 - out[..., 3]
