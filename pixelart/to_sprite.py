"""Picture or doodle -> the 32x32 sprite grid that Pixel Art Edit (sdedit) starts from."""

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
