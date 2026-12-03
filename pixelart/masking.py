"""Composable, model-free ports of sprite keying and Solstice silhouette masks."""

import numpy as np
import torch
from scipy import ndimage
from torch.nn import functional as F
from .experimental import _rgba


class CornerKey:
    CATEGORY = "Pixel Art/Experimental"
    FUNCTION = "key"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = "Remove exterior-connected key colors only. Sample background corners; enclosed matching details are retained."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "corner": (
                    ["all", "top_left", "top_right", "bottom_left", "bottom_right"],
                ),
                "patch": ("INT", {"default": 1, "min": 1, "max": 64}),
                "tolerance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 441.67}),
                "neighbors": (["8-neighbor", "4-neighbor"],),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def key(self, image, corner, patch, tolerance, neighbors, source_mask=None):
        pixels = _rgba(image, source_mask)
        if not 1 <= patch <= min(pixels.shape[1:3]) or not 0 <= tolerance <= 441.67:
            raise ValueError("Invalid corner patch size or RGB tolerance")
        if neighbors not in ("4-neighbor", "8-neighbor"):
            raise ValueError("Unknown connectivity")
        structure = ndimage.generate_binary_structure(
            2, 1 if neighbors == "4-neighbor" else 2
        )
        for p in pixels:
            rgb = np.rint(p[..., :3] * 255).astype(np.int32)
            s = patch
            patches = dict(
                top_left=rgb[:s, :s],
                top_right=rgb[:s, -s:],
                bottom_left=rgb[-s:, :s],
                bottom_right=rgb[-s:, -s:],
            )
            samples = patches.values() if corner == "all" else [patches[corner]]
            key = np.rint(
                np.median(np.concatenate([c.reshape(-1, 3) for c in samples]), axis=0)
            )
            eligible = ((rgb - key) ** 2).sum(-1) <= tolerance**2
            seeds = eligible.copy()
            seeds[1:-1, 1:-1] = False
            exterior = ndimage.binary_propagation(
                seeds, structure=structure, mask=eligible
            )
            p[exterior, 3] = 0
        rgba = torch.from_numpy(pixels)
        return rgba, 1 - rgba[..., 3]


class SilhouetteMasks:
    CATEGORY = "Pixel Art/Experimental"
    FUNCTION = "convert"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK", "MASK")
    RETURN_NAMES = ("binary_rgba", "foreground", "outline_ring", "transparency")
    DESCRIPTION = "Convert alpha to the Solstice 8-bit opacity threshold. The outline ring straddles both sides of the silhouette."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"image": ("IMAGE",)},
            "optional": {"source_mask": ("MASK",)},
        }

    def convert(self, image, source_mask=None):
        p = torch.from_numpy(_rgba(image, source_mask))
        fg = ((p[..., 3] * 255).round() > 127).float()
        p[..., 3] = fg
        p[..., :3] *= fg[..., None]
        pad = F.pad(fg[:, None], (1, 1, 1, 1))
        ring = F.max_pool2d(pad, 3, 1) + F.max_pool2d(-pad, 3, 1)
        return p, fg, ring[:, 0], 1 - fg
