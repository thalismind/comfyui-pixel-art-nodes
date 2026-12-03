"""Experimental, model-independent sprite image nodes."""

import numpy as np
import torch
from .reduction import _image_grid, grid_vote, reduce4, repair


def _rgba(images, source_mask=None):
    pixels = images.detach().cpu().float().numpy()
    if pixels.ndim != 4 or pixels.shape[0] == 0 or pixels.shape[3] not in (3, 4):
        raise ValueError("IMAGE must be a nonempty BHWC RGB or RGBA tensor")
    if not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels > 1):
        raise ValueError("IMAGE values must be finite and in0..1")
    if pixels.shape[3] == 3:
        pixels = np.concatenate(
            (pixels, np.ones((*pixels.shape[:3], 1), np.float32)), axis=3
        )
    else:
        pixels = pixels.copy()
    if source_mask is not None:
        mask = source_mask.detach().cpu().float().numpy()
        if mask.ndim == 2:
            mask = mask[None]
        if mask.ndim != 3 or mask.shape[0] not in (1, pixels.shape[0]):
            raise ValueError("MASK must have batch1 or match IMAGE batch")
        if not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1):
            raise ValueError("MASK values must be finite and in0..1")
        if mask.shape[1:] != pixels.shape[1:3]:
            # LoadImage uses an empty64x64 MASK for RGB inputs, regardless of
            # image size. Accept that opaque sentinel, but never resize content.
            if mask.shape[1:] != (64, 64) or np.any(mask):
                raise ValueError("Nonempty MASK dimensions must match IMAGE")
        else:
            pixels[..., 3] = np.minimum(pixels[..., 3], 1 - mask)
    return pixels


def packed(batch):
    image = torch.from_numpy(np.stack(batch)).float() / 255
    return image, 1 - image[..., 3]


class GridDownsample:
    CATEGORY = "Pixel Art/Experimental"
    FUNCTION = "reduce"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    METHODS = ["color vote", "median", "center"]
    DESCRIPTION = "Reduce aligned integer cells; dimensions must be divisible by scale. Color vote picks an existing RGBA tuple."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": ("INT", {"default": 4, "min": 1, "max": 64}),
                "method": (cls.METHODS,),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def reduce(self, image, scale, method, source_mask=None):
        out = []
        for p in _rgba(image, source_mask):
            a, s = _image_grid(np.rint(p * 255).astype(np.uint8), scale)
            h, w = a.shape[:2]
            if method == "color vote":
                result = grid_vote(a, s)
            elif method == "center":
                result = a[s // 2 :: s, s // 2 :: s]
            elif method == "median":
                result = np.median(
                    a.reshape(h // s, s, w // s, s, 4), axis=(1, 3)
                ).astype(np.uint8)
            else:
                raise ValueError(f"Unknown grid method: {method}")
            out.append(result)
        return packed(out)


class OutlineBox:
    CATEGORY = GridDownsample.CATEGORY
    FUNCTION = "reduce"
    RETURN_TYPES = GridDownsample.RETURN_TYPES
    RETURN_NAMES = GridDownsample.RETURN_NAMES
    DESCRIPTION = "Opacity-aware box reducer: search the grid phase, preserve dark outline and paired features. Returns the reference padded grid (floor(size/scale)+2)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": ("INT", {"default": 4, "min": 2, "max": 8}),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def reduce(self, image, scale, source_mask=None):
        if not 2 <= scale <= 8:
            raise ValueError("Outline box scale must be 2..8")
        return packed(
            [
                reduce4(np.rint(p * 255).astype(np.uint8), f=scale)
                for p in _rgba(image, source_mask)
            ]
        )


class BorderRepair:
    CATEGORY = GridDownsample.CATEGORY
    FUNCTION = "fix"
    RETURN_TYPES = GridDownsample.RETURN_TYPES
    RETURN_NAMES = GridDownsample.RETURN_NAMES
    DESCRIPTION = "Repair gaps and doubled dark outlines at native resolution. 8-neighbor includes diagonal touches when finding silhouette edges. Does not redraw the whole outline."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "neighbors": (["4-neighbor", "8-neighbor"],),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def fix(self, image, neighbors, source_mask=None):
        if neighbors not in ("4-neighbor", "8-neighbor"):
            raise ValueError("Select 4-neighbor or 8-neighbor")
        pixels = _rgba(image, source_mask)
        for p in pixels:
            original = np.rint(p * 255).astype(np.uint8)
            fixed, _, _ = repair(original, diag=neighbors == "8-neighbor")
            changed = (fixed[..., :3] != original[..., :3]).any(-1)
            p[changed, :3] = fixed[changed, :3] / 255
        result = torch.from_numpy(pixels)
        return result, 1 - result[..., 3]
