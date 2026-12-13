"""Model-free sprite nodes: Recolour (recolour.py) and Atlas / Atlas Split (atlas.py)."""

import torch

from . import atlas
from . import recolour as rc


class Recolour:
    CATEGORY = "Pixel Art"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "recoloured")
    DESCRIPTION = (
        "Palette swap: rotate the hue of one colour cluster in OKLab, keeping lightness, so every shading step "
        "keeps its rank (goblin skin teal -> purple with the brown tunic untouched). The cluster is every opaque "
        "coloured pixel within tolerance degrees of hue of the source: a picked colour, the k-th most common "
        "coloured (non-grey) colour, or the dominant hue. Every other pixel is returned unchanged, bit for bit. "
        "Greys (black, white, steel) have no hue: pick a coloured source. recoloured is 1 on the changed pixels."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "source": (list(rc.SOURCES), {"default": "colour"}),
                "colour": ("INT", {"default": 0x3E8948, "min": 0, "max": 0xFFFFFF, "display": "color",
                                   "tooltip": "source=colour: a colour of the cluster to change"}),
                "k": ("INT", {"default": 1, "min": 1, "max": 256,
                              "tooltip": "source=most common: 1 = the most common coloured colour"}),
                "tolerance": ("FLOAT", {"default": 40.0, "min": 1.0, "max": 180.0, "step": 1.0,
                                        "tooltip": "hue degrees either side of the source hue"}),
                "hue_shift": ("FLOAT", {"default": 120.0, "min": -180.0, "max": 180.0, "step": 1.0}),
                "chroma_scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 3.0, "step": 0.05,
                                           "tooltip": "1 keeps the saturation; 0 turns the cluster grey"}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Load Image's MASK for RGB images (1 = transparent)"})},
        }

    def apply(self, image, source, colour, k, tolerance, hue_shift, chroma_scale, mask=None):
        out, sel = rc.recolour(image, source, colour, k, tolerance, hue_shift, chroma_scale, mask)
        return out, sel


class Atlas:
    CATEGORY = "Pixel Art"
    FUNCTION = "pack"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("sheet", "transparency", "frames")
    DESCRIPTION = (
        "Pack a batch of sprites into one sheet on a grid, in reading order, with transparent padding around each "
        "cell (extrude repeats the edge pixels into it, against filtering bleed in game engines). frames is JSON "
        "with each sprite's x, y, w, h. Pixel Art Atlas Split with the same cell size, padding and columns gives the "
        "batch back exactly."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "columns": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": "0 = a square-ish grid"}),
                "padding": ("INT", {"default": 1, "min": 0, "max": 64}),
                "extrude": ("INT", {"default": 0, "min": 0, "max": 64,
                                    "tooltip": "edge pixels repeated into the padding (at most padding)"}),
            }
        }

    def pack(self, images, columns, padding, extrude):
        sheet, frames = atlas.pack(images, columns, padding, extrude)
        mask = 1 - sheet[..., 3] if sheet.shape[-1] == 4 else torch.zeros(sheet.shape[:3])
        return sheet, mask, frames


class AtlasSplit:
    CATEGORY = "Pixel Art"
    FUNCTION = "split"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("images", "transparency")
    DESCRIPTION = (
        "Cut a sprite sheet into a batch: cells of cell_width x cell_height with padding on every side, in reading "
        "order. columns 0 fits as many as the sheet is wide; count 0 takes every full cell."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "sheet": ("IMAGE",),
                "cell_width": ("INT", {"default": 32, "min": 1, "max": 4096}),
                "cell_height": ("INT", {"default": 32, "min": 1, "max": 4096}),
                "padding": ("INT", {"default": 1, "min": 0, "max": 64}),
                "columns": ("INT", {"default": 0, "min": 0, "max": 256}),
                "count": ("INT", {"default": 0, "min": 0, "max": 4096}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "Load Image's MASK (1 = transparent): added as alpha to an "
                                           "RGB sheet"})},
        }

    def split(self, sheet, cell_width, cell_height, padding, columns, count, mask=None):
        if sheet.shape[-1] == 3 and mask is not None:
            sheet = torch.cat([sheet, 1 - mask.float().reshape(-1, *sheet.shape[1:3], 1)[:1]], -1)
        images = atlas.split(sheet, cell_width, cell_height, padding, columns, count)
        mask = 1 - images[..., 3] if images.shape[-1] == 4 else torch.zeros(images.shape[:3])
        return images, mask
