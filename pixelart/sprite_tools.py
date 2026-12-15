"""Model-free sprite nodes: Recolour (recolour.py), Atlas / Atlas Split (atlas.py) and 9-Patch Border / Border
Preset (ninepatch.py)."""

import torch

from . import atlas
from . import ninepatch as np9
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
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's MASK for RGB images (1 = transparent)"}),
                "skip_grey": ("BOOLEAN", {"default": False,
                                          "tooltip": "most common / dominant hue: leave sprites with no coloured "
                                          "pixels unchanged instead of stopping with an error (batches of mixed "
                                          "sprites)"}),
            },
        }

    def apply(self, image, source, colour, k, tolerance, hue_shift, chroma_scale, mask=None, skip_grey=False):
        out, sel = rc.recolour(image, source, colour, k, tolerance, hue_shift, chroma_scale, mask, skip_grey)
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


class BorderPreset:
    CATEGORY = "Pixel Art"
    FUNCTION = "make"
    RETURN_TYPES = ("IMAGE", "MASK", "INT", "INT", "INT", "INT")
    RETURN_NAMES = ("border", "transparency", "left", "top", "right", "bottom")
    DESCRIPTION = (
        "A built-in border for Pixel Art 9-Patch Border, with its four slice insets: outline (3x3, a 1 px frame), "
        "bevel (5x5, a 1 px outline with a 1 px inner bevel), rounded (7x7, a 1 px frame with rounded corners) or "
        "panel (the bevel with a filled centre). colour is the outline; the bevel shades are tints of it. Save the "
        "border to edit it in a pixel editor, or connect it and the insets to the 9-patch node."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "preset": (list(np9.PRESETS), {"default": "outline"}),
                "colour": ("INT", {"default": np9.DEFAULT_COLOUR, "min": 0, "max": 0xFFFFFF, "display": "color",
                                   "tooltip": "the outline colour; bevel and panel shades are tints of it"}),
            }
        }

    def make(self, preset, colour):
        border, insets = np9.preset(preset, colour)
        return (border, 1 - border[..., 3], *insets)


class NinePatch:
    CATEGORY = "Pixel Art"
    FUNCTION = "apply"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("image", "transparency")
    DESCRIPTION = (
        "Draw a 9-patch (9-slice) border on a sprite. inside keeps the canvas size and draws the border within it; "
        "expand grows the canvas by the border thickness (plus padding), so the sprite keeps every pixel. The "
        "border image is cut by the left, top, right and bottom insets: corners are copied 1:1, edges and the "
        "centre are tiled or stretched (nearest), never smoothed. With no border image connected the preset is "
        "used, with its own insets. One border serves a whole batch of sprites."
    )

    @classmethod
    def INPUT_TYPES(cls):
        inset = {"default": 1, "min": 0, "max": 1024, "tooltip": "slice inset in border-image pixels, before "
                 "scale; used with a connected border image (a preset has its own)"}
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The sprites: RGBA, or RGB with the mask input for transparency"}),
                "mode": (list(np9.MODES), {"default": "inside", "tooltip": "inside: same canvas size; expand: the "
                                           "canvas grows by the border thickness and the padding"}),
                "fill": (list(np9.FILLS), {"default": "tile", "tooltip": "edges and centre: tiled from the top "
                                           "left, or stretched with nearest sampling"}),
                "order": (list(np9.ORDERS), {"default": np9.ORDERS[0]}),
                "centre": ("BOOLEAN", {"default": False, "tooltip": "draw the border image's centre patch (a panel "
                                       "behind the sprite with sprite over border); off leaves it transparent"}),
                "scale": ("INT", {"default": 1, "min": 1, "max": 16,
                                  "tooltip": "border pixel size: 2 draws each border pixel as 2x2"}),
                "padding": ("INT", {"default": 0, "min": 0, "max": 256, "tooltip": "transparent pixels between the "
                                    "border and the sprite: grows the canvas in expand, shrinks the inner area of "
                                    "inside clip / shrink"}),
                "fit": (list(np9.FITS), {"default": "keep", "tooltip": "inside only. keep: the sprite as is; clip: "
                                         "its pixels under the border removed; shrink: the sprite resized "
                                         "(nearest, aspect kept) into the inner area"}),
                "preset": (list(np9.PRESETS), {"default": "outline",
                                               "tooltip": "the border when no border image is connected"}),
                "colour": ("INT", {"default": np9.DEFAULT_COLOUR, "min": 0, "max": 0xFFFFFF, "display": "color",
                                   "tooltip": "the preset's outline colour"}),
                "left": ("INT", inset),
                "top": ("INT", inset),
                "right": ("INT", inset),
                "bottom": ("INT", inset),
            },
            "optional": {
                "border": ("IMAGE", {"tooltip": "The 9-patch source: RGBA, or RGB with border_mask. One border, or "
                                     "one per sprite"}),
                "mask": ("MASK", {"tooltip": "Load Image's MASK for an RGB sprite (1 = transparent)"}),
                "border_mask": ("MASK", {"tooltip": "Load Image's MASK for an RGB border image (1 = transparent)"}),
            },
        }

    def apply(self, image, mode, fill, order, centre, scale, padding, fit, preset, colour, left, top, right, bottom,
              border=None, mask=None, border_mask=None):
        if border is None:
            frame, insets = np9.preset(preset, colour)
        else:
            frame, insets = np9.rgba(border, border_mask), (left, top, right, bottom)
        out = np9.apply(np9.rgba(image, mask), frame, insets, mode, fill, order, centre, scale, padding, fit)
        return out, 1 - out[..., 3]
