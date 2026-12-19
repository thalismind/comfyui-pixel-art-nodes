"""A sprite over a background, pixel for pixel, plus the masks for a cohesion pass with Pixel Art Inpaint.

The composite is a hard alpha-over: sprite alpha is cut at 0.5 like everywhere else in this pack, the sprite is scaled
by whole numbers with nearest sampling and nothing is smoothed. The cohesion pass is Pixel Art Inpaint at a low
strength (0.25-0.35) with redraw_mask as its edit_mask: `none` redraws the whole tile lightly (SDEdit), `keep sprite`
redraws only the background around the unchanged sprite, `edge ring` only a band around the sprite's edge.
"""

import torch
from torch.nn import functional as F

ANCHORS = ("centre", "bottom", "as drawn")
RESIZES = ("nearest", "area")
PROTECT = ("none", "keep sprite", "edge ring")


def to_rgba(image, mask=None):
    """ComfyUI IMAGE [B, H, W, 3 or 4] (+ Load Image's MASK, 1 = transparent, for RGB images) -> [B, H, W, 4] in
    0..1 with binary alpha (cut at 0.5) and black where transparent."""
    x = image.detach().float().cpu().clamp(0, 1)
    if x.ndim != 4 or x.shape[-1] not in (3, 4) or x.shape[0] == 0:
        raise ValueError("IMAGE must be a nonempty [B, H, W, 3 or 4] tensor")
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        m = mask.detach().float().cpu()
        m = m.reshape(-1, *m.shape[-2:])
        if tuple(m.shape[-2:]) != tuple(x.shape[1:3]):
            raise ValueError(f"the mask is {m.shape[-1]}x{m.shape[-2]} but the image is {x.shape[2]}x{x.shape[1]}")
        if m.shape[0] not in (1, x.shape[0]):
            raise ValueError("the mask batch must be 1 or match the image batch")
        alpha = (1 - m)[..., None].expand(x.shape[0], -1, -1, -1)
    else:
        alpha = torch.ones_like(x[..., :1])
    opaque = (alpha >= 0.5).float()
    return torch.cat([x[..., :3] * opaque, opaque], -1)


def fit(background, width, height, resize="nearest"):
    """[B, H, W, 4] -> [B, height, width, 4]: nearest keeps hard pixels (pixel art at a multiple of the size); area
    averages the covered colours (photos, painted or larger scenes), alpha-weighted, opaque where more than half is
    covered."""
    if resize not in RESIZES:
        raise ValueError(f"resize must be one of {', '.join(RESIZES)}")
    if tuple(background.shape[1:3]) == (height, width):
        return background
    x = background.permute(0, 3, 1, 2)
    if resize == "nearest":
        out = F.interpolate(x, size=(height, width), mode="nearest-exact")
    else:
        premultiplied = torch.cat([x[:, :3] * x[:, 3:], x[:, 3:]], 1)
        small = F.interpolate(premultiplied, size=(height, width), mode="area")
        cover = small[:, 3:]
        rgb = torch.where(cover > 0, small[:, :3] / cover.clamp(min=1e-6), torch.zeros_like(small[:, :3]))
        opaque = (cover > 0.5).float()
        out = torch.cat([rgb * opaque, opaque], 1)
    return out.permute(0, 2, 3, 1).contiguous()


def place(sprite, width, height, scale=1, offset_x=0, offset_y=0, anchor="centre"):
    """One sprite [H, W, 4] (binary alpha) -> a [height, width, 4] layer, transparent around it.

    centre and bottom place the sprite's visible pixels (its bounding box): centred, or centred across with the
    lowest opaque row on the bottom row (feet on the ground). as drawn centres the whole sprite canvas, so a 32x32
    sprite on a 32x32 background keeps every pixel where it was drawn. Then the offsets move it (x right, y down);
    whatever leaves the canvas is cut off."""
    if anchor not in ANCHORS:
        raise ValueError(f"anchor must be one of {', '.join(ANCHORS)}")
    if scale < 1:
        raise ValueError("scale must be a whole number of at least 1")
    layer = torch.zeros(height, width, 4)
    if anchor != "as drawn":
        visible = (sprite[..., 3] > 0).nonzero()
        if not len(visible):
            return layer
        (y0, x0), (y1, x1) = visible.min(0).values.tolist(), (visible.max(0).values + 1).tolist()
        sprite = sprite[y0:y1, x0:x1]
    if scale > 1:
        sprite = sprite.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
    h, w = sprite.shape[:2]
    left = (width - w) // 2 + offset_x
    top = (height - h if anchor == "bottom" else (height - h) // 2) + offset_y
    ty0, tx0 = max(top, 0), max(left, 0)
    ty1, tx1 = min(top + h, height), min(left + w, width)
    if ty0 < ty1 and tx0 < tx1:
        layer[ty0:ty1, tx0:tx1] = sprite[ty0 - top : ty1 - top, tx0 - left : tx1 - left]
    return layer


def alpha_over(layer, background):
    """[..., 4] binary-alpha layer over a [..., 4] background: the layer's opaque pixels replace the background's
    exactly; alpha is the union."""
    a = layer[..., 3:]
    return torch.cat([a * layer[..., :3] + (1 - a) * background[..., :3], torch.maximum(a, background[..., 3:])], -1)


def grow(mask, n):
    """Dilate (n > 0) or erode (n < 0) a [B, H, W] 0/1 mask by |n| pixels (8-neighbourhood, square)."""
    if n == 0:
        return mask
    m, k = mask[:, None], 2 * abs(n) + 1
    out = F.max_pool2d(m, k, 1, abs(n)) if n > 0 else 1 - F.max_pool2d(1 - m, k, 1, abs(n))
    return out[:, 0]


def edge_ring(sprite_mask, outside=2, inside=0):
    """[B, H, W] 0/1: the pixels within `outside` pixels outside the sprite's edge and `inside` pixels inside it."""
    return (grow(sprite_mask, outside) - grow(sprite_mask, -inside)).clamp(0, 1)


def redraw_mask(sprite_mask, protect, outside=2, inside=0):
    """Pixel Art Inpaint's edit_mask (1 = may change) for a protect mode."""
    if protect == "none":
        return torch.ones_like(sprite_mask)
    if protect == "keep sprite":
        return 1 - sprite_mask
    if protect == "edge ring":
        return edge_ring(sprite_mask, outside, inside)
    raise ValueError(f"protect must be one of {', '.join(PROTECT)}")


def composite(sprites, backgrounds, width=32, height=32, resize="nearest", scale=1, offset_x=0, offset_y=0,
              anchor="centre"):
    """[B1, h, w, 4] sprites over [B2, H, W, 4] backgrounds (to_rgba) -> (composite [B, height, width, 4], sprite
    mask [B, height, width]); a batch of 1 on either side is used with every item of the other."""
    n = max(sprites.shape[0], backgrounds.shape[0])
    if sprites.shape[0] not in (1, n) or backgrounds.shape[0] not in (1, n):
        raise ValueError(f"sprite batch {sprites.shape[0]} and background batch {backgrounds.shape[0]} differ; "
                         "use equal batches or a batch of 1 on one side")
    bg = fit(backgrounds, width, height, resize)
    layers = torch.stack([place(s, width, height, scale, offset_x, offset_y, anchor) for s in sprites])
    layers, bg = layers.expand(n, -1, -1, -1), bg.expand(n, -1, -1, -1)
    return alpha_over(layers, bg), layers[..., 3].clone()


class SpriteComposite:
    CATEGORY = "Pixel Art"
    FUNCTION = "composite"
    RETURN_TYPES = ("IMAGE", "MASK", "MASK")
    RETURN_NAMES = ("composite", "redraw_mask", "sprite_mask")
    DESCRIPTION = (
        "Put a sprite on a background, pixel for pixel: the background is resized to width x height, the sprite is "
        "scaled by a whole number (nearest) and pasted over it with hard alpha, centred, standing on the bottom row "
        "or where it was drawn, then moved by the offsets. For a cohesive scene, connect composite to Pixel Art "
        "Inpaint's image and redraw_mask to its edit_mask, with strength 0.25-0.35 and a prompt naming the scene "
        "and the subject (\"snowy landscape, red fox standing in the snow\"): protect picks what that pass may "
        "change. Inpaint and Edit take 32x32 images."
    )

    @classmethod
    def INPUT_TYPES(cls):
        size = lambda: ("INT", {"default": 32, "min": 8, "max": 512, "tooltip": "The composite's size; Pixel Art "  # noqa: E731
                                "Inpaint and Edit take 32x32"})
        offset = lambda axis: ("INT", {"default": 0, "min": -512, "max": 512,  # noqa: E731
                                       "tooltip": f"Move the sprite {axis} after anchoring"})
        return {
            "required": {
                "sprite": ("IMAGE", {"tooltip": "The sprite: RGBA with a transparent background (a Sampler output), "
                                     "or RGB with the sprite_mask input"}),
                "background": ("IMAGE", {"tooltip": "The scene: a full-frame tile (a scene LoRA such as Snowy "
                                         "Landscape) or any picture, resized to width x height"}),
                "width": size(),
                "height": size(),
                "resize": (list(RESIZES), {"default": "nearest",
                           "tooltip": "Background resize: nearest keeps hard pixels (pixel art); area averages "
                           "(photos, painted or larger scenes)"}),
                "anchor": (list(ANCHORS), {"default": "centre",
                           "tooltip": "centre: the sprite's visible pixels centred; bottom: centred across, lowest "
                           "opaque row on the bottom row (feet on the ground; a negative offset_y lifts it); as "
                           "drawn: the whole sprite canvas centred, so a 32x32 sprite keeps its own position"}),
                "scale": ("INT", {"default": 1, "min": 1, "max": 16,
                                  "tooltip": "Whole-number nearest scale for the sprite"}),
                "offset_x": offset("right (negative: left)"),
                "offset_y": offset("down (negative: up)"),
                "protect": (list(PROTECT), {"default": "keep sprite",
                            "tooltip": "What the cohesion pass (Pixel Art Inpaint with redraw_mask) may change. "
                            "none: the whole tile, lightly (the sprite too); keep sprite: everything but the "
                            "sprite, which stays pixel for pixel; edge ring: only a band around the sprite's edge"}),
                "ring_outside": ("INT", {"default": 2, "min": 0, "max": 16,
                                         "tooltip": "edge ring: pixels of background around the sprite"}),
                "ring_inside": ("INT", {"default": 0, "min": 0, "max": 16,
                                        "tooltip": "edge ring: pixels inside the sprite's edge that may change too "
                                        "(1 lets the outline pick up the scene's light, but parts 1-2 pixels thin, "
                                        "like a sword blade, lie wholly in the ring; 0 keeps the whole sprite)"}),
            },
            "optional": {
                "sprite_mask": ("MASK", {"tooltip": "Load Image's mask for an RGB sprite: 1 where transparent. "
                                         "Ignored for RGBA sprites."}),
                "background_mask": ("MASK", {"tooltip": "Load Image's mask for an RGB background: 1 where "
                                             "transparent. Without it an RGB background is opaque."}),
            },
        }

    def composite(self, sprite, background, width, height, resize, anchor, scale, offset_x, offset_y, protect,
                  ring_outside, ring_inside, sprite_mask=None, background_mask=None):
        out, mask = composite(to_rgba(sprite, sprite_mask), to_rgba(background, background_mask), width, height,
                              resize, scale, offset_x, offset_y, anchor)
        return out, redraw_mask(mask, protect, ring_outside, ring_inside), mask
