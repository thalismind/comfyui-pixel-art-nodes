"""Equipment nodes: Item Mask (a text-query mask), Inpaint (redraw only the masked pixels), Item Extract (the item
alone) and Paper Doll (layer an item over or under a sprite). See equip.py for the methods."""

import torch

from . import equip as eq
from . import palette as pal

COLOUR_CHOICES = ("any", *eq.COLOURS)


def _model_space(image, mask=None):
    """ComfyUI IMAGE [B, 32, 32, 3 or 4] (+ Load Image's MASK, 1 = transparent) -> [B, 4, 32, 32] model space."""
    x = image.float().cpu().clamp(0, 1)
    if tuple(x.shape[1:3]) != (32, 32):
        raise ValueError(f"Pixel Art equipment nodes take 32x32 sprites, got {x.shape[2]}x{x.shape[1]}")
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        alpha = 1 - mask.float().cpu().reshape(-1, 32, 32, 1).expand(x.shape[0], -1, -1, -1)
    else:
        alpha = torch.ones_like(x[..., :1])
    opaque = (alpha >= 0.5).float()
    return torch.cat([(x[..., :3] * 2 - 1) * opaque, opaque * 2 - 1], -1).permute(0, 3, 1, 2)


def _edit_mask(mask, n):
    """A ComfyUI MASK [B or 1, 32, 32] or [32, 32], 1 = the item / redraw -> [n, 1, 32, 32] 0/1."""
    m = mask.float().cpu()
    m = m.reshape(-1, 1, *m.shape[-2:])
    if tuple(m.shape[-2:]) != (32, 32):
        raise ValueError(f"the edit mask must be 32x32, got {m.shape[-1]}x{m.shape[-2]}")
    return (m >= 0.5).float().expand(n, -1, -1, -1).clone() if m.shape[0] == 1 else (m >= 0.5).float()


def _image(x, family="Solstice"):
    from .nodes import rgba

    out = rgba(x, family).float() / 255
    return out, 1 - out[..., 3]


def _setup(model, conditionings, core_loops=0, cuda_graph=False):
    from .nodes import _checked_backend

    for c in conditionings:
        if c is not None and c[0] != model.family:
            raise ValueError("Encoder and generator families must match")
    backend = _checked_backend(model, core_loops, cuda_graph)
    return backend, (lambda c: tuple(v.to(backend.device) for v in c))


def _solver(backend, solver):
    return backend.sampler if solver == "checkpoint" else solver.removeprefix("pixel_art_")


def _sampler_inputs():
    from .nodes import Sampler

    types = Sampler.INPUT_TYPES()
    return types["required"], types["optional"]


class ItemMask:
    CATEGORY = "Pixel Art"
    FUNCTION = "mask"
    RETURN_TYPES = ("MASK", "IMAGE", "MASK")
    RETURN_NAMES = ("item_mask", "preview", "relevance")
    DESCRIPTION = (
        "Find an item on a sprite from text (DiffEdit): conditioning is the sprite's own caption, query_conditioning "
        "the same caption with only the item changed (\"holding a battle axe\" for a sword, \"wearing a wizard hat\" "
        "for a helmet) or left out. The model's predictions under the two captions differ where the item is; that "
        "region is the mask (1 = item), grown a pixel to take the outline in. For worn clothing, query the garment in "
        "another colour rather than leaving it out. colour narrows the mask to pixels of that colour (recolours)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        req, opt = _sampler_inputs()
        return {
            "required": {
                "model": req["model"],
                "image": ("IMAGE", {"tooltip": "The sprite: 32x32 RGBA, or RGB with the mask input"}),
                "conditioning": (req["conditioning"][0], {"tooltip": "The sprite's own caption"}),
                "query_conditioning": (req["conditioning"][0], {
                    "tooltip": "The same caption with only the item changed or left out"}),
                "threshold": ("FLOAT", {"default": 0.5, "min": 0.05, "max": 0.95, "step": 0.05,
                                        "tooltip": "Share of the strongest difference a pixel needs (lower = larger mask)"}),
                "grow": ("INT", {"default": 1, "min": 0, "max": 8, "tooltip": "Pixels of dilation (1 takes the outline in)"}),
                "reach": ("INT", {"default": 4, "min": 0, "max": 32,
                                  "tooltip": "How far past the silhouette the mask may go (room for a taller hat or a "
                                  "longer weapon)"}),
                "room": ("INT", {"default": 3, "min": 0, "max": 16,
                                 "tooltip": "Empty (transparent) pixels this close to the item join the mask, so a "
                                 "new item can take another shape (an axe head beside a blade, a taller hat). 0 for "
                                 "extraction masks"}),
                "colour": (list(COLOUR_CHOICES), {"default": "any",
                                                  "tooltip": "Keep only pixels of this colour (recolours); any = off"}),
                "draws": ("INT", {"default": 8, "min": 1, "max": 64, "tooltip": "Noise draws per t (3 t values)"}),
                "seed": req["seed"],
                "guidance": req["guidance"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "cuda_graph": opt["cuda_graph"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def mask(self, model, image, conditioning, query_conditioning, threshold, grow, reach, room, colour, draws, seed,
             guidance, mask=None, cuda_graph=False, core_loops=0):
        from comfy import model_management as mm

        x = _model_space(image, mask)
        backend, to = _setup(model, (conditioning, query_conditioning), core_loops, cuda_graph)
        n = x.shape[0]
        exp = lambda c: tuple(v.expand(n, *v.shape[1:]) for v in to(c))  # noqa: E731
        rel = eq.diffedit(backend, x, exp(conditioning[1]), exp(query_conditioning[1]), exp(conditioning[2]),
                          guidance, seed, draws, interrupt=mm.throw_exception_if_processing_interrupted).cpu()
        silhouette = (x[:, 3:] > 0).float()
        item = eq.map_to_mask(rel, threshold, grow, silhouette, reach, 0 if colour != "any" else room)
        if colour != "any":
            item = eq.despeckle(eq.colour_mask(x, colour) * eq.grow(item, 2), 0.1) * silhouette
        preview = x.clone()
        tint = torch.tensor([1.0, -1.0, 0.6, 1.0]).reshape(1, 4, 1, 1)
        preview = item * (0.4 * preview + 0.6 * tint) + (1 - item) * preview
        return item[:, 0], _image(preview, model.family)[0], rel[:, 0]


class Inpaint:
    CATEGORY = "Pixel Art"
    FUNCTION = "inpaint"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "Redraw only the masked pixels of a sprite with a new prompt; every other pixel stays exactly as it was "
        "(equipment swaps: a sword becomes an axe, a helmet a wizard hat, a shield is added). Prompt the whole new "
        "sprite (\"knight in steel armour holding a battle axe\"). The mask (1 = redraw) comes from Pixel Art Item Mask "
        "or is painted. resample 3 (RePaint) blends the seam; strength below 1 keeps the masked region's shape and "
        "shading (recolours, with keep_silhouette)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        req, opt = _sampler_inputs()
        return {
            "required": {
                "model": req["model"],
                "conditioning": req["conditioning"],
                "image": ("IMAGE", {"tooltip": "The sprite: 32x32 RGBA, or RGB with the mask input"}),
                "edit_mask": ("MASK", {"tooltip": "1 = redraw (Pixel Art Item Mask, or a painted mask)"}),
                "resample": ("INT", {"default": 3, "min": 0, "max": 10,
                                     "tooltip": "RePaint passes per step: blend the seam (each pass costs a step)"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.05, "max": 1.0, "step": 0.05,
                                       "tooltip": "1 draws the masked region anew; lower keeps its shape and shading "
                                       "(0.85 for recolours)"}),
                "keep_silhouette": ("BOOLEAN", {"default": False,
                                                "tooltip": "Keep the alpha channel everywhere (recolours)"}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
                "preview_every": req["preview_every"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "solver": (["checkpoint", "pixel_art_euler", "pixel_art_heun"], {"default": "checkpoint"}),
                "cuda_graph": opt["cuda_graph"],
                "core_loops": opt["core_loops"],
                "palette": opt["palette"],
            },
        }

    @torch.inference_mode()
    def inpaint(self, model, conditioning, image, edit_mask, resample, strength, keep_silhouette, seed, steps,
                guidance, preview_every, mask=None, solver="checkpoint", cuda_graph=False, core_loops=0,
                palette=None):
        from comfy import model_management as mm

        from .nodes import _progress

        x = _model_space(image, mask)
        n = x.shape[0]
        keep = (1 - _edit_mask(edit_mask, n)).expand(-1, 4, -1, -1).clone()
        if keep_silhouette:
            keep[:, 3] = 1
        backend, to = _setup(model, (conditioning,), core_loops, cuda_graph)
        steps = steps or backend.steps
        out = eq.inpaint(
            backend, x, keep, to(conditioning[1]), to(conditioning[2]), steps, guidance, seed,
            _solver(backend, solver), resample, strength, pal.guide(palette), lambda y: pal.snap(y, palette),
            _progress(model.family, steps, preview_every, 256), mm.throw_exception_if_processing_interrupted,
        )
        return _image(out, model.family)


class ItemExtract:
    CATEGORY = "Pixel Art"
    FUNCTION = "extract"
    RETURN_TYPES = ("IMAGE", "IMAGE", "MASK")
    RETURN_NAMES = ("item", "layer", "transparency")
    DESCRIPTION = (
        "The item alone, from a character sprite and its item mask (Pixel Art Item Mask): the item's pixels are cut "
        "out and centred, and the rest of the item (what the character hid) is drawn with the item prompt (\"steel "
        "sword\", \"pointed blue wizard hat\") in the item's own colours. The cut pixels stay exactly as they were. "
        "item: centred (inventory icons); layer: at its place in the sprite, for Pixel Art Paper Doll."
    )

    @classmethod
    def INPUT_TYPES(cls):
        req, opt = _sampler_inputs()
        return {
            "required": {
                "model": req["model"],
                "conditioning": (req["conditioning"][0], {"tooltip": "The item alone (\"steel sword\")"}),
                "image": ("IMAGE", {"tooltip": "The character sprite: 32x32 RGBA, or RGB with the mask input"}),
                "item_mask": ("MASK", {"tooltip": "1 = the item (Pixel Art Item Mask, or a painted mask)"}),
                "pad": ("INT", {"default": 3, "min": 0, "max": 16,
                                "tooltip": "Pixels around the item's box the model may draw in (hidden parts)"}),
                "centre": ("BOOLEAN", {"default": True, "tooltip": "Centre the item on the canvas"}),
                "palette_lock": ("BOOLEAN", {"default": True,
                                             "tooltip": "Draw the hidden parts in the item's own colours"}),
                "resample": ("INT", {"default": 3, "min": 0, "max": 10}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
                "preview_every": req["preview_every"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "solver": (["checkpoint", "pixel_art_euler", "pixel_art_heun"], {"default": "checkpoint"}),
                "cuda_graph": opt["cuda_graph"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def extract(self, model, conditioning, image, item_mask, pad, centre, palette_lock, resample, seed, steps,
                guidance, preview_every, mask=None, solver="checkpoint", cuda_graph=False, core_loops=0):
        from comfy import model_management as mm

        from .nodes import _progress

        x = _model_space(image, mask)
        m = _edit_mask(item_mask, x.shape[0])
        backend, to = _setup(model, (conditioning,), core_loops, cuda_graph)
        steps = steps or backend.steps
        items, layers = [], []
        for b in range(x.shape[0]):
            xb, mb = x[b : b + 1], m[b : b + 1]
            layer, keep, (dy, dx) = eq.extract_setup(xb, mb, pad, centre)
            p = None
            if palette_lock:
                colours = eq.palette_of(xb, mb)
                if len(colours):
                    p = pal.Palette(tuple(tuple(int(round(v * 255)) for v in c) for c in colours.tolist()))
            out = eq.inpaint(
                backend, layer, keep, to(conditioning[1]), to(conditioning[2]), steps, guidance, seed + b,
                _solver(backend, solver), resample, 1.0, pal.guide(p), lambda y, p=p: pal.snap(y, p),
                _progress(model.family, steps, preview_every, 256), mm.throw_exception_if_processing_interrupted,
            ).cpu()
            items.append(out)
            layers.append(eq.shift(out, -dy, -dx, eq.TRANSPARENT))
        item, transparency = _image(torch.cat(items), model.family)
        return item, _image(torch.cat(layers), model.family)[0], transparency


class PaperDoll:
    CATEGORY = "Pixel Art"
    FUNCTION = "layer"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "Layer an item sprite onto a base sprite, paper-doll style: front draws the item's opaque pixels over the "
        "base (held items, hats), behind only where the base is transparent (cloaks, capes). Both are 32x32; offset "
        "moves the item. No model."
    )

    @classmethod
    def INPUT_TYPES(cls):
        offset = lambda: ("INT", {"default": 0, "min": -31, "max": 31})  # noqa: E731
        return {
            "required": {
                "base": ("IMAGE", {"tooltip": "32x32 RGBA, or RGB with base_mask"}),
                "layer": ("IMAGE", {"tooltip": "32x32 RGBA (Pixel Art Item Extract's layer), or RGB with layer_mask"}),
                "order": (["front", "behind"], {"default": "front"}),
                "offset_x": offset(),
                "offset_y": offset(),
            },
            "optional": {
                "base_mask": ("MASK", {"tooltip": "Load Image's mask for base: 1 where transparent"}),
                "layer_mask": ("MASK", {"tooltip": "Load Image's mask for layer: 1 where transparent"}),
            },
        }

    def layer(self, base, layer, order, offset_x, offset_y, base_mask=None, layer_mask=None):
        b, item = _model_space(base, base_mask), _model_space(layer, layer_mask)
        if item.shape[0] != b.shape[0]:
            item = item[:1].expand(b.shape[0], -1, -1, -1) if item.shape[0] == 1 else item
            b = b[:1].expand(item.shape[0], -1, -1, -1) if b.shape[0] == 1 else b
        item = eq.shift(item, offset_y, offset_x, eq.TRANSPARENT)
        return _image(eq.composite(b, item, order == "behind"))


NODE_CLASS_MAPPINGS = {
    "PixelArtItemMask": ItemMask,
    "PixelArtInpaint": Inpaint,
    "PixelArtItemExtract": ItemExtract,
    "PixelArtPaperDoll": PaperDoll,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelArtItemMask": "Pixel Art Item Mask",
    "PixelArtInpaint": "Pixel Art Inpaint",
    "PixelArtItemExtract": "Pixel Art Item Extract",
    "PixelArtPaperDoll": "Pixel Art Paper Doll",
}
