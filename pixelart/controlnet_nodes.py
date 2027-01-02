"""Nodes for Solstice ControlNets (controlnet.py) and the maps they follow (control_maps.py)."""

from dataclasses import replace

import folder_paths
import torch

from . import control_maps as cm
from . import controlnet as cn
from .equip_nodes import _edit_mask
from .experimental import _rgba
from .guides import model_space
from .to_sprite import source_sprite, to_grid, unscale

LINK = "https://huggingface.co/ThalisAI/solstice-62m-controlnet"


def _line_drawing(image, mask):
    """A line drawing (IMAGE, one picture, with Load Image's MASK for RGB) -> RGBA [32, 32, 4], filled up to its outline."""
    pixels = _rgba(image, mask if image.shape[-1] == 3 else None)[0]
    if max(pixels.shape[:2]) > 32:
        pixels = unscale(pixels)
    if max(pixels.shape[:2]) > 32:
        raise ValueError(f"A line drawing must be 32x32 pixels, or that enlarged by a whole number, not {pixels.shape[1]}x"
                         f"{pixels.shape[0]}: thin lines break when they are shrunk. Draw it on a 32x32 canvas with a 1-pixel pen")
    return torch.from_numpy(cm.fill_drawing(to_grid(pixels)))


class ControlNetMap:
    CATEGORY = "Pixel Art/ControlNet"
    FUNCTION = "build"
    RETURN_TYPES = ("IMAGE",)
    RETURN_NAMES = ("map",)
    DESCRIPTION = (
        "Make the map a Solstice ControlNet follows from a finished sprite: its edges, a depth map, its parts "
        "(segmentation), a scribble or a stick figure (pose). inpaint takes the sprite and the area to redraw (edit_mask), "
        "palette takes colours, and rough takes a placeholder you draw in flat colours. For a drawn outline, "
        "choose edge or scribble and turn on line_drawing. Connect it to Pixel Art ControlNet. edge and scribble are "
        "computed; depth, segmentation and pose download a small model on first use (Depth Anything V2 Small, SAM 2.1 "
        "small, ViTPose++ large). The sprite needs a transparent background. Maps are 32x32 and aren't always right: "
        "look at the map before you blame the net."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "kind": (list(cm.KINDS), {"tooltip": "The kind the ControlNet file was trained on. pose needs one "
                                          "person or creature with arms and legs"}),
            },
            "optional": {
                "source": ("IMAGE", {"tooltip": "The sprite: RGBA (a Sampler's output), or RGB with source_mask (Load "
                                     "Image). A batch gives one map per sprite. Needed for every kind; for palette, "
                                     "either this (its own main colours are used) or the palette input. For rough, your "
                                     "placeholder: flat colours, no outline"}),
                "source_mask": ("MASK", {"tooltip": "Load Image's MASK (1 = transparent)"}),
                "map_model": ("STRING", {"default": "", "advanced": True,
                                         "tooltip": "depth, segmentation and pose: empty for the model the nets were "
                                         "trained with, or a local folder holding it"}),
                "allow_download": ("BOOLEAN", {"default": True,
                                               "tooltip": "let transformers fetch the model for depth, segmentation or "
                                               "pose into the Hugging Face cache; off = local files only"}),
                "edit_mask": ("MASK", {"tooltip": "inpaint: 1 = redraw (Pixel Art Item Mask, or a painted mask). Everything "
                                       "else stays as it is"}),
                "palette": ("PALETTE", {"tooltip": "palette: the colours, from Pixel Art Palette (4 to 16). Only its colours "
                                        "are used"}),
                "line_drawing": ("BOOLEAN", {"default": False,
                                             "tooltip": "edge and scribble: source is a line drawing, dark lines on white or "
                                             "transparent, 32x32 or enlarged by a whole number. What the lines close off is "
                                             "filled first. Off: source is a sprite"}),
            },
        }

    @torch.inference_mode()
    def build(self, source=None, kind="edge", source_mask=None, map_model="", allow_download=True, edit_mask=None, palette=None,
              line_drawing=False):
        from comfy import model_management as mm

        if edit_mask is not None and kind != "inpaint":
            raise ValueError(f"edit_mask is for the inpaint map, not {kind}: choose kind inpaint or disconnect it")
        if palette is not None and kind != "palette":
            raise ValueError(f"The palette input is for the palette map, not {kind}: choose kind palette or disconnect it")
        if line_drawing and kind not in ("edge", "scribble"):
            raise ValueError(f"line_drawing is for the edge and scribble maps, not {kind}: turn it off")
        if palette is not None:
            if source is not None:
                raise ValueError("The palette map takes its colours from palette or from source: disconnect one of them")
            if not 4 <= len(palette.colors) <= 16:
                raise ValueError(f"The palette ControlNet takes 4 to 16 colours, not {len(palette.colors)}")
            return (cm.swatches(torch.tensor(palette.colors).float() / 255).permute(0, 2, 3, 1).contiguous(),)
        if source is None:
            raise ValueError(f"Connect the sprite to source: the {kind} map is made from it" + (
                ", or connect a palette" if kind == "palette" else ""))
        if kind == "inpaint" and edit_mask is None:
            raise ValueError("The inpaint map needs edit_mask: the area to redraw (Pixel Art Item Mask, or a painted mask)")
        masks = None if source_mask is None else source_mask.reshape(-1, *source_mask.shape[-2:])
        if masks is not None and len(masks) not in (1, len(source)):
            raise ValueError(f"source_mask has {len(masks)} masks for {len(source)} sprites")
        pictures = [(source[i:i + 1], None if masks is None else masks[min(i, len(masks) - 1)][None]) for i in range(len(source))]
        if line_drawing:
            sprites = [_line_drawing(*picture) for picture in pictures]
        else:
            hint = " (for dark lines on white, turn on line_drawing)" if kind in ("edge", "scribble") else ""
            sprites = [source_sprite(*picture, f"Pixel Art ControlNet Map{hint}") for picture in pictures]
        if kind in cm.MODELS:
            make = cm.load_estimator(kind, mm.get_torch_device(), map_model.strip(), allow_download)
            maps = []
            for sprite in sprites:
                mm.throw_exception_if_processing_interrupted()
                maps.append(make((sprite * 255).round().to(torch.uint8).numpy()))
        elif kind == "inpaint":
            areas = _edit_mask(edit_mask, len(sprites))
            if not areas.flatten(1).any(1).all():
                raise ValueError("edit_mask marks nothing to redraw: 1 is the area the ControlNet fills")
            maps = [cm.erased(model_space(sprite), area[None]) for sprite, area in zip(sprites, areas)]
        elif kind == "palette":
            found = [cm.colours_of(model_space(sprite))[0].unique(dim=0) for sprite in sprites]
            if min(map(len, found)) < 4:
                raise ValueError("The palette ControlNet needs at least 4 colours, and this sprite has fewer: use the palette input")
            maps = [cm.swatches(colours) for colours in found]
        else:
            make = cm.drawing if kind == "rough" else getattr(cm, kind)
            maps = [make(model_space(sprite)) for sprite in sprites]
        return (torch.cat(maps).permute(0, 2, 3, 1).contiguous(),)


class ControlNetApply:
    CATEGORY = "Pixel Art/ControlNet"
    FUNCTION = "apply"
    RETURN_TYPES = ("PIXEL_MODEL",)
    DESCRIPTION = (
        "Draw a new sprite after a map of an old one: put this between Pixel Art Model and the sampler, like a LoRA, and "
        "connect Pixel Art ControlNet Map. Prompt the whole new sprite. Works with the Regular, Guidance and Turbo "
        f"safetensors of Solstice 62M 1.0 in {cn.SUPPORTED}. Save the files from {LINK} in models/controlnet. Strength: "
        "0.6 for inpaint, edge and depth, 1.2 for segmentation, scribble, palette and rough, 1.0 for pose. For rough, name the colours "
        "in the prompt. An inpaint net works in "
        "Pixel Art Sampler, which then keeps every pixel outside the area. To use two nets, connect a second one of these after "
        "the first: they add up."
    )

    @classmethod
    def INPUT_TYPES(cls):
        names = [n for n in folder_paths.get_filename_list("controlnet") if n.endswith(".safetensors")]
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "control_net": (names, {"tooltip": f"A Solstice ControlNet in models/controlnet, from {LINK}"}),
                "map": ("IMAGE", {"tooltip": "From Pixel Art ControlNet Map, or your own 32x32 picture in the same "
                                  "colours. One map for the whole batch, or one per sprite"}),
                "strength": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 2.0, "step": 0.05,
                                       "tooltip": "0.6 for inpaint, edge and depth, 1.2 for segmentation, scribble, "
                                       "palette and rough, 1.0 for pose. Higher follows the map more closely and the prompt less; 0 is off"}),
            },
            "optional": {
                "start": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True,
                                    "tooltip": "The net joins in after this part of the drawing. 0: from the start"}),
                "end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05, "advanced": True,
                                  "tooltip": "The net stops after this part of the drawing. 1: never"}),
            },
        }

    def apply(self, model, control_net, map, strength, start=0.0, end=1.0):
        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art ControlNet needs a Solstice safetensors model, not Nyx or an ONNX graph")
        path = folder_paths.get_full_path_or_raise("controlnet", control_net)
        kind, release = cn.read_kind(path)
        cn.check_release(model.path, path, release)
        drawn = cm.check_map(kind, map)
        if not start < end:
            raise ValueError(f"end ({end:g}) must be after start ({start:g}): they are parts of the drawing, from 0 to 1")
        if not strength:
            return (model,)
        if kind == "inpaint" and cn.keep_rest(model.controls):
            raise ValueError("Only one inpaint ControlNet at a time: each keeps everything outside its own area. Give one net "
                             "both areas in edit_mask")
        return (replace(model, controls=(*model.controls, cn.ControlNet(path, strength, drawn, start, end))),)
