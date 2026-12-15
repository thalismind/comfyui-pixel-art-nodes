"""Nodes for idle animation (idle.py) and a transparent GIF writer for sprite frames."""

import numpy as np
import torch
from PIL import Image

from . import idle
from .clip import ClipEncode


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


def _sprite(image, mask=None, node="Pixel Art Idle Animation"):
    """The first IMAGE of a batch as uint8 RGBA [32, 32, 4]: alpha from a 4th channel or `mask` (1 = transparent),
    transparent pixels black."""
    x = image[:1].float().cpu().clamp(0, 1)
    if tuple(x.shape[1:3]) != (32, 32):
        raise ValueError(f"{node} takes a 32x32 sprite, got {x.shape[2]}x{x.shape[1]}")
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        alpha = 1 - mask[:1].float().cpu().reshape(1, 32, 32, 1)
    else:
        alpha = torch.ones_like(x[..., :1])
    opaque = alpha >= 0.5
    rgb = torch.where(opaque, (x[..., :3] * 255).round(), torch.zeros_like(x[..., :3]))
    return torch.cat([rgb, opaque * 255.0], -1)[0].to(torch.uint8).numpy()


class IdleAnimation:
    CATEGORY = "Pixel Art"
    FUNCTION = "animate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("frames", "transparency", "sheet", "mode")
    DESCRIPTION = (
        "A 2-4 frame idle loop from one 32x32 sprite that keeps the sprite as it is. body: the upper body drops "
        "1 px (breathing) with a blink on the last frame; float: the whole sprite bobs 1 px with a blink; flame: "
        "only the flame pixels are redrawn each frame (torches, candles, campfires); liquid: the inside of a bottle "
        "bubbles; sway: the top of a plant leans 1 px left and right. auto picks the mode from the prompt's words "
        "(anything unknown breathes). Every frame keeps the sprite's own colours. Give the prompt the sprite was "
        "drawn with. Outputs the frames as a batch (for Save Animated WEBP or Pixel Art Save GIF) and a horizontal "
        "sprite sheet. Solstice native safetensors models (Regular, Guidance and Turbo; on Guidance and Turbo models "
        "the blink runs at guidance 8 or more and eyes left open are closed by hand)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = _core().Sampler.INPUT_TYPES()
        req, opt = types["required"], types["optional"]
        text = lambda tip: ("STRING", {"default": "", "multiline": True, "tooltip": tip})  # noqa: E731
        return {
            "required": {
                "model": req["model"],
                "clip": ("CLIP",),
                "image": ("IMAGE", {"tooltip": "The sprite: 32x32 RGBA (a Sampler output), or RGB with the mask "
                                    "input"}),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "black cat with yellow eyes, sitting, front view, facing the viewer",
                    "tooltip": "The sprite's prompt: steers the redrawn parts, and auto picks the mode from it"}),
                "mode": (list(idle.MODES), {"default": "auto"}),
                "seed": req["seed"],
                "frames": ("INT", {"default": 4, "min": 2, "max": 4,
                                   "tooltip": "4: the full loop. 3 drops frame 2 (a hold of the base); 2 keeps the "
                                   "base and the last frame"}),
                "steps": req["steps"],
                "guidance": req["guidance"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "motion_mask": ("MASK", {"tooltip": "flame and liquid modes: 1 where the sprite may change, in place "
                                         "of the automatic flame or bottle-interior mask"}),
                "blink": ("BOOLEAN", {"default": True, "tooltip": "body and float: close the eyes on the last frame"}),
                "blink_prompt": text("The prompt with its eyes closed (\"... with closed eyes ...\"). Empty: the "
                                     "prompt's eye phrase becomes \"closed eyes\", or \", eyes closed\" is added"),
                "liquid_prompt": text("liquid mode's prompt. Empty: the prompt + \", bubbling\""),
                "accent_prompt": text("Optional second pulse on frames 2-3: the whole sprite with the change (\"... "
                                      "holding a wooden staff with a glowing tip ...\"), applied by FlowEdit"),
                "flame_strength": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.0, "step": 0.05,
                                             "tooltip": "flame: the t the flame is redrawn from (0.5 timid, 0.8 "
                                             "changes the flame's shape)"}),
                "liquid_strength": ("FLOAT", {"default": 0.6, "min": 0.05, "max": 1.0, "step": 0.05,
                                              "tooltip": "liquid: the t the interior is redrawn from"}),
                "blink_strength": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 1.0, "step": 0.05,
                                             "tooltip": "FlowEdit n_max for the blink and the accent"}),
                "repair": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 0.5, "step": 0.05,
                                     "tooltip": "body: light redraw of the squash seam from this t; sway uses 0.25. "
                                     "0 turns both off (plain 1 px shifts)"}),
                "noise_spread": ("FLOAT", {"default": 0.8, "min": 0.0, "max": 1.5708, "step": 0.05,
                                           "tooltip": "flame and liquid: how far apart each frame's noise is "
                                           "(radians on a closed loop; 1.57 = independent)"}),
                "palette_lock": ("BOOLEAN", {"default": True,
                                             "tooltip": "Snap every frame to the sprite's own colours"}),
                "core_loops": opt["core_loops"],
                "blink_guidance": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 20.0, "step": 0.5,
                                             "tooltip": "Guidance for the blink's FlowEdit only. 0 = auto: the "
                                             "guidance input on Regular models, at least 8 on Guidance and Turbo "
                                             "models (at 4 they often leave the eyes open)"}),
                "blink_check": (["auto", "on", "off"], {
                    "default": "auto",
                    "tooltip": "Close by hand the eyes the blink's FlowEdit left open (small contrasting eye blobs). "
                    "auto: on for Guidance and Turbo models, off for Regular"}),
            },
        }

    @torch.inference_mode()
    def animate(self, model, clip, image, prompt, mode, seed, frames, steps, guidance, mask=None, motion_mask=None,
                blink=True, blink_prompt="", liquid_prompt="", accent_prompt="", flame_strength=0.7,
                liquid_strength=0.6, blink_strength=0.8, repair=0.2, noise_spread=0.8, palette_lock=True,
                core_loops=0, blink_guidance=0.0, blink_check="auto"):
        from comfy import model_management as mm

        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art Idle Animation needs a native safetensors Solstice model")
        base = _sprite(image, mask)
        moves = None
        if motion_mask is not None:
            moves = motion_mask[:1].float().cpu().reshape(32, 32).numpy() > 0.5
        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        encoder, cache = ClipEncode(), {}

        def encode(text):
            if text not in cache:
                c = encoder.encode(model, clip, text)[0]
                cache[text] = tuple(tuple(v.to(backend.device) for v in part) for part in c[1:])
            return cache[text]

        blink_g, check = idle.blink_settings(backend, guidance, blink_guidance, blink_check)
        ctx = idle.Context(backend, encode, steps or backend.steps, guidance, backend.sampler,
                           mm.throw_exception_if_processing_interrupted)
        out, used = idle.animate(
            ctx, base, prompt.strip(), mode, seed, frames, repair, flame_strength, liquid_strength, noise_spread,
            blink, blink_strength, blink_prompt.strip() or None, liquid_prompt.strip() or None,
            accent_prompt.strip() or None, moves, palette_lock, blink_g, check,
        )
        batch = torch.from_numpy(np.stack(out)).float() / 255
        sheet = torch.cat(list(batch), 1)[None]
        return batch, 1 - batch[..., 3], sheet, used


def gif_frames(images, mask=None, scale=1):
    """IMAGE [F, H, W, 3 or 4] -> palette images with index 0 transparent (alpha < 0.5, or mask >= 0.5), each
    enlarged `scale` times with nearest sampling."""
    x = images.float().cpu().clamp(0, 1)
    if x.shape[-1] == 4:
        opaque = x[..., 3] >= 0.5
    elif mask is not None:
        opaque = mask.float().cpu().reshape(-1, *x.shape[1:3]).expand(x.shape[0], -1, -1) < 0.5
    else:
        opaque = torch.ones(x.shape[:3], dtype=torch.bool)
    rgb = (x[..., :3] * 255).round().to(torch.uint8).numpy()
    opaque = opaque.numpy()
    out = []
    for f, a in zip(rgb, opaque):
        f = f.repeat(scale, 0).repeat(scale, 1)
        a = a.repeat(scale, 0).repeat(scale, 1)
        p = Image.fromarray(f, "RGB").quantize(255, dither=Image.Dither.NONE)
        idx = np.array(p, np.uint8) + 1
        idx[~a] = 0
        q = Image.fromarray(idx, "P")
        q.putpalette([0, 0, 0] + p.getpalette()[:255 * 3])
        q.info["transparency"] = 0
        out.append(q)
    return out


class SaveGif:
    CATEGORY = "Pixel Art"
    FUNCTION = "save"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Save a batch of frames as a looping GIF with 1-bit transparency, enlarged with nearest sampling so every "
        "sprite pixel stays a square block (scale 1 for game engines)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "filename_prefix": ("STRING", {"default": "pixel-art/idle"}),
                "fps": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 60.0, "step": 0.5}),
                "scale": ("INT", {"default": 4, "min": 1, "max": 32}),
            },
            "optional": {"mask": ("MASK", {"tooltip": "1 where transparent, for RGB frames"})},
        }

    def save(self, images, filename_prefix, fps, scale, mask=None):
        import folder_paths

        frames = gif_frames(images, mask, scale)
        folder, name, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, folder_paths.get_output_directory(), frames[0].width, frames[0].height
        )
        filename = f"{name}_{counter:05}_.gif"
        frames[0].save(f"{folder}/{filename}", save_all=True, append_images=frames[1:],
                       duration=int(round(1000 / fps)), loop=0, disposal=2, transparency=0)
        return {"ui": {"images": [{"filename": filename, "subfolder": subfolder, "type": "output"}],
                       "animated": (True,)}}
