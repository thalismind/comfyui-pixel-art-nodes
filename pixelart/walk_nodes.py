"""Pixel Art Walk Cycle node (walk.py): a 4, 6 or 8 frame walk (or hop) from one 32x32 sprite or a prompt."""

import numpy as np
import torch

from . import idle
from . import walk
from .clip import ClipEncode
from .idle_nodes import _sprite
from .regular_sampling import reject_profiles
from .sampling import NATIVE, native, sample


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


class WalkCycle:
    CATEGORY = "Pixel Art"
    FUNCTION = "animate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("frames", "transparency", "sheet", "info")
    DESCRIPTION = (
        "A 4, 6 or 8 frame walk cycle from one 32x32 sprite, or from the prompt and seed when no image is connected. "
        "side: the legs spread into a stride and close for the passing poses, with a 1 px body bob, and the other "
        "leg leads in the second half (four-legged animals move both leg pairs); front and back: the classic step, "
        "one foot raised then the other; hop: slimes squash, stretch and jump. Only the legs are then redrawn "
        "lightly by the model, with attention to the base sprite, and every frame keeps the sprite's own colours, so "
        "everything above the hips stays exactly as drawn. method redraw (side view) draws the legs anew several "
        "times and lays the widest and narrowest strides on the cycle: livelier legs, more change between frames. "
        "auto reads the view and kind from the prompt. Native safetensors Solstice models (PyTorch only); tuned on "
        "the d62-1211 Regular model."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = _core().Sampler.INPUT_TYPES(profiles=False)
        req, opt = types["required"], types["optional"]
        return {
            "required": {
                "model": req["model"],
                "clip": ("CLIP",),
                "prompt": ("STRING", {
                    "multiline": True,
                    "default": "knight in silver armour with a red cape, holding a sword, walking, side view, "
                    "facing right",
                    "tooltip": "The sprite's prompt (draws the sprite when no image is connected). auto view reads "
                    "'side view' / 'front view' / 'back view' from it; auto kind reads animals and slimes."}),
                "view": (list(walk.VIEWS), {"default": "auto"}),
                "kind": (list(walk.KINDS), {
                    "default": "auto",
                    "tooltip": "biped (people, robots, skeletons), quadruped (cats, dogs, horses), hop (slimes)"}),
                "frames": ("INT", {"default": 4, "min": 4, "max": 8, "step": 2,
                                   "tooltip": "4: contact, passing, contact, passing. 6 and 8 add a 'down' frame "
                                   "after each contact (and 8 a half stride before it)"}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "The sprite: 32x32 RGBA (a Sampler output), or RGB with the mask "
                                    "input. Draw it facing right for side walks (or set facing)."}),
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "method": (list(walk.METHODS), {
                    "default": "shear",
                    "tooltip": "shear: the drawn legs moved apart and together, then lightly redrawn (keeps the "
                    "sprite best). redraw: side view only; legs drawn anew `candidates` times, laid out by stride"}),
                "repair": ("FLOAT", {"default": 0.35, "min": 0.0, "max": 0.6, "step": 0.05,
                                     "tooltip": "shear: the t the leg pixels are redrawn from (0 = plain pixel "
                                     "moves, 0.5 smoother legs that drift more)"}),
                "window_end": ("FLOAT", {"default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                                         "tooltip": "Reference attention to the base sprite for t <= this "
                                         "(0 = off)"}),
                "stride": ("INT", {"default": 0, "min": 0, "max": 6,
                                   "tooltip": "shear: how far the feet move apart, in pixels per side; 0 = a third "
                                   "of the leg height"}),
                "candidates": ("INT", {"default": 12, "min": 4, "max": 32,
                                       "tooltip": "redraw: how many leg redraws to choose from"}),
                "facing": (["right", "left"], {"default": "right",
                                              "tooltip": "side: which way the sprite faces (the leading leg is "
                                              "drawn on top)"}),
                "palette_lock": ("BOOLEAN", {"default": True,
                                             "tooltip": "Snap every frame to the sprite's own colours"}),
                "solver": opt["solver"],
                "scheduler": opt["scheduler"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def animate(self, model, clip, prompt, view, kind, frames, seed, steps, guidance, image=None, mask=None,
                method="shear", repair=0.35, window_end=0.6, stride=0, candidates=12, facing="right",
                palette_lock=True, solver="checkpoint", scheduler="pixel_art_uniform", core_loops=0):
        from comfy import model_management as mm

        reject_profiles(solver, scheduler)

        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art Walk Cycle needs a native safetensors Solstice model (PyTorch only, no ONNX)")
        if frames not in walk.FRAMES:
            raise ValueError("frames must be 4, 6 or 8")
        prompt = prompt.strip()
        if image is None and not prompt:
            raise ValueError("Pixel Art Walk Cycle needs an image or a prompt")
        base = None if image is None else _sprite(image, mask, "Pixel Art Walk Cycle")
        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        steps = steps or backend.steps
        encoder, cache = ClipEncode(), {}

        def encode(text):
            if text not in cache:
                c = encoder.encode(model, clip, text)[0]
                cache[text] = tuple(tuple(v.to(backend.device) for v in part) for part in c[1:])
            return cache[text]

        interrupt = mm.throw_exception_if_processing_interrupted
        if base is None:
            cond, uncond = encode(prompt)
            x = sample(backend, cond, uncond, steps, guidance, seed,
                       native(backend.sampler) if solver == "checkpoint" else solver, None, interrupt, scheduler)
            base = core.rgba(x, model.family)[0].numpy()
        ctx = idle.Context(backend, encode, steps, guidance, NATIVE.get(solver, backend.sampler), interrupt)
        out, info = walk.walk(ctx, base, prompt, view, kind, frames, seed, method, repair, window_end, stride,
                              candidates, facing, palette_lock)
        batch = torch.from_numpy(np.stack(out)).float() / 255
        sheet = torch.cat(list(batch), 1)[None]
        return batch, 1 - batch[..., 3], sheet, info
