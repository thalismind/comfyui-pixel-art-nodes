"""Pixel Art Turnaround node (turnaround.py): front, side, back and three-quarter views of one sprite."""

import torch

from . import turnaround as ta
from .clip import ClipEncode
from .idle import to_model
from .idle_nodes import _sprite
from .regular_sampling import reject_profiles
from .sampling import native


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


class Turnaround:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("views", "transparency", "sheet", "labels")
    DESCRIPTION = (
        "One character or object in several views: front, left, right, back, three-quarter (front-right). The front "
        "is drawn first (exactly what Pixel Art Sampler draws for the front prompt and seed), or connect your own "
        "32x32 front sprite. Every other view uses the same seed with only the view words changed, plus reference "
        "attention to the front sprite for t <= window_end, so the view's pose comes from the prompt and its colours "
        "and details from the front. With mirror on, the left side is the exact flip of the right side (turn it off "
        "for text or an item held in one hand). It does not hold size between views; if one view comes out wrong, "
        "reroll just that view. PyTorch only: native safetensors Solstice models, no ONNX path; the recipe was "
        "tuned on the d62-1211 Regular model."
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
                    "default": "knight in silver armour with a red cape, holding a sword, <view>",
                    "tooltip": "The subject, with <view> where the view words go (front view, facing the viewer / "
                    "side view, facing left / side view, facing right / back view, facing away / three-quarter "
                    "view, facing front-right). Without <view>, any view phrase in the prompt is replaced and the "
                    "view words go at the end."}),
                "views": ("STRING", {
                    "default": ", ".join(ta.ORDER),
                    "tooltip": "Comma list of front, left, right, back, three-quarter. Outputs always come in that "
                    "order."}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
                "window_end": ("FLOAT", {
                    "default": 0.6, "min": 0.0, "max": 1.0, "step": 0.05,
                    "tooltip": "Reference attention to the front for t <= this. 0.6 keeps the asked views; 0.7 and "
                    "above start copying the front pose; 0 turns it off (same seed only)."}),
                "mirror": ("BOOLEAN", {
                    "default": True,
                    "tooltip": "Left = the exact horizontal flip of right. Off draws the left side on its own "
                    "(for text, or an item that must stay in one hand)."}),
            },
            "optional": {
                "front": ("IMAGE", {"tooltip": "Your own 32x32 front sprite (RGBA, or RGB with the mask input) "
                                    "in place of drawing one. Give the prompt that describes it."}),
                "mask": ("MASK", {"tooltip": "Load Image's mask for an RGB front: 1 where transparent"}),
                "reroll": ("STRING", {
                    "default": "",
                    "tooltip": "Redraw single views from another seed: 'back: 1, right: 2' draws the back from "
                    "seed + 1 and the right side from seed + 2; the rest stay as they are."}),
                "solver": opt["solver"],
                "scheduler": opt["scheduler"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, clip, prompt, views, seed, steps, guidance, window_end, mirror, front=None,
                 mask=None, reroll="", solver="checkpoint", scheduler="pixel_art_uniform", core_loops=0):
        from comfy import model_management as mm

        reject_profiles(solver, scheduler)
        from comfy.utils import ProgressBar

        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art Turnaround needs a native safetensors Solstice model (PyTorch only, no ONNX)")
        picked = ta.parse_views(views)
        rerolls = ta.parse_rerolls(reroll)
        sprite = None if front is None else _sprite(front, mask, "Pixel Art Turnaround")
        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        steps = steps or backend.steps
        encoder, cache = ClipEncode(), {}

        def encode(text):
            if text not in cache:
                c = encoder.encode(model, clip, text)[0]
                cache[text] = tuple(tuple(v.to(backend.device) for v in part) for part in c[1:])
            return cache[text]

        bar = ProgressBar(steps * (1 + (sprite is None)))
        drawn = ta.draw(
            backend, encode, prompt.strip(), picked, seed, steps, guidance,
            native(backend.sampler) if solver == "checkpoint" else solver,
            window_end=window_end, mirror=mirror,
            front=None if sprite is None else to_model(sprite, backend.device),
            rerolls=rerolls, scheduler=scheduler, interrupt=mm.throw_exception_if_processing_interrupted,
            callback=lambda i, total: bar.update_absolute(i, total),
        )
        x = torch.cat([drawn[v] for v in picked])
        images = core.rgba(x, model.family).float() / 255
        sheet = torch.cat(list(images), 1)[None]
        return images, 1 - images[..., 3], sheet, ", ".join(picked)
