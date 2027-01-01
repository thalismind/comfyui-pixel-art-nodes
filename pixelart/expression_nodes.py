"""Pixel Art Expression Sheet node (expressions.py): one character in several facial expressions."""

import numpy as np
import torch

from . import expressions as ex
from .clip import ClipEncode
from .idle_nodes import _sprite
from .regular_sampling import reject_profiles
from .sampling import native


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


class ExpressionSheet:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("frames", "transparency", "sheet", "face_mask", "prompts")
    DESCRIPTION = (
        "One character in several facial expressions (neutral, happy, sad, angry, surprised, scared, laughing, "
        "sleepy) with the body, hair, outfit and colours kept pixel for pixel: only the face changes. The neutral "
        "sprite is drawn first (exactly what Pixel Art Sampler draws for the neutral prompt and seed), or connect "
        "your own 32x32 sprite with its caption. The face is found by comparing the model's predictions under the "
        "neutral and the expression prompts (DiffEdit); each expression is drawn from the same seed with reference "
        "attention to the neutral sprite, pasted inside the face and snapped to the neutral sprite's colours. Best "
        "on head-and-shoulders portraits with the Portrait LoRA at 1.0 ('portrait, ...' prompts); on full-body "
        "sprites only neutral, angry, surprised and eyes closed read, and only when the face is visible. PyTorch "
        "only: native safetensors Solstice models, no ONNX path; tuned on the d62-1211 Regular model."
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
                    "default": "portrait, adult woman, pale skin, long red hair, green dress, <expression>, "
                    "front view, facing the viewer",
                    "tooltip": "The character, with <expression> where the expression words go. Without it the "
                    "words go before the view tag (', front view, ...') or at the end. With an image connected, "
                    "give the sprite's caption with <expression> in place of its expression word. 'portrait' in "
                    "the prompt makes head_fraction auto pick the bust setting."}),
                "expressions": ("STRING", {
                    "default": ", ".join(ex.EXPRESSIONS),
                    "tooltip": "Comma list, in sheet order. Names in the word table use its words; any other name "
                    "goes into the prompt as it is (winking, embarrassed)."}),
                "expression_words": ("STRING", {
                    "multiline": True,
                    "default": ex.table_text(),
                    "tooltip": "One 'expression: words' line each. Naming the face parts that carry the expression "
                    "(wide eyes, open mouth, gritted teeth, eyes closed) makes it read at 32 px."}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.5,
                                       "tooltip": "4 is the tested default; 6 is a little stronger with a few "
                                       "harsher faces. flowedit runs at 7 or more."}),
                "method": (list(ex.METHODS), {
                    "default": "reference",
                    "tooltip": "reference: each expression drawn from the same seed with attention to the neutral "
                    "sprite, pasted inside the face (keeps the face's features; the default). inpaint: the face "
                    "redrawn from scratch (strongest faces, but eye colour or a moustache can change). flowedit: "
                    "the face edited by the prompt difference (cleanest, weak for sleepy and scared)."}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Your own 32x32 neutral sprite (RGBA, or RGB with the mask input) in "
                                    "place of drawing one. Give its caption as the prompt."}),
                "mask": ("MASK", {"tooltip": "Load Image's mask for an RGB image: 1 where transparent"}),
                "face_mask": ("MASK", {"tooltip": "Your own face mask (32x32, 1 = may change) in place of the "
                                       "automatic one, e.g. the face_mask output touched up by hand."}),
                "threshold": ("FLOAT", {"default": ex.FACE_THRESHOLD, "min": 0.05, "max": 0.95, "step": 0.05,
                                        "tooltip": "Automatic face mask: the share of the strongest prediction "
                                        "difference a pixel needs (lower = larger mask)."}),
                "head_fraction": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                            "tooltip": "The face mask is cut to this top share of the sprite. 0 = "
                                            "auto: 0.75 for portraits ('portrait' in the prompt), 0.4 for full-body "
                                            "sprites."}),
                "palette_snap": ("BOOLEAN", {"default": True,
                                             "tooltip": "Snap every frame to the neutral sprite's own colours"}),
                "reroll": ("STRING", {
                    "default": "",
                    "tooltip": "Redraw single expressions from another seed: 'sad: 1, sleepy: 2' draws sad from "
                    "seed + 1 and sleepy from seed + 2; the rest stay as they are."}),
                "solver": opt["solver"],
                "scheduler": opt["scheduler"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, clip, prompt, expressions, expression_words, seed, steps, guidance, method,
                 image=None, mask=None, face_mask=None, threshold=ex.FACE_THRESHOLD, head_fraction=0.0,
                 palette_snap=True, reroll="", solver="checkpoint", scheduler="pixel_art_uniform", core_loops=0):
        from comfy import model_management as mm

        reject_profiles(solver, scheduler)
        from comfy.utils import ProgressBar

        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art Expression Sheet needs a native safetensors Solstice model (PyTorch only, "
                             "no ONNX)")
        if method not in ex.METHODS:
            raise ValueError(f"method must be one of {', '.join(ex.METHODS)}")
        names = ex.parse_expressions(expressions)
        table = ex.parse_table(expression_words)
        rerolls = ex.parse_rerolls(reroll, names)
        base = None if image is None else _sprite(image, mask, "Pixel Art Expression Sheet")
        face = None
        if face_mask is not None:
            m = face_mask.float().cpu()
            if tuple(m.shape[-2:]) != (32, 32):
                raise ValueError(f"face_mask must be 32x32, got {m.shape[-1]}x{m.shape[-2]}")
            face = (m.reshape(-1, 32, 32)[0] >= 0.5).numpy()
        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        steps = steps or backend.steps
        encoder, cache = ClipEncode(), {}

        def encode(text):
            if text not in cache:
                c = encoder.encode(model, clip, text)[0]
                cache[text] = tuple(tuple(v.to(backend.device) for v in part) for part in c[1:])
            return cache[text]

        bar = ProgressBar(1)
        out = ex.draw(
            backend, encode, prompt.strip(), names, seed, steps, guidance,
            native(backend.sampler) if solver == "checkpoint" else solver,
            method=method, base=base, face=face, threshold=threshold, head=head_fraction, snap=palette_snap,
            rerolls=rerolls, table=table, scheduler=scheduler, interrupt=mm.throw_exception_if_processing_interrupted,
            callback=lambda i, total: bar.update_absolute(i, total),
        )
        frames = torch.from_numpy(np.ascontiguousarray(out["frames"])).float() / 255
        sheet = torch.cat(list(frames), 1)[None]
        face_out = torch.from_numpy(out["face"].astype(np.float32))[None]
        prompts = "\n".join(f"{name}: {text}" for name, text in out["prompts"])
        return frames, 1 - frames[..., 3], sheet, face_out, prompts
