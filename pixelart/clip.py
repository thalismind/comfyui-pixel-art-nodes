"""Local HF towers exposed as a Comfy-managed CLIP, without global loader patches."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import torch
import folder_paths
from .siglip import wrap_prompt

MODELS = {
    "Solstice": "google/t5gemma-2b-2b-ul2",
    "Nyx": "google/siglip-base-patch16-224",
}


def installed():
    sources = {
        f"{family} (HF cache)": (family, repo) for family, repo in MODELS.items()
    }
    import json

    for root in folder_paths.get_folder_paths("text_encoders"):
        for file in Path(root).glob("**/config.json"):
            try:
                kind = json.loads(file.read_text()).get("model_type")
            except (ValueError, OSError):
                continue
            family = {
                "siglip": "Nyx",
                "siglip_text_model": "Nyx",
                "t5gemma": "Solstice",
            }.get(kind)
            if family:
                sources.setdefault(
                    str(file.parent.relative_to(root)), (family, str(file.parent))
                )
    return sources


class Tokenizer:
    def __init__(self, source, **kwargs):
        from transformers import AutoTokenizer

        self.tok = AutoTokenizer.from_pretrained(source, local_files_only=True)
        self.tok.padding_side = "right"

    def tokenize_with_weights(self, text, return_word_ids=False, **kwargs):
        return self.tok(
            text,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        )

    def state_dict(self):
        return {}


class Tower(torch.nn.Module):
    def __init__(self, family, source, weight_dtype, dtype, device, **kwargs):
        super().__init__()
        from transformers import T5GemmaEncoderModel, SiglipTextModel

        self.family = family
        cls = T5GemmaEncoderModel if family == "Solstice" else SiglipTextModel
        args = {"is_encoder_decoder": False} if family == "Solstice" else {}
        encoder = cls.from_pretrained(source, local_files_only=True, dtype=dtype, **args)
        if weight_dtype == "fp8":
            from .fp8 import to_fp8

            encoder = to_fp8(encoder)
        self.encoder = encoder.eval().requires_grad_(False).to(device)
        self.dtypes = {dtype}

    def reset_clip_options(self):
        pass

    def set_clip_options(self, options):
        pass

    def encode_token_weights(self, batch):
        batch = batch.to(next(self.encoder.parameters()).device)
        if "attention_mask" not in batch:
            batch["attention_mask"] = torch.ones_like(batch.input_ids)
        o = self.encoder(**batch)
        hidden = o.last_hidden_state.float()
        mask = batch.attention_mask.bool()
        if self.family == "Solstice":
            hidden = hidden.masked_fill(~mask[..., None], 0)
            pool = hidden.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        else:
            hidden = hidden[:, :32]
            mask = mask[:, :32].clone()
            mask[:, 0] = True
            pool = o.pooler_output.float()
        return hidden, pool, {"attention_mask": mask}


class ClipLoader:
    CATEGORY = "Pixel Art"
    FUNCTION = "load"
    RETURN_TYPES = ("CLIP",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"encoder": (list(installed()),)},
            "optional": {"weight_dtype": (["default", "fp8"], {"default": "default"})},
        }

    def load(self, encoder, weight_dtype="default"):
        from comfy.sd import CLIP
        from comfy import model_management as mm

        family, source = installed()[encoder]
        device = mm.text_encoder_device()
        dtype = (
            torch.float32
            if device.type != "cuda"
            else (
                torch.bfloat16
                if family == "Solstice" and torch.cuda.is_bf16_supported()
                else torch.float16
            )
        )
        target = SimpleNamespace(
            params={},
            clip=partial(Tower, family, source, weight_dtype if device.type == "cuda" else "default"),
            tokenizer=partial(Tokenizer, source),
        )
        return (
            CLIP(
                target,
                model_options={
                    "dtype": dtype,
                    "initial_device": mm.text_encoder_offload_device(),
                },
                disable_dynamic=True,
            ),
        )


class ClipEncode:
    CATEGORY = "Pixel Art"
    FUNCTION = "encode"
    RETURN_TYPES = ("PIXEL_CONDITION",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "clip": ("CLIP",),
                "prompt": ("STRING", {"multiline": True}),
            }
        }

    @torch.inference_mode()
    def encode(self, model, clip, prompt):
        family = model.family
        if getattr(clip.cond_stage_model, "family", family) != family:
            raise ValueError("Encoder family does not match the selected generator")
        text = (
            f"pixel art, 32px, {prompt}"
            if family == "Solstice"
            else wrap_prompt(prompt)
        )

        def one(s):
            d = clip.encode_from_tokens(clip.tokenize(s), return_dict=True)
            x = d["cond"]
            m = d.get("attention_mask")
            pool = d.get("pooled_output")
            shape = (1, 64, 2304) if family == "Solstice" else (1, 32, 768)
            if (
                tuple(x.shape) != shape
                or m is None
                or tuple(m.shape) != shape[:2]
                or pool is None
                or tuple(pool.shape) != (1, shape[2])
            ):
                raise ValueError(
                    f"{family} requires the matching tower with token, attention mask and pooled outputs; select {MODELS[family]} in Pixel Art Text Encoder Loader"
                )
            return x.float().cpu(), m.bool().cpu(), pool.float().cpu()

        return ((family, one(text), one("")),)
