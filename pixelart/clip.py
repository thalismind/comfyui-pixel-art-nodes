"""Local HF towers exposed as a Comfy-managed CLIP, without global loader patches."""

from functools import partial
from pathlib import Path
from types import SimpleNamespace
import torch
import folder_paths
from . import prism
from . import regular_sampling as regular
from .siglip import wrap_prompt

MODELS = {
    "Solstice": "google/t5gemma-2b-2b-ul2",
    "Nyx": "google/siglip-base-patch16-224",
}


def installed():
    """Menu label -> (family, source). Prism labels resolve (and download) at load time. Solstice Prism 60M comes
    first, so it is the default: it is ungated and downloads without a Hugging Face login. google/t5gemma-2b-2b-ul2
    (the "Solstice (HF cache)" entry) is gated: accept its terms on Hugging Face and log in before using it."""
    sources = {name: ("Solstice", name) for name in prism.SOURCES}
    sources["Solstice (HF cache)"] = ("Solstice", MODELS["Solstice"])
    sources["Nyx (HF cache)"] = ("Nyx", MODELS["Nyx"])
    import json

    roots = folder_paths.get_folder_paths("text_encoders")
    named = {p.resolve() for name in prism.SOURCES for p in prism.folder(name, roots)}
    for root in roots:
        for file in Path(root).glob("**/config.json"):
            if file.parent.resolve() in named:
                continue  # listed under its Solstice Prism name
            try:
                kind = json.loads(file.read_text()).get("model_type")
            except (ValueError, OSError):
                continue
            family = {
                "siglip": "Nyx",
                "siglip_text_model": "Nyx",
                "t5gemma": "Solstice",
                prism.MODEL_TYPE: "Solstice",
            }.get(kind)
            if family:
                sources.setdefault(
                    str(file.parent.relative_to(root)), (family, str(file.parent))
                )
    return sources


class Tokenizer:
    def __init__(self, source, local_files_only=True, **kwargs):
        from transformers import AutoTokenizer

        # Prism folders carry remote code for AutoModel; the tokenizer is plain Gemma and never needs it.
        self.tok = AutoTokenizer.from_pretrained(
            source, local_files_only=local_files_only, trust_remote_code=False
        )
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
    def __init__(self, family, source, weight_dtype, dtype, device, local_files_only=True, **kwargs):
        super().__init__()
        from transformers import T5GemmaEncoderModel, SiglipTextModel

        self.family = family
        self.prism = family == "Solstice" and prism.is_prism(source)
        from . import fp8

        if family == "Solstice" and fp8.chosen(source, weight_dtype):
            # a pre-quantised folder (model_fp8.safetensors): loaded as is, no upstream weights or conversion
            encoder, weight_dtype = fp8.load_folder(source, dtype), "loaded"
        elif self.prism:
            encoder = prism.Prism.from_pretrained(source, dtype)
        else:
            cls = T5GemmaEncoderModel if family == "Solstice" else SiglipTextModel
            args = {"is_encoder_decoder": False} if family == "Solstice" else {}
            encoder = cls.from_pretrained(
                source, local_files_only=local_files_only, dtype=dtype, **args
            )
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
        if self.prism:  # padding zeroed and masked-mean pool inside, as for T5Gemma below
            hidden, pool = self.encoder(batch.input_ids, batch.attention_mask)
            return hidden, pool, {"attention_mask": batch.attention_mask.bool()}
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


WEIGHT_DTYPES = ["default", "fp32", "bf16", "fp16", "fp8"]
DTYPES = {"fp32": torch.float32, "bf16": torch.bfloat16, "fp16": torch.float16}


def compute_dtype(family, is_prism, weight_dtype, device):
    """Activation and stored-weight dtype for a tower (fp8 keeps fp8 weights and computes in this dtype)."""
    if weight_dtype in DTYPES:
        return DTYPES[weight_dtype]
    if device.type != "cuda":
        return torch.float32
    if is_prism and weight_dtype != "fp8":
        return torch.float32  # released in fp32; small enough to keep it
    if family == "Solstice" and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    return torch.float16


class ClipLoader:
    CATEGORY = "Pixel Art"
    FUNCTION = "load"
    RETURN_TYPES = ("CLIP",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {"encoder": (list(installed()),)},
            "optional": {
                "weight_dtype": (
                    WEIGHT_DTYPES,
                    {
                        "default": "default",
                        "tooltip": "default: fp32 on CPU; on CUDA bf16 for T5Gemma (fp16 without bf16 support), "
                        "fp16 for SigLIP and fp32 for Solstice Prism. fp8 stores weights as fp8 with one scale "
                        "per row (CUDA only; ignored on CPU). The fp8 entries are already fp8 files: they load as "
                        "they are, on CUDA or the CPU, and this sets only their compute dtype (default: bf16 on "
                        "CUDA, fp32 on the CPU).",
                    },
                ),
                "allow_download": (
                    "BOOLEAN",
                    {
                        "default": True,
                        "tooltip": "Download a missing encoder: Solstice Prism from its pinned Hugging Face "
                        "revision into models/text_encoders, HF cache entries into the HF cache.",
                    },
                ),
            },
        }

    def load(self, encoder, weight_dtype="default", allow_download=True):
        from comfy.sd import CLIP
        from comfy import model_management as mm

        family, source = installed()[encoder]
        if source in prism.SOURCES:
            from comfy.utils import ProgressBar

            bar = ProgressBar(100)
            source = prism.resolve(
                source,
                folder_paths.get_folder_paths("text_encoders"),
                allow_download,
                lambda done, total: total and bar.update_absolute(done * 100 // total, 100),
                mm.throw_exception_if_processing_interrupted,
            )
        device = mm.text_encoder_device()
        from . import fp8

        # a pre-quantised folder computes like fp8 by default: bf16 on CUDA, fp32 on the CPU
        quantised = family == "Solstice" and fp8.chosen(source, weight_dtype) is not None
        dtype = compute_dtype(
            family, prism.is_prism(source), "fp8" if quantised and weight_dtype == "default" else weight_dtype, device
        )
        local = not allow_download
        target = SimpleNamespace(
            params={},
            clip=partial(
                Tower,
                family,
                source,
                weight_dtype if device.type == "cuda" else "default",
                local_files_only=local,
            ),
            tokenizer=partial(Tokenizer, source, local),
        )
        clip = CLIP(
            target,
            model_options={
                "dtype": dtype,
                "initial_device": mm.text_encoder_offload_device(),
            },
            disable_dynamic=True,
        )
        clip.cond_stage_model.pinned_prism60 = not quantised and regular.pinned_prism(encoder, source, weight_dtype)
        return (clip,)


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
        weights = None
        if family == "Solstice":  # ComfyUI weight syntax (weights.py); Nyx reads brackets as text, as before
            from . import weights as prompt_weights

            (prompt,), weights = prompt_weights.prompt_token_weights(clip.tokenizer.tok, [prompt])
            text = prompt_weights.TEMPLATE.replace("<caption>", prompt)
        else:
            text = wrap_prompt(prompt)

        # The prompt and the empty prompt in one batch, as generate.py encodes them: on CUDA a batch of one gives
        # different bf16 rounding, enough to change the sampled sprite.
        d = clip.encode_from_tokens(clip.tokenize([text, ""]), return_dict=True)
        x = d["cond"]
        m = d.get("attention_mask")
        pool = d.get("pooled_output")
        shape = (2, 64, 2304) if family == "Solstice" else (2, 32, 768)
        if (
            tuple(x.shape) != shape
            or m is None
            or tuple(m.shape) != shape[:2]
            or pool is None
            or tuple(pool.shape) != (2, shape[2])
        ):
            wanted = MODELS[family] + (
                " or a Solstice Prism" if family == "Solstice" else ""
            )
            raise ValueError(
                f"{family} requires the matching tower with token, attention mask and pooled outputs; select {wanted} in Pixel Art Text Encoder Loader"
            )
        both = x.float().cpu(), m.bool().cpu(), pool.float().cpu()
        if weights is not None:  # row 0 is the prompt, row 1 the empty prompt (unchanged)
            cond = prompt_weights.apply(tuple(v[0:1] for v in both), weights)
            both = tuple(torch.cat([c, v[1:2]]) for c, v in zip(cond, both))
        result = (family, *(tuple(v[i : i + 1] for v in both) for i in range(2)))
        if getattr(clip.cond_stage_model, "pinned_prism60", False) is True:
            result = regular.Prism60Condition(result)
        return (result,)
