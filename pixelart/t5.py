"""Adapted from pinned Solstice generate.py: offline loading."""

import torch


class TextEncoder:
    def __init__(self, name, device, local_files_only=True, weight_dtype="default"):
        from transformers import AutoTokenizer, T5GemmaEncoderModel

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            name, local_files_only=local_files_only
        )
        self.tokenizer.padding_side = "right"
        dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
        from . import fp8

        if fp8.chosen(name, weight_dtype):  # pre-quantised folder: no upstream weights, no conversion; CPU too
            self.encoder = fp8.load_folder(name, dtype).to(device)
            return
        encoder = T5GemmaEncoderModel.from_pretrained(
            name,
            local_files_only=local_files_only,
            dtype=dtype,
            is_encoder_decoder=False,
        )
        if weight_dtype == "fp8" and device.type == "cuda":
            from .fp8 import to_fp8

            encoder = to_fp8(encoder)
        self.encoder = encoder.to(device).eval().requires_grad_(False)

    @torch.inference_mode()
    def encode(self, prompt):
        from . import weights as prompt_weights

        # ComfyUI weight syntax: the encoder reads the prompt without it, then weighted tokens are scaled (weights.py)
        (prompt,), weights = prompt_weights.prompt_token_weights(self.tokenizer, [prompt])
        # The empty string is deliberately unprefixed: it is the unconditional prompt.
        strings = [prompt_weights.TEMPLATE.replace("<caption>", prompt), ""]
        batch = self.tokenizer(
            strings,
            padding="max_length",
            max_length=64,
            truncation=True,
            return_tensors="pt",
        ).to(self.device)
        mask = batch.attention_mask.bool()
        hidden, pool = self.states(batch, mask)
        condition = (hidden, mask, pool)
        cond, uncond = tuple(x[0:1] for x in condition), tuple(x[1:2] for x in condition)
        if weights is not None:
            cond = prompt_weights.apply(cond, weights)
        return cond, uncond

    def states(self, batch, mask):
        hidden = self.encoder(**batch).last_hidden_state.float()
        hidden = torch.where(mask[..., None], hidden, 0.0)
        pool = hidden.sum(1) / mask.sum(1).clamp(min=1)[:, None]
        return hidden, pool


class PrismEncoder(TextEncoder):
    """Solstice Prism from a local folder: same template, tokens and conditioning as TextEncoder."""

    def __init__(self, path, device, weight_dtype="default"):
        from transformers import AutoTokenizer
        from .prism import Prism

        self.device = device
        self.tokenizer = AutoTokenizer.from_pretrained(
            path, local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "right"
        from . import fp8 as fp8_file

        if fp8_file.chosen(path, weight_dtype):  # pre-quantised folder, on CUDA (bf16) or the CPU (fp32)
            dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
            self.encoder = fp8_file.load_folder(path, dtype).to(device)
            return
        fp8 = weight_dtype == "fp8" and device.type == "cuda"
        encoder = Prism.from_pretrained(path, torch.bfloat16 if fp8 else torch.float32)
        if fp8:
            from .fp8 import to_fp8

            encoder = to_fp8(encoder)
        self.encoder = encoder.to(device)

    def states(self, batch, mask):
        return self.encoder(batch.input_ids, batch.attention_mask)
