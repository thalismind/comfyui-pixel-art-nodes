"""Inference subset of Nyx nyx_v2/text.py."""

from dataclasses import dataclass
from typing import Optional
import torch

SIGLIP_MODEL_NAME = "google/siglip-base-patch16-224"
MAX_SIGLIP_TOKENS = 32
SIGLIP_PAD_LENGTH = 64
TEXT_DIM = 768
PROMPT_PREFIX = "pixel art icon of a "


def wrap_prompt(prompt: str) -> str:
    """Wrap a short object prompt in the dataset's house caption template.

    Every caption in ``azyg0s/pixelart-172k`` begins with
    ``"pixel art icon of a ..."``.  Empty prompts (used for CFG) and strings
    that already carry the template are left untouched.
    """
    text = prompt.strip()
    if not text:
        return ""
    lowered = text.lower()
    if (
        lowered.startswith("pixel art icon of ")
        or " style pixel art icon of " in lowered
    ):
        return text
    return f"{PROMPT_PREFIX}{text}"


@dataclass
class TextFeatures:
    """Container for frozen SigLIP text features.

    Attributes
    ----------
    tokens:
        ``float32`` tensor of shape ``[B, 32, 768]`` holding the first 32 token
        embeddings of the SigLIP text tower.
    pool:
        ``float32`` tensor of shape ``[B, 768]`` holding the pooled sentence
        vector.
    mask:
        ``bool`` tensor of shape ``[B, 32]``.  ``True`` marks a valid (non
        padding) token.  Index ``0`` is always ``True`` so an empty prompt can
        never produce an all-``False`` key-padding mask.
    """

    tokens: "torch.Tensor"
    pool: "torch.Tensor"
    mask: "torch.Tensor"


class SiglipTextEncoder:
    """Frozen SigLIP text encoder with a fixed 64-token padding contract.

    Parameters
    ----------
    model_name:
        HuggingFace model id or local path of the SigLIP *text* tower.
    device:
        Torch device the model runs on.
    dtype:
        Weight dtype.  ``None`` selects ``float32`` on CPU and ``float16`` on
        CUDA devices.
    local_files_only:
        When ``True`` the model and tokenizer are loaded from the local
        HuggingFace cache only (no network access).

    Notes
    -----
    The model is frozen: ``eval()`` mode is enabled and every parameter has
    ``requires_grad=False``.
    """

    def __init__(
        self,
        model_name: str = SIGLIP_MODEL_NAME,
        device: str = "cpu",
        dtype: Optional[torch.dtype] = None,
        local_files_only: bool = False,
    ) -> None:
        from transformers import AutoTokenizer, SiglipTextModel

        self.model_name = model_name
        self.device = torch.device(device)
        if dtype is None:
            dtype = torch.float32 if self.device.type == "cpu" else torch.float16
        self.dtype = dtype
        self.local_files_only = bool(local_files_only)

        self.tokenizer = AutoTokenizer.from_pretrained(
            model_name, local_files_only=self.local_files_only
        )
        try:
            self.model = SiglipTextModel.from_pretrained(
                model_name, dtype=self.dtype, local_files_only=self.local_files_only
            )
        except TypeError:  # pragma: no cover - older transformers kwarg name
            self.model = SiglipTextModel.from_pretrained(
                model_name,
                torch_dtype=self.dtype,
                local_files_only=self.local_files_only,
            )
        self.model.eval()
        self.model.requires_grad_(False)
        self.model.to(device=self.device)

    @torch.no_grad()
    def encode(self, prompts: list[str], batch_size: int = 32) -> TextFeatures:
        """Encode a list of prompts into SigLIP text features.

        Parameters
        ----------
        prompts:
            List of prompt strings.
        batch_size:
            Number of prompts tokenised and forwarded at once.

        Returns
        -------
        TextFeatures
            CPU ``float32`` tensors with ``tokens`` ``[B, 32, 768]``, ``pool``
            ``[B, 768]`` and boolean ``mask`` ``[B, 32]``.

        Raises
        ------
        TypeError
            If ``prompts`` is not a list of strings.
        ValueError
            If ``batch_size`` is not positive.
        """
        if not isinstance(prompts, list):
            raise TypeError(
                f"prompts must be a list[str], got {type(prompts).__name__}"
            )
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        for prompt in prompts:
            if not isinstance(prompt, str):
                raise TypeError(
                    f"every prompt must be a str, got {type(prompt).__name__}"
                )

        if not prompts:
            empty_tokens = torch.zeros(
                (0, MAX_SIGLIP_TOKENS, TEXT_DIM), dtype=torch.float32
            )
            return TextFeatures(
                tokens=empty_tokens,
                pool=torch.zeros((0, TEXT_DIM), dtype=torch.float32),
                mask=torch.zeros((0, MAX_SIGLIP_TOKENS), dtype=torch.bool),
            )

        token_chunks: list[torch.Tensor] = []
        pool_chunks: list[torch.Tensor] = []
        mask_chunks: list[torch.Tensor] = []

        for start in range(0, len(prompts), batch_size):
            chunk = prompts[start : start + batch_size]
            encoded = self.tokenizer(
                chunk,
                padding="max_length",
                max_length=SIGLIP_PAD_LENGTH,
                truncation=True,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded.get("attention_mask")
            if attention_mask is None:
                attention_mask = torch.ones_like(input_ids)
            features = self.encode_batch(input_ids, attention_mask)
            token_chunks.append(features.tokens)
            pool_chunks.append(features.pool)
            mask_chunks.append(features.mask)

        return TextFeatures(
            tokens=torch.cat(token_chunks, dim=0),
            pool=torch.cat(pool_chunks, dim=0),
            mask=torch.cat(mask_chunks, dim=0),
        )

    @torch.no_grad()
    def encode_batch(
        self, input_ids: torch.Tensor, attention_mask: torch.Tensor
    ) -> TextFeatures:
        """Encode a pre-tokenised batch.

        Parameters
        ----------
        input_ids:
            ``[B, L]`` integer token ids (``L`` is typically 64).
        attention_mask:
            ``[B, L]`` mask where ``1`` marks a real token.

        Returns
        -------
        TextFeatures
            CPU ``float32`` tensors: tokens ``[B, 32, 768]``, pool ``[B, 768]``
            and boolean mask ``[B, 32]`` with index ``0`` forced to ``True``.
        """
        input_ids = input_ids.to(self.device)
        attention_mask = attention_mask.to(self.device)

        outputs = self.model(input_ids=input_ids, attention_mask=attention_mask)
        last_hidden_state = outputs.last_hidden_state
        tokens = last_hidden_state[:, :MAX_SIGLIP_TOKENS, :].detach().to(torch.float32)
        mask = build_text_mask(attention_mask, MAX_SIGLIP_TOKENS)

        pooler_output: Optional[torch.Tensor] = getattr(outputs, "pooler_output", None)
        if pooler_output is None:
            # Safe fallback: mean over the valid tokens, index 0 is always valid
            # so the denominator can never be zero.
            weights = mask.unsqueeze(-1).to(torch.float32)
            denominator = weights.sum(dim=1).clamp(min=1.0)
            pool = (tokens * weights).sum(dim=1) / denominator
        else:
            pool = pooler_output.detach().to(torch.float32)

        return TextFeatures(
            tokens=tokens.cpu(),
            pool=pool.cpu(),
            mask=mask.cpu(),
        )


def build_text_mask(attention_mask: torch.Tensor, max_tokens: int = 32) -> torch.Tensor:
    """Build the boolean key-padding mask used by the text tower.

    Parameters
    ----------
    attention_mask:
        ``[B, L]`` attention mask (``1`` = real token).
    max_tokens:
        Number of leading positions to keep.

    Returns
    -------
    torch.Tensor
        Boolean tensor ``[B, max_tokens]``.  Position ``0`` is always ``True``
        so an empty prompt never yields an all-``False`` mask (which would make
        masked attention produce NaNs).
    """
    if attention_mask.dim() == 1:
        attention_mask = attention_mask.unsqueeze(0)
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be [B, L], got shape {tuple(attention_mask.shape)}"
        )
    if max_tokens <= 0:
        raise ValueError(f"max_tokens must be positive, got {max_tokens}")

    flat = attention_mask.reshape(attention_mask.shape[0], -1)
    mask = torch.zeros(
        (flat.shape[0], max_tokens), dtype=torch.bool, device=flat.device
    )
    keep = min(max_tokens, flat.shape[1])
    if keep > 0:
        mask[:, :keep] = flat[:, :keep].to(torch.bool)
    mask[:, 0] = True
    return mask
