"""Nyx v2 -- native 32x32 RGBA Rectified Flow hourglass DiT.

The network is a continuous 4-channel RGBA rectified-flow velocity predictor.
There is no masking, no palette-token vocabulary, no discrete diffusion and no
16x16 pixel-space stage: the *token* resolution is 16x16 while the *pixel*
resolution is always exactly 32x32.

Spatial upsampling is nearest-neighbour only (``F.interpolate(...,
mode="nearest")``) followed by a 3x3 convolution, so 1px pixel art survives
the hourglass untouched.  ``nn.ConvTranspose2d`` is never used.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "NyxRGBAHourglassDiT",
    "SinusoidalEmbedding",
    "RMSNorm",
    "Rotary2D",
    "SelfAttention",
    "CrossAttention",
    "SwiGLU",
    "DiTBlock",
    "ConvResBlock",
    "IMAGE_SIZE",
    "TEXT_DIM",
    "COND_DIM",
    "MAX_TEXT_TOKENS",
]

IMAGE_SIZE = 32
TEXT_DIM = 768
COND_DIM = 384
TIME_EMBED_DIM = 256
MAX_TEXT_TOKENS = 32


class SinusoidalEmbedding(nn.Module):
    """Classic transformer sinusoidal timestep embedding (no learned weights)."""

    def __init__(self, dim: int = TIME_EMBED_DIM, max_period: float = 10_000.0) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError("sinusoidal embedding dimension must be even")
        half = dim // 2
        inv_freq = 1.0 / (max_period ** (torch.arange(0, half, dtype=torch.float32) / half))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.ndim != 1:
            raise ValueError(f"expected [B] timestep tensor, got {tuple(t.shape)}")
        freqs = t.float().unsqueeze(-1) * self.inv_freq.unsqueeze(0)
        emb = torch.cat([torch.cos(freqs), torch.sin(freqs)], dim=-1)
        return emb.to(dtype=self.inv_freq.dtype)


class RMSNorm(nn.Module):
    """Root-mean-square layer norm; the scale is learned only when requested."""

    def __init__(self, dim: int, eps: float = 1e-6, elementwise_affine: bool = True) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim)) if elementwise_affine else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        x32 = x32.to(dtype)
        if self.weight is not None:
            x32 = x32 * self.weight
        return x32


class Rotary2D(nn.Module):
    """2D rotary position embedding for an exact ``(H, W)`` token grid.

    The head dimension is split in two halves: the first half is rotated with
    the row (height) frequencies, the second half with the column (width)
    frequencies.  Token order is row-major (``index = y * width + x``), matching
    the channel-first flatten used by the encoder and decoder.
    """

    def __init__(self, height: int, width: int, head_dim: int, base: float = 10_000.0) -> None:
        super().__init__()
        if head_dim % 4 != 0:
            raise ValueError("head_dim must be divisible by 4 for 2D RoPE")
        self.height = height
        self.width = width
        self.head_dim = head_dim
        self.axis_dim = head_dim // 2
        self.pair_dim = self.axis_dim // 2

        # The tables are static, so they are built with numpy: this keeps model
        # construction free of transcendental kernels and bit-identical on every
        # platform.
        pair = np.arange(self.pair_dim, dtype=np.float64)
        inv_freq = 1.0 / (base ** (pair / self.pair_dim))
        row_pos = np.arange(height, dtype=np.float64)
        col_pos = np.arange(width, dtype=np.float64)
        freqs_row = np.outer(row_pos, inv_freq)  # [H, pair_dim]
        freqs_col = np.outer(col_pos, inv_freq)  # [W, pair_dim]

        grid_row = np.repeat(freqs_row, width, axis=0)  # [H*W, pair_dim]
        grid_col = np.tile(freqs_col, (height, 1))  # [H*W, pair_dim]
        self.register_buffer("cos_row", torch.from_numpy(np.cos(grid_row)).float(), persistent=False)
        self.register_buffer("sin_row", torch.from_numpy(np.sin(grid_row)).float(), persistent=False)
        self.register_buffer("cos_col", torch.from_numpy(np.cos(grid_col)).float(), persistent=False)
        self.register_buffer("sin_col", torch.from_numpy(np.sin(grid_col)).float(), persistent=False)

    def _rotate(self, vec: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        first, second = vec.chunk(2, dim=-1)
        return torch.cat([first * cos - second * sin, first * sin + second * cos], dim=-1)

    def forward(
        self, q: torch.Tensor, k: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Rotate ``q``/``k`` shaped ``[B, heads, L, head_dim]`` in place-safe fashion."""
        length = q.shape[-2]
        if length != self.height * self.width:
            raise ValueError(f"expected {self.height * self.width} tokens, got {length}")
        cos_row = self.cos_row.to(q.dtype).unsqueeze(0).unsqueeze(0)
        sin_row = self.sin_row.to(q.dtype).unsqueeze(0).unsqueeze(0)
        cos_col = self.cos_col.to(q.dtype).unsqueeze(0).unsqueeze(0)
        sin_col = self.sin_col.to(q.dtype).unsqueeze(0).unsqueeze(0)

        def rotate(x: torch.Tensor) -> torch.Tensor:
            row_half, col_half = x.chunk(2, dim=-1)
            row_half = self._rotate(row_half, cos_row, sin_row)
            col_half = self._rotate(col_half, cos_col, sin_col)
            return torch.cat([row_half, col_half], dim=-1)

        return rotate(q), rotate(k)


class SelfAttention(nn.Module):
    """Multi-head self attention with 2D-RoPE and RMSNorm QK normalisation."""

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.qkv = nn.Linear(dim, 3 * dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(self, x: torch.Tensor, rope: Rotary2D) -> torch.Tensor:
        batch, length, dim = x.shape
        qkv = self.qkv(x).view(batch, length, 3, self.num_heads, self.head_dim)
        qkv = qkv.permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)
        q = self.q_norm(q)
        k = self.k_norm(k)
        q, k = rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v)
        out = out.transpose(1, 2).reshape(batch, length, dim)
        return self.proj(out)


class CrossAttention(nn.Module):
    """Cross attention over text tokens with a boolean key-padding mask.

    ``key_padding_mask`` is ``True`` for *valid* tokens.  Index 0 is always
    forced valid so an empty prompt can never produce an all-masked row (which
    would yield NaNs).
    """

    def __init__(self, dim: int, num_heads: int) -> None:
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError("dim must be divisible by num_heads")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.q = nn.Linear(dim, dim, bias=False)
        self.k = nn.Linear(dim, dim, bias=False)
        self.v = nn.Linear(dim, dim, bias=False)
        self.proj = nn.Linear(dim, dim, bias=False)
        self.q_norm = RMSNorm(self.head_dim)
        self.k_norm = RMSNorm(self.head_dim)

    def forward(
        self,
        x: torch.Tensor,
        context: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch, length, dim = x.shape
        context_len = context.shape[1]
        q = self.q(x).view(batch, length, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k(context).view(batch, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v(context).view(batch, context_len, self.num_heads, self.head_dim).transpose(1, 2)
        q = self.q_norm(q)
        k = self.k_norm(k)

        attn_mask = None
        if key_padding_mask is not None:
            mask = key_padding_mask.to(torch.bool).clone()
            mask[:, 0] = True
            attn_mask = mask[:, None, None, :].expand(batch, 1, length, context_len)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask)
        out = out.transpose(1, 2).reshape(batch, length, dim)
        return self.proj(out)


class SwiGLU(nn.Module):
    """SwiGLU feed-forward network (``w12`` -> 2*hidden, ``w3`` -> dim)."""

    def __init__(self, dim: int, hidden: int) -> None:
        super().__init__()
        self.w12 = nn.Linear(dim, 2 * hidden)
        self.w3 = nn.Linear(hidden, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        first, second = self.w12(x).chunk(2, dim=-1)
        return self.w3(F.silu(first) * second)


class DiTBlock(nn.Module):
    """DiT block: AdaLN-Zero self attention + cross attention + SwiGLU.

    The AdaLN projection produces ``6 * dim`` values: ``(shift, scale, gate)``
    for the self-attention branch and for the SwiGLU branch.  It is zero
    initialised, so every block starts as the identity.  The cross-attention
    branch uses a pre-RMSNorm and its own zero-initialised gate.
    """

    def __init__(self, dim: int, num_heads: int, mlp_hidden: int, cond_dim: int = COND_DIM) -> None:
        super().__init__()
        self.dim = dim
        self.ada = nn.Linear(cond_dim, 6 * dim)
        nn.init.zeros_(self.ada.weight)
        nn.init.zeros_(self.ada.bias)

        self.norm_in = RMSNorm(dim, elementwise_affine=False)
        self.norm_mlp = RMSNorm(dim, elementwise_affine=False)
        self.cross_norm = RMSNorm(dim)

        self.self_attn = SelfAttention(dim, num_heads)
        self.cross_attn = CrossAttention(dim, num_heads)
        self.mlp = SwiGLU(dim, mlp_hidden)
        self.cross_gate = nn.Parameter(torch.zeros(1))

    def forward(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        rope: Rotary2D,
        context: torch.Tensor,
        context_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        shift1, scale1, gate1, shift2, scale2, gate2 = self.ada(cond).chunk(6, dim=-1)
        shift1 = shift1.unsqueeze(1)
        scale1 = scale1.unsqueeze(1)
        gate1 = gate1.unsqueeze(1)
        shift2 = shift2.unsqueeze(1)
        scale2 = scale2.unsqueeze(1)
        gate2 = gate2.unsqueeze(1)

        h = self.norm_in(x) * (1.0 + scale1) + shift1
        x = x + gate1 * self.self_attn(h, rope)

        x = x + self.cross_gate * self.cross_attn(self.cross_norm(x), context, context_mask)

        h = self.norm_mlp(x) * (1.0 + scale2) + shift2
        x = x + gate2 * self.mlp(h)
        return x


class ConvResBlock(nn.Module):
    """Pixel-exact residual conv block with AdaGN conditioning."""

    def __init__(self, channels: int, cond_dim: int = COND_DIM, groups: int = 8) -> None:
        super().__init__()
        self.norm = nn.GroupNorm(groups, channels)
        self.ada = nn.Linear(cond_dim, 2 * channels)
        self.conv = nn.Conv2d(channels, channels, kernel_size=3, padding=1)

    def forward(self, x: torch.Tensor, cond: torch.Tensor) -> torch.Tensor:
        scale, shift = self.ada(cond)[:, :, None, None].chunk(2, dim=1)
        h = self.norm(x) * (1.0 + scale) + shift
        h = F.silu(h)
        h = self.conv(h)
        return x + h


class NyxRGBAHourglassDiT(nn.Module):
    """Native 32x32 RGBA rectified-flow hourglass DiT.

    Shape contract at every stage:

    ==========  ==========================  =========================
    stage        resolution                  tensor
    ==========  ==========================  =========================
    stem         32x32 pixels                ``[B, 64, 32, 32]``
    down 1       16x16 tokens                ``[B, 256, 16, 16]``
    outer enc.   16x16 tokens                ``[B, 256, 256]``
    down 2       8x8 tokens                  ``[B, 384, 8, 8]``
    bottleneck   8x8 tokens                  ``[B, 64, 384]``
    up 1         16x16 tokens                ``[B, 256, 16, 16]``
    outer dec.   16x16 tokens                ``[B, 256, 256]``
    head         32x32 pixels                ``[B, 4, 32, 32]``
    ==========  ==========================  =========================
    """

    def __init__(
        self,
        text_dim: int = TEXT_DIM,
        cond_dim: int = COND_DIM,
        time_embed_dim: int = TIME_EMBED_DIM,
        max_text_tokens: int = MAX_TEXT_TOKENS,
        outer_blocks: int = 2,
        bottleneck_blocks: int = 8,
        outer_heads: int = 4,
        bottleneck_heads: int = 6,
        outer_mlp_hidden: int = 768,
        bottleneck_mlp_hidden: int = 1024,
        stem_channels: int = 64,
    ) -> None:
        super().__init__()
        self.text_dim = text_dim
        self.cond_dim = cond_dim
        self.max_text_tokens = max_text_tokens

        # Conditioning ------------------------------------------------------------
        self.time_embed = SinusoidalEmbedding(time_embed_dim)
        self.time_mlp = nn.Sequential(
            nn.Linear(time_embed_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.pool_mlp = nn.Sequential(
            nn.Linear(text_dim, cond_dim),
            nn.SiLU(),
            nn.Linear(cond_dim, cond_dim),
        )
        self.text_proj_outer = nn.Linear(text_dim, 256)
        self.text_proj_inner = nn.Linear(text_dim, 384)

        # Stage 0 -- pixel exact stem ---------------------------------------------
        self.stem_conv = nn.Conv2d(4, stem_channels, kernel_size=3, padding=1)
        self.stem_blocks = nn.ModuleList(
            [ConvResBlock(stem_channels, cond_dim) for _ in range(2)]
        )

        # Stage 1 -- downsample 32 -> 16 ------------------------------------------
        self.down_32 = nn.Conv2d(stem_channels, 256, kernel_size=2, stride=2)

        # Stage 2 -- outer encoder -------------------------------------------------
        self.rope_16 = Rotary2D(16, 16, 64)
        self.outer_encoder = nn.ModuleList(
            [
                DiTBlock(256, outer_heads, outer_mlp_hidden, cond_dim)
                for _ in range(outer_blocks)
            ]
        )

        # Stage 3 -- bottleneck downsample 16 -> 8 ---------------------------------
        self.down_16 = nn.Conv2d(256, 384, kernel_size=2, stride=2)

        # Stage 4 -- bottleneck ----------------------------------------------------
        self.rope_8 = Rotary2D(8, 8, 64)
        self.bottleneck = nn.ModuleList(
            [
                DiTBlock(384, bottleneck_heads, bottleneck_mlp_hidden, cond_dim)
                for _ in range(bottleneck_blocks)
            ]
        )

        # Stage 5 -- upsample 8 -> 16 + skip fusion --------------------------------
        self.up_16 = nn.Conv2d(384, 256, kernel_size=3, padding=1)
        self.fuse_16 = nn.Conv2d(512, 256, kernel_size=1)

        # Stage 6 -- outer decoder -------------------------------------------------
        self.outer_decoder = nn.ModuleList(
            [
                DiTBlock(256, outer_heads, outer_mlp_hidden, cond_dim)
                for _ in range(outer_blocks)
            ]
        )

        # Stage 7 -- pixel exact head + skip fusion --------------------------------
        self.up_32 = nn.Conv2d(256, stem_channels, kernel_size=3, padding=1)
        self.fuse_32 = nn.Conv2d(2 * stem_channels, stem_channels, kernel_size=1)
        self.out_blocks = nn.ModuleList(
            [ConvResBlock(stem_channels, cond_dim) for _ in range(2)]
        )
        self.out_norm = nn.GroupNorm(8, stem_channels)
        self.out_conv = nn.Conv2d(stem_channels, 4, kernel_size=3, padding=1)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

        self.apply(self._init_weights)
        # Restore the exact zero-initialisations required by the contract.
        for block in self.diT_blocks():
            nn.init.zeros_(block.ada.weight)
            nn.init.zeros_(block.ada.bias)
            nn.init.zeros_(block.cross_gate)
        nn.init.zeros_(self.out_conv.weight)
        nn.init.zeros_(self.out_conv.bias)

    # -- helpers -----------------------------------------------------------------
    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv2d):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, (nn.GroupNorm, nn.LayerNorm)):
            if module.weight is not None:
                nn.init.ones_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def diT_blocks(self):
        """Iterate over every DiT block (used by the optimizer param grouping)."""
        yield from self.outer_encoder
        yield from self.bottleneck
        yield from self.outer_decoder

    def num_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    # -- forward -----------------------------------------------------------------
    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        text_pool: torch.Tensor,
        text_tokens: torch.Tensor,
        text_mask: torch.Tensor,
    ) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != 4 or x.shape[2] != IMAGE_SIZE or x.shape[3] != IMAGE_SIZE:
            raise ValueError(f"x must be [B, 4, 32, 32], got {tuple(x.shape)}")
        batch = x.shape[0]
        if text_tokens.shape[0] != batch or text_tokens.shape[1] != self.max_text_tokens:
            raise ValueError(
                f"text_tokens must be [B, {self.max_text_tokens}, {self.text_dim}], "
                f"got {tuple(text_tokens.shape)}"
            )

        mask = text_mask.to(torch.bool).clone()
        mask[:, 0] = True

        time_emb = self.time_mlp(self.time_embed(t))
        pool_emb = self.pool_mlp(text_pool)
        cond = time_emb + pool_emb

        ctx_outer = self.text_proj_outer(text_tokens)
        ctx_inner = self.text_proj_inner(text_tokens)

        # Stage 0 -- pixel exact stem.
        h = self.stem_conv(x)
        for block in self.stem_blocks:
            h = block(h, cond)
        skip_32 = h

        # Stage 1 -- 32 -> 16 tokens.
        h = self.down_32(h)
        tokens = h.flatten(2).transpose(1, 2)

        # Stage 2 -- outer encoder.
        for block in self.outer_encoder:
            tokens = block(tokens, cond, self.rope_16, ctx_outer, mask)
        h = tokens.transpose(1, 2).reshape(batch, 256, 16, 16)
        skip_16 = h

        # Stage 3 -- 16 -> 8 tokens.
        h = self.down_16(h)
        tokens = h.flatten(2).transpose(1, 2)

        # Stage 4 -- bottleneck.
        for block in self.bottleneck:
            tokens = block(tokens, cond, self.rope_8, ctx_inner, mask)
        h = tokens.transpose(1, 2).reshape(batch, 384, 8, 8)

        # Stage 5 -- 8 -> 16 pixels + skip fusion.
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up_16(h)
        h = torch.cat([h, skip_16], dim=1)
        h = self.fuse_16(h)
        tokens = h.flatten(2).transpose(1, 2)

        # Stage 6 -- outer decoder.
        for block in self.outer_decoder:
            tokens = block(tokens, cond, self.rope_16, ctx_outer, mask)
        h = tokens.transpose(1, 2).reshape(batch, 256, 16, 16)

        # Stage 7 -- 16 -> 32 pixels + skip fusion.
        h = F.interpolate(h, scale_factor=2, mode="nearest")
        h = self.up_32(h)
        h = torch.cat([h, skip_32], dim=1)
        h = self.fuse_32(h)
        for block in self.out_blocks:
            h = block(h, cond)
        h = self.out_norm(h)
        h = F.silu(h)
        out = self.out_conv(h)

        if out.shape != (batch, 4, IMAGE_SIZE, IMAGE_SIZE):
            raise RuntimeError(f"unexpected output shape {tuple(out.shape)}")
        return out
