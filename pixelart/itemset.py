"""Item sets: one batch of related sprites (iron / gold / wooden sword) that share one design.

Every row starts from the same seed's noise, and in the chosen self-attention blocks each row also attends to the
first row's (the anchor's) keys and values: row i's attention runs over its own N tokens plus the anchor's N tokens,
with log(weight) added to the anchor logits. The anchor attends only to itself, so row 0 is exactly the sprite a
plain batch would draw. Written from the shared-attention papers (StyleAligned, Hertz et al. 2024; mutual
self-attention) and the Solstice research of 2026-12-12: same seed + anchor sharing in the 16x16 encoder and decoder
blocks at weight 1 kept the design (sword length and guard, shield rim) while each row kept its own material.
Views (front / side / back turnarounds) do not work this way: sharing makes the views identical. turnaround.py draws
them with reference attention to the front sprite late in sampling instead.
"""

import math
from contextlib import contextmanager

import torch
import torch.nn.functional as F

STACKS = {"enc": "outer_encoder", "core": "bottleneck", "dec": "outer_decoder"}
BLOCKS = ("enc,dec", "core", "enc,core,dec", "off")


def anchor_attention(q, k, v, bias=0.0):
    """q, k, v [B, H, N, D] (rotary applied). Row 0 plain; rows >= 1 over their own tokens + row 0's."""
    b, _, n, d = q.shape
    if b == 1:
        return F.scaled_dot_product_attention(q, k, v)
    scale = 1.0 / math.sqrt(d)
    own = (q @ k.transpose(-1, -2)) * scale
    shared = (q @ k[:1].transpose(-1, -2)) * scale + bias
    logits = torch.cat([own, shared], -1)
    logits[0, :, :, n:] = float("-inf")
    values = torch.cat([v, v[:1].expand(b, -1, -1, -1)], 2)
    return logits.float().softmax(-1).to(v.dtype) @ values


def _forward(mod, bias):
    def forward(x, rope):
        b, n, d = x.shape
        q, k, v = mod.qkv(x).view(b, n, 3, mod.heads, mod.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rope(mod.q_norm(q), mod.k_norm(k))
        return mod.proj(anchor_attention(q, k, v, bias).transpose(1, 2).reshape(b, n, d))

    return forward


def attention_modules(model, blocks):
    """The self-attention modules of the named stacks ("enc,dec", "core", ...); [] for "off"."""
    if blocks == "off":
        return []
    out = []
    for part in blocks.split(","):
        stack = getattr(model, STACKS[part.strip()])
        out += [blk.self_attn for blk in stack]
    return out


@contextmanager
def shared(model, blocks="enc,dec", weight=1.0):
    """Patch the blocks' self-attention to anchor sharing for the duration of the block (weight 0 = off)."""
    mods = attention_modules(model, blocks) if weight > 0 else []
    bias = math.log(weight) if weight > 0 else 0.0
    try:
        for mod in mods:
            mod.forward = _forward(mod, bias)
        yield mods
    finally:
        for mod in mods:
            mod.__dict__.pop("forward", None)
