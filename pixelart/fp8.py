"""Weight-only fp8 for the frozen text encoders (same scheme as Solstice generate.py --text-encoder-dtype fp8):
float8_e4m3fn weights with one bf16 scale per row, dequantised to the activation dtype on use. Halves the
T5Gemma encoder from 5.2 GB (bf16) to 2.6 GB; sprites barely change (silhouette 0.970 vs fp32, against 0.994
for bf16, on 144 showcase sprites)."""

import torch


def _rows(weight):
    scale = (weight.float().abs().amax(1, keepdim=True) / torch.finfo(torch.float8_e4m3fn).max).clamp(min=1e-12)
    return (weight.float() / scale).to(torch.float8_e4m3fn), scale.to(torch.bfloat16)


class Fp8Linear(torch.nn.Module):
    def __init__(self, linear):
        super().__init__()
        weight, scale = _rows(linear.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.bias = linear.bias

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, self.weight8.to(x.dtype) * self.scale.to(x.dtype), bias)


class Fp8Embedding(torch.nn.Module):
    def __init__(self, embedding):
        super().__init__()
        weight, scale = _rows(embedding.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.padding_idx, self.embedding_dim = embedding.padding_idx, embedding.embedding_dim
        self.num_embeddings = embedding.num_embeddings

    @property
    def weight(self):
        return self.weight8

    def forward(self, ids):
        return self.weight8[ids].to(torch.bfloat16) * self.scale[ids]


def to_fp8(module):
    """Swap every Linear and Embedding for its fp8 form. Call on the CPU, before moving to the GPU."""
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, Fp8Linear(child))
            elif isinstance(child, torch.nn.Embedding):
                setattr(parent, name, Fp8Embedding(child))
    return module
