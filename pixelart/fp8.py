"""Weight-only fp8 for the frozen text encoders (same scheme as Solstice generate.py --text-encoder-dtype fp8):
float8_e4m3fn weights with one bf16 scale per row, dequantised to the activation dtype on use. Halves the
T5Gemma encoder from 5.2 GB (bf16) to 2.6 GB; sprites barely change (silhouette 0.970 vs fp32, against 0.994
for bf16, on 144 showcase sprites).

A pre-quantised encoder (FILE beside its config.json and tokenizer, in LAYOUT) loads with load_folder directly: no
upstream weights and no conversion at load."""

import json
from pathlib import Path

import torch

FILE = "model_fp8.safetensors"
LAYOUT = (
    "<module>.weight float8_e4m3fn [out, in] and <module>.weight_scale bfloat16 [out, 1] for every Linear and "
    "Embedding, weight = weight.float() * weight_scale; every other tensor as stored"
)


def _rows(weight):
    """The scale is rounded to bf16 before dividing, so the stored scale dequantises exactly."""
    fmax = torch.finfo(torch.float8_e4m3fn).max
    scale = (weight.float().abs().amax(1, keepdim=True) / fmax).clamp(min=1e-12).to(torch.bfloat16)
    return (weight.float() / scale.float()).clamp(-fmax, fmax).to(torch.float8_e4m3fn), scale


class Fp8Linear(torch.nn.Module):
    def __init__(self, linear, quantised=None):
        super().__init__()
        weight, scale = quantised or _rows(linear.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.bias = linear.bias

    def forward(self, x):
        bias = None if self.bias is None else self.bias.to(x.dtype)
        return torch.nn.functional.linear(x, self.weight8.to(x.dtype) * self.scale.to(x.dtype), bias)


class Fp8Embedding(torch.nn.Module):
    def __init__(self, embedding, quantised=None, dtype=torch.bfloat16):
        super().__init__()
        weight, scale = quantised or _rows(embedding.weight.data)
        self.register_buffer("weight8", weight)
        self.register_buffer("scale", scale)
        self.padding_idx, self.embedding_dim = embedding.padding_idx, embedding.embedding_dim
        self.num_embeddings = embedding.num_embeddings
        self.dtype = dtype  # the encoder's compute dtype

    @property
    def weight(self):
        return self.weight8

    def forward(self, ids):
        return self.weight8[ids].to(self.dtype) * self.scale[ids].to(self.dtype)


def to_fp8(module):
    """Swap every Linear and Embedding for its fp8 form. Call on the CPU, before moving to the GPU."""
    for parent in list(module.modules()):
        for name, child in list(parent.named_children()):
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, Fp8Linear(child))
            elif isinstance(child, torch.nn.Embedding):
                setattr(parent, name, Fp8Embedding(child))
    return module


def state(module):
    """A module's state dict in LAYOUT, as load() reads it (every Linear / Embedding weight quantised)."""
    out = dict(module.state_dict())
    for name, child in module.named_modules():
        if isinstance(child, (torch.nn.Linear, torch.nn.Embedding)):
            out[f"{name}.weight"], out[f"{name}.weight_scale"] = _rows(child.weight.data)
    return {k: v.contiguous() for k, v in out.items()}


def file(folder):
    """The pre-quantised encoder in a folder, or None."""
    path = Path(folder) / FILE if folder else None
    return path if path is not None and path.is_file() else None


def empty(build):
    """Run build() with every new parameter on the meta device (buffers stay real): no random init of weights."""
    register = torch.nn.Module.register_parameter

    def meta(self, name, param):
        register(self, name, None if param is None else torch.nn.Parameter(param.to("meta"), param.requires_grad))

    torch.nn.Module.register_parameter = meta
    try:
        return build()
    finally:
        torch.nn.Module.register_parameter = register


def load(module, path, dtype):
    """Fill a module built by empty() from a pre-quantised file: each Linear / Embedding with a <name>.weight_scale
    becomes its fp8 form, every other tensor loads cast to the compute dtype."""
    from safetensors.torch import load_file

    state = load_file(str(path))
    fp8 = set()
    for prefix, parent in list(module.named_modules()):
        for name, child in list(parent.named_children()):
            key = f"{prefix}.{name}" if prefix else name
            if f"{key}.weight_scale" not in state:
                continue
            quantised = state.pop(f"{key}.weight"), state.pop(f"{key}.weight_scale")
            if isinstance(child, torch.nn.Linear):
                setattr(parent, name, Fp8Linear(child, quantised))
            elif isinstance(child, torch.nn.Embedding):
                setattr(parent, name, Fp8Embedding(child, quantised, dtype))
            else:
                raise ValueError(f"{path}: {key} has fp8 weights but is a {type(child).__name__}")
            fp8 |= {f"{key}.weight8", f"{key}.scale"}
    state = {k: v.to(dtype) if v.is_floating_point() else v for k, v in state.items()}
    missing, unexpected = module.load_state_dict(state, strict=False, assign=True)
    missing = [k for k in missing if k not in fp8]
    if missing or unexpected or any(p.is_meta for p in module.parameters()):
        raise ValueError(f"{path} does not match the encoder: missing {missing[:3]}, unexpected {unexpected[:3]}")
    return module.eval().requires_grad_(False)


def chosen(folder, weight_dtype):
    """The pre-quantised file to load from `folder`: when fp8 is asked for, or when it is the folder's only weights."""
    path = file(folder)
    if path is None:
        return None
    full = any((Path(folder) / f).is_file() for f in ("model.safetensors", "model.safetensors.index.json"))
    return path if weight_dtype == "fp8" or not full else None


def load_folder(folder, dtype):
    """A pre-quantised T5Gemma-2b or Solstice Prism folder -> its encoder, computing in `dtype`."""
    from . import prism

    if prism.is_prism(folder):
        config = json.loads((Path(folder) / "config.json").read_text())
        model = empty(lambda: prism.Prism(config))
    else:
        from transformers import AutoConfig, T5GemmaEncoderModel

        config = AutoConfig.from_pretrained(folder, local_files_only=True)
        config.is_encoder_decoder = False
        model = empty(lambda: T5GemmaEncoderModel(config))
    return load(model, file(folder), dtype)
