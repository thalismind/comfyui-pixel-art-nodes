"""Solstice Prism: small distilled stand-ins for the T5Gemma-2b encoder Solstice reads. SOURCES also lists the
pre-quantised fp8 encoders (T5Gemma-2b and both Prism sizes), which download the same way.

Same tokenizer, inputs and [64, 2304] output as T5Gemma-2b, so the rest of a Solstice graph is unchanged. This
module re-implements the published forward pass (modeling_solstice_prism.py at the pinned revisions below) so the
weights load without ``trust_remote_code``.

Licensing: modeling_solstice_prism.py is ThalisAI's own code, so this re-implementation is licensed with the rest
of the pack under Apache-2.0 (LICENSE). Only the Prism weights are Gemma Model Derivatives under the Gemma Terms of
Use; they are not part of this pack and are downloaded with their terms beside them. See NOTICE.
"""

import json
from pathlib import Path

import torch
import torch.nn.functional as F

# Pinned upstream revisions (see NOTICE); downloads never float to a newer commit.
SOURCES = {
    "Solstice Prism 60M": ("ThalisAI/solstice-prism-60m-t5gemma2b", "c1ad9921a0ed90121b46286a9a2f3e2146623a1d"),
    "Solstice Prism 140M": ("ThalisAI/solstice-prism-140m-t5gemma2b", "e8585ad1cb622b4b837fdb24aa766e95830cd69a"),
    # pre-quantised fp8 encoders (model_fp8.safetensors, loaded by fp8.load_folder)
    "Solstice T5Gemma-2b fp8": ("ThalisAI/solstice-t5gemma-2b-encoder-fp8", "d2dee676834f70f443647ce7444cc81828431115"),
    "Solstice Prism 60M fp8": ("ThalisAI/solstice-prism-60m-t5gemma2b-fp8", "d580c1ec8082eb105eac60960dfbe0cda72e0d57"),
    "Solstice Prism 140M fp8": ("ThalisAI/solstice-prism-140m-t5gemma2b-fp8", "5d2ca5a133ae42b78a6d4bdc43eb8e6407d487ac"),
}
# Everything the encoder needs, plus the Gemma terms that must travel with the weights. No ONNX, no remote code.
FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "tokenizer.model",
    "NOTICE",
    "GEMMA_TERMS.md",
    "GEMMA_PROHIBITED_USE_POLICY.md",
    "model.safetensors",
)
# The fp8 repos: the same files with model_fp8.safetensors as the weights (T5Gemma also has special_tokens_map.json).
FP8_FILES = FILES[:-1] + ("model_fp8.safetensors",)
T5GEMMA_FP8_FILES = FILES[:4] + ("special_tokens_map.json",) + FILES[4:-1] + ("model_fp8.safetensors",)
MODEL_TYPE = "solstice_prism"


def files(name):
    """The files a named encoder downloads; the weights come last."""
    if name == "Solstice T5Gemma-2b fp8":
        return T5GEMMA_FP8_FILES
    return FP8_FILES if name.endswith(" fp8") else FILES


def is_prism(source):
    """True for a local directory whose config.json is a Solstice Prism."""
    if not source:
        return False
    config = Path(source) / "config.json"
    try:
        return json.loads(config.read_text()).get("model_type") == MODEL_TYPE
    except (OSError, ValueError):
        return False


def folder(name, roots):
    """Where a named Prism lives under models/text_encoders: <root>/<repo name>."""
    repo, _ = SOURCES[name]
    return [Path(root) / repo.split("/")[1] for root in roots]


def complete(path, wanted=FILES):
    return all((Path(path) / f).is_file() for f in wanted)


def resolve(name, roots, allow_download=False, progress=lambda done, total: None, check=lambda: None):
    """Return the local directory of a named Prism, downloading the pinned revision when allowed."""
    targets = folder(name, roots)
    wanted = files(name)
    for path in targets:
        if complete(path, wanted):
            return path
    repo, revision = SOURCES[name]
    if not allow_download:
        raise FileNotFoundError(
            f"{name} is not installed. Enable allow_download, or put the files of {repo} "
            f"({', '.join(wanted)}) in {targets[0]}"
        )
    from .download import download

    dest = targets[0]
    for f in wanted:  # the weights come last, so a folder is never complete without them
        quiet = f != wanted[-1]
        download(repo, revision, f, dest / f, (lambda d, t: None) if quiet else progress, check)
    return dest


class Head(torch.nn.Module):
    """Linear projection to the teacher's width plus a GELU MLP branch."""

    def __init__(self, width, out_dim, hidden):
        super().__init__()
        self.lin = torch.nn.Linear(width, out_dim)
        self.up = torch.nn.Linear(width, hidden)
        self.down = torch.nn.Linear(hidden, out_dim)

    def forward(self, h):
        return self.lin(h) + self.down(F.gelu(self.up(h)))


class Prism(torch.nn.Module):
    """T5Gemma encoder body with a pruned vocabulary table, a projection head to 2304 and a Gemma-id remap."""

    def __init__(self, config):
        super().__init__()
        from transformers import T5GemmaConfig, T5GemmaEncoderModel

        self.config = config
        tc = T5GemmaConfig(**config["t5gemma"])
        tc.is_encoder_decoder = False
        tc._attn_implementation = "eager"  # T5Gemma's encoder supports eager attention only
        tc.encoder._attn_implementation = "eager"
        width = tc.encoder.hidden_size
        tc.encoder.vocab_size = config["table_rows"]  # build the pruned table directly, not the 256k one
        self.body = T5GemmaEncoderModel(tc)
        self.body.set_input_embeddings(torch.nn.Embedding(config["table_rows"], width, padding_idx=0))
        self.head = Head(width, config["out_dim"], config["head_hidden"])
        # Gemma id -> row of the pruned table; ids outside the table map to the <unk> row
        self.register_buffer("remap", torch.zeros(config["vocab_size"], dtype=torch.long))

    @classmethod
    def from_pretrained(cls, path, dtype=torch.float32):
        from safetensors.torch import load_file

        path = Path(path)
        model = cls(json.loads((path / "config.json").read_text()))
        model.load_state_dict(load_file(str(path / "model.safetensors")), strict=True)
        return model.to(dtype).eval().requires_grad_(False)

    def forward(self, input_ids, attention_mask=None):
        """Token ids and mask -> (tokens [B, L, 2304] with padding zeroed, pool [B, 2304] masked mean), float32."""
        if attention_mask is None:
            attention_mask = torch.ones_like(input_ids)
        mask = attention_mask.bool()
        h = self.body(
            input_ids=self.remap[input_ids], attention_mask=attention_mask.long()
        ).last_hidden_state
        h = torch.where(mask[..., None], self.head(h).float(), 0.0)
        pool = h.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
        return h, pool
