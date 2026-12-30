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
import logging
import shutil
from pathlib import Path

import torch
import torch.nn.functional as F
from huggingface_hub.errors import HfHubHTTPError

log = logging.getLogger(__name__)

# Pinned upstream revisions (see NOTICE); downloads never float to a newer commit.
SOURCES = {
    "Solstice Prism 60M": ("ThalisAI/solstice-prism-60m-t5gemma2b", "6a290b0490f7b3dfd824d860019b177c57fa646a"),
    "Solstice Prism 140M": ("ThalisAI/solstice-prism-140m-t5gemma2b", "d65f573553f0fd1a320fa0ce66d54e41c07b2a8b"),
    # pre-quantised fp8 encoders (model_fp8.safetensors, loaded by fp8.load_folder)
    "Solstice T5Gemma-2b fp8": ("ThalisAI/solstice-t5gemma-2b-encoder-fp8", "d2dee676834f70f443647ce7444cc81828431115"),
    "Solstice Prism 60M fp8": ("ThalisAI/solstice-prism-60m-t5gemma2b-fp8", "294a867649743b828ba807c3229eace391e45d42"),
    "Solstice Prism 140M fp8": ("ThalisAI/solstice-prism-140m-t5gemma2b-fp8", "6a17d5326aea41e73896b578335cdda66709f12c"),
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
# SHA-256 of the weights in earlier releases of the same repositories. The folder name did not change between releases,
# so an install from before an update still holds one of these; resolve() replaces only these exact files.
SUPERSEDED = {
    "638911dd81acf463bbd7298d58b7f310755985197eb7f763ae785eb242652a31",  # 60M, 2026-12-09
    "deb2837eb97a004c48092205d5eb28d9630b173ad2bb7ecb6fbd682ab9253702",  # 60M, 2026-12-11
    "42340e92c7aa83adcff53f4c30712d21963117e6f688f4f94f9ec30869256054",  # 140M, 2026-12-09
    "66536de655cc4ba13a7172cce884754fa5aa8465d4642d4153fe1e9f57037e7d",  # 140M, 2026-12-11
    "956ff5ffb2f68a297590615dcaed4425e2bdcb359398a94e0e8ddebbb413b71d",  # 60M fp8, 2026-12-15
    "026e4bafa7fb81630c87c50d38325a44fa3d3389a6e1a08fdfe37f71e9ddc7ae",  # 140M fp8, 2026-12-15
}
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


def superseded(weights):
    """True when the weights file is one of our earlier releases (hashed once, then cached by size and time)."""
    from .a1111 import file_sha256

    return file_sha256(weights) in SUPERSEDED


def update(name, path, wanted, allow_download, progress, check):
    """Replace an earlier release in ``path`` with the pinned one. If that is not possible, warn and keep the old files."""
    repo, revision = SOURCES[name]
    old = f"{name} in {path} is an earlier release and draws some subjects and LoRAs wrong"
    if not allow_download:
        log.warning("%s. Turn on allow_download to update it, or replace the folder with the files of %s", old, repo)
        return
    from .download import download

    log.warning("%s; downloading the current release", old)
    staged = path / ".update"
    try:
        for f in wanted:
            quiet = f != wanted[-1]
            download(repo, revision, f, staged / f, (lambda d, t: None) if quiet else progress, check)
        for f in wanted:  # every file is here and checked: swap them in, the weights last
            (staged / f).replace(path / f)
    except (OSError, HfHubHTTPError) as e:  # offline, no space, read-only folder
        log.warning("%s was not updated (%s); using the earlier release", name, e)
        return
    shutil.rmtree(staged, ignore_errors=True)


def resolve(name, roots, allow_download=False, progress=lambda done, total: None, check=lambda: None):
    """Return the local directory of a named Prism, downloading the pinned revision when allowed."""
    targets = folder(name, roots)
    wanted = files(name)
    for path in targets:
        if complete(path, wanted):
            if superseded(path / wanted[-1]):
                update(name, path, wanted, allow_download, progress, check)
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
