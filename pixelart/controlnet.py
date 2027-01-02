"""ControlNet for Solstice: a small trained copy of the model's first layers reads a map of a sprite (edges, depth, pose...)
and adds what it finds to the frozen model. Written from Zhang, Rao and Agrawala, https://arxiv.org/abs/2302.05543, and the
same network as research/controlnet in github.com/thalismind/solstice-62m, which trains it.

  branch    copies of the 32x32 stem and the 16x16 encoder, with the map added to the stem's input
  links     1x1 convolutions that started training at zero; their 32x32, 16x16 and 8x8 features are added to the model's
            two skip connections and to the output of its core (SolsticeGenerator.forward's `control`)

Pixel Art ControlNet puts a ControlNet on the model spec; backend.Native builds the branch beside the model.
"""

import copy
from dataclasses import dataclass
from pathlib import Path

import torch
from safetensors import safe_open
from torch import nn

from .control_maps import KINDS, held
from .solstice import sinusoidal

FORMAT = "solstice-controlnet-v1"
# what the branch copies from the model (the adaLN map only exists in models with ada_rank)
COPIED = ("time_mlp", "pool_mlp", "pool_norm", "text_norm", "text_proj_outer", "stem_conv", "stem_blocks", "down_32",
          "ada_shared_outer", "outer_encoder", "down_16")
SUPPORTED = "Pixel Art Sampler, Item Set Sampler, Edit, Inpaint and NPC Crowd"
INPAINT_CHANNELS = 5


@dataclass(frozen=True, eq=False)  # compared by identity: the map is a tensor
class ControlNet:
    """One applied net: its file, its strength, its map [1 or B, channels, 32, 32] in 0..1, and the part of the drawing it
    works in (0 is pure noise, 1 the finished sprite)."""

    path: Path
    strength: float
    map: torch.Tensor
    start: float = 0.0
    end: float = 1.0


def keep_rest(controls):
    """The sampler hook of an inpaint net, which keeps every pixel outside its area, or None without one."""
    found = [c for c in controls if c.map.shape[1] == INPAINT_CHANNELS]
    return held(found[-1].map) if found else None


class Branch(nn.Module):
    """forward(map, model inputs) -> the 32x32, 16x16 and 8x8 features to add to the model."""

    def __init__(self, model, channels=3, hidden=32):
        """channels: of the map. hidden: of the small network that reads it."""
        super().__init__()
        for name in COPIED:
            if hasattr(model, name):
                setattr(self, name, copy.deepcopy(getattr(model, name)))
        stem, outer, core = self.stem_conv.out_channels, model.outer_dim, model.core_dim
        self.rope = copy.deepcopy(model.rope_16)
        self.read_map = nn.Sequential(nn.Conv2d(channels, hidden, 3, padding=1), nn.SiLU(), nn.Conv2d(hidden, stem, 1))
        self.link_32, self.link_16, self.link_8 = (nn.Conv2d(n, n, 1) for n in (stem, outer, core))

    def forward(self, control, x, t, pool, tokens, mask, sc=None):
        """The first half of SolsticeGenerator.forward, with the map read in after the first convolution. Turbo's
        guidance input is left out: the nets are trained on Regular, which has none."""
        if self.stem_conv.in_channels > x.shape[1]:
            x = torch.cat([x, torch.zeros_like(x) if sc is None else sc.to(x.dtype)], 1)
        mask = mask.clone()
        mask[:, 0] = True
        cond = self.time_mlp(sinusoidal(t).to(x.dtype))
        if hasattr(self, "pool_mlp"):
            cond = cond + self.pool_mlp(self.pool_norm(pool))
        text = self.text_proj_outer(self.text_norm(tokens))
        shared = self.ada_shared_outer(cond) if hasattr(self, "ada_shared_outer") else None
        h = self.stem_conv(x) + self.read_map(control)
        for block in self.stem_blocks:
            h = block(h, cond)
        z = self.down_32(h)
        size = z.shape
        z = z.flatten(2).transpose(1, 2)
        for block in self.outer_encoder:
            z = block(z, cond, self.rope, text, mask, shared)
        z = z.transpose(1, 2).reshape(size)
        return self.link_32(h), self.link_16(z), self.link_8(self.down_16(z))


def read_kind(path):
    """(the kind of map a ControlNet file was trained on, the model release it was trained for or None)."""
    name = Path(path).name
    try:
        with safe_open(str(path), framework="pt") as f:
            meta = f.metadata() or {}
    except Exception as e:  # safetensors raises its own error type for files it cannot read
        raise ValueError(f"{name} is not a readable safetensors file: {e}") from e
    if meta.get("format_version") != FORMAT:
        raise ValueError(f"{name} is not a Solstice ControlNet. Nets for Stable Diffusion, Flux and other models don't "
                         "fit; get one from https://huggingface.co/ThalisAI/solstice-62m-controlnet")
    if meta.get("kind") not in KINDS:
        raise ValueError(f"{name} doesn't name a kind of map this pack knows ({', '.join(KINDS)}): {meta.get('kind')!r}")
    return meta["kind"], (meta.get("base") or "").split(" ")[0] or None


def check_release(model_path, path, release):
    """Another release can have the same layer shapes, so its net would load and draw badly without an error."""
    with safe_open(str(model_path), framework="pt") as f:
        config = (f.metadata() or {}).get("config")
    if release and config and Path(config).stem != release:
        raise ValueError(f"{Path(path).name} was trained for Solstice {release}, but the model is {Path(config).stem}. "
                         f"Choose a {release} model in Pixel Art Model")


def load_branch(model, path):
    """The trained branch for `model`, on the CPU."""
    with safe_open(str(path), framework="pt") as f:
        state = {k: f.get_tensor(k) for k in f.keys()}
    hidden, channels = state["read_map.0.weight"].shape[:2] if "read_map.0.weight" in state else (32, 3)
    branch = Branch(model, channels, hidden)
    try:
        branch.load_state_dict(state)
    except RuntimeError as e:
        raise ValueError(f"{Path(path).name} doesn't fit this model: {e}") from e
    return branch.eval().requires_grad_(False)


class Controls:
    """The nets applied to one loaded model. features() runs them, each at its own strength; the model adds them up. at(t)
    picks the ones that work at that time."""

    def __init__(self, model, controls, device):
        self.nets = [(load_branch(model, c.path).to(device), c.map.to(device), c.strength) for c in controls]
        self.spans = [(c.start, c.end) for c in controls]
        self.working = (True,) * len(self.nets)

    def at(self, t):
        """Call before every forward. t: 1 is pure noise, 0 the finished sprite. Returns which nets work, for cuda_graph."""
        done = 1 - float(t) + 1e-6
        self.working = tuple(start <= done and (done < end or end >= 1) for start, end in self.spans)
        return self.working

    def features(self, x, t, pool, tokens, mask, sc=None):
        """For each working net, its 32x32, 16x16 and 8x8 features."""
        found = []
        for (branch, drawn, strength), working in zip(self.nets, self.working):
            if not working:
                continue
            if len(drawn) not in (1, len(x)):
                raise ValueError(f"The ControlNet has {len(drawn)} maps for a batch of {len(x)} sprites: give one map, or "
                                 "one for each sprite")
            found.append([v * strength for v in branch(drawn.to(x).expand(len(x), -1, -1, -1), x, t, pool, tokens, mask, sc)])
        return found
