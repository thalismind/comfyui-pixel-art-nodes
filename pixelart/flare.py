"""Pixel Art Flare: draw through the Solstice 62M Flare engine (github.com/thalismind/solstice-62m-flare).

The node sets Spec.flare; nodes._backend then builds a Flare backend instead of Native. Flare is an optional
dependency: without the solstice_flare package the node refuses (or, with if_unsupported = use standard sampler,
passes the model through unchanged) and the rest of the pack works as before.

Flare covers the d62-1211 Turbo and Guidance models on NVIDIA Blackwell and newer cards (compute capability 10.0
and up). It is not bit-identical to eager PyTorch: a fraction of a percent of pixels differ by a few levels.
"""

import importlib.util
import logging
from dataclasses import dataclass

import torch
from safetensors import safe_open

ERROR, FALLBACK = "error", "use standard sampler"
CHOICES = [ERROR, FALLBACK]
MIN_CAPABILITY = (10, 0)
INSTALL = "pip install git+https://github.com/thalismind/solstice-62m-flare"
log = logging.getLogger(__name__)


@dataclass(frozen=True)
class FlareOptions:
    """The Flare node's settings, kept on the model spec (frozen, so it takes part in the spec's equality)."""

    if_unsupported: str = ERROR


def installed():
    return importlib.util.find_spec("solstice_flare") is not None


def graphs_allowed():
    """False under the cudaMallocAsync allocator (ComfyUI's default), where capturing Flare's kernels fails."""
    return torch.cuda.get_allocator_backend() != "cudaMallocAsync"


def device_reason(device):
    """Why Flare cannot run on this device, or None."""
    device = torch.device(device)
    if device.type != "cuda":
        return "Flare needs an NVIDIA CUDA device"
    cap = torch.cuda.get_device_capability(device)
    if tuple(cap) < MIN_CAPABILITY:
        return (f"{torch.cuda.get_device_name(device)} has compute capability {cap[0]}.{cap[1]}; Flare needs a "
                f"Blackwell card or newer ({MIN_CAPABILITY[0]}.{MIN_CAPABILITY[1]} and up)")
    return None


def model_reason(spec):
    """Why Flare cannot draw this model, from the spec alone, or None."""
    if spec.path.suffix == ".onnx":
        return "Flare draws native safetensors checkpoints, not ONNX graphs; choose the safetensors file"
    if spec.family != "Solstice":
        return "Flare covers Solstice checkpoints, not Nyx"
    if spec.head is not None:
        return ("Flare does not cover heads (Pixel Art Head Loader); the Head Sampler draws with the standard "
                "sampler")
    if spec.controls:
        return "Flare does not cover ControlNets (Pixel Art ControlNet)"
    try:
        with safe_open(str(spec.path), framework="pt") as f:
            meta = f.metadata() or {}
    except (OSError, RuntimeError, ValueError):
        return None  # unreadable here; the sampler reports it when it loads the file
    if meta.get("guidance_distilled") != "true":
        return ("Flare covers the Turbo and Guidance models, not the Regular model (self-conditioning and "
                "guidance pairs); choose a Turbo or Guidance checkpoint")
    return None


def node_reason(spec, device):
    """Everything the Flare node can check before a draw: the model, the package and the card."""
    reason = model_reason(spec)
    if reason:
        return reason
    if not installed():
        return f"the solstice_flare package is not installed ({INSTALL})"
    return device_reason(device)


def refuse(options, reason):
    """Raise for if_unsupported = error; otherwise log and return (the caller uses the standard sampler)."""
    if options.if_unsupported == ERROR:
        raise ValueError(f"Pixel Art Flare: {reason}. Set its if_unsupported option to '{FALLBACK}' to draw with "
                         "the standard sampler instead.")
    log.warning("Pixel Art Flare: %s; drawing with the standard sampler", reason)


class Flare:
    """The Native model, LoRAs merged, wrapped in a solstice_flare Engine; same interface as Native.

    eager(what) is the way out for draws that patch the model's attention modules (reference attention, item set
    sharing): the engine runs its own kernels and would ignore the patches, so these get the merged Native model
    (if_unsupported = use standard sampler) or an error."""

    cuda_graph = False  # the engine captures its own graphs; the samplers' cuda_graph switch is ignored

    def __init__(self, native, options):
        from solstice_flare import Engine

        reason = device_reason(native.device)
        if reason:
            raise ValueError(reason)
        self.native, self.options, self.warned = native, options, set()
        # Flare's Triton kernels cannot be captured into CUDA graphs under the cudaMallocAsync allocator, which
        # ComfyUI turns on by default; there the engine runs its kernels without graphs (still faster than eager
        # PyTorch, slower than with graphs). ComfyUI's --disable-cuda-malloc flag brings the graphs back.
        self.graphs = graphs_allowed()
        if not self.graphs:
            log.warning("Pixel Art Flare: ComfyUI is using the cudaMallocAsync allocator, under which Flare cannot "
                        "capture CUDA graphs; drawing with Flare's kernels without graphs. Start ComfyUI with "
                        "--disable-cuda-malloc for full speed.")
        # after the LoRA merge: the engine pre-casts the weights
        self.engine = Engine(native.model, steps=native.steps, graphs=self.graphs)
        self.device, self.family, self.model = native.device, native.family, native.model
        self.guided, self.self_cond = native.guided, native.self_cond
        self.steps, self.sampler = native.steps, native.sampler

    def call(self, x, t, condition, guidance, sc=None):
        if tuple(x.shape[-2:]) != (32, 32):  # the engine is built for 32 px sprites
            return self.eager(f"{x.shape[-1]}x{x.shape[-2]} canvases").call(x, t, condition, guidance, sc)
        return self.engine.call(x, t, condition, guidance, sc)

    def eager(self, what):
        if what not in self.warned:  # once per backend, not at every step
            refuse(self.options, f"Flare does not cover {what}")
            self.warned.add(what)
        return self.native


def eager(backend, what):
    """`backend`, or its Native model when it is a Flare backend and the draw needs `what` (see Flare.eager)."""
    return backend.eager(what) if isinstance(backend, Flare) else backend


def build(spec, device, core_loops, cuda_graph, native_cls):
    """The backend for a spec with flare set: Flare, or a Native model when Flare cannot draw it and
    if_unsupported = use standard sampler. Called by nodes._backend, which caches the result on the spec."""
    options = spec.flare
    reason = node_reason(spec, device)
    if not reason and core_loops:
        reason = "Flare runs the trained core loop count; set core_loops to 0"
    if reason:
        refuse(options, reason)
        return native_cls(spec.family, spec.path, device, spec.adapters, core_loops,
                          cuda_graph=cuda_graph, controls=spec.controls)
    native = native_cls(spec.family, spec.path, device, spec.adapters)
    if not native.guided:
        refuse(options, "Flare covers the Turbo and Guidance models, not the Regular model")
        return native
    from solstice_flare import unsupported

    reason = unsupported(native.model, native.device)
    if reason:
        refuse(options, f"Flare does not cover this checkpoint ({reason})")
        return native
    return Flare(native, options)
