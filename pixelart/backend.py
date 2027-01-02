"""Backends share a small velocity interface; no global model or RNG state."""

import json
from pathlib import Path

import numpy as np
import torch
from safetensors import safe_open
from safetensors.torch import load_file

from .controlnet import Controls
from .fp8 import load_generator_state
from .nyx import NyxRGBAHourglassDiT
from .solstice import SolsticeGenerator

ROOT = Path(__file__).parent
CATALOG = json.loads((ROOT / "catalog.json").read_text())

# Solstice 62M 1.0 (d62-1224). Both distillation chains are published in the model repository, but only the
# recommended one is listed in the model picker (and in the model card and the README): 20/8/4/2. This tuple alone
# decides which few-step students the picker lists, so going back to the beta's 10/5/2 ladder is a one-line change
# (the commented line). The 2-step file is student-2-step.safetensors either way.
RECOMMENDED_CHAIN_1224 = ("student-8-step", "student-4-step", "student-2-step")
# RECOMMENDED_CHAIN_1224 = ("student-10-step", "student-5-step", "student-2-step")
RELEASE_1224 = "d62-1224"
ONNX_PRECISIONS = ("fp32", "bf16", "bf16w", "int8_dynamic")


def release_1224_entries(chain=RECOMMENDED_CHAIN_1224):
    """Catalog entries ({release path: [steps, sampler]}) for d62-1224: Regular (30 Heun), Guidance 40-step, Turbo
    20-step and the recommended chain's students, as safetensors and as the four ONNX precisions."""
    variants = {"teacher": [30, "heun"], "guidance-40-step": [40, "euler"], "student-20-step": [20, "euler"]}
    variants.update({name: [int(name.split("-")[1]), "euler"] for name in chain})
    entries = {}
    for name, defaults in variants.items():
        entries[f"pytorch/{RELEASE_1224}/{name}.safetensors"] = list(defaults)
        for precision in ONNX_PRECISIONS:
            entries[f"onnx/{RELEASE_1224}/{name}/{precision}.onnx"] = list(defaults)
    return entries


# Reduced-precision copies of the native files that the model repository publishes beside them, as
# pytorch/<release>/<precision>/<variant>.safetensors with the fp32 file's name: bf16 (same steps and solver, cast to
# fp32 when loaded, bf16 autocast on CUDA as for every native file) and weight-only fp8 (dequantised to fp32 on load,
# see fp8.load_generator_state). The picker lists them as "safetensors bf16" / "safetensors fp8".
SAFETENSORS_PRECISIONS = {RELEASE_1224: ("bf16", "fp8"), "d62-1211": ("bf16",)}


def precision_entries(catalog, precisions=SAFETENSORS_PRECISIONS):
    """Catalog entries for the published bf16 / fp8 copies of every listed fp32 safetensors file, with its defaults."""
    entries = {}
    for path, defaults in catalog.items():
        kind, release, *rest = path.split("/")
        if kind == "pytorch" and len(rest) == 1:
            for precision in precisions.get(release, ()):
                entries[f"pytorch/{release}/{precision}/{rest[0]}"] = list(defaults)
    return entries


CATALOG.update(release_1224_entries())
CATALOG.update(precision_entries(CATALOG))


def set_core_loops(model, loops):
    """Run a looped Solstice core ``loops`` times instead of its trained count.

    Each pass adds its learned loop embedding to the conditioning; passes past
    the trained count reuse the last one, so the extra passes refine like the
    final trained pass. Fewer passes use the first ``loops`` embeddings.
    """
    if model.loop_emb is None:
        raise ValueError(
            "core_loops needs a looped-core checkpoint (l62 and later); set it to 0 for this model"
        )
    weight = model.loop_emb.weight.detach()
    index = torch.arange(loops).clamp(max=len(weight) - 1)
    model.loop_emb = torch.nn.Embedding.from_pretrained(weight[index].clone())
    model.core_loops = loops


class Native:
    """A native safetensors generator. cuda_graph=True replays each forward from a CUDA graph captured on first use
    (one per input shape set; the teacher's first step, without a self-conditioning input, gets its own). The output
    is identical to eager mode. One eager forward is mostly kernel launch overhead (about 66 ms of CPU time against
    under 9 ms on the GPU for a Solstice student on an RTX PRO 5000), so graphs make a sprite about 6 to 8x faster.
    Capture costs a few extra forwards and some GPU memory per shape, once per run."""

    controls = None  # controlnet.Controls when the spec has ControlNets

    def __init__(self, family, path, device, adapters=(), loops=0, cuda_graph=False, controls=()):
        self.device = torch.device(device)
        if cuda_graph and self.device.type != "cuda":
            raise ValueError("cuda_graph needs a CUDA device")
        self.cuda_graph = cuda_graph
        self.graphs = {}
        self.use_bf16 = (
            family == "Solstice"
            and self.device.type == "cuda"
            and torch.cuda.is_bf16_supported()
        )
        self.guided = self.self_cond = False
        self.steps, self.sampler = 30, "heun"
        self.family = family
        if family == "Nyx":
            model = NyxRGBAHourglassDiT()
        else:
            with safe_open(str(path), framework="pt") as f:
                meta = f.metadata() or {}
            configs = {
                "configs/s80-1201.json": "s-s80-1201.json",
                "config.json": "s-config.json",
                "configs/d62-1211.json": "s-d62-1211.json",
                "configs/d62-1224.json": "s-d62-1224.json",  # same architecture as d62-1211
                "configs/l62-1204.json": "s-l62-1204.json",
                # l62-1204 files published before cce94bc name the config by its averaged checkpoints
                "configs/l62-1204-avg230-236-244.json": "s-l62-1204.json",
            }
            config = json.loads(
                (
                    ROOT
                    / "configs"
                    / configs[meta.get("config", "configs/s80-1201.json")]
                ).read_text()
            )
            self.guided = meta.get("guidance_distilled") == "true"
            model = SolsticeGenerator(
                **dict(config["constructor"], guidance=self.guided)
            )
            self.self_cond = model.self_cond and not self.guided
            # the l62 guidance model stores sampling_steps 0; its catalog entry has the trained count
            self.steps = int(
                meta.get("sampling_steps", config["sampling"]["teacher_steps"])
            ) or next(
                (CATALOG[k] for k in ("/".join(Path(path).parts[-n:]) for n in (4, 3)) if k in CATALOG), [40]
            )[0]
            self.sampler = (
                "euler"
                if self.guided
                else meta.get("sampler", config["sampling"].get("solver", "euler"))
            )
        state = load_file(str(path)) if family == "Nyx" else load_generator_state(path, meta)
        model.load_state_dict(state, strict=True)
        for adapter, strength in adapters:
            merge(model, adapter, strength)
        if loops:
            set_core_loops(model, loops)
        self.model = model.eval().requires_grad_(False).to(device)
        if controls:
            self.controls = Controls(self.model, controls, device)

    def _forward(self, x, tt, pool, tokens, mask, w, sc, ropes=None):
        if self.family == "Nyx":
            return self.model(x, tt, pool, tokens, mask)
        with torch.autocast("cuda", torch.bfloat16, enabled=self.use_bf16):
            control = None if self.controls is None else self.controls.features(x, tt, pool, tokens, mask, sc)
            return self.model(x, tt, pool, tokens, mask, w, sc=sc, ropes=ropes, control=control).float()

    def call(self, x, t, condition, guidance, sc=None, ropes=None):
        """ropes: position encodings for a canvas that isn't 32 px (large.py); such a call is never captured."""
        tokens, mask, pool = condition
        tt = x.new_full((x.shape[0],), t)  # one per row, as in generate.py, so batches work
        w = x.new_full((x.shape[0],), guidance) if self.guided and self.family != "Nyx" else None
        working = None if self.controls is None else self.controls.at(t)
        if not self.cuda_graph or ropes is not None:
            return self._forward(x, tt, pool, tokens, mask, w, sc, ropes)
        inputs = [x, tt, pool, tokens, mask, w, sc]
        key = (working, *(None if v is None else (tuple(v.shape), v.dtype) for v in inputs))
        if key not in self.graphs:
            static = [None if v is None else v.detach().clone().contiguous() for v in inputs]
            stream = torch.cuda.Stream(self.device)
            stream.wait_stream(torch.cuda.current_stream(self.device))
            with torch.cuda.stream(stream):  # warm up off the default stream, as capture requires
                for _ in range(2):
                    self._forward(*static)
            torch.cuda.current_stream(self.device).wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = self._forward(*static)
            self.graphs[key] = (graph, static, out)
        graph, static, out = self.graphs[key]
        for dst, src in zip(static, inputs):
            if dst is not None:
                dst.copy_(src)
        graph.replay()
        return out.clone()  # the next replay overwrites `out`; Heun and CFG keep earlier velocities


@torch.no_grad()
def merge(model, path, strength):
    """Merge only into a private native model. Validate every key, even at zero."""
    with safe_open(str(path), framework="pt") as f:
        meta = f.metadata() or {}
        targets = {}
        for key in f.keys():
            for suffix, side in [
                (".A", "A"),
                (".B", "B"),
                (".lora_A.weight", "A"),
                (".lora_B.weight", "B"),
            ]:
                if key.endswith(suffix):
                    pair = targets.setdefault(key[: -len(suffix)], {})
                    if side in pair:
                        raise ValueError(f"Duplicate LoRA factor: {key}")
                    pair[side] = key
                    break
            else:
                raise ValueError(f"Unknown LoRA key: {key}")
        if not targets:
            raise ValueError("Empty LoRA")
        modules = dict(model.named_modules())
        for name, pair in targets.items():
            layer = modules.get(name)
            if not isinstance(layer, torch.nn.Linear) or set(pair) != {"A", "B"}:
                raise ValueError(f"Incompatible LoRA target: {name}")
            a, b = (f.get_tensor(pair[k]).float() for k in "AB")
            if (
                a.ndim != 2
                or b.shape != (layer.out_features, a.shape[0])
                or a.shape[1] != layer.in_features
                or not a.shape[0]
            ):
                raise ValueError(f"Incompatible LoRA shapes: {name}")
            layer.weight.addmm_(
                b,
                a,
                beta=1,
                alpha=strength * float(meta.get("alpha", a.shape[0])) / a.shape[0],
            )


BF16_WARNING = "BF16 compute requires CUDA ONNX Runtime. On CPU choose fp32, int8_dynamic, or bf16w (FP32 compute)."


CUDA_EP_HINT = (
    "If ONNX Runtime's log above says CUDAExecutionProvider failed to load, the installed onnxruntime-gpu was built "
    "for other CUDA or cuDNN versions (the log names the ones it needs): install the onnxruntime-gpu build for your "
    "PyTorch's CUDA version, or choose int8_dynamic, which runs on the CPU."
)


class Graph:
    def __init__(self, path, device):
        import onnxruntime as ort

        path = Path(path)
        precision = path.stem
        cuda = device.type == "cuda" and precision != "int8_dynamic"
        if precision == "bf16" and not cuda:
            raise ValueError(BF16_WARNING)
        provider = "CUDAExecutionProvider" if cuda else "CPUExecutionProvider"
        if provider not in ort.get_available_providers():
            raise RuntimeError(f"Install an ONNX Runtime build with {provider}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = min(4, torch.get_num_threads())
        try:
            self.session = ort.InferenceSession(
                str(path), sess_options=opts, providers=[provider]
            )
        except Exception as e:
            # A CUDA provider that fails to load falls back to the CPU, where bf16 graphs have no kernels
            if cuda:
                raise RuntimeError(
                    f"ONNX Runtime could not open {path.name} with CUDAExecutionProvider: {e}. {CUDA_EP_HINT}"
                ) from e
            raise
        if self.session.get_providers()[0] != provider:
            raise RuntimeError(f"ONNX Runtime failed to initialize {provider}." + (f" {CUDA_EP_HINT}" if cuda else ""))
        names = {i.name for i in self.session.get_inputs()}
        self.device = torch.device("cpu")  # host-side sampler passes numpy arrays
        self.guided, self.self_cond = "w" in names, "sc" in names
        key = "onnx/" + "/".join(path.parts[-3:])
        if key in CATALOG:
            self.steps, self.sampler = CATALOG[key]
        elif self.self_cond and not self.guided:
            self.steps, self.sampler = 30, "heun"  # r80 teacher export
        else:
            raise ValueError(
                "Keep ONNX release/variant/precision.onnx directory names intact"
            )

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        feed = dict(
            x=x.numpy(),
            t=np.array([t], np.float32),
            pool=pool.numpy(),
            tokens=tokens.numpy(),
            mask=mask.numpy(),
        )
        if self.guided:
            feed["w"] = np.array([guidance], np.float32)
        if self.self_cond:
            feed["sc"] = (torch.zeros_like(x) if sc is None else sc).numpy()
        return torch.from_numpy(self.session.run(None, feed)[0])
