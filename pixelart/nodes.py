from dataclasses import dataclass, field, replace
import weakref
from pathlib import Path

import folder_paths
import torch
from PIL import Image

from .backend import BF16_WARNING, Graph, Native
from .blend import blend as blend_conditions
from .clip import ClipEncode, ClipLoader
from .controlnet import SUPPORTED, keep_rest
from . import flare as fl
from .flare import FlareOptions
from .sampling import NATIVE, native, native_solver, sample, sampler_names, scheduler_names
from . import regular_sampling as regular
from . import grid
from . import guides as gd
from . import palette as pal
from .tileset import MODES

FOLDER = "pixel_art"
folder_paths.add_model_folder_path(FOLDER, str(Path(folder_paths.models_dir) / FOLDER))


@dataclass(frozen=True)
class Spec:
    family: str
    path: Path
    adapters: tuple = ()
    # (head file path, head kind) from Pixel Art Head Loader, or None. Only Pixel Art Head Sampler draws with a head.
    head: tuple = None
    # FlareOptions from Pixel Art Flare, or None. Set, the samplers draw through the Flare engine (see flare.py).
    flare: FlareOptions = None
    # controlnet.ControlNet entries from Pixel Art ControlNet, in the order they are applied.
    controls: tuple = ()
    # The generator built from this spec, kept for the spec's lifetime. ComfyUI caches the loader and LoRA nodes'
    # outputs, so the sampler gets this same object back while their inputs are unchanged: a new seed or prompt
    # reuses the loaded model (and, with cuda_graph, its captured graphs) instead of reading and building it again,
    # which is most of a Turbo run's cost beyond sampling. Comfy frees it with the node cache. replace() starts empty.
    loaded: dict = field(default_factory=dict, init=False, repr=False, compare=False)


class Loader:
    CATEGORY = "Pixel Art"
    FUNCTION = "load"
    RETURN_TYPES = ("PIXEL_MODEL",)

    @classmethod
    def INPUT_TYPES(cls):
        names = [
            n
            for n in folder_paths.get_filename_list(FOLDER)
            if n.endswith((".safetensors", ".onnx"))
        ]
        return {
            "required": {
                "family": (["Solstice", "Nyx"],),
                "checkpoint": (names, {"tooltip": BF16_WARNING}),
            }
        }

    DESCRIPTION = BF16_WARNING

    @classmethod
    def VALIDATE_INPUTS(cls, checkpoint):
        if Path(checkpoint).name == "bf16.onnx":
            from comfy import model_management as mm

            if mm.get_torch_device().type != "cuda":
                return BF16_WARNING
        return True

    def load(self, family, checkpoint):
        path = Path(folder_paths.get_full_path_or_raise(FOLDER, checkpoint))
        if family == "Nyx" and path.suffix != ".safetensors":
            raise ValueError("Select the Nyx safetensors checkpoint")
        return (Spec(family, path),)


class Adapter:
    CATEGORY = "Pixel Art"
    FUNCTION = "apply"
    RETURN_TYPES = ("PIXEL_MODEL",)
    DESCRIPTION = (
        "Apply a LoRA to a native safetensors model of the release it was trained for. "
        "LoRAs trained on the Regular model also work on the Turbo models; "
        "the effect can be stronger there, so lower the strength if it overshoots."
    )

    @classmethod
    def INPUT_TYPES(cls):
        names = [
            n
            for n in folder_paths.get_filename_list("loras")
            if n.endswith(".safetensors")
        ]
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "adapter": (names,),
                "strength": ("FLOAT", {"default": 1.0, "min": -8.0, "max": 8.0}),
            }
        }

    def apply(self, model, adapter, strength):
        if model.path.suffix == ".onnx":
            raise ValueError("LoRAs require native safetensors, not baked ONNX graphs")
        patch = folder_paths.get_full_path_or_raise("loras", adapter), strength
        return (replace(model, adapters=(*model.adapters, patch)),)


class FlareNode:
    CATEGORY = "Pixel Art"
    FUNCTION = "apply"
    RETURN_TYPES = ("PIXEL_MODEL",)
    DESCRIPTION = (
        "Draw with the Solstice 62M Flare engine: every sampler that takes this model runs its steps through Flare's "
        "fused kernels and CUDA graphs, several times faster at batch 1 than the samplers' cuda_graph switch, which "
        "is ignored while Flare is on. Needs the solstice_flare package (" + fl.INSTALL + "), an NVIDIA Blackwell "
        "or newer card, and a d62-1211 Turbo or Guidance model. Place it anywhere in the model chain, before or "
        "after LoRA nodes: LoRAs are merged before the engine is built. Sprites are close to the standard "
        "sampler's, not bit-identical."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "if_unsupported": (
                    fl.CHOICES,
                    {
                        "default": fl.ERROR,
                        "tooltip": "What to do when Flare cannot draw this model, card or sampler setting (ONNX, "
                        "Nyx, the Regular model, core_loops, heads, reference attention, cards before Blackwell, "
                        "the package missing): stop with the reason, or draw with the standard sampler.",
                    },
                ),
            }
        }

    def apply(self, model, if_unsupported):
        from comfy import model_management as mm

        options = FlareOptions(if_unsupported)
        reason = fl.node_reason(model, mm.get_torch_device())
        if reason:
            fl.refuse(options, reason)
            return (replace(model, flare=None),)
        return (replace(model, flare=options),)


DEFAULT_ENCODER = "Solstice Prism 60M"   # ungated: downloads without a Hugging Face login


class Encode:
    CATEGORY = "Pixel Art"
    FUNCTION = "encode"
    RETURN_TYPES = ("PIXEL_CONDITION",)

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "prompt": ("STRING", {"multiline": True}),
                "encoder_path": (
                    "STRING",
                    {
                        "default": "",
                        "tooltip": "Empty for the default encoder (Solstice: Solstice Prism 60M, ungated, downloads "
                        "on first use; google/t5gemma-2b-2b-ul2 is gated and needs a Hugging Face login). For "
                        "Solstice also: Solstice Prism 60M, "
                        "Solstice Prism 140M, the fp8 encoders Solstice T5Gemma-2b fp8, Solstice Prism 60M fp8 "
                        "and Solstice Prism 140M fp8 (or their repo ids), or a local Prism or fp8 folder.",
                    },
                ),
                "allow_download": ("BOOLEAN", {"default": True}),
            },
            "optional": {"weight_dtype": (["default", "fp8"], {"default": "default"})},
        }

    @torch.inference_mode()
    def encode(self, model, prompt, encoder_path="", allow_download=True, weight_dtype="default"):
        from comfy import model_management as mm

        device = mm.text_encoder_device()
        pinned = False
        if model.family == "Solstice":
            from . import prism
            from .t5 import PrismEncoder, TextEncoder

            name = next(
                (n for n, (repo, _) in prism.SOURCES.items() if (encoder_path or DEFAULT_ENCODER) in (n, repo)),
                None,
            )
            if name:  # a Prism, or a pre-quantised fp8 encoder: its pinned download folder
                encoder_path = str(prism.resolve(
                    name, folder_paths.get_folder_paths("text_encoders"), allow_download
                ))
            if prism.is_prism(encoder_path):
                encoder = PrismEncoder(encoder_path, device, weight_dtype)
                pinned = regular.pinned_prism(name, encoder_path, weight_dtype)
            else:
                encoder = TextEncoder(
                    encoder_path or "google/t5gemma-2b-2b-ul2", device, not allow_download, weight_dtype
                )
            cond = encoder.encode(prompt)
        else:
            from .siglip import SiglipTextEncoder, wrap_prompt, SIGLIP_MODEL_NAME

            encoder = SiglipTextEncoder(
                encoder_path or SIGLIP_MODEL_NAME,
                device,
                local_files_only=not allow_download,
            )
            batch = encoder.encode([wrap_prompt(prompt), ""])
            cond = [
                tuple(v[i : i + 1] for v in (batch.tokens, batch.mask, batch.pool))
                for i in range(2)
            ]
        result = (model.family, *(tuple(x.cpu() for x in c) for c in cond))
        return (regular.Prism60Condition(result) if pinned else result,)


def rgba(x, family):
    x = x.detach().cpu().float().clamp(-1, 1)
    alpha = x[:, 3:] > 0 if family == "Solstice" else (x[:, 3:] + 1) * 127.5 >= 128
    rgb = ((x[:, :3] + 1) * 127.5).round() * alpha
    return (
        torch.cat([rgb, alpha * 255], 1)
        .to(torch.uint8)
        .permute(0, 2, 3, 1)
        .contiguous()
    )


# Specs holding a loaded generator, so ComfyUI's "Unload models" (/free) can release them too.
_LOADED = weakref.WeakSet()


def free_loaded():
    """Drop every loaded generator (and captured CUDA graphs); the next run loads again."""
    for spec in list(_LOADED):
        spec.loaded.clear()
    _LOADED.clear()
    from .crowd import free_siglip as free_crowd_siglip
    from .rerank import free_siglip

    free_siglip()
    free_crowd_siglip()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _hook_unload():
    """Make comfy.model_management.unload_all_models(), which /free calls, also free this plugin's generators."""
    try:
        from comfy import model_management as mm
    except ImportError:
        return
    original = mm.unload_all_models
    if getattr(original, "_pixel_art", False):
        return

    def unload_all_models(*args, **kwargs):
        free_loaded()
        return original(*args, **kwargs)

    unload_all_models._pixel_art = True
    mm.unload_all_models = unload_all_models


_hook_unload()


def _backend(model, device, core_loops, cuda_graph):
    """The spec's loaded generator for these sampler settings; other settings replace it (one per spec)."""
    if model.head is not None:
        raise ValueError(
            "This model has a head attached (Pixel Art Head Loader), and only Pixel Art Head Sampler draws with a "
            "head. Connect this node to the model from before the Head Loader."
        )
    key = (core_loops, cuda_graph, str(device), model.flare)
    if key not in model.loaded:
        model.loaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _LOADED.add(model)
        if model.flare is not None:
            model.loaded[key] = fl.build(model, device, core_loops, cuda_graph, Native)
        elif model.path.suffix == ".onnx":
            model.loaded[key] = Graph(model.path, torch.device(device))
        else:
            model.loaded[key] = Native(model.family, model.path, device, model.adapters, core_loops,
                                       cuda_graph=cuda_graph, controls=model.controls)
    return model.loaded[key]


def _checked_backend(model, core_loops, cuda_graph, controlnet=False, inpaint=False):
    """controlnet: the calling node draws whole 32x32 sprites, so a ControlNet's map means the same there.
    inpaint: it also keeps the pixels an inpaint ControlNet must not change."""
    from comfy import model_management as mm

    if model.controls and not controlnet:
        raise ValueError(
            f"This node does not draw with a ControlNet; {SUPPORTED} do. Connect it to the model from before Pixel Art "
            "ControlNet."
        )
    if not inpaint and keep_rest(model.controls):
        raise ValueError("An inpaint ControlNet works in Pixel Art Sampler only. Connect this node to the model from before "
                         "Pixel Art ControlNet.")

    if core_loops and model.family != "Solstice":
        raise ValueError("core_loops applies to Solstice checkpoints; set it to 0 for Nyx")
    if core_loops and model.path.suffix == ".onnx":
        raise ValueError(
            "ONNX graphs bake in the trained core loop count; set core_loops to 0 or choose safetensors"
        )
    device = mm.get_torch_device()
    if model.flare is not None:
        cuda_graph = False  # Flare captures its own graphs; a fallback to the standard sampler draws eagerly
    if cuda_graph and model.path.suffix == ".onnx":
        raise ValueError("cuda_graph applies to native safetensors; turn it off for ONNX")
    if cuda_graph and torch.device(device).type != "cuda":
        raise ValueError("cuda_graph needs a CUDA device; turn it off on this machine")
    return _backend(model, device, core_loops, cuda_graph)


def _progress(family, steps, preview_every, size):
    """A sampling callback that drives a Comfy progress bar with nearest-neighbor previews, `size` pixels on the
    longer side."""
    from comfy.utils import ProgressBar

    bar = ProgressBar(steps)

    def progress(i, x):
        preview = None
        if preview_every and (i % preview_every == 0 or i == steps):
            img = Image.fromarray(rgba(x, family)[0].numpy())
            scale = size / max(img.size)  # the longer side is `size` pixels
            img = img.resize((round(img.width * scale), round(img.height * scale)), Image.Resampling.NEAREST)
            preview = ("PNG", img, None)
        bar.update_absolute(i, steps, preview)

    return progress


def autoguide_call(guides, model, backend):
    """sampling.sample's autoguide tuple for the chain's Autoguidance guide, or None."""
    ag = gd.autoguidance(guides)
    if ag is None or not ag.scale:
        return None
    if model.family != "Solstice" or model.path.suffix == ".onnx":
        raise ValueError("Pixel Art Autoguidance needs a native safetensors Solstice model")
    if backend.guided:
        raise ValueError("Pixel Art Autoguidance needs the Regular (teacher) model, not a Guidance or Turbo model")
    if ag.weak is None:
        key = ("autoguidance", "loops1", str(backend.device))
        if key not in model.loaded:
            model.loaded[key] = Native(model.family, model.path, backend.device, model.adapters, 1,
                                       controls=model.controls)
        weak = model.loaded[key]
    else:
        if ag.weak.family != "Solstice" or ag.weak.path.suffix == ".onnx":
            raise ValueError("The weak model must be a native safetensors Solstice model")
        weak = _backend(ag.weak, backend.device, 0, False)
        if weak.guided:
            raise ValueError("The weak model must be a Regular (teacher) checkpoint, like the strong one")
    return weak.call, ag.scale, ag.t_start, ag.t_end


class Sampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")

    @classmethod
    def INPUT_TYPES(cls, *, profiles=True):
        profile_tip = ("BNS/fitted: Regular d62-1224 safetensors, Prism 60M, guidance 4, shift 1, 9 or 11 steps. "
                       "Use pixel_art_bns on uniform or fitted, or pixel_art_euler on fitted. " if profiles else "")
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "conditioning": ("PIXEL_CONDITION",),
                "seed": ("INT", {"default": 0, "min": 0, "max": 2**64 - 1, "control_after_generate": True}),
                "steps": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 256,
                        "tooltip": "0 uses checkpoint default",
                    },
                ),
                "guidance": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0}),
                "preview_every": ("INT", {"default": 1, "min": 0, "max": 256}),
            },
            "optional": {
                "solver": (
                    ["checkpoint", *sampler_names(profiles=profiles)],
                    {
                        "tooltip": profile_tip + "Use checkpoint unless intentionally comparing solvers. Turbo models are distilled for Euler. "
                        "checkpoint picks pixel_art_euler or pixel_art_heun. pixel_art_fireflow is experimental "
                        "(one initial velocity plus one midpoint per step). "
                        "The rest, including plain euler and heun, are ComfyUI's samplers run as a flow model."
                    },
                ),
                "scheduler": (
                    scheduler_names(profiles=profiles),
                    {
                        "default": "pixel_art_uniform",
                        "tooltip": profile_tip + "pixel_art_uniform is this module's exact uniform 1→0 grid, the one every release was trained and verified on. "
                        "The rest are ComfyUI's schedulers; simple matches it only when steps divide 1000, and Turbo models may degrade on others."
                    },
                ),
                "shift": (
                    "FLOAT",
                    {
                        "default": 1.0,
                        "min": 0.1,
                        "max": 20.0,
                        "step": 0.05,
                        "tooltip": "Rectified-flow timestep shift on the schedule: t' = shift·t / (1 + (shift−1)·t). "
                        "1 is the grid every release was trained and verified on. Above 1 spends more steps at high noise "
                        "(composition), below 1 more at low noise (detail). Turbo models are distilled on shift 1 and may degrade.",
                    },
                ),
                "cuda_graph": (
                    "BOOLEAN",
                    {
                        "default": False,
                        "tooltip": "Replay the generator from CUDA graphs: same sprites, several times faster sampling. "
                        "Native safetensors on a CUDA device only. The graphs are kept with the loaded generator, "
                        "so only the first run pays the capture; Unload models releases both.",
                    },
                ),
                "core_loops": (
                    "INT",
                    {
                        "default": 0,
                        "min": 0,
                        "max": 16,
                        "tooltip": "0 uses checkpoint default. Passes of the weight-tied core per model evaluation, "
                        "for looped Solstice safetensors (l62 and later, trained with 3). More passes cost more time; "
                        "passes past the trained count reuse the last loop embedding. ONNX graphs bake in the trained count.",
                    },
                ),
                "palette": (
                    "PALETTE",
                    {"tooltip": "From Pixel Art Palette: draw in its colours (guide) or snap the result to them (snap)."},
                ),
                "guides": (
                    "PIXEL_GUIDE",
                    {"tooltip": "From Pixel Art Structure Guide, Symmetry Guide or Autoguidance (chain them): steer "
                     "the shape or the composition while sampling."},
                ),
                "batch_size": (
                    "INT",
                    {"default": 1, "min": 1, "max": 256,
                     "tooltip": "Sprites to draw, sprite i from seed + i (so any one can be redrawn alone with its "
                     "seed). For Pixel Art Reranker: draw 16-32 with a Turbo model and keep the best."},
                ),
            },
        }

    @torch.inference_mode()
    def generate(
        self,
        model,
        conditioning,
        seed,
        steps,
        guidance,
        preview_every,
        solver="checkpoint",
        scheduler="pixel_art_uniform",
        core_loops=0,
        cuda_graph=False,
        palette=None,
        guides=None,
        batch_size=1,
        shift=1.0,
    ):
        from comfy import model_management as mm

        if model.family != conditioning[0]:
            raise ValueError("Encoder and generator families must match")
        if regular.selected(solver, scheduler):
            regular.check_settings(solver, scheduler, steps, shift)
            if guidance != 4.0:
                raise ValueError("BNS/fitted needs guidance 4")
            regular.check_graph(model, conditioning, core_loops, cuda_graph, guides, palette)
        backend = _checked_backend(model, core_loops, cuda_graph, controlnet=True, inpaint=True)
        keep = keep_rest(model.controls)
        steps = steps or backend.steps
        progress = _progress(model.family, steps, preview_every, 256)
        cond, uncond = (
            tuple(x.to(backend.device) for x in c) for c in conditioning[1:]
        )
        # A batched condition (Pixel Art Prompt Blend) gives one sprite per row, all from the seed's noise.
        frames = cond[0].shape[0]
        if frames > 1 and model.path.suffix == ".onnx":
            raise ValueError("Batched conditions (Pixel Art Prompt Blend) need native safetensors, not ONNX")
        init = (lambda noise: noise[:1].expand_as(noise).clone()) if frames > 1 else None
        if batch_size > 1:
            if frames > 1:
                raise ValueError("batch_size draws one prompt several times; use 1 with a batched condition")
            frames = batch_size
            cond = tuple(c.expand(frames, *c.shape[1:]) for c in cond)
        uncond = tuple(u.expand(frames, *u.shape[1:]) for u in uncond)
        x = sample(
            backend,
            cond,
            uncond,
            steps,
            guidance,
            seed,
            native(backend.sampler) if solver == "checkpoint" else solver,
            progress,
            mm.throw_exception_if_processing_interrupted,
            scheduler,
            shape=(frames, 4, 32, 32),
            init=init,
            batch_seeds=batch_size > 1,
            x0_hook=gd.x0_hook(guides, pal.guide(palette), keep),
            autoguide=autoguide_call(guides, model, backend),
            shift=shift,
        )
        x = pal.snap(x, palette)
        image = rgba(x if keep is None else keep(x, 0), model.family).float() / 255
        return image, 1 - image[..., 3]


class TilesetSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE", "INT")
    RETURN_NAMES = ("tiles", "sheet", "seed")
    DESCRIPTION = (
        "Generate all 16 tiles of a corner Wang tileset for the Solstice Tileset LoRA from two material names. "
        "tiles are 0 to 15 in the LoRA's numbering; sheet is the 4x4 wrap-around map that holds each tile once; "
        "seed is the seed used (compose may move to the next one). Modes: sheet samples the tiles together on one "
        "seamless sheet, MultiDiffusion style (about twice the cost of 16 samplers). compose and plain match "
        "make_tileset.py and generate.py: plain samples the 16 tiles as one batch from one noise; compose also "
        "makes tile0 and tile15 periodic, ties the other tiles to them, and rebuilds the mixed tiles from their "
        "pixels, so every material looks the same in every tile."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = Sampler.INPUT_TYPES(profiles=False)
        required = dict(types["required"])
        del required["conditioning"]
        return {
            "required": {
                "model": required.pop("model"),
                "clip": ("CLIP",),
                "first_material": (
                    "STRING",
                    {"default": "gold coins", "tooltip": "The upper material: in the corners of each tile's bits"},
                ),
                "second_material": ("STRING", {"default": "red velvet fabric", "tooltip": "The lower material"}),
                "mode": (list(MODES), {"default": "sheet"}),
                **required,
                "seam_px": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 16,
                        "tooltip": "sheet mode: pixels on each side of a tile edge shared by every edge of the "
                        "same type, so tiles join in any legal map, not only on the sheet. 0 turns it off.",
                    },
                ),
                "tries": (
                    "INT",
                    {
                        "default": 3,
                        "min": 1,
                        "max": 16,
                        "tooltip": "compose mode: seeds to try (the next one each time) when the mixed tiles come "
                        "out far from half upper material, which means tile0 or tile15 does not match them.",
                    },
                ),
            },
            "optional": {k: v for k, v in types["optional"].items() if k != "palette"},
        }

    @torch.inference_mode()
    def generate(
        self,
        model,
        clip,
        first_material,
        second_material,
        mode,
        seed,
        steps,
        guidance,
        preview_every,
        seam_px=4,
        tries=3,
        solver="checkpoint",
        scheduler="pixel_art_uniform",
        core_loops=0,
        cuda_graph=False,
        shift=1.0,
        batch_size=1,
        guides=None,
    ):
        from comfy import model_management as mm

        from . import tileset

        regular.reject_profiles(solver, scheduler)
        if mode not in tileset.MODES:
            raise ValueError(f"mode must be one of {', '.join(tileset.MODES)}")
        # The optional inputs are the Sampler's, so saved workflows send all of them.
        if batch_size > 1:
            raise ValueError("the tileset sampler draws one set of 16 tiles; set batch_size to 1")
        if guides is not None:
            raise ValueError("the tileset sampler does not take guides; disconnect them")
        if mode != "sheet" and shift != 1.0:
            raise ValueError(f"{mode} mode runs make_tileset.py's own loop on the trained grid: use shift 1, or sheet mode")
        if mode != "sheet" and (
            (solver != "checkpoint" and solver not in tileset.NATIVE_NAMES) or scheduler != "pixel_art_uniform"
        ):
            raise ValueError(
                f"{mode} mode cannot use {solver} with {scheduler}: use pixel_art_euler or pixel_art_heun and "
                "the pixel_art_uniform scheduler, or choose sheet mode"
            )
        backend = _checked_backend(model, core_loops, cuda_graph)
        sampler = native(backend.sampler) if solver == "checkpoint" else solver
        if mode != "sheet" and sampler not in tileset.NATIVE_NAMES:
            raise ValueError(f"{mode} mode does not support {sampler}; choose sheet mode")
        to = lambda c: tuple(x.to(backend.device) for x in c)  # noqa: E731
        encoder = ClipEncode()
        encoded = [
            encoder.encode(model, clip, tileset.prompt(i, first_material, second_material))[0] for i in range(16)
        ]
        conds, empty = [to(e[1]) for e in encoded], to(encoded[0][2])
        steps = steps or backend.steps
        interrupt = mm.throw_exception_if_processing_interrupted

        if mode == "sheet":
            tie = tileset.Tie(seam_px, backend.device)
            cond = [conds[i] for i in tileset.windows()]
            x = sample(
                backend,
                cond,
                [empty] * len(cond),
                steps,
                guidance,
                seed,
                sampler,
                _progress(model.family, steps, preview_every, 512),
                interrupt,
                scheduler,
                shape=(1, 4, tileset.SIZE, tileset.SIZE),
                call=tileset.sheet_call(backend, tie),
                init=lambda noise: tie.copy(tileset.tile_noise(noise)),
                shift=shift,
            )
            x = tie.mean(x)  # Comfy's stochastic samplers add untied noise; settle it
            tiles = rgba(tileset.cut(x), model.family)
        else:
            for attempt in range(tries if mode == "compose" else 1):
                progress = _progress(model.family, steps, preview_every, 512)
                x = tileset.sample_set(
                    backend,
                    conds,
                    [empty] * 16,
                    steps,
                    guidance,
                    seed,
                    tileset.NATIVE_NAMES[sampler],
                    mode,
                    lambda i, x: progress(i, tileset.uncut(x)),
                    interrupt,
                )
                tiles = rgba(x, model.family)
                if mode != "compose":
                    break
                tiles = torch.from_numpy(tileset.compose(tiles.numpy()))
                share = tileset.upper_share(tiles.numpy())
                if abs(share - 0.5) <= tileset.SHARE_TOLERANCE:
                    break
                print(
                    f"[Pixel Art Tileset] seed {seed}: {share:.0%} of the mixed tiles came out upper material "
                    "(about 50% expected); tile0 or tile15 does not match the other tiles"
                )
                if attempt + 1 < tries:
                    seed += 1
        sheet = tileset.uncut(tiles.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return tiles.float() / 255, sheet.float() / 255, seed


class GridSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("rgba", "transparency", "cells")
    DESCRIPTION = (
        "Sample one canvas of columns x rows 32x32 cells, each cell with its own prompt, joined into one piece "
        "MultiDiffusion style: every step runs the model on each cell and on seam windows that straddle the cell "
        "borders, and averages them with a taper. Cell prompts are the global prompt followed by one line of "
        "cell_prompts, in reading order (left to right, then top to bottom). seams=blend gives each seam window the "
        "mean of the cell prompts it covers, global gives it the global prompt, none leaves separate sprites."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = Sampler.INPUT_TYPES(profiles=False)
        required = dict(types["required"])
        del required["conditioning"]
        return {
            "required": {
                "model": required.pop("model"),
                "clip": ("CLIP",),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "small stone cottage with a red roof",
                        "tooltip": "The global prompt: the start of every cell prompt, and the seam prompt for "
                        "seams=global",
                    },
                ),
                "cell_prompts": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "in spring with flowers and green grass\nin summer with green bushes\n"
                        "in autumn with orange leaves\nin winter covered in white snow",
                        "tooltip": "One line per cell in reading order, each added after the global prompt. "
                        "Write the whole subject in the global prompt and only what changes per cell here.",
                    },
                ),
                "columns": ("INT", {"default": 2, "min": 1, "max": 8}),
                "rows": ("INT", {"default": 2, "min": 1, "max": 8}),
                "seams": (list(grid.SEAMS), {"default": "blend"}),
                "seam_weight": (
                    "FLOAT",
                    {
                        "default": 0.3,
                        "min": 0.05,
                        "max": 4.0,
                        "step": 0.05,
                        "tooltip": "Weight of the seam windows against the cell windows. Lower keeps each cell "
                        "closer to its own prompt; the cell borders are always drawn by the seam windows.",
                    },
                ),
                **required,
            },
            "optional": types["optional"],
        }

    @torch.inference_mode()
    def generate(
        self,
        model,
        clip,
        prompt,
        cell_prompts,
        columns,
        rows,
        seams,
        seam_weight,
        seed,
        steps,
        guidance,
        preview_every,
        solver="checkpoint",
        scheduler="pixel_art_uniform",
        core_loops=0,
        cuda_graph=False,
        palette=None,
        shift=1.0,
        batch_size=1,
        guides=None,
    ):
        from comfy import model_management as mm

        regular.reject_profiles(solver, scheduler)
        # The optional inputs are the Sampler's, so saved workflows send all of them.
        if batch_size > 1:
            raise ValueError("the grid sampler draws one canvas; set batch_size to 1")
        if guides is not None:
            raise ValueError("the grid sampler does not take guides; disconnect them")
        lines = [line.strip() for line in cell_prompts.splitlines() if line.strip()]
        if len(lines) != columns * rows:
            raise ValueError(f"cell_prompts has {len(lines)} lines; {columns} x {rows} cells need {columns * rows}")
        backend = _checked_backend(model, core_loops, cuda_graph)
        to = lambda c: tuple(x.to(backend.device) for x in c)  # noqa: E731
        encoder = ClipEncode()
        encoded = [
            encoder.encode(model, clip, " ".join(p for p in (prompt.strip(), line) if p))[0]
            for line in [""] + lines
        ]
        glob, empty = to(encoded[0][1]), to(encoded[0][2])
        cells = [to(e[1]) for e in encoded[1:]]
        windows = grid.layout(columns, rows, seams)
        steps = steps or backend.steps
        x = sample(
            backend,
            grid.window_conditions(windows, cells, glob),
            tuple(torch.cat([u] * len(windows)) for u in empty),
            steps,
            guidance,
            seed,
            native(backend.sampler) if solver == "checkpoint" else solver,
            _progress(model.family, steps, preview_every, 512),
            mm.throw_exception_if_processing_interrupted,
            scheduler,
            shape=(1, 4, rows * grid.CELL, columns * grid.CELL),
            call=grid.grid_call(backend, windows, len(cells), seam_weight),
            x0_hook=pal.guide(palette),
            shift=shift,
        )
        image = rgba(pal.snap(x, palette), model.family).float() / 255
        tiles = image.reshape(rows, grid.CELL, columns, grid.CELL, 4).permute(0, 2, 1, 3, 4)
        return image, 1 - image[..., 3], tiles.reshape(-1, grid.CELL, grid.CELL, 4)


class Outpaint:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "Extend a sprite onto a larger canvas: pad each side by a multiple of 16 pixels and the model draws the new "
        "area around the unchanged sprite, every step on 32x32 windows of the whole canvas, averaged with a taper. "
        "Windows over new pixels take the prompt of their side, so name what goes there (\"green tree\"); a side "
        "prompt left empty uses the global prompt. Plan 32 pixels of new canvas for each new object."
    )

    @classmethod
    def INPUT_TYPES(cls):
        sampler = Sampler.INPUT_TYPES()["required"]
        optional = Sampler.INPUT_TYPES()["optional"]
        pad = lambda default: ("INT", {"default": default, "min": 0, "max": 256, "step": 16})  # noqa: E731
        side = lambda default: ("STRING", {"default": default, "multiline": True})  # noqa: E731
        return {
            "required": {
                "model": sampler["model"],
                "clip": ("CLIP",),
                "image": ("IMAGE", {"tooltip": "The sprite: RGBA, or RGB with the mask input for transparency"}),
                "prompt": (
                    "STRING",
                    {
                        "multiline": True,
                        "default": "small stone cottage with a slate roof between two green trees",
                        "tooltip": "The whole scene: used by the windows that hold only the sprite",
                    },
                ),
                "left_prompt": side("green tree"),
                "right_prompt": side("green tree"),
                "top_prompt": side(""),
                "bottom_prompt": side(""),
                "pad_left": pad(32),
                "pad_right": pad(32),
                "pad_top": pad(0),
                "pad_bottom": pad(0),
                "seed": sampler["seed"],
                "steps": sampler["steps"],
                "guidance": sampler["guidance"],
                "preview_every": sampler["preview_every"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "solver": (["checkpoint", *NATIVE], {"default": "checkpoint"}),
                "cuda_graph": optional["cuda_graph"],
                "core_loops": optional["core_loops"],
                "palette": optional["palette"],
            },
        }

    @torch.inference_mode()
    def generate(
        self,
        model,
        clip,
        image,
        prompt,
        left_prompt,
        right_prompt,
        top_prompt,
        bottom_prompt,
        pad_left,
        pad_right,
        pad_top,
        pad_bottom,
        seed,
        steps,
        guidance,
        preview_every,
        mask=None,
        solver="checkpoint",
        cuda_graph=False,
        core_loops=0,
        palette=None,
    ):
        from comfy import model_management as mm

        from . import outpaint

        image = image[:1].float().cpu()
        if image.shape[-1] == 3:
            alpha = torch.ones_like(image[..., :1]) if mask is None else 1 - mask[:1, ..., None].float().cpu()
            image = torch.cat([image, alpha], -1)
        known, keep, side = outpaint.canvas(image, (pad_left, pad_right, pad_top, pad_bottom))
        wins = outpaint.windows(side)
        backend = _checked_backend(model, core_loops, cuda_graph)
        to = lambda c: tuple(x.to(backend.device) for x in c)  # noqa: E731
        encoder = ClipEncode()
        prompts = [prompt] + [p.strip() or prompt for p in (left_prompt, right_prompt, top_prompt, bottom_prompt)]
        encoded = [encoder.encode(model, clip, p)[0] for p in prompts]
        conds, empty = [to(e[1]) for e in encoded], to(encoded[0][2])
        steps = steps or backend.steps
        x = outpaint.sample(
            backend,
            known,
            keep,
            wins,
            tuple(torch.cat([conds[k][j] for _, _, k in wins]) for j in range(3)),
            tuple(torch.cat([u] * len(wins)) for u in empty),
            steps,
            guidance,
            seed,
            native_solver(backend, solver),
            _progress(model.family, steps, preview_every, 512),
            mm.throw_exception_if_processing_interrupted,
            pal.guide(palette),
        )
        if palette is not None:  # the new area only: the sprite keeps its own colours
            keep = keep.to(x.device)
            x = keep * x + (1 - keep) * pal.snap(x, palette)  # unchanged unless the mode snaps
        out = rgba(x, model.family).float() / 255
        return out, 1 - out[..., 3]


class PaletteNode:
    CATEGORY = "Pixel Art"
    FUNCTION = "build"
    RETURN_TYPES = ("PALETTE", "IMAGE", "STRING")
    RETURN_NAMES = ("palette", "swatch", "hex")
    DESCRIPTION = (
        "A colour palette for Pixel Art Sampler, Region Grid Sampler and Outpaint (their optional palette input), or "
        "Pixel Art Palette Snap. Source: a preset, a custom hex list, or colours picked from a reference image. "
        "guide+snap (palette lock) pulls the sampler's estimate toward the palette from t_max on, then snaps every "
        "opaque pixel to it; guide pulls without the snap; snap only snaps the result; scheme leans the sprite's hues "
        "toward the palette's 2-4 colours (no exact colours). swatch is an IMAGE of the colours for Preview Image; hex "
        "lists them."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "source": ([*pal.PRESETS, "custom", "reference image"], {"default": "PICO-8"}),
                "custom_hex": (
                    "STRING",
                    {"default": "#1a1c2c, #5d275d, #b13e53, #ef7d57, #ffcd75, #a7f070", "multiline": True,
                     "tooltip": "source=custom: #rrggbb colours, separated by commas, spaces or new lines"},
                ),
                "mode": (list(pal.MODES), {"default": "guide+snap"}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "guide: how far the estimate moves toward the palette (at t = 0 with "
                                       "schedule=ramp); scheme: how far hues turn while sampling (0.6 works)"}),
                "t_max": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "the pull starts at t = t_max (1 = noise, 0 = done). 0.5 with "
                                    "schedule=ramp keeps the drawing; earlier starts recolour or redraw the subject"}),
                "distance": (list(pal.DISTANCES), {"default": "oklab",
                             "tooltip": "nearest colour in OKLab with the colour axes counted twice (keeps reds red), "
                             "or plain RGB"}),
                "max_colors": ("INT", {"default": 8, "min": 0, "max": 256,
                               "tooltip": "reference image: colours to keep; presets and custom lists: only with "
                               "fit_to_image (0 = all)"}),
                "method": (list(pal.METHODS), {"default": "most_common",
                           "tooltip": "reference image: most_common (exact colours by count), median_cut, k_means "
                           "(deterministic, in the distance space) or octree"}),
                "bits": ("INT", {"default": 5, "min": 0, "max": 8,
                                 "tooltip": "reference image: bits per channel before counting, so near-identical "
                                 "shades merge (0 or 8 = off)"}),
                "merge": ("FLOAT", {"default": 0.03, "min": 0.0, "max": 1.0, "step": 0.005,
                                    "tooltip": "merge picked colours closer than this (in the distance space)"}),
                "min_share": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.005,
                                        "tooltip": "reference image: drop colours on fewer than this share of the "
                                        "opaque pixels"}),
                "sort": (list(pal.SORTS), {"default": "frequency"}),
                "keep_darkest": ("BOOLEAN", {"default": False,
                                             "tooltip": "reference image: always keep the darkest colour (outlines)"}),
                "ignore_background": ("BOOLEAN", {"default": False,
                                                  "tooltip": "reference image: drop the most common border colour "
                                                  "(flat backgrounds)"}),
                "alpha_threshold": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05}),
                "fit_to_image": ("BOOLEAN", {"default": False,
                                             "tooltip": "preset or custom: keep only the max_colors entries the "
                                             "reference image uses most"}),
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "The reference image (Load Image's IMAGE)"}),
                "mask": ("MASK", {"tooltip": "Load Image's MASK (1 = transparent), for RGB references"}),
                "schedule": (list(pal.SCHEDULES), {"default": "ramp",
                             "tooltip": "ramp: the pull rises from 0 at t_max to strength at the end (keeps the "
                             "prompt's colours); flat: strength from t_max on"}),
                "match": (list(pal.MATCHES), {"default": "auto",
                          "tooltip": "colour: nearest colour; tone: each sprite's light-to-dark range spread over "
                          "the palette's (Game Boy greens, two-colour sets); auto: tone for two-colour and "
                          "single-hue palettes"}),
                "sprite_colors": ("INT", {"default": 0, "min": 0, "max": 256,
                                  "tooltip": "keep only this many palette entries per sprite, the ones it uses most "
                                  "(cleaner, fewer stray pixels with big palettes; 6 works); 0 = all"}),
                "outline": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
                            "tooltip": "opaque pixels darker than this OKLab lightness become black (keeps black "
                            "outlines in palettes without black; 0.2 works); 0 = off"}),
                "dither": ("FLOAT", {"default": 0.0, "min": 0.0, "max": 0.5, "step": 0.01,
                           "tooltip": "snap mode and Palette Snap: ordered (Bayer) dithering amount, e.g. 0.08; "
                           "0 = off"}),
            },
        }

    def build(self, source, custom_hex, mode, strength, t_max, distance, max_colors, method, bits, merge, min_share,
              sort, keep_darkest, ignore_background, alpha_threshold, fit_to_image, image=None, mask=None,
              schedule="ramp", match="auto", sprite_colors=0, outline=0.0, dither=0.0):
        px = None
        if image is not None and (source == "reference image" or fit_to_image):
            px = pal.pixels(image, mask, alpha_threshold, ignore_background)
        if source == "reference image":
            if px is None:
                raise ValueError("source=reference image needs the image input")
            colors, _ = pal.reduce(px, max_colors, method, bits, merge, min_share, sort, keep_darkest, distance)
        else:
            colors = pal.parse_hex(custom_hex if source == "custom" else pal.PRESETS[source])
            if fit_to_image:
                if px is None:
                    raise ValueError("fit_to_image needs the image input")
                colors = pal.fit(colors, px, max_colors, distance)
        palette = pal.Palette(tuple(colors), mode, strength, t_max, distance, schedule, match, sprite_colors, outline,
                              dither)
        return palette, pal.swatch(colors), pal.to_hex(colors)


class PaletteSnap:
    CATEGORY = "Pixel Art"
    FUNCTION = "snap"
    RETURN_TYPES = ("IMAGE",)
    DESCRIPTION = "Set every opaque pixel of an image to its nearest palette colour (any image, after any node)."

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"image": ("IMAGE",), "palette": ("PALETTE",)}, "optional": {"mask": ("MASK",)}}

    def snap(self, image, palette, mask=None):
        return (pal.snap_image(image, palette, mask),)


class Edit:
    CATEGORY = "Pixel Art"
    FUNCTION = "edit"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "Edit an existing 32x32 sprite with a new prompt (img2img). rf_inversion (default) runs the sprite back to "
        "noise and samples it again with the new prompt, pulled toward the original for the first eta_steps steps: "
        "what the prompt does not change stays almost pixel for pixel (a red cape on the same knight, a gradient "
        "blade on the same sword). flowedit (needs source_conditioning) moves the sprite by the difference between the "
        "new and the original prompt from t = n_max down, with no inversion: what the prompts agree on stays pixel "
        "for pixel (a sword becomes an axe on the same knight), and it works on the Turbo models too. sdedit noises "
        "the sprite to strength and samples from there: higher strength changes more. Prompt the whole new sprite (\"knight in steel armour with a red cape\"), not just the change."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = Sampler.INPUT_TYPES()
        req, opt = types["required"], types["optional"]
        from . import edit

        return {
            "required": {
                "model": req["model"],
                "conditioning": req["conditioning"],
                "image": ("IMAGE", {"tooltip": "The sprite: 32x32 RGBA (a Sampler output), or RGB with the mask input"}),
                "mode": (list(edit.MODES), {"default": "rf_inversion"}),
                "strength": ("FLOAT", {"default": 0.7, "min": 0.05, "max": 1.0, "step": 0.05,
                                       "tooltip": "sdedit: how far to noise the sprite (1 = a new sprite). Turbo "
                                       "keeps more of the sprite: add about 0.15 (Turbo 0.85 = Regular 0.7)"}),
                "eta": ("FLOAT", {"default": 0.9, "min": 0.0, "max": 1.0, "step": 0.05,
                                  "tooltip": "rf_inversion: pull toward the original in the first eta_steps steps"}),
                "eta_steps": ("INT", {"default": 3, "min": 0, "max": 256,
                                      "tooltip": "rf_inversion: steps that use eta. Regular model: 3 of 30; "
                                      "Turbo 20-step: 2-3; Turbo 10-step: 1-3; Turbo 5-step: 1; "
                                      "Turbo 2-step: use flowedit"}),
                "gamma": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "rf_inversion: how hard the inversion steers to the run's noise"}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
                "preview_every": req["preview_every"],
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "source_conditioning": ("PIXEL_CONDITION", {"tooltip": "rf_inversion: the original sprite's prompt "
                                        "(default: the empty prompt). flowedit: required."}),
                "solver": (["checkpoint", *NATIVE], {"default": "checkpoint"}),
                "cuda_graph": opt["cuda_graph"],
                "core_loops": opt["core_loops"],
                "palette": opt["palette"],
                "n_max": ("FLOAT", {"default": 0.8, "min": 0.05, "max": 1.0, "step": 0.05,
                                    "tooltip": "flowedit: the t the edit starts at (higher changes more; 0.6 is "
                                    "too little for object swaps)"}),
                "n_avg": ("INT", {"default": 2, "min": 1, "max": 8,
                                  "tooltip": "flowedit: noise draws averaged per step (each costs 2-4 model calls)"}),
            },
        }

    @torch.inference_mode()
    def edit(self, model, conditioning, image, mode, strength, eta, eta_steps, gamma, seed, steps, guidance,
             preview_every, mask=None, source_conditioning=None, solver="checkpoint", cuda_graph=False, core_loops=0,
             palette=None, n_max=0.8, n_avg=2):
        from comfy import model_management as mm

        from . import edit

        if model.family != conditioning[0] or (source_conditioning and source_conditioning[0] != model.family):
            raise ValueError("Encoder and generator families must match")
        x = image.float().cpu().clamp(0, 1)
        if tuple(x.shape[1:3]) != (32, 32):
            raise ValueError(f"Pixel Art Edit takes 32x32 sprites, got {x.shape[2]}x{x.shape[1]}")
        if x.shape[-1] == 4:
            alpha = x[..., 3:]
        elif mask is not None:
            alpha = 1 - mask.float().cpu().reshape(-1, 32, 32, 1).expand(x.shape[0], -1, -1, -1)
        else:
            alpha = torch.ones_like(x[..., :1])
        opaque = (alpha >= 0.5).float()
        x_in = torch.cat([(x[..., :3] * 2 - 1) * opaque, opaque * 2 - 1], -1).permute(0, 3, 1, 2)
        backend = _checked_backend(model, core_loops, cuda_graph, controlnet=True)
        n = x_in.shape[0]
        to = lambda c: tuple(v.to(backend.device).expand(n, *v.shape[1:]) for v in c)  # noqa: E731
        cond, uncond = to(conditioning[1]), to(conditioning[2])
        source = to(source_conditioning[1]) if source_conditioning else None
        steps = steps or backend.steps
        out = edit.sample(
            backend, x_in, cond, uncond, steps, guidance, seed, mode, strength, eta, eta_steps, gamma, source,
            native_solver(backend, solver),
            _progress(model.family, steps, preview_every, 256),
            mm.throw_exception_if_processing_interrupted,
            pal.guide(palette),
            n_max,
            n_avg,
        )
        result = rgba(pal.snap(out, palette), model.family).float() / 255
        return result, 1 - result[..., 3]


class PromptBlend:
    CATEGORY = "Pixel Art"
    FUNCTION = "blend"
    RETURN_TYPES = ("PIXEL_CONDITION",)
    DESCRIPTION = (
        "Interpolate two prompts over a batch of frames: frame 1 is start, the last frame is end, and the text "
        "conditioning (tokens and pooled vector) moves between them in equal steps, through middle at the halfway "
        "frame if it is connected. Pixel Art Sampler draws every frame from the same seed's noise, so the sprite "
        "keeps its layout while the prompt changes (summer to winter, day to night, new to rusty)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "start": ("PIXEL_CONDITION",),
                "end": ("PIXEL_CONDITION",),
                "frames": ("INT", {"default": 8, "min": 2, "max": 64}),
            },
            "optional": {"middle": ("PIXEL_CONDITION",)},
        }

    def blend(self, start, end, frames, middle=None):
        conditions = [c for c in (start, end, middle) if c is not None]
        if len({c[0] for c in conditions}) != 1:
            raise ValueError("Blended conditions must come from the same model family")
        if any(c[1][0].shape[0] != 1 for c in conditions):
            raise ValueError("Blend single prompts, not an already blended batch")
        mid = None if middle is None else middle[1]
        return ((start[0], blend_conditions(start[1], end[1], frames, mid), start[2]),)


NODE_CLASS_MAPPINGS = {
    "PixelArtLoader": Loader,
    "PixelArtLoRA": Adapter,
    "PixelArtFlare": FlareNode,
    "PixelArtEncode": Encode,
    "PixelArtSampler": Sampler,
}
NODE_DISPLAY_NAME_MAPPINGS = dict(
    zip(
        NODE_CLASS_MAPPINGS,
        [
            "Pixel Art Model",
            "Pixel Art LoRA",
            "Pixel Art Flare",
            "Pixel Art Text Encode",
            "Pixel Art Sampler",
        ],
    )
)

from .experimental import BorderRepair, Defringe, GridDownsample, OutlineBox

NODE_CLASS_MAPPINGS.update(
    PixelArtGridDownsample=GridDownsample,
    PixelArtOutlineBox=OutlineBox,
    PixelArtBorderRepair=BorderRepair,
)
NODE_DISPLAY_NAME_MAPPINGS.update(
    PixelArtGridDownsample="Grid Downsample (NumPy)",
    PixelArtOutlineBox="Outline-Aware Box Downsample",
    PixelArtBorderRepair="Sprite Border Repair",
)

from .masking import CornerKey, SilhouetteMasks

NODE_CLASS_MAPPINGS.update(
    PixelArtCornerKey=CornerKey, PixelArtSilhouetteMasks=SilhouetteMasks
)
NODE_DISPLAY_NAME_MAPPINGS.update(
    PixelArtCornerKey="Connected Corner Chroma Key",
    PixelArtSilhouetteMasks="Sprite Silhouette Masks",
)

from .download import fetch
from .picker import DEFAULT_KEY, FIELDS, choices, release_files, rows as release_rows


# Shown to users as Regular / Turbo; the input and file names keep teacher / student.
MODEL_KINDS = (
    "Model type. Regular (teacher) = the multi-step diffusion model with real CFG: 30-40 steps, "
    "best quality, slowest. Turbo N-step (student-N-step) = distilled from the Regular model to "
    "run in N Euler steps (5, 10 or 20); fewer steps are faster and lose more detail. "
    "Guidance 40-step = the Regular model with CFG distilled in, one model call per step instead of two."
)


class ModelPicker(Loader):
    DESCRIPTION = (
        "Choose any published release file. Files marked ⬇ are not downloaded yet; "
        "running the workflow downloads them from the pinned Hugging Face revision "
        "into models/pixel_art, with progress on this node. "
        + MODEL_KINDS
        + " "
        + BF16_WARNING
    )

    @classmethod
    def INPUT_TYPES(cls):
        rows = release_rows()
        required = {
            name: (list(dict.fromkeys(row[i] for row in rows)),)
            for i, name in enumerate(FIELDS)
        }
        for name, value in zip(FIELDS, DEFAULT_KEY):
            required[name] = (required[name][0], {"default": value})
        required["family"][1]["pixel_art_rows"] = rows
        required["student"][1]["tooltip"] = MODEL_KINDS
        return {"required": required}

    @classmethod
    def VALIDATE_INPUTS(cls, family, release, weight, student):
        key = (family, release, weight, student)
        filename = choices().get(key) or release_files().get(key)
        if filename is None:
            return "No published release file matches these choices."
        return Loader.VALIDATE_INPUTS(filename)

    def load(self, family, release, weight, student):
        key = (family, release, weight, student)
        filename = choices().get(key)
        if filename:
            return super().load(family, filename)
        from comfy import model_management as mm
        from comfy.utils import ProgressBar

        bar = ProgressBar(100)
        path = fetch(
            key,
            lambda done, total: total and bar.update_absolute(done * 100 // total, 100),
            mm.throw_exception_if_processing_interrupted,
        )
        _announce_download(key, path)
        return (Spec(family, path),)


def _announce_download(key, path):
    """Tell open browsers to refresh their downloaded markers."""
    try:
        from server import PromptServer

        PromptServer.instance.send_sync(
            "pixel_art.downloaded", {"key": list(key), "path": path.name}
        )
    except (ImportError, AttributeError):
        pass


Loader.DEPRECATED = Encode.DEPRECATED = True
ModelPicker.DEPRECATED = False
NODE_CLASS_MAPPINGS.update(
    PixelArtModelPicker=ModelPicker,
    PixelArtTextEncoderLoader=ClipLoader,
    PixelArtClipEncode=ClipEncode,
    PixelArtTilesetSampler=TilesetSampler,
    PixelArtGridSampler=GridSampler,
    PixelArtOutpaint=Outpaint,
    PixelArtPalette=PaletteNode,
    PixelArtPaletteSnap=PaletteSnap,
    PixelArtEdit=Edit,
    PixelArtPromptBlend=PromptBlend,
)
NODE_DISPLAY_NAME_MAPPINGS.update(
    PixelArtLoader="Pixel Art Model (legacy)",
    PixelArtEncode="Pixel Art Text Encode (legacy)",
    PixelArtModelPicker="Pixel Art Model",
    PixelArtTextEncoderLoader="Pixel Art Text Encoder Loader",
    PixelArtClipEncode="Pixel Art Text Encode",
    PixelArtTilesetSampler="Pixel Art Tileset Sampler",
    PixelArtGridSampler="Pixel Art Region Grid Sampler",
    PixelArtOutpaint="Pixel Art Outpaint",
    PixelArtPalette="Pixel Art Palette",
    PixelArtPaletteSnap="Pixel Art Palette Snap",
    PixelArtEdit="Pixel Art Edit",
    PixelArtPromptBlend="Pixel Art Prompt Blend",
)


from .tiled import TiledDiffusion  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtTiledDiffusion=TiledDiffusion)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtTiledDiffusion="Pixel Art Tiled Diffusion")

NODE_CLASS_MAPPINGS.update(PixelArtDefringe=Defringe)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtDefringe="Sprite Defringe")


from .guide_nodes import (  # noqa: E402
    AutoguidanceNode,
    ItemSetSampler,
    Reranker,
    ShadingGuide,
    StructureGuide,
    SymmetryGuide,
)
from .sprite_tools import Atlas, AtlasSplit, BorderPreset, NinePatch, Recolour  # noqa: E402

NODE_CLASS_MAPPINGS.update(
    PixelArtStructureGuide=StructureGuide,
    PixelArtShadingGuide=ShadingGuide,
    PixelArtSymmetryGuide=SymmetryGuide,
    PixelArtAutoguidance=AutoguidanceNode,
    PixelArtItemSetSampler=ItemSetSampler,
    PixelArtReranker=Reranker,
    PixelArtRecolour=Recolour,
    PixelArtAtlas=Atlas,
    PixelArtAtlasSplit=AtlasSplit,
    PixelArtNinePatch=NinePatch,
    PixelArtBorderPreset=BorderPreset,
)
NODE_DISPLAY_NAME_MAPPINGS.update(
    PixelArtStructureGuide="Pixel Art Structure Guide",
    PixelArtShadingGuide="Pixel Art Shading Guide",
    PixelArtSymmetryGuide="Pixel Art Symmetry Guide",
    PixelArtAutoguidance="Pixel Art Autoguidance",
    PixelArtItemSetSampler="Pixel Art Item Set Sampler",
    PixelArtReranker="Pixel Art Reranker",
    PixelArtRecolour="Pixel Art Recolour",
    PixelArtAtlas="Pixel Art Atlas",
    PixelArtAtlasSplit="Pixel Art Atlas Split",
    PixelArtNinePatch="Pixel Art 9-Patch Border",
    PixelArtBorderPreset="Pixel Art Border Preset",
)

from .to_sprite import ImageToSprite  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtImageToSprite=ImageToSprite)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtImageToSprite="Pixel Art Image To Sprite Grid")

from .idle_nodes import IdleAnimation, SaveGif  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtIdleAnimation=IdleAnimation, PixelArtSaveGif=SaveGif)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtIdleAnimation="Pixel Art Idle Animation", PixelArtSaveGif="Pixel Art Save GIF")

from .equip_nodes import NODE_CLASS_MAPPINGS as _EQUIP_NODES  # noqa: E402
from .equip_nodes import NODE_DISPLAY_NAME_MAPPINGS as _EQUIP_NAMES  # noqa: E402

NODE_CLASS_MAPPINGS.update(_EQUIP_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_EQUIP_NAMES)

from .turnaround_nodes import Turnaround  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtTurnaround=Turnaround)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtTurnaround="Pixel Art Turnaround")

from .tiers_nodes import EnemyTiers  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtEnemyTiers=EnemyTiers)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtEnemyTiers="Pixel Art Enemy Tiers")

from .gamejam_nodes import NODE_CLASS_MAPPINGS as _JAM_NODES  # noqa: E402
from .gamejam_nodes import NODE_DISPLAY_NAME_MAPPINGS as _JAM_NAMES  # noqa: E402

NODE_CLASS_MAPPINGS.update(_JAM_NODES)
NODE_DISPLAY_NAME_MAPPINGS.update(_JAM_NAMES)

from .walk_nodes import WalkCycle  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtWalkCycle=WalkCycle)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtWalkCycle="Pixel Art Walk Cycle")

from .expression_nodes import ExpressionSheet  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtExpressionSheet=ExpressionSheet)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtExpressionSheet="Pixel Art Expression Sheet")

from .crowd_nodes import NPCCrowd  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtNPCCrowd=NPCCrowd)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtNPCCrowd="Pixel Art NPC Crowd")

from .head_nodes import Head16Sampler, HeadLoader, HeadSampler  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtHeadLoader=HeadLoader, PixelArtHeadSampler=HeadSampler,
                           PixelArtHead16Sampler=Head16Sampler)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtHeadLoader="Pixel Art Head Loader", PixelArtHeadSampler="Pixel Art Head Sampler",
                                  PixelArtHead16Sampler="Pixel Art 16 px Head Sampler")

from .composite import SpriteComposite  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtSpriteComposite=SpriteComposite)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtSpriteComposite="Pixel Art Sprite Composite")

from .save_nodes import PreviewImage as PixelArtPreviewImage, SaveImage as PixelArtSaveImage  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtSaveImage=PixelArtSaveImage, PixelArtPreviewImage=PixelArtPreviewImage)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtSaveImage="Pixel Art Save Image", PixelArtPreviewImage="Pixel Art Preview Image")

from .upscale import Upscale  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtUpscale=Upscale)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtUpscale="Pixel Art Upscale")

from .large import LargeSampler  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtLargeSampler=LargeSampler)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtLargeSampler="Pixel Art 48 px Sampler")

from .controlnet_nodes import ControlNetApply, ControlNetMap  # noqa: E402

NODE_CLASS_MAPPINGS.update(PixelArtControlNet=ControlNetApply, PixelArtControlNetMap=ControlNetMap)
NODE_DISPLAY_NAME_MAPPINGS.update(PixelArtControlNet="Pixel Art ControlNet", PixelArtControlNetMap="Pixel Art ControlNet Map")
