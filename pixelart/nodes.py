from dataclasses import dataclass, field, replace
import weakref
from pathlib import Path

import folder_paths
import torch
from PIL import Image

from .backend import BF16_WARNING, Graph, Native
from .clip import ClipEncode, ClipLoader
from .sampling import native, sample, sampler_names, scheduler_names

FOLDER = "pixel_art"
folder_paths.add_model_folder_path(FOLDER, str(Path(folder_paths.models_dir) / FOLDER))


@dataclass(frozen=True)
class Spec:
    family: str
    path: Path
    adapters: tuple = ()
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
                        "tooltip": "Empty for the default encoder. For Solstice also: Solstice Prism 60M, "
                        "Solstice Prism 140M (or their repo ids), or a local Prism folder.",
                    },
                ),
                "allow_download": ("BOOLEAN", {"default": False}),
            },
            "optional": {"weight_dtype": (["default", "fp8"], {"default": "default"})},
        }

    @torch.inference_mode()
    def encode(self, model, prompt, encoder_path="", allow_download=False, weight_dtype="default"):
        from comfy import model_management as mm

        device = mm.text_encoder_device()
        if model.family == "Solstice":
            from . import prism
            from .t5 import PrismEncoder, TextEncoder

            name = next(
                (n for n, (repo, _) in prism.SOURCES.items() if encoder_path in (n, repo)),
                None,
            )
            if name or prism.is_prism(encoder_path):
                if name:
                    encoder_path = prism.resolve(
                        name, folder_paths.get_folder_paths("text_encoders"), allow_download
                    )
                encoder = PrismEncoder(encoder_path, device, weight_dtype)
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
        return ((model.family, *(tuple(x.cpu() for x in c) for c in cond)),)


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
    key = (core_loops, cuda_graph, str(device))
    if key not in model.loaded:
        model.loaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        _LOADED.add(model)
        model.loaded[key] = (
            Graph(model.path, torch.device(device))
            if model.path.suffix == ".onnx"
            else Native(model.family, model.path, device, model.adapters, core_loops, cuda_graph=cuda_graph)
        )
    return model.loaded[key]


def _checked_backend(model, core_loops, cuda_graph):
    from comfy import model_management as mm

    if core_loops and model.family != "Solstice":
        raise ValueError("core_loops applies to Solstice checkpoints; set it to 0 for Nyx")
    if core_loops and model.path.suffix == ".onnx":
        raise ValueError(
            "ONNX graphs bake in the trained core loop count; set core_loops to 0 or choose safetensors"
        )
    device = mm.get_torch_device()
    if cuda_graph and model.path.suffix == ".onnx":
        raise ValueError("cuda_graph applies to native safetensors; turn it off for ONNX")
    if cuda_graph and torch.device(device).type != "cuda":
        raise ValueError("cuda_graph needs a CUDA device; turn it off on this machine")
    return _backend(model, device, core_loops, cuda_graph)


def _progress(family, steps, preview_every, size):
    """A sampling callback that drives a Comfy progress bar with nearest-neighbor previews of `size` pixels."""
    from comfy.utils import ProgressBar

    bar = ProgressBar(steps)

    def progress(i, x):
        preview = None
        if preview_every and (i % preview_every == 0 or i == steps):
            img = Image.fromarray(rgba(x, family)[0].numpy()).resize((size, size), Image.Resampling.NEAREST)
            preview = ("PNG", img, None)
        bar.update_absolute(i, steps, preview)

    return progress


class Sampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")

    @classmethod
    def INPUT_TYPES(cls):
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
                    ["checkpoint", *sampler_names()],
                    {
                        "tooltip": "Use checkpoint unless intentionally comparing solvers. Turbo models are distilled for Euler. "
                        "pixel_art_euler and pixel_art_heun are this module's upstream-verified Solstice integrators (checkpoint picks one). "
                        "The rest, including plain euler and heun, are ComfyUI's samplers run as a flow model."
                    },
                ),
                "scheduler": (
                    scheduler_names(),
                    {
                        "default": "pixel_art_uniform",
                        "tooltip": "pixel_art_uniform is this module's exact uniform 1→0 grid, the one every release was trained and verified on. "
                        "The rest are ComfyUI's schedulers; simple matches it only when steps divide 1000, and Turbo models may degrade on others."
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
    ):
        from comfy import model_management as mm

        if model.family != conditioning[0]:
            raise ValueError("Encoder and generator families must match")
        backend = _checked_backend(model, core_loops, cuda_graph)
        steps = steps or backend.steps
        progress = _progress(model.family, steps, preview_every, 256)
        cond, uncond = (
            tuple(x.to(backend.device) for x in c) for c in conditioning[1:]
        )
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
        )
        image = rgba(x, model.family).float() / 255
        return image, 1 - image[..., 3]


class TilesetSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "IMAGE")
    RETURN_NAMES = ("tiles", "sheet")
    DESCRIPTION = (
        "Generate all 16 tiles of a corner Wang tileset together on one seamless 128x128 sheet, for the Solstice "
        "Tileset LoRA. Each step runs the model on the 16 tiles and on 16 windows shifted by half a tile, and "
        "averages them, so neighboring tiles join. Edge pixels within seam_px of a tile edge are shared by every "
        "edge of the same type, so any legal map joins too. tiles are 0 to 15 in the LoRA's numbering; "
        "sheet is the 4x4 arrangement they were generated in. Costs about twice as much as 16 separate samplers."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = Sampler.INPUT_TYPES()
        required = dict(types["required"])
        del required["conditioning"]
        return {
            "required": {
                "model": required.pop("model"),
                "clip": ("CLIP",),
                "first_material": ("STRING", {"default": "gold coins", "tooltip": "The material of set corner bits"}),
                "second_material": ("STRING", {"default": "red velvet fabric"}),
                **required,
                "seam_px": (
                    "INT",
                    {
                        "default": 4,
                        "min": 0,
                        "max": 16,
                        "tooltip": "Pixels on each side of a tile edge that are shared by every edge of the same "
                        "type, so tiles join in any legal map, not only on the sheet. 0 turns it off.",
                    },
                ),
            },
            "optional": types["optional"],
        }

    @torch.inference_mode()
    def generate(
        self,
        model,
        clip,
        first_material,
        second_material,
        seed,
        steps,
        guidance,
        preview_every,
        seam_px=4,
        solver="checkpoint",
        scheduler="pixel_art_uniform",
        core_loops=0,
        cuda_graph=False,
    ):
        from comfy import model_management as mm

        from . import tileset

        backend = _checked_backend(model, core_loops, cuda_graph)
        encoder = ClipEncode()
        encoded = {
            i: encoder.encode(model, clip, tileset.prompt(i, first_material, second_material))[0]
            for i in set(tileset.windows())
        }
        to = lambda c: tuple(x.to(backend.device) for x in c)  # noqa: E731
        cond = [to(encoded[i][1]) for i in tileset.windows()]
        uncond = [to(next(iter(encoded.values()))[2])] * len(cond)
        steps = steps or backend.steps
        tie = tileset.Tie(seam_px, backend.device)
        x = sample(
            backend,
            cond,
            uncond,
            steps,
            guidance,
            seed,
            native(backend.sampler) if solver == "checkpoint" else solver,
            _progress(model.family, steps, preview_every, 512),
            mm.throw_exception_if_processing_interrupted,
            scheduler,
            shape=(1, 4, tileset.SIZE, tileset.SIZE),
            call=tileset.sheet_call(backend, tie),
            init=tie.copy,
        )
        x = tie.mean(x)  # Comfy's stochastic samplers add untied noise; settle it
        tiles = rgba(tileset.cut(x), model.family).float() / 255
        sheet = rgba(x, model.family).float() / 255
        return tiles, sheet


NODE_CLASS_MAPPINGS = {
    "PixelArtLoader": Loader,
    "PixelArtLoRA": Adapter,
    "PixelArtEncode": Encode,
    "PixelArtSampler": Sampler,
}
NODE_DISPLAY_NAME_MAPPINGS = dict(
    zip(
        NODE_CLASS_MAPPINGS,
        [
            "Pixel Art Model",
            "Pixel Art LoRA",
            "Pixel Art Text Encode",
            "Pixel Art Sampler",
        ],
    )
)

from .experimental import BorderRepair, GridDownsample, OutlineBox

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
)
NODE_DISPLAY_NAME_MAPPINGS.update(
    PixelArtLoader="Pixel Art Model (legacy)",
    PixelArtEncode="Pixel Art Text Encode (legacy)",
    PixelArtModelPicker="Pixel Art Model",
    PixelArtTextEncoderLoader="Pixel Art Text Encoder Loader",
    PixelArtClipEncode="Pixel Art Text Encode",
    PixelArtTilesetSampler="Pixel Art Tileset Sampler",
)
