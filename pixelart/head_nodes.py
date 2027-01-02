"""Pixel Art Head Loader, Pixel Art Head Sampler and Pixel Art 16 px Head Sampler: sprites at other sizes from a head
on a frozen Solstice model (heads.py)."""

from dataclasses import replace
from pathlib import Path, PurePosixPath

import folder_paths
import numpy as np
import torch
from PIL import Image

from . import heads

FOLDER = "solstice_heads"
folder_paths.add_model_folder_path(FOLDER, str(Path(folder_paths.models_dir) / FOLDER))
BUILTIN = "Solstice 62M 64 px head (Hugging Face)"
BUILTIN16 = "Solstice 62M 16 px head (Hugging Face)"
BUILTIN16_ATLAS = "Solstice 62M 16 px Atlas head (Hugging Face)"
# earlier names of built-in entries, still accepted from saved workflows
RENAMED = {"Solstice 62M 16 px head (Hugging Face, experimental)": BUILTIN16}
# built-in entry -> (repository, pinned file, pinned revision)
BUILTINS = {
    BUILTIN: (heads.HUB_REPO, heads.HUB_FILE, heads.HUB_REVISION),
    BUILTIN16: (heads.HUB16_REPO, heads.HUB16_FILE, heads.HUB16_REVISION),
    BUILTIN16_ATLAS: (heads.HUB16_REPO, heads.HUB16_ATLAS_FILE, heads.HUB16_ATLAS_REVISION),
}


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


def hub_path(revision, filename, repo=heads.HUB_REPO):
    """Where a built-in head lands: models/solstice_heads/<repo name>/<revision>/<file>, one folder per revision so a
    new revision of the same file name never reuses an older download."""
    rel = PurePosixPath(filename)
    if not filename or rel.is_absolute() or ".." in rel.parts or rel.suffix != ".safetensors":
        raise ValueError(f"hub_file must be a .safetensors path inside the repository, got {filename!r}")
    if not revision or "/" in revision or ".." in revision:
        raise ValueError("hub_revision must be a commit hash (or a branch or tag name without slashes)")
    root = Path(folder_paths.get_folder_paths(FOLDER)[0]) / repo.split("/")[-1] / revision
    return root.joinpath(*rel.parts)


HUB_DIR = heads.HUB_REPO.split("/")[-1]


class HeadLoader:
    CATEGORY = "Pixel Art"
    FUNCTION = "load"
    RETURN_TYPES = ("PIXEL_MODEL",)
    DESCRIPTION = (
        "Attach a head to a Solstice model: a small set of layers on the frozen model that draws sprites at another "
        "size (the 64 px head draws 64x64, the 16 px head 16x16). Model in, model out, like a LoRA: LoRAs "
        "before or after this node apply to the 32 px model and the head draws on top. Draw with Pixel Art Head "
        "Sampler (64 px head) or Pixel Art 16 px Head Sampler (16 px head). The head's kind and size come from its "
        "file. The built-in entries download the head from Hugging Face at hub_revision into models/solstice_heads; "
        "other entries are your own files in models/solstice_heads. There are two built-in 16 px heads for "
        "the 1.0 (d62-1224) Regular model: the 16 px head trained on 32 px sprites reduced to 16 px, and the 16 px Atlas "
        "head trained on sprites drawn at 16 px, from Pixel Art Atlas. For the d62-1211 beta model pick the 16 px head "
        "and set hub_revision to 798d65dda7c91942fca9f3c4ce670f232af85faf. The built-in 64 px "
        "entry (experimental) is for the 1.0 (d62-1224) Regular model too; for the d62-1211 model set hub_revision to "
        f"{heads.HUB_REVISION_1211}."
    )

    @classmethod
    def INPUT_TYPES(cls):
        names = [n for n in folder_paths.get_filename_list(FOLDER) if n.endswith(".safetensors")]
        return {
            "required": {
                "model": ("PIXEL_MODEL",),
                "head": ([*BUILTINS, *names], {"default": BUILTIN,
                                               "tooltip": "A head file in models/solstice_heads, or a built-in head "
                                               "(downloaded on first use): the 64 px head, the 16 px head (trained on "
                                               "32 px sprites reduced to 16 px) or the 16 px Atlas head (trained on "
                                               "sprites drawn at 16 px)"}),
            },
            "optional": {
                "hub_file": ("STRING", {"default": heads.HUB_FILE,
                                        "tooltip": f"Built-in entries only: the file in the head's repository "
                                        f"({heads.HUB_REPO} or {heads.HUB16_REPO}). Left at the 64 px default "
                                        "(or empty), the 16 px entries use their own pinned files."}),
                "hub_revision": ("STRING", {"default": heads.HUB_REVISION,
                                            "tooltip": "Built-in entries only: the repository commit to download. A "
                                            "newer head published under the same file name loads by changing this. "
                                            "Each revision gets its own folder. Left at the 64 px default (or empty), "
                                            "the 16 px entries use their own pinned revisions."}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, head):
        """Accept the earlier names of the built-in entries as well as the menu's."""
        names = [*BUILTINS, *RENAMED, *folder_paths.get_filename_list(FOLDER)]
        return True if head in names else f"No head named {head!r} in the menu or in models/{FOLDER}"

    def load(self, model, head, hub_file=heads.HUB_FILE, hub_revision=heads.HUB_REVISION):
        head = RENAMED.get(head, head)
        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Heads need a native safetensors Solstice model, not Nyx or an ONNX graph")
        if model.head is not None:
            raise ValueError("This model already has a head; take the model from before the first Head Loader")
        trunk_meta = heads.read_metadata(model.path)
        if trunk_meta.get("guidance_distilled") == "true":
            raise ValueError("Heads were trained on the Regular (teacher) model; Turbo and Guidance models are not "
                             "supported")
        if head in BUILTINS:
            path = self.fetch(*builtin_source(head, hub_file, hub_revision))
        else:
            path = Path(folder_paths.get_full_path_or_raise(FOLDER, head))
        kind, meta = heads.head_kind(path)
        release, base = heads.head_release(meta), trunk_meta.get("checkpoint")
        if release and base and release != base:
            hint = {"d62-1224": ", or clear hub_revision to use the 1.0 head",
                    "d62-1211": f", or set hub_revision to {heads.HUB_REVISION_1211} to use the d62-1211 head",
                    }.get(base, "") if head == BUILTIN else ""
            raise ValueError(f"{path.name} was trained on Solstice {release}; this model is {base}. Load the "
                             f"{release} Regular model{hint}.")
        return (replace(model, head=(path, kind)),)

    @staticmethod
    def fetch(revision, filename, repo=heads.HUB_REPO):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar

        from .download import download

        dest = hub_path(revision, filename, repo)
        if dest.is_file():
            return dest
        bar = ProgressBar(100)
        return download(
            repo, revision, filename, dest,
            lambda done, total: total and bar.update_absolute(done * 100 // total, 100),
            mm.throw_exception_if_processing_interrupted,
        )


def builtin_source(entry, hub_file, hub_revision):
    """(revision, file, repository) to download for a built-in entry. The hub_file / hub_revision widgets default to the
    64 px head's pins; for another built-in, those defaults (or empty fields) mean that head's own pins.
    So do the pins of any other built-in, which a saved workflow keeps when you pick another head in it.
    Workflows saved before the 64 px pin moved hold the earlier default revision, which counts as the default too."""
    repo, pin_file, pin_rev = BUILTINS[entry]
    f, r = (hub_file or "").strip(), (hub_revision or "").strip()
    others = [pins for name, pins in BUILTINS.items() if name != entry]
    stale = {rev for _, _, rev in others}
    if entry != BUILTIN:
        stale.add(heads.HUB_REVISION_1211)
    if entry == BUILTIN16_ATLAS:
        stale.update(heads.HUB16_EARLIER)
    f = pin_file if f in {file for _, file, _ in others} else f
    r = pin_rev if r in stale else r
    return r or pin_rev, f or pin_file, repo


def head_backend(model):
    """(Native generator, head module) for a spec with a head, kept with the spec like the samplers' generators."""
    from comfy import model_management as mm

    from .backend import Native

    core = _core()
    if model.controls:
        raise ValueError("Heads do not draw with a ControlNet; connect the model from before Pixel Art ControlNet")
    device = mm.get_torch_device()
    if model.flare is not None:
        from . import flare

        flare.refuse(model.flare, "Flare does not cover heads")
    key = ("head", str(device))
    if key not in model.loaded:
        model.loaded.clear()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        core._LOADED.add(model)
        native = Native(model.family, model.path, device, model.adapters)
        if native.guided:
            raise ValueError("Heads need the Regular (teacher) model")
        head, _, _ = heads.load_head(native.model, model.head[0], heads.read_metadata(model.path))
        model.loaded[key] = (native, head)
    return model.loaded[key]


def _sprites(image, mask):
    """IMAGE [B,32,32,3|4] (+ MASK, 1 = transparent) -> uint8 RGBA [B,32,32,4], transparent pixels black."""
    x = image.float().cpu().clamp(0, 1)
    if tuple(x.shape[1:3]) != (32, 32):
        raise ValueError(f"Pixel Art Head Sampler upscales 32x32 sprites, got {x.shape[2]}x{x.shape[1]}")
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        alpha = 1 - mask.float().cpu().reshape(-1, 32, 32, 1).expand(x.shape[0], -1, -1, -1)
    else:
        alpha = torch.ones_like(x[..., :1])
    opaque = alpha >= 0.5
    rgb = torch.where(opaque, (x[..., :3] * 255).round(), torch.zeros_like(x[..., :3]))
    return torch.cat([rgb, opaque * 255.0], -1).to(torch.uint8).numpy()


def snap_mode(value):
    """palette_snap as a cascade64.py --snap mode; a saved boolean (the switch before the modes) maps to merge / none."""
    if isinstance(value, bool):
        return "merge" if value else "none"
    if value not in heads.SNAP_MODES:
        raise ValueError(f"palette_snap must be one of {', '.join(heads.SNAP_MODES)}, got {value!r}")
    return value


class HeadSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("rgba", "transparency", "sprite_32")
    DESCRIPTION = (
        "Draw a larger sprite with the head attached by Pixel Art Head Loader (64x64 for the 64 px head), as a "
        "cascade: the 32 px model draws the sprite (guidance_32), then the head redraws it at its size from the same "
        "seed (guidance), keeping the 32 px design while t >= anchor_until, then cleans up the colours (palette_snap: "
        "merge near-duplicate colours and remove lone pixels, or snap to the 32 px sprite's palette). Connect image "
        "to upscale an existing 32x32 sprite instead (describe it in the prompt). Same pixels as the head "
        "repository's cascade64.py for the same seed, prompt and settings."
    )

    @classmethod
    def INPUT_TYPES(cls):
        req = _core().Sampler.INPUT_TYPES()["required"]
        return {
            "required": {
                "model": ("PIXEL_MODEL", {"tooltip": "A Solstice model with a head (Pixel Art Head Loader)"}),
                "conditioning": req["conditioning"],
                "seed": req["seed"],
                "steps": ("INT", {"default": 30, "min": 1, "max": 256,
                                  "tooltip": "Heun steps for each stage (30, as the head was tested)"}),
                "guidance": ("FLOAT", {"default": 3.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                       "tooltip": "Head stage guidance; 3 is the recommended value"}),
                "guidance_32": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                          "tooltip": "32 px stage guidance (the Regular model's default 4)"}),
                "anchor_until": ("FLOAT", {"default": 0.25, "min": 0.0, "max": 1.0, "step": 0.05,
                                           "tooltip": "Keep the 32 px design while t >= this. 0.5 looks nearly "
                                           "the same; 0.75 changes colours and small parts and adds no detail"}),
                "palette_snap": (list(heads.SNAP_MODES), {
                    "default": "merge",
                    "tooltip": "Colour clean-up (cascade64.py --snap). merge: near-duplicate colours merged, then lone "
                    "pixels take their neighbours' colour; flatter colours, fewer specks. palette: every pixel snaps "
                    "to the 32 px sprite's cleaned palette (flatter). none: the raw output "
                    "(many slightly different colours). Workflows saved with the old on/off switch load as merge / none."}),
                "preview_every": req["preview_every"],
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "Upscale these 32x32 sprites instead of drawing one (RGBA, or RGB with "
                                    "mask). Sprite i uses seed + i."}),
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
            },
        }

    @classmethod
    def VALIDATE_INPUTS(cls, palette_snap):
        """Accept the 0.4.0 pre-release on/off switch (True / False) as well as the modes: see snap_mode."""
        try:
            snap_mode(palette_snap)
        except ValueError as e:
            return str(e)
        return True

    @torch.inference_mode()
    def generate(self, model, conditioning, seed, steps, guidance, guidance_32, anchor_until, palette_snap,
                 preview_every, image=None, mask=None):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar

        if model.head is None:
            raise ValueError("Attach a head first: Pixel Art Head Loader between the model and this node")
        if model.head[1] == "head16":
            raise ValueError("This is the 16 px head: draw with Pixel Art 16 px Head Sampler")
        if conditioning[0] != model.family:
            raise ValueError("Encoder and generator families must match")
        native, head = head_backend(model)
        device = native.device
        cond, unc = (tuple(v.to(device) for v in c) for c in conditioning[1:])
        if cond[0].shape[0] != 1:
            raise ValueError("Pixel Art Head Sampler takes one prompt (no batched conditions)")
        inits = [None] if image is None else list(_sprites(image, mask))
        stages = 1 if image is not None else 2
        total = len(inits) * stages * steps
        bar = ProgressBar(total)
        done = {"n": 0}

        def progress(stage, i, x):
            done["n"] += 1
            preview = None
            if preview_every and (i % preview_every == 0 or i == steps):
                img = Image.fromarray(heads.to_u8(x)[0])
                preview = ("PNG", img.resize((256, 256), Image.Resampling.NEAREST), None)
            bar.update_absolute(done["n"], total, preview)

        def trunk_fn(x, t, pool, tokens, mask, sc=None):
            return native.model(x, t, pool, tokens, mask, sc=sc)

        out, small = [], []
        for i, init in enumerate(inits):
            final, _, s32 = heads.cascade(
                trunk_fn, head, cond, unc, seed + i, device, guidance_32, guidance, steps, anchor_until,
                type(head).factor, init, snap_mode(palette_snap), native.use_bf16, progress,
                mm.throw_exception_if_processing_interrupted,
            )
            out.append(final)
            small.append(s32)
        result = torch.from_numpy(np.stack(out)).float() / 255
        return result, 1 - result[..., 3], torch.from_numpy(np.stack(small)).float() / 255


class Head16Sampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE")
    RETURN_NAMES = ("rgba", "transparency", "sprite_32")
    DESCRIPTION = (
        "Draw a native 16x16 sprite from the prompt with the 16 px head (attach it with Pixel Art Head "
        "Loader on the d62-1224 Regular model). The head draws on the 16 px grid with binary transparency and a 1 px "
        "outline, sampled from the seed's noise (no 32 px anchor), then merges near-duplicate colours (colour_merge). "
        "sprite_32 is the base model's 32 px sprite from the same starting noise, for comparison: a related sprite, not "
        "the same design (some come out mirrored). LoRAs work under the head."
    )

    @classmethod
    def INPUT_TYPES(cls):
        req = _core().Sampler.INPUT_TYPES()["required"]
        return {
            "required": {
                "model": ("PIXEL_MODEL", {"tooltip": "A Solstice model with the 16 px head (Pixel Art Head Loader)"}),
                "conditioning": req["conditioning"],
                "seed": req["seed"],
                "steps": ("INT", {"default": 30, "min": 1, "max": 256,
                                  "tooltip": "Heun steps (30, as the head was tested)"}),
                "guidance": ("FLOAT", {"default": 4.0, "min": 0.0, "max": 20.0, "step": 0.1,
                                       "tooltip": "Guidance for the head (4, as the head was tested)"}),
                "colour_merge": ("BOOLEAN", {"default": True,
                                             "tooltip": "Merge near-duplicate colours (radius 8). Off: the raw output, "
                                             "about 110 colours with near-duplicate shades. Lone pixels are kept: "
                                             "single pixels matter at 16 px."}),
                "draw_32": ("BOOLEAN", {"default": True,
                                        "tooltip": "Also draw the base model's 32 px sprite from the same starting "
                                        "noise (the sprite_32 output). Off: sprite_32 is blank and the node runs "
                                        "about twice as fast."}),
                "preview_every": req["preview_every"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, conditioning, seed, steps, guidance, colour_merge, draw_32, preview_every):
        from comfy import model_management as mm
        from comfy.utils import ProgressBar

        if model.head is None:
            raise ValueError("Attach the 16 px head first: Pixel Art Head Loader between the model and this node")
        if model.head[1] != "head16":
            raise ValueError(f"This is a {model.head[1]} head; Pixel Art 16 px Head Sampler draws with the 16 px head "
                             "(head16). Use Pixel Art Head Sampler for the 64 px head.")
        if conditioning[0] != model.family:
            raise ValueError("Encoder and generator families must match")
        native, head = head_backend(model)
        device = native.device
        cond, unc = (tuple(v.to(device) for v in c) for c in conditioning[1:])
        if cond[0].shape[0] != 1:
            raise ValueError("Pixel Art 16 px Head Sampler takes one prompt (no batched conditions)")
        total = steps * (2 if draw_32 else 1)
        bar = ProgressBar(total)
        done = {"n": 0}

        def progress(stage, i, x):
            done["n"] += 1
            preview = None
            if preview_every and (i % preview_every == 0 or i == steps):
                img = Image.fromarray(heads.to_u8(x)[0])
                preview = ("PNG", img.resize((256, 256), Image.Resampling.NEAREST), None)
            bar.update_absolute(done["n"], total, preview)

        def trunk_fn(x, t, pool, tokens, mask, sc=None):
            return native.model(x, t, pool, tokens, mask, sc=sc)

        final, _, s32 = heads.sample16(
            trunk_fn, head, cond, unc, seed, device, guidance, steps, bool(colour_merge),
            guidance if draw_32 else None, native.use_bf16, progress, mm.throw_exception_if_processing_interrupted,
        )
        if s32 is None:
            s32 = np.zeros((32, 32, 4), np.uint8)
        result = torch.from_numpy(final[None]).float() / 255
        return result, 1 - result[..., 3], torch.from_numpy(s32[None]).float() / 255
