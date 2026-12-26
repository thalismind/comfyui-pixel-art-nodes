"""Pixel Art Save Image and Pixel Art Preview Image: ComfyUI's Save Image and Preview Image, plus the A1111
``parameters`` text chunk (a1111.py) beside ComfyUI's own ``prompt`` and ``workflow`` chunks."""

import json
import random
from pathlib import Path

import folder_paths
import numpy as np
from PIL import Image
from PIL.PngImagePlugin import PngInfo

from . import a1111
from .backend import CATALOG
from .picker import choices, release_files

FOLDER = "pixel_art"
METADATA_TOOLTIP = (
    "Also write the A1111 `parameters` text (prompt, steps, sampler, CFG scale, seed, size, the model and LoRA file "
    "names with their AutoV2 hashes, version) that A1111/Forge PNG Info and Civitai read, traced from the nearest "
    "Pixel Art sampler upstream. File names only, never paths. The first save of a model reads the whole file "
    "once to hash it; the hash is cached by path, size and modification time. ComfyUI's own workflow metadata is "
    "kept either way (and ComfyUI's --disable-metadata turns all of it off)."
)


def resolve_model(kind, inputs):
    """The checkpoint file a model picker or loader uses (a picker file not downloaded yet: its future path)."""
    if kind == "PixelArtLoader":
        name = inputs.get("checkpoint")
        return name and folder_paths.get_full_path(FOLDER, name)
    key = tuple(inputs.get(f) for f in ("family", "release", "weight", "student"))
    installed = choices().get(key)
    if installed:
        return folder_paths.get_full_path(FOLDER, installed)
    relpath = release_files().get(key)
    return relpath and Path(folder_paths.get_folder_paths(FOLDER)[0]) / relpath


def resolve_lora(name):
    return name and folder_paths.get_full_path("loras", name)


def parameters_for(prompt, unique_id, images):
    """One A1111 infotext (or None) per image of the batch."""
    count, height, width = images.shape[0], images.shape[1], images.shape[2]
    if not prompt or unique_id is None:
        return [None] * count
    try:
        return a1111.graph_parameters(prompt, unique_id, count, (width, height), resolve_model, resolve_lora, CATALOG)
    except Exception as e:  # metadata must never cost the image
        print(f"Pixel Art Save Image: no A1111 metadata ({type(e).__name__}: {e})")
        return [None] * count


class SaveImage:
    CATEGORY = "Pixel Art"
    FUNCTION = "save_images"
    RETURN_TYPES = ()
    OUTPUT_NODE = True
    DESCRIPTION = (
        "Save Image with A1111-style metadata: the PNG keeps ComfyUI's workflow and also gets the `parameters` text "
        "that A1111/Forge PNG Info and Civitai read (Civitai links the model and LoRAs by their hashes)."
    )

    def __init__(self):
        self.output_dir = folder_paths.get_output_directory()
        self.type = "output"
        self.prefix_append = ""
        self.compress_level = 4

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "The images to save."}),
                "filename_prefix": ("STRING", {"default": "PixelArt"}),
                "a1111_metadata": ("BOOLEAN", {"default": True, "tooltip": METADATA_TOOLTIP}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    def save_images(self, images, filename_prefix="PixelArt", a1111_metadata=True, prompt=None, extra_pnginfo=None,
                    unique_id=None):
        from comfy.cli_args import args

        filename_prefix += self.prefix_append
        folder, filename, counter, subfolder, _ = folder_paths.get_save_image_path(
            filename_prefix, self.output_dir, images[0].shape[1], images[0].shape[0]
        )
        with_metadata = not args.disable_metadata
        parameters = (
            parameters_for(prompt, unique_id, images) if with_metadata and a1111_metadata else [None] * len(images)
        )
        results = []
        for number, (image, text) in enumerate(zip(images, parameters)):
            img = Image.fromarray(np.clip(255.0 * image.cpu().numpy(), 0, 255).astype(np.uint8))
            metadata = None
            if with_metadata:
                metadata = PngInfo()
                if prompt is not None:
                    metadata.add_text("prompt", json.dumps(prompt))
                for key, value in (extra_pnginfo or {}).items():
                    metadata.add_text(key, json.dumps(value))
                if text:
                    metadata.add_text("parameters", text)  # iTXt when the prompt is not Latin-1, as A1111 writes it
            file = f"{filename.replace('%batch_num%', str(number))}_{counter:05}_.png"
            img.save(Path(folder) / file, pnginfo=metadata, compress_level=self.compress_level)
            results.append({"filename": file, "subfolder": subfolder, "type": self.type})
            counter += 1
        return {"ui": {"images": results}}


class PreviewImage(SaveImage):
    DESCRIPTION = "Preview Image with A1111-style metadata in the temporary PNG (see Pixel Art Save Image)."

    def __init__(self):
        self.output_dir = folder_paths.get_temp_directory()
        self.type = "temp"
        self.prefix_append = "_temp_" + "".join(random.choice("abcdefghijklmnopqrstuvwxyz") for _ in range(5))
        self.compress_level = 1

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE",),
                "a1111_metadata": ("BOOLEAN", {"default": True, "tooltip": METADATA_TOOLTIP}),
            },
            "hidden": {"prompt": "PROMPT", "extra_pnginfo": "EXTRA_PNGINFO", "unique_id": "UNIQUE_ID"},
        }

    def save_images(self, images, a1111_metadata=True, prompt=None, extra_pnginfo=None, unique_id=None):
        return super().save_images(images, "PixelArt", a1111_metadata, prompt, extra_pnginfo, unique_id)
