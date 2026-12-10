"""Write the node side of the tileset parity fixture shared with the release's generate.py.

    python scripts/tileset_parity.py OUT CHECKPOINT LORA [--cpu] [MODE ...]

Runs Pixel Art Tileset Sampler's own generate() for each pair and mode (default: sheet, compose, plain), with seed
42, CHECKPOINT (the l62-1204 Regular model, teacher.safetensors), the tileset LoRA at strength 1.0, the T5Gemma-2b
encoder from the HF cache (bf16 on CUDA, fp32 on CPU, as the node's loader picks), guidance 4 and the checkpoint's
sampler and steps. Writes OUT/node/<mode>/<upper>-on-<lower>.npy, [16, 32, 32, 4] uint8 tiles in index order, and
<upper>-on-<lower>.json with the seed used. Compare with generate.py's tiles for the same pairs:

    python generate.py pytorch/l62-1204/teacher.safetensors --lora tileset.safetensors --seed 42 \
        --tileset "gold coins" "red velvet fabric" --tileset-mode sheet --output OUT/generate/sheet/...

Needs no ComfyUI install (the node's requirements.txt is enough): when `comfy` is not importable, the few ComfyUI
modules the node imports are stubbed.
"""

import json
import sys
import time
import types
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
PAIRS = [("gold coins", "red velvet fabric"), ("toxic green slime", "cobblestones")]
SEED = 42
ENCODER = "google/t5gemma-2b-2b-ul2"


def stub_comfy(device):
    """Minimal folder_paths / comfy modules for running the node outside ComfyUI."""
    try:
        import comfy  # noqa: F401
        import folder_paths  # noqa: F401

        return
    except ImportError:
        pass
    folder_paths = types.ModuleType("folder_paths")
    folder_paths.models_dir = str(ROOT / "models")
    folder_paths.add_model_folder_path = lambda *a, **k: None
    folder_paths.get_filename_list = lambda name: []
    folder_paths.get_folder_paths = lambda name: []
    comfy = types.ModuleType("comfy")
    mm = types.ModuleType("comfy.model_management")
    mm.get_torch_device = mm.text_encoder_device = lambda: torch.device(device)
    mm.throw_exception_if_processing_interrupted = lambda: None
    mm.unload_all_models = lambda *a, **k: None
    utils = types.ModuleType("comfy.utils")

    class ProgressBar:
        def __init__(self, total):
            pass

        def update_absolute(self, *a):
            pass

    utils.ProgressBar = ProgressBar
    comfy.model_management, comfy.utils = mm, utils
    sys.modules.update(
        {"folder_paths": folder_paths, "comfy": comfy, "comfy.model_management": mm, "comfy.utils": utils}
    )


class Clip:
    """The node's T5Gemma tower and tokenizer behind the two CLIP methods ClipEncode calls."""

    def __init__(self, device):
        from pixelart.clip import Tokenizer, Tower, compute_dtype

        dtype = compute_dtype("Solstice", False, "default", device)
        self.cond_stage_model = Tower("Solstice", ENCODER, "default", dtype, device)
        self.tokenizer = Tokenizer(ENCODER)

    def tokenize(self, text):
        return self.tokenizer.tokenize_with_weights(text)

    def encode_from_tokens(self, tokens, return_dict=True):
        hidden, pool, extra = self.cond_stage_model.encode_token_weights(tokens)
        return {"cond": hidden, "pooled_output": pool, **extra}


def main(out, checkpoint, lora, device, modes):
    stub_comfy(device)
    sys.path.insert(0, str(ROOT))
    from pixelart.nodes import Spec, TilesetSampler

    model = Spec("Solstice", Path(checkpoint), adapters=((str(lora), 1.0),))
    clip = Clip(torch.device(device))
    for mode in modes:
        folder = Path(out) / "node" / mode
        folder.mkdir(parents=True, exist_ok=True)
        for upper, lower in PAIRS:
            name = f"{upper}-on-{lower}".replace(" ", "-")
            start = time.time()
            tiles, _, seed = TilesetSampler().generate(model, clip, upper, lower, mode, SEED, 0, 4.0, 0)
            np.save(folder / f"{name}.npy", (tiles.numpy() * 255).round().astype(np.uint8))
            (folder / f"{name}.json").write_text(json.dumps({"seed": seed}) + "\n")
            print(f"{mode} {name} seed {seed} {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    rest = [a for a in sys.argv[1:] if a != "--cpu"]
    if len(rest) < 3:
        sys.exit(__doc__)
    device = "cpu" if "--cpu" in sys.argv or not torch.cuda.is_available() else "cuda"
    modes = [a for a in rest[3:] if a in ("sheet", "compose", "plain")] or ("sheet", "compose", "plain")
    main(*rest[:3], device, modes)
