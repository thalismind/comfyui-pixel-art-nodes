"""Build and render the head64 example workflow (Pixel Art Head Loader + Pixel Art Head Sampler).

    PYTHONPATH=path/to/ComfyUI:. python scripts/head64_example.py --models path/to/ComfyUI/models [--device cpu]

Writes example_workflows/head64.json (canvas), example_workflows/api/head64.api.json (API prompt) and
example_workflows/head64.png: the 32 px sprite at 8x beside the 64 px sprite at 4x, with both graphs embedded as
ComfyUI saves them. The nodes run here outside a ComfyUI server, with `--models` as ComfyUI's models folder
(pixel_art/pytorch/d62-1224/teacher.safetensors must be there; the head downloads into solstice_heads/ on first use)
and Solstice Prism 60M, which downloads on first use.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
PROMPT = "red potion bottle with a cork, front view"
SEED = 11


def api_prompt():
    from pixelart import heads
    from pixelart.head_nodes import BUILTIN

    return {
        "1": {"class_type": "PixelArtModelPicker",
              "inputs": {"family": "Solstice", "release": "d62-1224", "weight": "safetensors", "student": "teacher"}},
        "2": {"class_type": "PixelArtHeadLoader",
              "inputs": {"model": ["1", 0], "head": BUILTIN, "hub_file": heads.HUB_FILE,
                         "hub_revision": heads.HUB_REVISION}},
        "3": {"class_type": "PixelArtTextEncoderLoader",
             "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["3", 0], "prompt": PROMPT}},
        "5": {"class_type": "PixelArtHeadSampler",
              "inputs": {"model": ["2", 0], "conditioning": ["4", 0], "seed": SEED, "steps": 30, "guidance": 3.0,
                         "guidance_32": 4.0, "anchor_until": 0.25, "palette_snap": "merge", "preview_every": 5}},
        "20": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "PixelArt-head64"}},
        "21": {"class_type": "SaveImage", "inputs": {"images": ["5", 2], "filename_prefix": "PixelArt-head64-32px"}},
    }


def run(api, models):
    """Run the graph's nodes in order (outside a ComfyUI server) and return the Head Sampler's outputs."""
    import torch

    from pixelart.clip import ClipEncode, ClipLoader
    from pixelart.head_nodes import HeadLoader, HeadSampler
    from pixelart.nodes import ModelPicker

    real = __import__("folder_paths").get_folder_paths

    def folders(name):
        return [str(Path(models) / name)] if name in ("pixel_art", "solstice_heads") else real(name)

    def full(name, filename):
        path = Path(folders(name)[0]) / filename
        if not path.exists():
            raise FileNotFoundError(path)
        return str(path)

    with patch("folder_paths.get_folder_paths", side_effect=folders), \
            patch("folder_paths.get_full_path_or_raise", side_effect=full), \
            patch("folder_paths.get_filename_list", return_value=["pytorch/d62-1224/teacher.safetensors"]), \
            patch("comfy.utils.ProgressBar"):
        i = {k: v["inputs"] for k, v in api.items()}
        model = ModelPicker().load(**{k: i["1"][k] for k in ("family", "release", "weight", "student")})[0]
        headed = HeadLoader().load(model, i["2"]["head"], i["2"]["hub_file"], i["2"]["hub_revision"])[0]
        clip = ClipLoader().load(i["3"]["encoder"])[0]
        cond = ClipEncode().encode(model, clip, i["4"]["prompt"])[0]
        s = i["5"]
        with torch.inference_mode():
            return HeadSampler().generate(headed, cond, s["seed"], s["steps"], s["guidance"], s["guidance_32"],
                                          s["anchor_until"], s["palette_snap"], s["preview_every"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="ComfyUI's models folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--save-raw", help="also save the 64 px and 32 px sprites at 1x into this folder")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = a.device == "cpu"
    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    api = api_prompt()
    kit.TITLES = {}
    graph = kit.canvas(api, NODE_CLASS_MAPPINGS)
    rgba, _, s32 = run(api, a.models)
    big = Image.fromarray((rgba[0].numpy() * 255).round().astype(np.uint8), "RGBA")
    small = Image.fromarray((s32[0].numpy() * 255).round().astype(np.uint8), "RGBA")
    if a.save_raw:
        Path(a.save_raw).mkdir(parents=True, exist_ok=True)
        big.save(Path(a.save_raw) / "head64.png")
        small.save(Path(a.save_raw) / "head64-32px.png")
    sheet = Image.new("RGBA", (512, 256))
    sheet.paste(small.resize((256, 256), Image.Resampling.NEAREST), (0, 0))
    sheet.paste(big.resize((256, 256), Image.Resampling.NEAREST), (256, 0))
    info = PngInfo()
    info.add_text("prompt", json.dumps(api))
    info.add_text("workflow", json.dumps(graph))
    (EXAMPLES / "head64.json").write_text(json.dumps(graph, indent=2) + "\n")
    (EXAMPLES / "api" / "head64.api.json").write_text(json.dumps(api, indent=2) + "\n")
    sheet.save(EXAMPLES / "head64.png", pnginfo=info, optimize=True)
    colours = len(np.unique(np.asarray(big).reshape(-1, 4), axis=0))
    print(f"wrote head64.json, api/head64.api.json, head64.png ({colours} RGBA values in the 64 px sprite)", flush=True)


if __name__ == "__main__":
    main()
