"""Build and render the head16 example workflow (Pixel Art Head Loader + Pixel Art 16 px Head Sampler).

    PYTHONPATH=path/to/ComfyUI:. python scripts/head16_example.py --models path/to/ComfyUI/models [--device cpu]

Writes example_workflows/head16.json (canvas), example_workflows/api/head16.api.json (API prompt) and
example_workflows/head16.png: the base model's 32 px sprite from the same starting noise at 8x beside the 16 px sprite
at 16x, with both graphs embedded as ComfyUI saves them. The nodes run here outside a ComfyUI server, with `--models` as
ComfyUI's models folder (pixel_art/pytorch/d62-1224/teacher.safetensors must be there; the head downloads into
solstice_heads/ on first use) and Solstice Prism 60M, which downloads on first use. --sheet PATH also draws a sheet
of more prompts (32 px | 16 px pairs) for checking by eye; it is not part of the example.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
PROMPT = "red potion bottle with a cork, front view"
SEED = 11
SHEET = ["red potion bottle with a cork, front view", "iron sword with a brown leather grip and a gold crossguard, "
         "pointing up, front view", "wooden treasure chest with gold trim, closed, three-quarter view",
         "brass oil lantern with a glowing yellow flame, front view", "red apple with a green leaf, front view",
         "pink frosted donut with sprinkles, front view", "lighthouse with red and white stripes and a glowing top, "
         "front view", "small wooden cottage with a red roof and a chimney, three-quarter view, facing front-left",
         "white rabbit with pink ears, sitting, side view, facing right", "green slime blob with a glossy highlight "
         "and an angry red face, front view", "old man with a white beard in a blue wizard robe holding a wooden staff, "
         "front view, facing the viewer", "woman in a green dress with long brown hair, standing, front view, facing "
         "the viewer"]


def api_prompt(prompt=PROMPT, seed=SEED):
    from pixelart import heads
    from pixelart.head_nodes import BUILTIN16

    return {
        "1": {"class_type": "PixelArtModelPicker",
              "inputs": {"family": "Solstice", "release": "d62-1224", "weight": "safetensors", "student": "teacher"}},
        "2": {"class_type": "PixelArtHeadLoader",
              "inputs": {"model": ["1", 0], "head": BUILTIN16, "hub_file": heads.HUB16_FILE,
                         "hub_revision": heads.HUB16_REVISION}},
        "3": {"class_type": "PixelArtTextEncoderLoader",
             "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["3", 0], "prompt": prompt}},
        "5": {"class_type": "PixelArtHead16Sampler",
              "inputs": {"model": ["2", 0], "conditioning": ["4", 0], "seed": seed, "steps": 30, "guidance": 4.0,
                         "colour_merge": True, "draw_32": True, "preview_every": 5}},
        "20": {"class_type": "SaveImage", "inputs": {"images": ["5", 0], "filename_prefix": "PixelArt-head16"}},
        "21": {"class_type": "SaveImage", "inputs": {"images": ["5", 2], "filename_prefix": "PixelArt-head16-32px"}},
    }


def run(api, models, prompts=None):
    """Run the graph's nodes in order (outside a ComfyUI server); the 16 px Head Sampler's outputs for the graph's
    prompt, or for each of `prompts` (same seed) when given."""
    import torch

    from pixelart.clip import ClipEncode, ClipLoader
    from pixelart.head_nodes import Head16Sampler, HeadLoader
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
        s = i["5"]
        out = []
        for prompt in prompts or [i["4"]["prompt"]]:
            cond = ClipEncode().encode(model, clip, prompt)[0]
            with torch.inference_mode():
                out.append(Head16Sampler().generate(headed, cond, s["seed"], s["steps"], s["guidance"],
                                                    s["colour_merge"], s["draw_32"], s["preview_every"]))
        return out if prompts else out[0]


def to_img(t):
    import numpy as np
    from PIL import Image

    return Image.fromarray((t[0].numpy() * 255).round().astype(np.uint8), "RGBA")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="ComfyUI's models folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--save-raw", help="also save the 16 px and 32 px sprites at 1x into this folder")
    ap.add_argument("--sheet", help="also draw the check sheet (32 px | 16 px pairs for more prompts) to this PNG")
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
    small, big = to_img(rgba), to_img(s32)
    if a.save_raw:
        Path(a.save_raw).mkdir(parents=True, exist_ok=True)
        small.save(Path(a.save_raw) / "head16.png")
        big.save(Path(a.save_raw) / "head16-32px.png")
    sheet = Image.new("RGBA", (512, 256))
    sheet.paste(big.resize((256, 256), Image.Resampling.NEAREST), (0, 0))
    sheet.paste(small.resize((256, 256), Image.Resampling.NEAREST), (256, 0))
    info = PngInfo()
    info.add_text("prompt", json.dumps(api))
    info.add_text("workflow", json.dumps(graph))
    (EXAMPLES / "head16.json").write_text(json.dumps(graph, indent=2) + "\n")
    (EXAMPLES / "api" / "head16.api.json").write_text(json.dumps(api, indent=2) + "\n")
    sheet.save(EXAMPLES / "head16.png", pnginfo=info, optimize=True)
    colours = len(np.unique(np.asarray(small).reshape(-1, 4), axis=0))
    print(f"wrote head16.json, api/head16.api.json, head16.png ({colours} RGBA values in the 16 px sprite)", flush=True)
    if a.sheet:
        outs = run(api, a.models, SHEET)
        cols = 4
        rows = -(-len(outs) // cols)
        check = Image.new("RGBA", (cols * 272, rows * 144), (40, 44, 60, 255))
        for k, (r16, _, r32) in enumerate(outs):
            x, y = (k % cols) * 272, (k // cols) * 144
            check.paste(to_img(r32).resize((128, 128), Image.Resampling.NEAREST), (x + 4, y + 8), to_img(r32).resize((128, 128), Image.Resampling.NEAREST))
            check.paste(to_img(r16).resize((128, 128), Image.Resampling.NEAREST), (x + 140, y + 8), to_img(r16).resize((128, 128), Image.Resampling.NEAREST))
        check.save(a.sheet)
        print(f"wrote {a.sheet}", flush=True)


if __name__ == "__main__":
    main()
