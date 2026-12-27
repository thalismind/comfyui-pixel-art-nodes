"""Build and render the sprite-composite example workflow (Pixel Art Sprite Composite + Pixel Art Inpaint).

    PYTHONPATH=path/to/ComfyUI:. python scripts/composite_example.py --models path/to/ComfyUI/models [--device cuda]

Writes example_workflows/sprite-composite.json (canvas), example_workflows/api/sprite-composite.api.json (API prompt)
and example_workflows/sprite-composite.png: the sprite, the background, the raw composite and the cohesive result,
each at 8x, with both graphs embedded as ComfyUI saves them. The nodes run here outside a ComfyUI server, with
`--models` as ComfyUI's models folder (pixel_art/pytorch/d62-1211/teacher.safetensors and
loras/snowy-landscape.safetensors must be there) and Solstice Prism 60M, which downloads on first use.
"""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
NAME = "sprite-composite"
SEED = 7
SPRITE = "red fox sitting, side view"
BACKGROUND = "snowy landscape, snow-covered pine trees on a white hill under a pale blue sky"
COHESION = "snowy landscape, red fox sitting in the snow, side view"
LORA = "snowy-landscape.safetensors"


def api_prompt(protect="keep sprite", strength=0.35):
    sampler = {"steps": 0, "guidance": 4.0, "preview_every": 2}
    return {
        "1": {"class_type": "PixelArtModelPicker",
              "inputs": {"family": "Solstice", "release": "d62-1211", "weight": "safetensors", "student": "teacher"}},
        "2": {"class_type": "PixelArtLoRA", "inputs": {"model": ["1", 0], "adapter": LORA, "strength": 0.75}},
        "3": {"class_type": "PixelArtTextEncoderLoader",
             "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["3", 0], "prompt": SPRITE}},
        "5": {"class_type": "PixelArtClipEncode",
              "inputs": {"model": ["2", 0], "clip": ["3", 0], "prompt": BACKGROUND}},
        "6": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["2", 0], "clip": ["3", 0], "prompt": COHESION}},
        "7": {"class_type": "PixelArtSampler",
              "inputs": {"model": ["1", 0], "conditioning": ["4", 0], "seed": SEED, **sampler}},
        "8": {"class_type": "PixelArtSampler",
              "inputs": {"model": ["2", 0], "conditioning": ["5", 0], "seed": SEED + 100, **sampler}},
        "9": {"class_type": "PixelArtSpriteComposite",
              "inputs": {"sprite": ["7", 0], "background": ["8", 0], "width": 32, "height": 32, "resize": "nearest",
                         "anchor": "bottom", "scale": 1, "offset_x": 0, "offset_y": 0, "protect": protect,
                         "ring_outside": 2, "ring_inside": 0}},
        "10": {"class_type": "PixelArtInpaint",
               "inputs": {"model": ["2", 0], "conditioning": ["6", 0], "image": ["9", 0], "edit_mask": ["9", 1],
                          "resample": 2, "strength": strength, "keep_silhouette": True, "seed": SEED, **sampler}},
        "20": {"class_type": "SaveImage", "inputs": {"images": ["10", 0], "filename_prefix": "composite/cohesive"}},
        "21": {"class_type": "SaveImage", "inputs": {"images": ["9", 0], "filename_prefix": "composite/raw"}},
    }


def run(api, models):
    """Run the graph's nodes in order (outside a ComfyUI server): sprite, background, composite, cohesive."""
    import torch

    from pixelart.clip import ClipEncode, ClipLoader
    from pixelart.composite import SpriteComposite
    from pixelart.equip_nodes import Inpaint
    from pixelart.nodes import Adapter, ModelPicker, Sampler

    real = __import__("folder_paths").get_folder_paths

    def folders(name):
        return [str(Path(models) / name)] if name in ("pixel_art", "loras") else real(name)

    def full(name, filename):
        path = Path(folders(name)[0]) / filename
        if not path.exists():
            raise FileNotFoundError(path)
        return str(path)

    with patch("folder_paths.get_folder_paths", side_effect=folders), \
            patch("folder_paths.get_full_path_or_raise", side_effect=full), \
            patch("folder_paths.get_filename_list", return_value=["pytorch/d62-1211/teacher.safetensors"]), \
            patch("comfy.utils.ProgressBar"):
        i = {k: v["inputs"] for k, v in api.items()}
        base = ModelPicker().load(**{k: i["1"][k] for k in ("family", "release", "weight", "student")})[0]
        scene = Adapter().apply(base, i["2"]["adapter"], i["2"]["strength"])[0]
        models_ = {"1": base, "2": scene}
        clip = ClipLoader().load(i["3"]["encoder"])[0]
        cond = {k: ClipEncode().encode(models_[i[k]["model"][0]], clip, i[k]["prompt"])[0] for k in ("4", "5", "6")}
        with torch.inference_mode():
            drawn = {}
            for k in ("7", "8"):
                s = i[k]
                drawn[k] = Sampler().generate(models_[s["model"][0]], cond[s["conditioning"][0]], s["seed"],
                                              s["steps"], s["guidance"], s["preview_every"])[0]
            c = i["9"]
            composite, redraw, _ = SpriteComposite().composite(
                drawn["7"], drawn["8"], c["width"], c["height"], c["resize"], c["anchor"], c["scale"], c["offset_x"],
                c["offset_y"], c["protect"], c["ring_outside"], c["ring_inside"])
            p = i["10"]
            cohesive = Inpaint().inpaint(models_[p["model"][0]], cond["6"], composite, redraw, p["resample"],
                                         p["strength"], p["keep_silhouette"], p["seed"], p["steps"], p["guidance"],
                                         p["preview_every"])[0]
    return drawn["7"], drawn["8"], composite, cohesive


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models", required=True, help="ComfyUI's models folder")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--protect", default="keep sprite")
    ap.add_argument("--strength", type=float, default=0.35)
    ap.add_argument("--out", help="write the PNG here instead of the example (for trying settings)")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = a.device == "cpu"
    import numpy as np
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    api = api_prompt(a.protect, a.strength)
    kit.TITLES = {"2": "Pixel Art LoRA (snowy landscape, trigger: snowy landscape)", "7": "Sprite",
                  "8": "Background (Snowy Landscape LoRA)", "10": "Cohesion pass (Pixel Art Inpaint)"}
    graph = kit.canvas(api, NODE_CLASS_MAPPINGS)
    images = run(api, a.models)
    sheet = Image.new("RGBA", (256 * len(images), 256))
    for n, image in enumerate(images):
        im = Image.fromarray((image[0].numpy() * 255).round().astype(np.uint8), "RGBA")
        sheet.paste(im.resize((256, 256), Image.Resampling.NEAREST), (256 * n, 0))
    info = PngInfo()
    info.add_text("prompt", json.dumps(api))
    info.add_text("workflow", json.dumps(graph))
    if a.out:
        sheet.save(a.out, pnginfo=info, optimize=True)
        print(f"wrote {a.out}", flush=True)
        return
    (EXAMPLES / f"{NAME}.json").write_text(json.dumps(graph, indent=2) + "\n")
    (EXAMPLES / "api" / f"{NAME}.api.json").write_text(json.dumps(api, indent=2) + "\n")
    sheet.save(EXAMPLES / f"{NAME}.png", pnginfo=info, optimize=True)
    changed = int(((images[3] - images[2]).abs().amax(-1) > 0.5 / 255).sum())
    print(f"wrote {NAME}.json, api/{NAME}.api.json, {NAME}.png ({changed} pixels changed by the cohesion pass)",
          flush=True)


if __name__ == "__main__":
    main()
