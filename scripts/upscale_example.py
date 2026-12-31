"""Build the upscale example workflow, and its image and the method comparison from a running ComfyUI.

    PYTHONPATH=path/to/ComfyUI:. python scripts/upscale_example.py                               # the JSON files
    PYTHONPATH=path/to/ComfyUI:. python scripts/upscale_example.py --server http://127.0.0.1:8188   # and the pictures

The server needs this pack. The example PNG shows the sprite and its three upscales, each enlarged to 384x384 by a whole
number. images/upscale-methods.png shows every method on three sprites the same way.
"""

import argparse
import io
import json
import time
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
NAME = "upscale"
TILE = 384  # 32, 64, 96 and 128 px all fit a whole number of times
PROMPT = "green frog sitting, front view"
COMPARED = ("red fox sitting, side view", "wizard with a wooden staff and a blue robe, front view",
            "red dragon with spread wings, side view")
THIN = "thin lines (Scale2x / Scale3x)"
SHOWN = (("MMPX", 2), (THIN, 3), ("xBR", 4))
METHODS = (("nearest", 2), ("Scale2x", 2), ("Scale3x", 3), ("MMPX", 2), ("xBR", 3), (THIN, 2), (THIN, 3))
NOTE = """# Upscale a sprite

**Pixel Art Upscale** enlarges a finished sprite without a model. This workflow draws one 32x32 sprite and enlarges it three ways.

**Pick a method**
- **nearest**: every pixel becomes a block. Any size.
- **Scale2x** (2x, 4x) and **Scale3x** (3x): round corners and diagonals.
- **MMPX** (2x, 4x): smooths diagonals, keeps square corners.
- **xBR** (2x, 3x, 4x): blends along edges, which adds colours. Turn on `snap_palette` to go back to the sprite's own.
- **thin lines** (2x, 3x): Scale2x or Scale3x, then lines thinned to 1 px.

**Your own picture**: use Load Image, and connect its MASK to `mask`. The picture must be at its real size, one pixel per pixel.
"""


def drawn(prompt, seed=42):
    """The nodes that draw one sprite: node 5 is the sampler."""
    return {
        "1": {"class_type": "PixelArtModelPicker", "inputs": {
            "family": "Solstice", "release": "d62-1224", "weight": "safetensors", "student": "student-20-step"}},
        "2": {"class_type": "PixelArtTextEncoderLoader",
              "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["2", 0], "prompt": prompt}},
        "5": {"class_type": "PixelArtSampler", "inputs": {"model": ["1", 0], "conditioning": ["4", 0], "seed": seed,
              "steps": 0, "guidance": 4.0, "preview_every": 0}},
    }


def save(node, prefix):
    return {"class_type": "SaveImage", "inputs": {"images": [node, 0], "filename_prefix": f"{NAME}/{prefix}"}}


def api_prompt():
    api = {**drawn(PROMPT), "6": save("5", "sprite")}
    for n, (method, scale) in enumerate(SHOWN):
        api[str(7 + 2 * n)] = {"class_type": "PixelArtUpscale", "inputs": {
            "image": ["5", 0], "method": method, "scale": scale, "match_similar": True, "hard_alpha": True,
            "snap_palette": False}}
        api[str(8 + 2 * n)] = save(str(7 + 2 * n), f"{method.split()[0].lower()}-{scale}x")
    return api


def canvas(api):
    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    kit.TITLES = {"4": "What to draw", "5": "Draw the sprite", "6": "Save: 32x32 sprite", "7": "MMPX, 64x64",
                  "9": "Thin lines, 96x96", "11": "xBR, 128x128", "8": "Save: MMPX", "10": "Save: thin lines",
                  "12": "Save: xBR"}
    graph = kit.canvas(api, NODE_CLASS_MAPPINGS)
    places = {1: (20, 40), 2: (20, 260), 4: (400, 40), 5: (400, 220), 6: (400, 700),
              7: (800, 40), 8: (800, 300), 9: (1180, 40), 10: (1180, 300), 11: (1560, 40), 12: (1560, 300)}
    sizes = {"PixelArtClipEncode": [340, 130], "PixelArtModelPicker": [340, 170], "SaveImage": [340, 400],
             "PixelArtTextEncoderLoader": [340, 130], "PixelArtSampler": [340, 430], "PixelArtUpscale": [340, 210]}
    for node in graph["nodes"]:
        node["pos"], node["size"] = list(places[node["id"]]), sizes[node["type"]]
    graph["nodes"].append({
        "id": 13, "type": "MarkdownNote", "pos": [-440, 40], "size": [420, 520], "flags": {},
        "order": len(graph["nodes"]), "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "title": "How to use", "widgets_values": [NOTE]})
    graph["last_node_id"] = 13
    return graph


def results(server, api):
    """Queue the prompt, wait, and return {node id: the first image}."""
    from PIL import Image

    def call(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(server + path, body, {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=60).read()

    run = json.loads(call("/prompt", {"prompt": api}))["prompt_id"]
    for _ in range(600):
        history = json.loads(call(f"/history/{run}")).get(run)
        if history:
            break
        time.sleep(0.5)
    if not history or history["status"]["status_str"] != "success":
        raise RuntimeError(f"the workflow did not finish: {history and history['status']}")
    return {node: Image.open(io.BytesIO(call("/view?" + urllib.parse.urlencode(out["images"][0])))).convert("RGBA")
            for node, out in history["outputs"].items() if out.get("images")}


def tile(image):
    from PIL import Image

    assert TILE % image.width == 0 and image.width == image.height
    return image.resize((TILE, TILE), Image.Resampling.NEAREST)


def comparison(sprites):
    """Every method on each sprite, with the method and the size above its column."""
    import numpy as np
    import torch
    from PIL import Image, ImageDraw, ImageFont

    from pixelart.upscale import upscale

    batch = torch.from_numpy(np.stack([np.array(s) for s in sprites])).float() / 255
    head = 56
    sheet = Image.new("RGBA", (TILE * len(METHODS), head + TILE * len(sprites)), (196, 196, 200, 255))
    draw, font = ImageDraw.Draw(sheet), ImageFont.load_default(26)
    for x, (method, scale) in enumerate(METHODS):
        draw.text((TILE * x + TILE // 2, head // 2), f"{method.split(' (')[0]}, {scale}x", (20, 20, 24), font, "mm")
        for y, out in enumerate(upscale(batch, method, scale)):
            image = Image.fromarray((out.numpy() * 255).round().astype(np.uint8), "RGBA")
            sheet.alpha_composite(tile(image), (TILE * x, head + TILE * y))
    sheet.convert("RGB").save(ROOT / "images" / "upscale-methods.png", optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="a running ComfyUI with this pack; also draws the pictures")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = True
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    api = api_prompt()
    graph = canvas(api)
    (EXAMPLES / f"{NAME}.json").write_text(json.dumps(graph, indent=2) + "\n")
    (EXAMPLES / "api" / f"{NAME}.api.json").write_text(json.dumps(api, indent=2) + "\n")
    if a.server:
        server = a.server.rstrip("/")
        got = results(server, api)
        sheet = Image.new("RGBA", (4 * TILE, TILE))
        for x, node in enumerate(("6", "8", "10", "12")):
            sheet.paste(tile(got[node]), (TILE * x, 0))
        info = PngInfo()
        info.add_text("prompt", json.dumps(api))
        info.add_text("workflow", json.dumps(graph))
        sheet.save(EXAMPLES / f"{NAME}.png", pnginfo=info, optimize=True)
        comparison([results(server, {**drawn(p), "6": save("5", "compared")})["6"] for p in COMPARED])
    print(f"wrote {NAME}", flush=True)


if __name__ == "__main__":
    main()
