"""Build the recolour and retexture example workflows, and their images from a running ComfyUI.

    PYTHONPATH=path/to/ComfyUI:. python scripts/restyle_examples.py                               # the JSON files
    PYTHONPATH=path/to/ComfyUI:. python scripts/restyle_examples.py --server http://127.0.0.1:8188   # and the PNGs

The server needs this pack and example_workflows/recolour-retexture-input.png in its input folder. Each PNG shows two
rows at 8x, the source and its four results: a sprite drawn in the workflow, then the input picture.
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
INPUT = "recolour-retexture-input.png"
SOURCE = "green dragon with spread wings, side view"
PROMPTS = {
    "recolour": ("red dragon with spread wings, side view", "purple rocket, front view"),
    "retexture": ("dragon with spread wings made of ice, side view", "rocket made of solid gold, front view"),
}
NOTES = {
    "recolour": """# Recolour a sprite

**Pixel Art Shading Guide** keeps the source's outline and its light and dark. The prompt gives the new colour.

**Change these**
- **New look** prompts: `<new colour> <subject>, <view>`. Put the colour first and leave the old colour out.
- **Your picture**: a sprite with a transparent background. Enlarged pixel art is fine.

Each sampler draws 4 seeds: keep the one you like, or change `seed` for more.

**If it isn't right**
- Pale or yellow colours on a very dark sprite come out dark: lower `strength` to 0.1-0.3.
- The whole sprite changes. For one part only, use the Equipment swap example.

Using only one of the two rows? Select the nodes of the other and press Ctrl+M to turn it off.
""",
    "retexture": """# Change the material

**Pixel Art Structure Guide** keeps the source's shape and dark outline. The prompt fills it with a new material.

**Change these**
- **New look** prompts: `<subject> made of <material>, <view>`. Always name the subject.
- **Your picture**: a sprite with a transparent background. Enlarged pixel art is fine.

Each sampler draws 4 seeds: keep the one you like, or change `seed` for more. Details inside the shape are redrawn.

**If it isn't right**
- Leave `exact` on.
- Ice, gold, emerald, snow and flowers work best. Autumn leaves rarely work, and thin weapons and tools are hit and miss.

Using only one of the two rows? Select the nodes of the other and press Ctrl+M to turn it off.
""",
}
TITLES = {"4": "Sprite to change", "5": "Draw the sprite", "6": "New look", "9": "Save: drawn sprite",
          "10": "Your picture", "11": "New look", "14": "Save: your picture"}
POSITIONS = {"1": (20, 400), "2": (20, 640), "4": (400, 80), "5": (400, 260), "6": (800, 80), "7": (800, 260),
             "8": (1200, 80), "9": (1560, 80), "10": (400, 820), "11": (800, 820), "12": (800, 1000),
             "13": (1200, 820), "14": (1560, 820)}


def api_prompt(name):
    drawn, own = PROMPTS[name]

    def text(prompt):
        return {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["2", 0], "prompt": prompt}}

    def guide(image, mask=None):
        inputs = {"source": [image, 0], **({} if mask is None else {"source_mask": [image, mask]})}
        if name == "recolour":
            return {"class_type": "PixelArtShadingGuide",
                    "inputs": {"strength": 0.7, "t_end": 0.2, "match_brightness": True, **inputs}}
        return {"class_type": "PixelArtStructureGuide",
                "inputs": {"shape": "mask", "strength": 1.0, "t_end": 0.2, "exact": True, "invert_mask": False, **inputs}}

    def sampler(cond, seed, guides=None):
        inputs = {"model": ["1", 0], "conditioning": [cond, 0], "seed": seed, "steps": 0, "guidance": 4.0,
                  "preview_every": 0}
        return {"class_type": "PixelArtSampler",
                "inputs": inputs if guides is None else {**inputs, "guides": [guides, 0], "batch_size": 4}}

    def save(images, prefix):
        return {"class_type": "SaveImage", "inputs": {"images": [images, 0], "filename_prefix": f"{name}/{prefix}"}}

    return {
        "1": {"class_type": "PixelArtModelPicker", "inputs": {
            "family": "Solstice", "release": "d62-1224", "weight": "safetensors", "student": "student-20-step"}},
        "2": {"class_type": "PixelArtTextEncoderLoader",
              "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": text(SOURCE), "5": sampler("4", 42), "6": text(drawn), "7": guide("5"), "8": sampler("6", 1, "7"),
        "9": save("8", "drawn"),
        "10": {"class_type": "LoadImage", "inputs": {"image": INPUT}}, "11": text(own), "12": guide("10", 1),
        "13": sampler("11", 1, "12"), "14": save("13", "own"),
    }


def canvas(name, api):
    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    kit.TITLES = TITLES
    graph = kit.canvas(api, NODE_CLASS_MAPPINGS)
    for node in graph["nodes"]:
        node["pos"] = list(POSITIONS[str(node["id"])])
        node["size"] = {"PixelArtClipEncode": [340, 130], "PixelArtModelPicker": [340, 170],
                        "PixelArtTextEncoderLoader": [340, 130], "SaveImage": [340, 420], "LoadImage": [340, 400],
                        "PixelArtShadingGuide": [340, 200], "PixelArtStructureGuide": [340, 400],
                        "PixelArtSampler": [320, 420]}[node["type"]]
        if node["type"] == "LoadImage":
            node["widgets_values"] = [INPUT, "image"]
    graph["nodes"].append({
        "id": 15, "type": "MarkdownNote", "pos": [-420, 40], "size": [400, 560], "flags": {},
        "order": len(graph["nodes"]), "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "title": "How to use", "widgets_values": [NOTES[name]]})
    graph["last_node_id"] = 15
    graph["groups"] = [
        {"id": 1, "title": "A sprite drawn here", "bounding": [385, 10, 1530, 710], "color": "#3f789e", "font_size": 24,
         "flags": {}},
        {"id": 2, "title": "Your own PNG", "bounding": [385, 750, 1530, 670], "color": "#8a6d3b", "font_size": 24,
         "flags": {}}]
    return graph


def results(server, api):
    """Queue the prompt with previews of the two sources added, wait, and return {node id: [PIL images]}."""
    from PIL import Image

    def call(path, data=None):
        body = None if data is None else json.dumps(data).encode()
        request = urllib.request.Request(server + path, body, {"Content-Type": "application/json"})
        return urllib.request.urlopen(request, timeout=60).read()

    extra = {"20": {"class_type": "PreviewImage", "inputs": {"images": ["5", 0]}}}
    run = json.loads(call("/prompt", {"prompt": {**api, **extra}}))["prompt_id"]
    for _ in range(600):
        history = json.loads(call(f"/history/{run}")).get(run)
        if history:
            break
        time.sleep(0.5)
    if not history or history["status"]["status_str"] != "success":
        raise RuntimeError(f"the workflow did not finish: {history and history['status']}")
    return {node: [Image.open(io.BytesIO(call("/view?" + urllib.parse.urlencode(i)))).convert("RGBA")
                   for i in out["images"]] for node, out in history["outputs"].items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="a running ComfyUI with this pack; also draws the PNGs")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = True
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo

    for name in PROMPTS:
        api = api_prompt(name)
        graph = canvas(name, api)
        (EXAMPLES / f"{name}.json").write_text(json.dumps(graph, indent=2) + "\n")
        (EXAMPLES / "api" / f"{name}.api.json").write_text(json.dumps(api, indent=2) + "\n")
        if a.server:
            got = results(a.server.rstrip("/"), api)
            sheet = Image.new("RGBA", (5 * 256, 2 * 256))
            for y, row in enumerate((got["20"] + got["9"], [Image.open(EXAMPLES / INPUT).convert("RGBA")] + got["14"])):
                for x, im in enumerate(row):
                    sheet.paste(im.resize((256, 256), Image.Resampling.NEAREST), (256 * x, 256 * y))
            info = PngInfo()
            info.add_text("prompt", json.dumps(api))
            info.add_text("workflow", json.dumps(graph))
            sheet.save(EXAMPLES / f"{name}.png", pnginfo=info, optimize=True)
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
