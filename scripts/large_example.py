"""Build the 48 px sprite example workflow, and its image and the method comparison from a running ComfyUI.

    PYTHONPATH=path/to/ComfyUI:. python scripts/large_example.py                               # the JSON files
    PYTHONPATH=path/to/ComfyUI:. python scripts/large_example.py --server http://127.0.0.1:8188   # and the pictures
    PYTHONPATH=path/to/ComfyUI:. python scripts/large_example.py --server http://127.0.0.1:8188 --size 64  # only the 64 px picture

The server needs this pack. The example PNG shows the 32 px sprite and the three 48 px ones, each enlarged to 384x384 by
a whole number. images/48px-methods.png shows the same four for more subjects, and
images/64px-methods.png shows them at 64 px on the Regular model.
"""

import argparse
import json

from scripts.upscale_example import EXAMPLES, ROOT, TILE, drawn, results, tile

NAME = "sprite-48px"
SEED = 42
PROMPT = "knight in silver armour with a red cape, holding a sword and a round blue shield, standing, front view"
COMPARED = ((PROMPT, SEED), ("orange tabby cat sitting, front view", 42),
            ("small stone cottage with a red tiled roof and a chimney, front view", 42),
            ("red pickup truck, side view, facing right", 42))
# From the 48 px research page's prompts and seeds
COMPARED_64 = (("knight in silver plate armour with a red cape, holding a steel sword pointing up and a blue round shield, "
                "standing, front view, facing the viewer", 31001),
               ("grey owl with yellow eyes perched on a brown branch, front view, facing the viewer", 31061),
               ("small stone cottage with a red tiled roof, a wooden door and a chimney, front view", 31131),
               ("long green crocodile with a long tail and open jaws, side view, facing right", 31141))
COLUMNS = ("32x32", "direct, {0}x{0}", "hires fix, {0}x{0}", "partial first pass, {0}x{0}")
NOTE = """# Draw a 48x48 sprite

**Pixel Art 48 px Sampler** draws 48x48 sprites with the normal 32 px Solstice model. No extra files are needed. This workflow draws one 32x32 sprite and three 48x48 ones from the same prompt and seed.

**Pick a method**
- **direct**: draws on the 48x48 canvas from noise. A new sprite, not the seed's 32x32 one.
- **hires fix**: enlarges a finished 32x32 sprite and redraws its detail. Same pose.
- **partial first pass**: stops the 32x32 sprite partway and finishes it at 48x48. Close to hires fix, with less work.

**`switch_level`** (hires fix and partial first pass): lower stays closer to the 32x32 sprite, higher redraws more. Start at 0.6.

**Your own sprite**: choose hires fix, connect Load Image to `image` and its MASK to `mask`, and describe the sprite in the prompt.
"""


def api_prompt(prompt=PROMPT, seed=SEED, prefix=NAME, size=48, student=None):
    def save(node, name):
        return {"class_type": "PixelArtSaveImage", "inputs": {
            "images": [node, 0], "filename_prefix": f"{prefix}/{name}", "a1111_metadata": True}}

    api = {**drawn(prompt, seed), "6": save("5", "32px")}
    if student:
        api["1"]["inputs"]["student"] = student
    for n, method in enumerate(("direct", "hires fix", "partial first pass")):
        node = str(7 + 2 * n)
        api[node] = {"class_type": "PixelArtLargeSampler", "inputs": {
            "model": ["1", 0], "conditioning": ["4", 0], "method": method, "size": size, "switch_level": 0.6, "seed": seed,
            "steps": 0, "guidance": 4.0, "preview_every": 0, "batch_size": 1}}
        if method == "hires fix":
            api[node]["inputs"]["image"] = ["5", 0]
        api[str(8 + 2 * n)] = save(node, method.replace(" ", "-"))
    return api


def canvas(api):
    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    kit.TITLES = {"4": "What to draw", "5": "The 32x32 sprite", "6": "Save: 32x32", "7": "48x48: direct",
                  "9": "48x48: hires fix", "11": "48x48: partial first pass", "8": "Save: direct", "10": "Save: hires fix",
                  "12": "Save: partial first pass"}
    graph = kit.canvas(api, NODE_CLASS_MAPPINGS)
    places = {1: (20, 40), 2: (20, 260), 4: (400, 40), 5: (400, 220), 6: (400, 700),
              7: (800, 40), 8: (800, 460), 9: (1180, 40), 10: (1180, 460), 11: (1560, 40), 12: (1560, 460)}
    sizes = {"PixelArtClipEncode": [340, 130], "PixelArtModelPicker": [340, 170], "PixelArtSaveImage": [340, 420],
             "PixelArtTextEncoderLoader": [340, 130], "PixelArtSampler": [340, 430], "PixelArtLargeSampler": [340, 370]}
    for node in graph["nodes"]:
        node["pos"], node["size"] = list(places[node["id"]]), sizes[node["type"]]
    graph["nodes"].append({
        "id": 13, "type": "MarkdownNote", "pos": [-440, 40], "size": [420, 560], "flags": {},
        "order": len(graph["nodes"]), "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "title": "How to use", "widgets_values": [NOTE]})
    graph["last_node_id"] = 13
    return graph


def row(server, api):
    """The 32 px sprite and the three 48 px ones, side by side."""
    from PIL import Image

    got = results(server, api)
    out = Image.new("RGBA", (4 * TILE, TILE))
    for x, node in enumerate(("6", "8", "10", "12")):
        out.paste(tile(got[node]), (TILE * x, 0))
    return out


def sheet(rows, size, path):
    from PIL import Image, ImageDraw, ImageFont

    head = 56
    out = Image.new("RGBA", (4 * TILE, head + TILE * len(rows)), (196, 196, 200, 255))
    draw, font = ImageDraw.Draw(out), ImageFont.load_default(26)
    for x, name in enumerate(COLUMNS):
        draw.text((TILE * x + TILE // 2, head // 2), name.format(size), (20, 20, 24), font, "mm")
    for y, image in enumerate(rows):
        out.alpha_composite(image, (0, head + TILE * y))
    out.convert("RGB").save(path, optimize=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="a running ComfyUI with this pack; also draws the pictures")
    ap.add_argument("--size", type=int, choices=(48, 64), default=48, help="64: draw only images/64px-methods.png")
    a = ap.parse_args()
    if a.size == 64:
        if not a.server:
            ap.error("--size 64 draws a picture, so it needs --server")
        rows = [row(a.server.rstrip("/"), api_prompt(*subject, size=64, student="teacher")) for subject in COMPARED_64]
        sheet(rows, 64, ROOT / "images" / "64px-methods.png")
        return
    from comfy.cli_args import args

    args.cpu = True
    from PIL.PngImagePlugin import PngInfo

    api = api_prompt()
    graph = canvas(api)
    (EXAMPLES / f"{NAME}.json").write_text(json.dumps(graph, indent=2) + "\n")
    (EXAMPLES / "api" / f"{NAME}.api.json").write_text(json.dumps(api, indent=2) + "\n")
    if a.server:
        server = a.server.rstrip("/")
        rows = [row(server, api_prompt(*subject)) for subject in COMPARED]
        info = PngInfo()
        info.add_text("prompt", json.dumps(api))
        info.add_text("workflow", json.dumps(graph))
        rows[0].save(EXAMPLES / f"{NAME}.png", pnginfo=info, optimize=True)  # the first subject is the example
        sheet(rows, 48, ROOT / "images" / "48px-methods.png")
    print(f"wrote {NAME}", flush=True)


if __name__ == "__main__":
    main()
