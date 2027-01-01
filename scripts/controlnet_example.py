"""Build the two ControlNet example workflows, and their images from a running ComfyUI.

    PYTHONPATH=path/to/ComfyUI:. python scripts/controlnet_example.py                               # the JSON files
    PYTHONPATH=path/to/ComfyUI:. python scripts/controlnet_example.py --server http://127.0.0.1:8188   # and the PNG

The server needs this pack, and edge.safetensors and inpaint.safetensors in models/controlnet. Each PNG shows the source, its map
and four results at 8x.
"""

import argparse
import json
from pathlib import Path

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
NAME = "controlnet"
NOTE = """# Draw after the lines of another sprite

**Pixel Art ControlNet Map** finds the edges of a finished sprite. **Pixel Art ControlNet** makes the model follow them, and the prompt decides what they become.

**First**: save `edge.safetensors` from [huggingface.co/ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) in `ComfyUI/models/controlnet`, then press R.

**Change these**
- **New sprite**: describe the whole new sprite, such as `sailing ship made of ice, side view`.
- **Your own sprite**: use Load Image with a transparent PNG. Connect IMAGE to `source` and MASK to `source_mask`.

**Other maps**: change `kind` and `control_net` together, and set `strength`:
- edge, depth: 0.6
- segmentation, scribble: 1.2
- pose: 1.0

Higher strength follows the map more closely and the prompt less. Depth, segmentation and pose download a small extra model.
"""
INPAINT = "controlnet-inpaint"
INPAINT_NOTE = """# Draw something new in one area

**Pixel Art ControlNet Map** erases an area of a finished sprite. **Pixel Art ControlNet** makes the model fill it after your prompt. Every pixel outside the area stays as it was.

**First**: save `inpaint.safetensors` from [huggingface.co/ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) in `ComfyUI/models/controlnet`, then press R.

**Change these**
- **New sprite**: describe the whole new sprite, not only the new part.
- **Area to redraw**: the box's width and height. `x` and `y` in **Place the area** move it. It must hold the old part completely, with room for the new one.
- **Your own sprite**: use Load Image with a transparent PNG. Connect IMAGE to `source` and MASK to `source_mask`.
- **Your own area**: connect Pixel Art Item Mask or a painted 32x32 mask to `edit_mask`.

Strength 0.6 is what we tested.
"""


def api_prompt():
    def text(prompt):
        return {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["2", 0], "prompt": prompt}}

    def sampler(model, cond, seed, **more):
        return {"class_type": "PixelArtSampler", "inputs": {"model": [model, 0], "conditioning": [cond, 0], "seed": seed,
                "steps": 0, "guidance": 4.0, "preview_every": 0, **more}}

    def save(images, prefix):
        return {"class_type": "SaveImage", "inputs": {"images": [images, 0], "filename_prefix": f"{NAME}/{prefix}"}}

    return {
        "1": {"class_type": "PixelArtModelPicker", "inputs": {
            "family": "Solstice", "release": "d62-1224", "weight": "safetensors", "student": "student-20-step"}},
        "2": {"class_type": "PixelArtTextEncoderLoader",
              "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "4": text("wooden sailing ship with white sails, side view"), "5": sampler("1", "4", 42),
        "6": {"class_type": "PixelArtControlNetMap", "inputs": {"source": ["5", 0], "kind": "edge"}}, "7": save("6", "map"),
        "8": {"class_type": "PixelArtControlNet", "inputs": {
            "model": ["1", 0], "control_net": "edge.safetensors", "map": ["6", 0], "strength": 0.6}},
        "9": text("sailing ship made of pink flowers, side view"), "10": sampler("8", "9", 1, batch_size=4),
        "11": save("10", "sprite"),
    }


def core(**inputs):
    """What the canvas needs to know of one of ComfyUI's own mask nodes."""
    return type("Core", (), {"INPUT_TYPES": classmethod(lambda cls: {"required": inputs}), "RETURN_TYPES": ("MASK",)})


MASKS = {
    "SolidMask": core(value=("FLOAT", {}), width=("INT", {}), height=("INT", {})),
    "MaskComposite": core(destination=("MASK",), source=("MASK",), x=("INT", {}), y=("INT", {}), operation=(["add"], {})),
}


def inpaint_prompt():
    """The same graph with an area to redraw: the top 13 rows, for a hat."""
    api = api_prompt()
    api["4"]["inputs"]["prompt"] = "knight in silver armour, front view"
    api["9"]["inputs"]["prompt"] = "knight in silver armour wearing a golden crown, front view"
    api["6"]["inputs"].update(kind="inpaint", edit_mask=["15", 0])
    api["8"]["inputs"]["control_net"] = "inpaint.safetensors"
    for node, prefix in (("7", "map"), ("11", "sprite")):
        api[node]["inputs"]["filename_prefix"] = f"{INPAINT}/{prefix}"
    api["13"] = {"class_type": "SolidMask", "inputs": {"value": 0.0, "width": 32, "height": 32}}
    api["14"] = {"class_type": "SolidMask", "inputs": {"value": 1.0, "width": 32, "height": 13}}
    api["15"] = {"class_type": "MaskComposite", "inputs": {
        "destination": ["13", 0], "source": ["14", 0], "x": 0, "y": 0, "operation": "add"}}
    return api


def canvas(api, note=NOTE):
    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    kit.TITLES = {"4": "Source sprite", "5": "Draw the source", "6": "Make the map", "7": "Save: map",
                  "8": "Follow the map", "9": "New sprite", "10": "Draw 4 new sprites", "11": "Save: new sprites", "13": "Whole canvas",
                  "14": "Area to redraw", "15": "Place the area"}
    graph = kit.canvas(api, {**NODE_CLASS_MAPPINGS, **MASKS})
    places = {1: (20, 40), 2: (20, 260), 4: (400, 40), 5: (400, 220), 6: (800, 40), 7: (800, 300), 8: (1200, 40),
              9: (1200, 240), 10: (1600, 40), 11: (1980, 40), 13: (20, 460), 14: (20, 640), 15: (400, 720)}
    sizes = {"PixelArtClipEncode": [340, 130], "PixelArtModelPicker": [340, 170], "SaveImage": [340, 400],
             "PixelArtTextEncoderLoader": [340, 130], "PixelArtSampler": [340, 430], "PixelArtControlNetMap": [340, 200],
             "PixelArtControlNet": [340, 140], "SolidMask": [340, 120], "MaskComposite": [340, 150]}
    for node in graph["nodes"]:
        node["pos"], node["size"] = list(places[node["id"]]), sizes[node["type"]]
        if node["type"] == "PixelArtControlNet":
            node["widgets_values"][0] = api["8"]["inputs"]["control_net"]
    graph["nodes"].append({
        "id": 12, "type": "MarkdownNote", "pos": [-440, 40], "size": [420, 620], "flags": {},
        "order": len(graph["nodes"]), "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "title": "How to use", "widgets_values": [note]})
    graph["last_node_id"] = max(n["id"] for n in graph["nodes"])
    return graph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="a running ComfyUI with this pack; also draws the PNG")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = True
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    from scripts.restyle_examples import results

    for name, api, note in ((NAME, api_prompt(), NOTE), (INPAINT, inpaint_prompt(), INPAINT_NOTE)):
        graph = canvas(api, note)
        (EXAMPLES / f"{name}.json").write_text(json.dumps(graph, indent=2) + "\n")
        (EXAMPLES / "api" / f"{name}.api.json").write_text(json.dumps(api, indent=2) + "\n")
        if a.server:
            got = results(a.server.rstrip("/"), api)  # 20: a preview of node 5, the source
            row = [*got["20"], *got["7"], *got["11"]]
            sheet = Image.new("RGBA", (256 * len(row), 256))
            for x, image in enumerate(row):
                sheet.paste(image.resize((256, 256), Image.Resampling.NEAREST), (256 * x, 0))
            info = PngInfo()
            info.add_text("prompt", json.dumps(api))
            info.add_text("workflow", json.dumps(graph))
            sheet.save(EXAMPLES / f"{name}.png", pnginfo=info, optimize=True)
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
