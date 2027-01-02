"""Build the five ControlNet example workflows, and their images from a running ComfyUI.

    PYTHONPATH=path/to/ComfyUI:. python scripts/controlnet_example.py                               # the JSON files
    PYTHONPATH=path/to/ComfyUI:. python scripts/controlnet_example.py --server http://127.0.0.1:8188   # and the PNG

The server needs this pack, edge, inpaint and rough.safetensors in models/controlnet, isometric.safetensors from
https://huggingface.co/ThalisAI/solstice-isometric-lora in models/loras, and the controlnet-*-input.png pictures in its input
folder. Each PNG shows the source, its map (a placeholder is its own map) and four results at 8x; the outline example has a second
row, with the LoRA. --only NAME builds one of them.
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
ROUGH = "controlnet-rough"
ROUGH_INPUT = "controlnet-rough-input.png"
ROUGH_NOTE = """# Turn a rough drawing into a sprite

Draw the rough shape in flat colours, and name the colours in the prompt. **Pixel Art ControlNet** makes the model keep the layout and draw the details.

**First**
- Save `rough.safetensors` from [huggingface.co/ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) in `ComfyUI/models/controlnet`, then press R.
- Copy `example_workflows/controlnet-rough-input.png` to `ComfyUI/input`, or pick your own drawing in **Your placeholder**.

**Your own placeholder**
- 32x32 pixels with a transparent background. A copy enlarged by a whole number works too.
- A few flat colours, without an outline or shading.

**Prompt**: the subject with its colours and the view, such as `gold key, side view`.

Strength 1.2 is what we tested. To keep your exact colours, try the Doodle To Sprite example, which redraws the picture without this net.
"""
TWO = "controlnet-two"
TWO_INPUT = "controlnet-two-input.png"
TWO_NOTE = """# Two ControlNets at once

A small 3D render becomes a sprite. The **edge** net keeps its shape and angle, and the **rough** net puts the colours in the right places. Two **Pixel Art ControlNet** nodes in a row add up.

**First**
- Save `edge.safetensors` and `rough.safetensors` from [huggingface.co/ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) in `ComfyUI/models/controlnet`, then press R.
- Copy `example_workflows/controlnet-two-input.png` to `ComfyUI/input`, or pick your own render in **Your render**.

**Your own render**: 32x32 pixels with a transparent background, without a dark outline. A copy enlarged by a whole number works too.

**Prompt**: name the colours, the view, and only the parts that this view shows. A door in the prompt is drawn even on a wall that has none.

**Strengths**: edge 0.6 and rough 1.2. Rough up to 1.6 brings the colours a little closer.
"""
OUTLINE = "controlnet-outline"
OUTLINE_INPUT = "controlnet-outline-input.png"
OUTLINE_NOTE = """# From a drawn outline to a matching set

Draw a plain outline, and let the prompt choose the material. Every prompt you give the same outline comes out at the same angle and size.

**First**
- Save `edge.safetensors` from [huggingface.co/ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) in `ComfyUI/models/controlnet`.
- For the lower row, save `isometric.safetensors` from [huggingface.co/ThalisAI/solstice-isometric-lora](https://huggingface.co/ThalisAI/solstice-isometric-lora) in `ComfyUI/models/loras`. To leave it out, select the lower row and press Ctrl+M.
- Copy `example_workflows/controlnet-outline-input.png` to `ComfyUI/input`, then press R.

**Your own outline**
- 32x32 pixels, with black 1-pixel lines on white or on a transparent background. A copy enlarged by a whole number works too.
- Close the outline. What it closes off is filled, so look at the map: the whole object must be green.
- Keep `line_drawing` on. With it off, lines on a transparent background give hollow sprites, without an error.

**Prompt**: the object and its material, such as `block of light blue ice`.

**Lower row**: the same outline and seeds with the Isometric LoRA at 0.5. At 1.0, stone gets flatter.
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


def rough_prompt():
    """A placeholder from a file, in place of the drawn source."""
    api = api_prompt()
    for node in ("4", "5", "7"):
        del api[node]
    api["3"] = {"class_type": "LoadImage", "inputs": {"image": ROUGH_INPUT}}
    api["6"]["inputs"] = {"source": ["3", 0], "source_mask": ["3", 1], "kind": "rough"}
    api["8"]["inputs"].update(control_net="rough.safetensors", strength=1.2)
    api["9"]["inputs"]["prompt"] = "blue shield with a gold cross, front view"
    api["11"]["inputs"]["filename_prefix"] = f"{ROUGH}/sprite"
    return dict(sorted(api.items(), key=lambda item: int(item[0])))


def two_prompt():
    """One picture, two maps, two nets in a chain."""
    api = rough_prompt()
    api["3"]["inputs"]["image"] = TWO_INPUT
    api["13"] = {"class_type": "PixelArtControlNetMap", "inputs": {**api["6"]["inputs"], "kind": "edge"}}
    api["7"] = {"class_type": "SaveImage", "inputs": {"images": ["13", 0], "filename_prefix": f"{TWO}/map"}}
    api["14"] = {"class_type": "PixelArtControlNet", "inputs": {
        "model": ["1", 0], "control_net": "edge.safetensors", "map": ["13", 0], "strength": 0.6}}
    api["8"]["inputs"]["model"] = ["14", 0]
    api["9"]["inputs"]["prompt"] = ("small house with cream walls, a red roof, a brown door, small blue windows and a grey chimney, "
                                    "three-quarter view")
    api["11"]["inputs"]["filename_prefix"] = f"{TWO}/sprite"
    return dict(sorted(api.items(), key=lambda item: int(item[0])))


def outline_prompt():
    """One line drawing, then the edge net alone and with the Isometric LoRA, at the same seeds."""
    api = rough_prompt()
    api["3"]["inputs"]["image"] = OUTLINE_INPUT
    api["6"]["inputs"].update(kind="edge", line_drawing=True)
    api["7"] = {"class_type": "SaveImage", "inputs": {"images": ["6", 0], "filename_prefix": f"{OUTLINE}/map"}}
    api["8"]["inputs"].update(control_net="edge.safetensors", strength=0.6)
    api["9"]["inputs"]["prompt"] = "grey stone crate"
    api["10"]["inputs"]["seed"] = 42
    api["11"]["inputs"]["filename_prefix"] = f"{OUTLINE}/sprite"
    api["13"] = {"class_type": "PixelArtLoRA", "inputs": {"model": ["1", 0], "adapter": "isometric.safetensors", "strength": 0.5}}
    api["14"] = {"class_type": "PixelArtControlNet", "inputs": {**api["8"]["inputs"], "model": ["13", 0]}}
    api["15"] = {"class_type": "PixelArtClipEncode", "inputs": {**api["9"]["inputs"], "prompt": "isomtrx, grey stone crate"}}
    api["16"] = {"class_type": "PixelArtSampler", "inputs": {**api["10"]["inputs"], "model": ["14", 0], "conditioning": ["15", 0]}}
    api["17"] = {"class_type": "SaveImage", "inputs": {"images": ["16", 0], "filename_prefix": f"{OUTLINE}/sprite-lora"}}
    return dict(sorted(api.items(), key=lambda item: int(item[0])))


def canvas(api, note=NOTE):
    import scripts.game_jam_kit as kit
    from pixelart.nodes import NODE_CLASS_MAPPINGS

    kit.TITLES = {"4": "Source sprite", "5": "Draw the source", "6": "Make the map", "7": "Save: map",
                  "8": "Follow the map", "9": "New sprite", "10": "Draw 4 new sprites", "11": "Save: new sprites", "13": "Whole canvas",
                  "14": "Area to redraw", "15": "Place the area", "3": "Your placeholder"}
    outline = "17" in api
    two = "14" in api and api["14"]["class_type"] == "PixelArtControlNet" and not outline
    if outline:
        kit.TITLES |= {"3": "Your outline", "8": "Follow the outline", "9": "Object and material", "10": "Draw 4 sprites",
                       "11": "Save: net alone", "13": "Isometric LoRA", "14": "Follow the outline", "15": "The same, with the trigger",
                       "16": "Draw 4 sprites", "17": "Save: net and LoRA"}
    if two:
        kit.TITLES |= {"3": "Your render", "13": "Make the edge map", "14": "1. Follow the edges", "6": "Make the rough map",
                       "8": "2. Follow the colours", "7": "Save: edge map"}
    graph = kit.canvas(api, {**NODE_CLASS_MAPPINGS, **MASKS})
    places = {1: (20, 40), 2: (20, 260), 4: (400, 40), 5: (400, 220), 6: (800, 40), 7: (800, 300), 8: (1200, 40),
              9: (1200, 240), 10: (1600, 40), 11: (1980, 40), 13: (20, 460), 14: (20, 640), 15: (400, 720), 3: (400, 40)}
    sizes = {"PixelArtClipEncode": [340, 130], "PixelArtModelPicker": [340, 170], "SaveImage": [340, 400],
             "PixelArtTextEncoderLoader": [340, 130], "PixelArtSampler": [340, 430], "PixelArtControlNetMap": [340, 200],
             "PixelArtLoRA": [340, 110], "PixelArtControlNet": [340, 140], "LoadImage": [340, 400], "SolidMask": [340, 120], "MaskComposite": [340, 150]}
    if outline:  # the LoRA row under the plain one
        places |= {13: (800, 740), 14: (1200, 740), 15: (1200, 940), 16: (1600, 740), 17: (1980, 740)}
    if two:  # two nets, one above the other
        places |= {13: (800, 40), 7: (800, 300), 14: (1200, 40), 6: (800, 740), 8: (1200, 740), 9: (1200, 240)}
    for node in graph["nodes"]:
        node["pos"], node["size"] = list(places[node["id"]]), sizes[node["type"]]
        if node["type"] == "PixelArtControlNet":
            node["widgets_values"][0] = api[str(node["id"])]["inputs"]["control_net"]
        if node["type"] == "PixelArtLoRA":
            node["widgets_values"][0] = api[str(node["id"])]["inputs"]["adapter"]
        if node["type"] == "LoadImage":
            node["widgets_values"] = [api["3"]["inputs"]["image"], "image"]
    graph["nodes"].append({
        "id": 12, "type": "MarkdownNote", "pos": [-440, 40], "size": [420, 620], "flags": {},
        "order": len(graph["nodes"]), "mode": 0, "inputs": [], "outputs": [], "properties": {},
        "title": "How to use", "widgets_values": [note]})
    graph["last_node_id"] = max(n["id"] for n in graph["nodes"])
    return graph


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server", help="a running ComfyUI with this pack; also draws the PNG")
    ap.add_argument("--only", help="build only this example")
    a = ap.parse_args()
    from comfy.cli_args import args

    args.cpu = True
    from PIL import Image
    from PIL.PngImagePlugin import PngInfo
    from scripts.restyle_examples import results

    for name, api, note in ((NAME, api_prompt(), NOTE), (INPAINT, inpaint_prompt(), INPAINT_NOTE),
                            (ROUGH, rough_prompt(), ROUGH_NOTE), (TWO, two_prompt(), TWO_NOTE),
                            (OUTLINE, outline_prompt(), OUTLINE_NOTE)):
        if a.only not in (None, name):
            continue
        graph = canvas(api, note)
        (EXAMPLES / f"{name}.json").write_text(json.dumps(graph, indent=2) + "\n")
        (EXAMPLES / "api" / f"{name}.api.json").write_text(json.dumps(api, indent=2) + "\n")
        if a.server:
            got = results(a.server.rstrip("/"), api)  # 20: a preview of node 5, the source
            file = {ROUGH: ROUGH_INPUT, TWO: TWO_INPUT, OUTLINE: OUTLINE_INPUT}.get(name)
            source = [*([Image.open(EXAMPLES / file)] if file else got["20"]), *got.get("7", [])]
            rows = [[*source, *got[node]] for node in ("11", "17") if node in got]
            sheet = Image.new("RGBA", (256 * len(rows[0]), 256 * len(rows)))
            for y, row in enumerate(rows):
                for x, image in enumerate(row):
                    sheet.paste(image.resize((256, 256), Image.Resampling.NEAREST), (256 * x, 256 * y))
            info = PngInfo()
            info.add_text("prompt", json.dumps(api))
            info.add_text("workflow", json.dumps(graph))
            sheet.save(EXAMPLES / f"{name}.png", pnginfo=info, optimize=True)
        print(f"wrote {name}", flush=True)


if __name__ == "__main__":
    main()
