"""Game-jam kit, headless: a theme file -> a game-ready asset folder (atlas.png, manifest.json, GIFs, sheets).

Builds the same ComfyUI graph as example_workflows/game-jam-kit.json from a theme file and runs it, either in this
process (the pack and a ComfyUI checkout on PYTHONPATH, no server) or on a running ComfyUI server.

    # in-process, with release files you already have (a ComfyUI checkout on PYTHONPATH; no server)
    PYTHONPATH=/path/to/ComfyUI python scripts/game_jam_kit.py run \\
        example_workflows/game-jam-kit/themes/haunted-forest.txt --out kits/haunted-forest \\
        --checkpoint /path/to/d62-1224/student-20-step.safetensors --lora-dir /path/to/loras

    # or queue it on your ComfyUI server (outputs land in its output folder, under game-jam/<theme>)
    python scripts/game_jam_kit.py run my-theme.txt --server http://127.0.0.1:8188

    # print the API prompt for a theme, or rebuild the example workflow JSON
    python scripts/game_jam_kit.py api my-theme.txt
    python scripts/game_jam_kit.py example example_workflows/game-jam-kit/themes/haunted-forest.txt --pack kits/haunted-forest

Theme files: see pixelart/gamejam.py (theme, seed, palette, hero, enemies, items, tiles, torch, ui, npcs, npc_theme,
npc_professions). `palette:` names a Pixel Art Palette preset (PICO-8, NES, Game Boy, Endesga 32) for a palette lock on
the whole set, or none. `npcs: N` adds a Pixel Art NPC Crowd of N townsfolk (the `npcs` group of the pack).
The tileset needs tileset.safetensors (d62-1224) from ThalisAI/solstice-tileset-lora in the LoRA folder.
"""

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from pixelart import gamejam as gj  # noqa: E402

RELEASE = ("Solstice", "d62-1224", "safetensors", "student-20-step")
VIEWS = "front, left, right, back"
T = "4"  # the theme node's id
TIERS = ("purple", "gold")  # tiers 2 and 3 (Enemy Tiers' normal / elite / boss set; the base sprites are tier 1)
THEME_OUT = {name: i for i, name in enumerate(
    ("hero_prompt", "hero_idle_prompt", "enemy_prompts", "enemy_names", "item_prompts", "item_names", "torch_prompt",
     "first_material", "second_material", "seed", "ui_colour", "title", "npc_theme", "npc_count"))}


def th(name):
    """A link to one output of the theme node."""
    return [T, THEME_OUT[name]]


def build_api(theme_text, folder=None, release=RELEASE, tileset_lora="tileset.safetensors"):
    """The API-format prompt for one theme. Every prompt comes from the Game Jam Theme node, so the graph is the
    same for every theme except the theme text, the export folder and the optional palette nodes."""
    theme = gj.parse_theme(theme_text)
    folder = folder or f"game-jam/{gj.slug(theme['theme'], 40).replace('_', '-')}"
    seed = th("seed")
    common = {"steps": 0, "guidance": 4.0}
    api = {
        "1": {"class_type": "PixelArtModelPicker", "inputs": dict(zip(("family", "release", "weight", "student"),
                                                                       release))},
        "2": {"class_type": "PixelArtTextEncoderLoader",
             "inputs": {"encoder": "Solstice Prism 60M", "allow_download": True}},
        "3": {"class_type": "PixelArtLoRA", "inputs": {"model": ["1", 0], "adapter": tileset_lora, "strength": 1.0}},
        T: {"class_type": "PixelArtGameJamTheme", "inputs": {"theme": theme_text}},
        # hero: four views, then an idle loop of the front view
        "6": {"class_type": "PixelArtTurnaround", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "prompt": th("hero_prompt"), "views": VIEWS, "seed": seed,
            **common, "window_end": 0.6, "mirror": True}},
        "7": {"class_type": "PixelArtIdleAnimation", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "image": ["6", 0], "prompt": th("hero_idle_prompt"), "mode": "auto",
            "seed": seed, "frames": 4, **common}},
        # enemies: one batch from the same seed, idle loops; tiers 2 and 3 (Enemy Tiers on the base sprites, then
        # their own idle loops, so every loop keeps one set of colours)
        "8": {"class_type": "PixelArtItemSetSampler", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "prompts": th("enemy_prompts"), "share_blocks": "off",
            "share_weight": 1.0, "seed": seed, **common, "preview_every": 2}},
        "9": {"class_type": "PixelArtIdleSet", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "images": ["8", 0], "prompts": th("enemy_prompts"), "mode": "auto",
            "seed": seed, "frames": 4, **common}},
        "10": {"class_type": "PixelArtEnemyTiers", "inputs": {"image": ["8", 0], "tiers": TIERS[0], "effect": "none",
                                                             "seed": seed}},
        "11": {"class_type": "PixelArtEnemyTiers", "inputs": {"image": ["8", 0], "tiers": TIERS[1], "effect": "none",
                                                             "seed": seed}},
        "42": {"class_type": "PixelArtIdleSet", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "images": ["10", 0], "prompts": th("enemy_prompts"), "mode": "auto",
            "seed": seed, "frames": 4, **common}},
        "43": {"class_type": "PixelArtIdleSet", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "images": ["11", 0], "prompts": th("enemy_prompts"), "mode": "auto",
            "seed": seed, "frames": 4, **common}},
        # items: one matched set
        "12": {"class_type": "PixelArtItemSetSampler", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "prompts": th("item_prompts"), "share_blocks": "core",
            "share_weight": 0.5, "seed": seed, **common, "preview_every": 2}},
        # torch: one sprite and its flame loop
        "13": {"class_type": "PixelArtClipEncode", "inputs": {"model": ["1", 0], "clip": ["2", 0],
                                                             "prompt": th("torch_prompt")}},
        "14": {"class_type": "PixelArtSampler", "inputs": {"model": ["1", 0], "conditioning": ["13", 0], "seed": seed,
                                                          **common, "preview_every": 2}},
        "15": {"class_type": "PixelArtIdleAnimation", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "image": ["14", 0], "prompt": th("torch_prompt"), "mode": "flame",
            "seed": seed, "frames": 4, **common}},
        # terrain: 16 corner Wang tiles with the Tileset LoRA
        "16": {"class_type": "PixelArtTilesetSampler", "inputs": {
            "model": ["3", 0], "clip": ["2", 0], "first_material": th("first_material"),
            "second_material": th("second_material"), "mode": "sheet", "seed": seed, **common, "preview_every": 2,
            "seam_px": 4, "tries": 3}},
        # UI: a filled panel (also for buttons) and a hollow frame 9-patch, and an inventory slot around every item
        "17": {"class_type": "PixelArtBorderPreset", "inputs": {"preset": "panel", "colour": th("ui_colour")}},
        "18": {"class_type": "PixelArtBorderPreset", "inputs": {"preset": "bevel", "colour": th("ui_colour")}},
        "19": {"class_type": "PixelArtNinePatch", "inputs": {
            "image": ["12", 0], "mode": "expand", "fill": "tile", "order": "sprite over border", "centre": True,
            "scale": 1, "padding": 1, "fit": "keep", "preset": "panel", "colour": th("ui_colour"),
            "left": 1, "top": 1, "right": 1, "bottom": 1}},
    }

    def add(node_id, src, kind, group, names, prev=None, suffix="", frame_count=0, fps=6.0, insets=None):
        inputs = {"images": src, "kind": kind, "group": group, "names": names, "frame_count": frame_count,
                  "fps": fps, "suffix": suffix}
        if prev:
            inputs["pack"] = [prev, 0]
        if insets:
            inputs.update(zip(("left", "top", "right", "bottom"), insets))
        api[node_id] = {"class_type": "PixelArtAssetPackAdd", "inputs": inputs}
        return node_id

    p = add("20", ["6", 0], "views", "hero", ["6", 3])
    p = add("21", ["7", 0], "animation", "hero", "hero", p, "_idle")
    p = add("22", ["8", 0], "sprites", "enemies", th("enemy_names"), p)
    p = add("23", ["9", 0], "animation", "enemies", th("enemy_names"), p, "_idle", ["9", 3])
    p = add("24", ["42", 0], "animation", "enemies", th("enemy_names"), p, "_t2", ["42", 3])
    p = add("25", ["43", 0], "animation", "enemies", th("enemy_names"), p, "_t3", ["43", 3])
    p = add("26", ["12", 0], "sprites", "items", th("item_names"), p)
    p = add("27", ["19", 0], "sprites", "ui", th("item_names"), p, "_slot")
    p = add("28", ["15", 0], "animation", "fx", "torch", p, "", 0, 8.0)
    p = add("29", ["16", 0], "tileset", "tiles", "terrain", p)
    p = add("30", ["17", 0], "ninepatch", "ui", "panel", p, insets=[["17", 2], ["17", 3], ["17", 4], ["17", 5]])
    p = add("31", ["18", 0], "ninepatch", "ui", "frame", p, insets=[["18", 2], ["18", 3], ["18", 4], ["18", 5]])
    if theme["npcs"]:
        # townsfolk: one NPC crowd (2x oversampled, unclean and near-duplicates dropped), named baker_01...
        api["44"] = {"class_type": "PixelArtNPCCrowd", "inputs": {
            "model": ["1", 0], "clip": ["2", 0], "theme": th("npc_theme"), "count": th("npc_count"), "seed": seed,
            "oversample": 2.0, **common}}
        p = add("45", ["44", 0], "sprites", "npcs", ["44", 3], p)
        api["46"] = {"class_type": "SaveImage", "inputs": {"images": ["44", 0], "filename_prefix": f"{folder}/npcs"}}
    api["32"] = {"class_type": "PixelArtAssetPackExport", "inputs": {
        "pack": [p, 0], "folder": folder, "padding": 1, "extrude": 0, "title": th("title")}}
    # previews of each part, as files next to the pack
    for nid, src, name in (("33", ["6", 2], "hero-views"), ("34", ["9", 2], "enemy-idle"), ("35", ["12", 0], "items"),
                           ("36", ["16", 1], "tileset-sheet"), ("37", ["10", 2], None)):
        if name:
            api[nid] = {"class_type": "SaveImage", "inputs": {"images": src, "filename_prefix": f"{folder}/{name}"}}
    for nid, src, name in (("38", ["7", 0], "hero-idle"), ("39", ["15", 0], "torch")):
        api[nid] = {"class_type": "PixelArtSaveGif", "inputs": {"images": src, "filename_prefix": f"{folder}/{name}",
                                                               "fps": 6.0, "scale": 4}}
    if theme["palette"].lower() not in ("", "none", "off"):
        add_palette(api, theme["palette"])
    return api


def add_palette(api, preset):
    """Palette lock on the whole set: the samplers draw in the palette, Turnaround's views and the tiles are snapped
    (they take no palette input). Idle frames and enemy tiers keep the sprites' own colours."""
    from pixelart.palette import PRESETS

    if preset not in PRESETS:
        raise ValueError(f"palette must be none or one of {', '.join(PRESETS)}, got {preset!r}")
    api["5"] = {"class_type": "PixelArtPalette", "inputs": {
        "source": preset, "custom_hex": "", "mode": "guide+snap", "strength": 1.0, "t_max": 0.5,
        "distance": "oklab", "max_colors": 8, "method": "most_common", "bits": 5, "merge": 0.03, "min_share": 0.0,
        "sort": "frequency", "keep_darkest": False, "ignore_background": False, "alpha_threshold": 0.5,
        "fit_to_image": False, "sprite_colors": 6, "outline": 0.2}}
    for nid in ("8", "12", "14", "44"):
        if nid in api:
            api[nid]["inputs"]["palette"] = ["5", 0]
    api["40"] = {"class_type": "PixelArtPaletteSnap", "inputs": {"image": ["6", 0], "palette": ["5", 0]}}
    api["41"] = {"class_type": "PixelArtPaletteSnap", "inputs": {"image": ["16", 0], "palette": ["5", 0]}}
    for node in api.values():
        for k, v in node["inputs"].items():
            if v == ["6", 0] and node is not api["40"]:
                node["inputs"][k] = ["40", 0]
            elif v == ["16", 0] and node is not api["41"]:
                node["inputs"][k] = ["41", 0]


# ---------------------------------------------------------------- canvas JSON (the ComfyUI workflow format)

WIDGET_TYPES = ("INT", "FLOAT", "STRING", "BOOLEAN")
TITLES = {"6": "Hero turnaround", "7": "Hero idle", "8": "Enemies", "9": "Enemy idle loops",
          "10": "Tier 2 (Enemy Tiers)", "11": "Tier 3 (Enemy Tiers)", "42": "Tier 2 idle loops",
          "43": "Tier 3 idle loops", "12": "Items", "14": "Torch", "15": "Torch flame loop", "16": "Terrain tileset",
          "17": "UI panel 9-patch", "18": "UI frame 9-patch", "19": "Inventory slots", "32": "Asset pack export",
          "44": "NPC crowd"}


def _types(cls):
    t = cls.INPUT_TYPES()
    return list(t.get("required", {}).items()) + list(t.get("optional", {}).items())


def _is_widget(spec):
    return isinstance(spec[0], list) or spec[0] in WIDGET_TYPES


def _is_link(v):
    return isinstance(v, list) and len(v) == 2 and isinstance(v[0], str)


def canvas(api, mappings):
    """API prompt -> a canvas workflow: nodes laid out in columns by depth, widgets in INPUT_TYPES order."""
    builtin = {"SaveImage": ([("images", ("IMAGE",)), ("filename_prefix", ("STRING", {}))], (), ()),
               "LoadImage": ([("image", ("STRING", {}))], ("IMAGE", "MASK"), ("IMAGE", "MASK"))}

    def info(ct):
        if ct in builtin:
            return builtin[ct]
        cls = mappings[ct]
        return _types(cls), cls.RETURN_TYPES, getattr(cls, "RETURN_NAMES", cls.RETURN_TYPES)

    theme_values = []
    if T in api and api[T]["class_type"] == "PixelArtGameJamTheme":
        theme_values = list(mappings["PixelArtGameJamTheme"]().build(api[T]["inputs"]["theme"]))
    depth = {}

    def d(nid):
        if nid not in depth:
            ups = [v[0] for v in api[nid]["inputs"].values() if _is_link(v)]
            depth[nid] = 1 + max((d(u) for u in ups), default=-1)
        return depth[nid]

    for nid in api:
        d(nid)
    ids = {nid: int(nid) for nid in api}
    nodes, links, column_y = [], [], {}
    out_links = {}
    for nid in sorted(api, key=lambda n: (depth[n], int(n))):
        node = api[nid]
        types, rtypes, rnames = info(node["class_type"])
        required = dict(_required(node["class_type"], mappings, builtin))
        inputs, widgets = [], []
        for name, spec in types:
            v = node["inputs"].get(name)
            if _is_widget(spec):
                default = spec[1].get("default") if len(spec) > 1 else None
                if default is None:
                    if isinstance(spec[0], list):  # a combo; an empty list (no LoRA files installed) has no default
                        default = spec[0][0] if spec[0] else None
                    else:
                        default = {"STRING": ""}.get(spec[0])
                if _is_link(v) and v[0] == T:  # a theme output: show the theme's value under the link
                    default = theme_values[v[1]]
                widgets.append(default if v is None or _is_link(v) else v)
                if name == "seed" or (len(spec) > 1 and spec[1].get("control_after_generate")):
                    widgets.append("fixed")
                if _is_link(v):
                    inputs.append({"name": name, "type": spec[0] if isinstance(spec[0], str) else "COMBO",
                                   "widget": {"name": name}, "link": None, "_src": v})
            elif _is_link(v) or name in required:
                inputs.append({"name": name, "type": spec[0], "link": None, "_src": v})
        col = depth[nid]
        h = 70 + 26 * len(widgets) + 22 * len(inputs)
        if node["class_type"] == "PixelArtGameJamTheme":
            h = 520
        y = column_y.get(col, 30)
        column_y[col] = y + h + 40
        n = {"id": ids[nid], "type": node["class_type"], "pos": [20 + 400 * col, y], "size": [340, h], "flags": {},
             "order": 0, "mode": 0, "inputs": inputs,
             "outputs": [{"name": rn, "type": rt, "links": []} for rt, rn in zip(rtypes, rnames)],
             "properties": {"Node name for S&R": node["class_type"]}, "widgets_values": widgets}
        if nid in TITLES:
            n["title"] = TITLES[nid]
        nodes.append(n)
        out_links[nid] = n
    byid = {n["id"]: n for n in nodes}
    lid = 0
    for n in nodes:
        for slot, inp in enumerate(n["inputs"]):
            src = inp.pop("_src", None)
            if not _is_link(src):
                continue
            lid += 1
            sn = byid[int(src[0])]
            out = sn["outputs"][src[1]]
            out["links"].append(lid)
            inp["link"] = lid
            links.append([lid, sn["id"], src[1], n["id"], slot, out["type"]])
    for order, n in enumerate(sorted(nodes, key=lambda n: (depth[str(n["id"])], n["id"]))):
        n["order"] = order
    return {"last_node_id": max(byid), "last_link_id": lid, "nodes": nodes, "links": links, "groups": [],
            "config": {}, "extra": {}, "version": 0.4}


def _required(ct, mappings, builtin):
    if ct in builtin:
        return builtin[ct][0]
    return list(mappings[ct].INPUT_TYPES().get("required", {}).items())


# ---------------------------------------------------------------- running a prompt in this process


def _save_image(images, filename_prefix):
    import folder_paths
    import numpy as np
    from PIL import Image

    folder, name, counter, _, _ = folder_paths.get_save_image_path(
        filename_prefix, folder_paths.get_output_directory(), images.shape[2], images.shape[1])
    for i, img in enumerate(images):
        a = (img.float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
        Image.fromarray(a).save(f"{folder}/{name}_{counter + i:05}_.png")
    return {}


def execute(api, checkpoint=None, log=lambda *a: print(*a, flush=True)):
    """Run an API prompt node by node (no ComfyUI server). checkpoint: a native safetensors release file used in
    place of every Pixel Art Model node's pick."""
    from pixelart.nodes import NODE_CLASS_MAPPINGS, Spec

    results, done = {}, set()

    def value(v):
        return results[v[0]][v[1]] if _is_link(v) else v

    def run(nid):
        if nid in done:
            return
        node = api[nid]
        for v in node["inputs"].values():
            if _is_link(v):
                run(v[0])
        ct = node["class_type"]
        kwargs = {k: value(v) for k, v in node["inputs"].items()}
        t0 = time.time()
        if ct == "PixelArtModelPicker" and checkpoint:
            out = (Spec(kwargs["family"], Path(checkpoint)),)
        elif ct == "SaveImage":
            out = _save_image(**kwargs)
        else:
            cls = NODE_CLASS_MAPPINGS[ct]
            out = getattr(cls(), cls.FUNCTION)(**kwargs)
        if isinstance(out, dict):
            out = out.get("result", ())
        results[nid] = out
        done.add(nid)
        log(f"[game-jam] {nid} {ct}: {time.time() - t0:.1f}s")

    for nid in api:
        run(nid)
    return results


def queue(api, server):
    """Queue an API prompt on a ComfyUI server; returns the prompt id."""
    body = json.dumps({"prompt": api}).encode()
    req = urllib.request.Request(f"{server.rstrip('/')}/prompt", body, {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())["prompt_id"]


def contact_sheet(folder, scale=4, bg=(196, 196, 200)):
    """The atlas enlarged with nearest sampling on a flat background, for checking a set by eye."""
    from PIL import Image

    atlas = Image.open(Path(folder) / "atlas.png").convert("RGBA")
    big = atlas.resize((atlas.width * scale, atlas.height * scale), Image.NEAREST)
    out = Image.new("RGBA", big.size, bg + (255,))
    out.alpha_composite(big)
    out.convert("RGB").save(Path(folder) / "contact.png")
    return Path(folder) / "contact.png"


def showcase(folder, scale=4):
    """One picture of a whole set from its atlas and manifest (nearest, scale x): the hero's views, its blink frame,
    the torch, the enemies; the items; tiers 2 and 3, the panel and frame 9-patches; a row of joined terrain tiles."""
    from PIL import Image

    folder = Path(folder)
    atlas = Image.open(folder / "atlas.png").convert("RGBA")
    m = json.loads((folder / "manifest.json").read_text())
    by = {a["name"]: a for a in m["assets"]}

    def cut(f):
        return atlas.crop((f["x"], f["y"], f["x"] + f["w"], f["y"] + f["h"]))

    def nine(asset, size=32):
        f, (left, top, right, bottom) = asset["frames"][0], asset["insets"]
        src, out = cut(f), Image.new("RGBA", (size, size))
        xs, ys = (0, left, f["w"] - right, f["w"]), (0, top, f["h"] - bottom, f["h"])
        dx, dy = (0, left, size - right, size), (0, top, size - bottom, size)
        for i in range(3):
            for j in range(3):
                if xs[j + 1] > xs[j] and ys[i + 1] > ys[i] and dx[j + 1] > dx[j] and dy[i + 1] > dy[i]:
                    patch = src.crop((xs[j], ys[i], xs[j + 1], ys[i + 1]))
                    out.alpha_composite(patch.resize((dx[j + 1] - dx[j], dy[i + 1] - dy[i]), Image.NEAREST),
                                        (dx[j], dy[i]))
        return out

    enemies = [a for a in m["assets"] if a["group"] == "enemies" and a["kind"] == "sprites"]
    rows = [
        [cut(f) for f in by["hero"]["frames"]] + [cut(by["hero_idle"]["frames"][-1]), cut(by["torch"]["frames"][0])]
        + [cut(a["frames"][0]) for a in enemies],
        [cut(a["frames"][0]) for a in m["assets"] if a["group"] == "items"],
        [cut(by[f"{a['name']}{t}"]["frames"][0]) for t in ("_t2", "_t3") for a in enemies]
        + [nine(by["panel"]), nine(by["frame"])],
    ]
    tiles = next(a for a in m["assets"] if a["kind"] == "tileset")["frames"]
    top, bottom = [1] * 11, [1, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1]
    rows.append([cut(tiles[top[c] + 2 * top[c + 1] + 4 * bottom[c + 1] + 8 * bottom[c]]) for c in range(10)])
    npcs = [cut(a["frames"][0]) for a in m["assets"] if a["group"] == "npcs"]
    rows += [npcs[k:k + 12] for k in range(0, len(npcs), 12)]
    cols = max(len(r) for r in rows)
    sheet = Image.new("RGBA", (cols * 32, len(rows) * 32))
    for y, row in enumerate(rows):
        for x, cell in enumerate(row):
            sheet.alpha_composite(cell, (x * 32 + (32 - cell.width) // 2, y * 32 + (32 - cell.height) // 2))
    return sheet.resize((sheet.width * scale, sheet.height * scale), Image.NEAREST)


def example_png(folder, api, graph, out):
    """The showcase with the canvas graph and API prompt embedded, as ComfyUI saves them."""
    from PIL.PngImagePlugin import PngInfo

    info = PngInfo()
    info.add_text("prompt", json.dumps(api))
    info.add_text("workflow", json.dumps(graph))
    showcase(folder).save(out, pnginfo=info, optimize=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run", help="make the asset set for a theme file")
    r.add_argument("theme", type=Path)
    r.add_argument("--out", type=Path, help="in-process: the output folder (the pack goes in <out>/)")
    r.add_argument("--checkpoint", type=Path, help="native safetensors release file (else the picker's file)")
    r.add_argument("--lora-dir", type=Path, help="folder holding tileset.safetensors")
    r.add_argument("--server", help="queue on this ComfyUI server instead of running in-process")
    r.add_argument("--release", default="d62-1224")
    r.add_argument("--student", default="student-20-step", help="a Turbo student, or teacher (Regular)")
    a = sub.add_parser("api", help="print the API prompt for a theme file")
    a.add_argument("theme", type=Path)
    e = sub.add_parser("example", help="write example_workflows/game-jam-kit.json and api/game-jam-kit.api.json")
    e.add_argument("theme", type=Path)
    e.add_argument("--pack", type=Path, help="the set made from the theme: also write game-jam-kit.png from it")
    args = ap.parse_args(argv)
    text = args.theme.read_text()

    if args.cmd == "api":
        print(json.dumps(build_api(text), indent=2))
        return
    if args.cmd == "example":
        from comfy.cli_args import args as comfy_args

        comfy_args.cpu = True
        from pixelart.nodes import NODE_CLASS_MAPPINGS

        api = build_api(text)
        ex = ROOT / "example_workflows"
        (ex / "api" / "game-jam-kit.api.json").write_text(json.dumps(api, indent=2) + "\n")
        graph = canvas(api, NODE_CLASS_MAPPINGS)
        (ex / "game-jam-kit.json").write_text(json.dumps(graph, indent=2) + "\n")
        print("wrote", ex / "game-jam-kit.json", ex / "api" / "game-jam-kit.api.json")
        if args.pack:
            example_png(args.pack, api, graph, ex / "game-jam-kit.png")
            print("wrote", ex / "game-jam-kit.png")
        return

    release = (RELEASE[0], args.release, "safetensors", args.student)
    if args.server:
        api = build_api(text, release=release)
        print("queued", queue(api, args.server))
        return
    if not args.out:
        ap.error("run needs --out (in-process) or --server")
    import folder_paths

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    folder_paths.set_output_directory(str(out.parent))
    if args.lora_dir:
        folder_paths.add_model_folder_path("loras", str(args.lora_dir.resolve()))
    api = build_api(text, folder=out.name, release=release)
    (out / "prompt.api.json").write_text(json.dumps(api, indent=2) + "\n")
    t0 = time.time()
    execute(api, args.checkpoint)
    sheet = contact_sheet(out)
    print(f"[game-jam] done in {time.time() - t0:.0f}s: {out} (contact sheet {sheet.name})")


if __name__ == "__main__":
    main()
