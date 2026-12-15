"""Game-jam kit nodes (gamejam.py): a theme node that fills every prompt of the set, Idle Set (one idle loop per
sprite of a batch), and Asset Pack Add / Export (one atlas PNG and a manifest JSON for the whole set)."""

import json
import os
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from . import gamejam as gj
from .idle import MODES as IDLE_MODES
from .idle_nodes import IdleAnimation

EXAMPLE_THEME = """theme: haunted forest
seed: 7
hero: young ranger in a green hooded cloak, holding a wooden bow
enemies:
  - ghost: pale floating ghost with glowing blue eyes
  - goblin: green goblin with a crooked dagger
  - mushroom: purple poison mushroom monster with angry eyes
items:
  - red health potion
  - blue mana potion
  - gold coin
  - silver key
  - glowing green crystal
  - old spell book
  - wooden shield
  - iron dagger
tiles: dark green grass / brown dirt
torch: wooden torch with a bright orange flame
ui: #4a3426
"""


class GameJamTheme:
    CATEGORY = "Pixel Art"
    FUNCTION = "build"
    RETURN_TYPES = ("STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "STRING", "INT",
                    "INT", "STRING", "STRING", "INT")
    RETURN_NAMES = ("hero_prompt", "hero_idle_prompt", "enemy_prompts", "enemy_names", "item_prompts", "item_names",
                    "torch_prompt", "first_material", "second_material", "seed", "ui_colour", "title", "npc_theme",
                    "npc_count")
    DESCRIPTION = (
        "The game-jam kit's prompts from one short theme: the hero (with <view> for Pixel Art Turnaround, and its "
        "front prompt for the idle loop), enemy and item prompts one per line (Item Set Sampler, Idle Set), their "
        "asset names, the torch, the two tileset materials ('upper / lower'), the seed and the UI border colour, and "
        "for Pixel Art NPC Crowd the crowd's theme and size (npcs: N; npc_theme: a preset, or npc_professions: "
        "'- profession: outfit | prop; prop' lines; 0 = no crowd). "
        "Lines are 'key: value'; enemies and items take '- item' lines, optionally '- name: prompt'. "
        "scripts/game_jam_kit.py reads the same theme files."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {"required": {"theme": ("STRING", {"multiline": True, "default": EXAMPLE_THEME,
                                                  "tooltip": "theme, seed, hero, enemies, items, tiles, torch, ui, "
                                                  "npcs, npc_theme, npc_professions"})}}

    def build(self, theme):
        p = gj.prompts(gj.parse_theme(theme))
        return tuple(p[k] for k in self.RETURN_NAMES)


class IdleSet:
    CATEGORY = "Pixel Art"
    FUNCTION = "animate"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "INT", "STRING")
    RETURN_NAMES = ("frames", "transparency", "sheet", "frame_count", "modes")
    DESCRIPTION = (
        "Pixel Art Idle Animation for every sprite of a batch, with prompt line i for sprite i (the last line is "
        "reused when there are fewer lines). frames holds every loop one after the other (sprite 0's frames, then "
        "sprite 1's...), sheet one row per sprite; frame_count is the frames per loop, for Asset Pack Add."
    )

    @classmethod
    def INPUT_TYPES(cls):
        base = IdleAnimation.INPUT_TYPES()
        req, opt = base["required"], base["optional"]
        return {
            "required": {
                "model": req["model"],
                "clip": req["clip"],
                "images": ("IMAGE", {"tooltip": "32x32 sprites (RGBA, or RGB with the mask input)"}),
                "prompts": ("STRING", {"multiline": True, "default": "",
                                       "tooltip": "the prompt each sprite was drawn with, one per line"}),
                "mode": req["mode"],
                "seed": req["seed"],
                "frames": req["frames"],
                "steps": req["steps"],
                "guidance": req["guidance"],
            },
            "optional": {
                "mask": opt["mask"],
                "palette_lock": opt["palette_lock"],
                "core_loops": opt["core_loops"],
            },
        }

    def animate(self, model, clip, images, prompts, mode, seed, frames, steps, guidance, mask=None, palette_lock=True,
                core_loops=0):
        lines = [p.strip() for p in prompts.splitlines() if p.strip()]
        if not lines:
            raise ValueError("Pixel Art Idle Set needs at least one prompt line")
        if mode not in IDLE_MODES:
            raise ValueError(f"mode must be one of {', '.join(IDLE_MODES)}")
        node, loops, used = IdleAnimation(), [], []
        for i in range(images.shape[0]):
            m = None if mask is None else mask[min(i, mask.shape[0] - 1):][:1]
            out, _, _, mode_used = node.animate(model, clip, images[i:i + 1], lines[min(i, len(lines) - 1)], mode,
                                                seed, frames, steps, guidance, mask=m, palette_lock=palette_lock,
                                                core_loops=core_loops)
            loops.append(out)
            used.append(mode_used)
        count = loops[0].shape[0]
        batch = torch.cat(loops)
        sheet = torch.cat([torch.cat(list(loop), 1) for loop in loops], 0)[None]
        return batch, 1 - batch[..., 3], sheet, count, "\n".join(used)


class AssetPackAdd:
    CATEGORY = "Pixel Art"
    FUNCTION = "add"
    RETURN_TYPES = ("ASSET_PACK",)
    RETURN_NAMES = ("pack",)
    DESCRIPTION = (
        "Add images to an asset pack for Pixel Art Asset Pack Export. kind: sprites (one asset per image, named by "
        "the names lines), views (one asset whose frames are labelled by names, e.g. Turnaround's labels), animation "
        "(one asset per frame_count frames, at fps), tileset (the 16 tiles of Tileset Sampler, with their corner "
        "materials) or ninepatch (a 9-slice source image with its insets). Chain the pack input to collect a set."
    )

    @classmethod
    def INPUT_TYPES(cls):
        inset = {"default": 0, "min": 0, "max": 1024, "tooltip": "ninepatch: slice inset in pixels"}
        return {
            "required": {
                "images": ("IMAGE",),
                "kind": (list(gj.KINDS), {"default": "sprites"}),
                "group": ("STRING", {"default": "items", "tooltip": "hero, enemies, items, tiles, ui, fx..."}),
                "names": ("STRING", {"multiline": True, "default": "",
                                     "tooltip": "one name per line (or a comma list): per image for sprites and "
                                     "ninepatch, per view for views, per animation for animation; empty = "
                                     "group_0, group_1..."}),
                "frame_count": ("INT", {"default": 0, "min": 0, "max": 256,
                                        "tooltip": "animation: frames per loop (0 = the whole batch is one loop)"}),
                "fps": ("FLOAT", {"default": 6.0, "min": 0.5, "max": 60.0, "step": 0.5}),
                "suffix": ("STRING", {"default": "", "tooltip": "added to every name: _idle, _t2..."}),
            },
            "optional": {
                "pack": ("ASSET_PACK", {"tooltip": "the pack so far"}),
                "mask": ("MASK", {"tooltip": "1 = transparent, for RGB images"}),
                "left": ("INT", inset),
                "top": ("INT", inset),
                "right": ("INT", inset),
                "bottom": ("INT", inset),
            },
        }

    def add(self, images, kind, group, names, frame_count, fps, suffix="", pack=None, mask=None, left=0, top=0, right=0,
            bottom=0):
        x = images.float().cpu()
        if x.shape[-1] == 3:
            alpha = torch.ones_like(x[..., :1]) if mask is None else \
                1 - mask.float().cpu().reshape(-1, *x.shape[1:3], 1).expand(x.shape[0], -1, -1, -1)
            x = torch.cat([x, alpha], -1)
        new = gj.entries(x, names, group, kind, frame_count, fps, (left, top, right, bottom), suffix)
        return (list(pack or []) + new,)


class AssetPackExport:
    CATEGORY = "Pixel Art"
    FUNCTION = "export"
    OUTPUT_NODE = True
    RETURN_TYPES = ("IMAGE", "MASK", "STRING")
    RETURN_NAMES = ("atlas", "transparency", "manifest")
    DESCRIPTION = (
        "Pack every frame of an asset pack into one atlas PNG (shelf packing, mixed sizes, transparent padding) and "
        "write a manifest JSON next to it: each asset's name, group, kind, frames (x, y, w, h, label), fps, tile "
        "corners and 9-patch insets. Writes <output>/<folder>/atlas.png, manifest.json and manifest.js (the "
        "manifest as a script, for pages opened from disk), replacing an earlier export in that folder."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "pack": ("ASSET_PACK",),
                "folder": ("STRING", {"default": "game-jam/kit", "tooltip": "folder under ComfyUI's output folder"}),
                "padding": ("INT", {"default": 1, "min": 0, "max": 64}),
                "extrude": ("INT", {"default": 0, "min": 0, "max": 64,
                                    "tooltip": "edge pixels repeated into the padding (at most padding)"}),
            },
            "optional": {"title": ("STRING", {"default": "", "tooltip": "the set's name in the manifest"})},
        }

    def export(self, pack, folder, padding, extrude, title=""):
        import folder_paths

        root = Path(folder_paths.get_output_directory()).resolve()
        target = write_pack(pack, root, folder, padding, extrude, title)
        atlas = torch.from_numpy(np.array(Image.open(target / "atlas.png"))).float()[None] / 255
        manifest = (target / "manifest.json").read_text()
        sub = target.relative_to(root).as_posix()
        return {"ui": {"images": [{"filename": "atlas.png", "subfolder": sub, "type": "output"}]},
                "result": (atlas, 1 - atlas[..., 3], manifest)}


def safe_folder(root, folder):
    """root / folder, refusing absolute paths and anything that leaves root."""
    rel = Path(folder.strip() or "game-jam/kit")
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError(f"folder must be a relative path inside the output folder, got {folder!r}")
    target = (Path(root) / rel).resolve()
    if os.path.commonpath([target, Path(root).resolve()]) != str(Path(root).resolve()):
        raise ValueError(f"folder {folder!r} leaves the output folder")
    return target


def write_pack(pack, root, folder, padding=1, extrude=0, title=""):
    """Write atlas.png, manifest.json and manifest.js into root/folder; returns the folder."""
    if not pack:
        raise ValueError("the asset pack is empty: connect Pixel Art Asset Pack Add")
    target = safe_folder(root, folder)
    target.mkdir(parents=True, exist_ok=True)
    atlas, manifest = gj.pack(pack, padding, extrude, title)
    Image.fromarray(atlas, "RGBA").save(target / "atlas.png", optimize=True)
    text = gj.manifest_json(manifest)
    (target / "manifest.json").write_text(text + "\n")
    key = json.dumps(gj.slug(title or target.name, 64))
    (target / "manifest.js").write_text(
        "// The manifest as a script, for pages opened from disk (file:// cannot fetch JSON).\n"
        f"(window.ASSET_PACKS = window.ASSET_PACKS || {{}})[{key}] = {text};\n")
    return target


NODE_CLASS_MAPPINGS = {
    "PixelArtGameJamTheme": GameJamTheme,
    "PixelArtIdleSet": IdleSet,
    "PixelArtAssetPackAdd": AssetPackAdd,
    "PixelArtAssetPackExport": AssetPackExport,
}
NODE_DISPLAY_NAME_MAPPINGS = {
    "PixelArtGameJamTheme": "Pixel Art Game Jam Theme",
    "PixelArtIdleSet": "Pixel Art Idle Set",
    "PixelArtAssetPackAdd": "Pixel Art Asset Pack Add",
    "PixelArtAssetPackExport": "Pixel Art Asset Pack Export",
}
