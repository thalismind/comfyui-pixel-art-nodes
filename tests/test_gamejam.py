"""Game-jam kit: theme parsing, asset pack entries, the atlas packer and manifest, the export node, Idle Set with a
stand-in Idle Animation, Recolour's skip_grey, the headless script's graph (enemy tiers) and the example workflow."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image
from comfy.cli_args import args

args.cpu = True
from pixelart import gamejam as gj  # noqa: E402
from pixelart import recolour as rc  # noqa: E402
from pixelart.gamejam_nodes import EXAMPLE_THEME, AssetPackAdd, AssetPackExport, GameJamTheme, IdleSet  # noqa: E402
from pixelart.gamejam_nodes import safe_folder, write_pack  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"
THEMES = EXAMPLES / "game-jam-kit" / "themes"


def script():
    spec = importlib.util.spec_from_file_location("game_jam_kit", ROOT / "scripts" / "game_jam_kit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def sprites(n, h=32, w=32, value=0.5):
    x = torch.zeros(n, h, w, 4)
    x[:, 1:-1, 1:-1] = torch.tensor([value, 0.2, 0.1, 1.0])
    for i in range(n):
        x[i, h // 2, w // 2, 1] = i / max(n, 1)  # tell sprites apart
    return x


class ThemeTests(unittest.TestCase):
    def test_parse(self):
        t = gj.parse_theme(EXAMPLE_THEME)
        self.assertEqual(t["theme"], "haunted forest")
        self.assertEqual(t["seed"], 7)
        self.assertEqual(t["ui"], 0x4A3426)
        self.assertEqual(t["enemies"][0], ("ghost", "pale floating ghost with glowing blue eyes"))
        self.assertEqual(t["items"][0], ("red_health_potion", "red health potion"))

    def test_names_comments_and_defaults(self):
        t = gj.parse_theme("theme: x  # a comment\n# whole line\nitems:\n  - knight helmet with a plume\n"
                           "  - Big Key: large iron key\nenemies: slime; bat with wings\n")
        self.assertEqual(t["theme"], "x")
        self.assertEqual([n for n, _ in t["items"]], ["knight_helmet", "big_key"])
        self.assertEqual([n for n, _ in t["enemies"]], ["slime", "bat"])
        self.assertEqual(t["tiles"], gj.DEFAULTS["tiles"])

    def test_errors(self):
        for text in ("colour: red", "- stray item", "tiles: grass", "ui: brown", "items:\nenemies: a"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                gj.prompts(gj.parse_theme(text))

    def test_prompts(self):
        p = gj.prompts(gj.parse_theme("hero: knight\nenemies:\n  - slime, side view\n  - bat\ntiles: sand / rock"))
        self.assertEqual(p["hero_prompt"], "knight, <view>")
        self.assertEqual(p["hero_idle_prompt"], "knight, front view, facing the viewer")
        self.assertEqual(p["enemy_prompts"].splitlines(), ["slime, side view", f"bat, {gj.FRONT}"])
        self.assertEqual((p["first_material"], p["second_material"]), ("sand", "rock"))

    def test_node_outputs(self):
        out = GameJamTheme().build(EXAMPLE_THEME)
        self.assertEqual(len(out), len(GameJamTheme.RETURN_TYPES))
        named = dict(zip(GameJamTheme.RETURN_NAMES, out))
        self.assertIn("<view>", named["hero_prompt"])
        self.assertEqual(named["enemy_names"].splitlines(), ["ghost", "goblin", "mushroom"])
        self.assertIsInstance(named["seed"], int)

    def test_theme_files(self):
        for path in THEMES.glob("*.txt"):
            with self.subTest(theme=path.name):
                t = gj.parse_theme(path.read_text())
                self.assertTrue(3 <= len(t["enemies"]) <= 4)
                self.assertTrue(8 <= len(t["items"]) <= 12)


class PackTests(unittest.TestCase):
    def test_entries(self):
        e = gj.entries(sprites(3), "a\nb", "Enemies", "sprites", suffix="_t2")
        self.assertEqual([x["name"] for x in e], ["a_t2", "b_t2", "enemies_2_t2"])
        v = gj.entries(sprites(4), "front, left, right, back", "hero", "views")
        self.assertEqual((len(v), v[0]["labels"]), (1, ["front", "left", "right", "back"]))
        a = gj.entries(sprites(8), "ghost\nbat", "enemies", "animation", frames=4, fps=8)
        self.assertEqual([(x["name"], len(x["frames"]), x["fps"]) for x in a], [("ghost", 4, 8), ("bat", 4, 8)])
        t = gj.entries(sprites(16), "", "tiles", "tileset")[0]
        self.assertEqual((t["corners"][0], t["corners"][15], t["corners"][5]), ([0] * 4, [1] * 4, [1, 0, 1, 0]))
        n = gj.entries(sprites(1, 5, 5), "panel", "ui", "ninepatch", insets=(2, 2, 2, 2))[0]
        self.assertEqual(n["insets"], [2, 2, 2, 2])
        with self.assertRaises(ValueError):
            gj.entries(sprites(6), "", "x", "animation", frames=4)
        with self.assertRaises(ValueError):
            gj.entries(sprites(3), "", "x", "tileset")

    def test_shelf_pack_has_no_overlaps(self):
        sizes = [(32, 32)] * 9 + [(38, 38)] * 4 + [(5, 5), (100, 20)]
        pos, (w, h) = gj.shelf_pack(sizes, padding=1)
        boxes = [(x - 1, y - 1, x + sw + 1, y + sh + 1) for (x, y), (sw, sh) in zip(pos, sizes)]
        for i, a in enumerate(boxes):
            self.assertTrue(a[0] >= 0 and a[1] >= 0 and a[2] <= w and a[3] <= h)
            for b in boxes[i + 1:]:
                self.assertFalse(a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3], (a, b))
        self.assertEqual(w & (w - 1), 0)

    def test_pack_round_trip(self):
        imgs = sprites(3)
        big = sprites(1, 38, 38, 0.9)
        e = gj.entries(imgs, "a\nb\nc", "items", "sprites") + gj.entries(big, "slot", "ui", "sprites") \
            + gj.entries(imgs[:1], "a", "items", "sprites")
        atlas, manifest = gj.pack(e, padding=1, title="t")
        self.assertEqual(manifest["size"], [atlas.shape[1], atlas.shape[0]])
        self.assertEqual([a["name"] for a in manifest["assets"]], ["a", "b", "c", "slot", "a_2"])
        for asset, entry in zip(manifest["assets"], e):
            f = asset["frames"][0]
            cut = atlas[f["y"]:f["y"] + f["h"], f["x"]:f["x"] + f["w"]]
            want = (entry["frames"][0].numpy() * 255).round().astype(np.uint8)
            np.testing.assert_array_equal(cut, want)
        json.loads(gj.manifest_json(manifest))

    def test_extrude(self):
        atlas, m = gj.pack(gj.entries(sprites(1, value=1.0) + 0, "", "x", "sprites"), padding=2, extrude=1)
        f = m["assets"][0]["frames"][0]
        np.testing.assert_array_equal(atlas[f["y"] - 1, f["x"]:f["x"] + 32], atlas[f["y"], f["x"]:f["x"] + 32])
        self.assertEqual(atlas[f["y"] - 2, f["x"], 3], 0)


class NodeTests(unittest.TestCase):
    def test_registered(self):
        for name in ("PixelArtGameJamTheme", "PixelArtIdleSet", "PixelArtAssetPackAdd", "PixelArtAssetPackExport"):
            self.assertIn(name, NODE_CLASS_MAPPINGS)

    def test_add_chains_and_rgb(self):
        (p,) = AssetPackAdd().add(sprites(2), "sprites", "items", "a\nb", 0, 6.0)
        rgb = torch.rand(1, 32, 32, 3)
        mask = torch.zeros(1, 32, 32)
        mask[0, 0, 0] = 1
        (p2,) = AssetPackAdd().add(rgb, "ninepatch", "ui", "panel", 0, 6.0, "", p, mask, 2, 2, 2, 2)
        self.assertEqual(len(p), 2)  # the input pack is not changed
        self.assertEqual([e["name"] for e in p2], ["a", "b", "panel"])
        self.assertEqual(p2[2]["frames"][0][0, 0, 3].item(), 0.0)
        self.assertEqual(p2[2]["insets"], [2, 2, 2, 2])

    def test_export_writes_atlas_manifest_and_script(self):
        (p,) = AssetPackAdd().add(sprites(16), "tileset", "tiles", "terrain", 0, 6.0)
        with tempfile.TemporaryDirectory() as d:
            with patch("folder_paths.get_output_directory", return_value=d):
                out = AssetPackExport().export(p, "jam/kit", 1, 0, "Haunted Forest")
            atlas, _, manifest = out["result"]
            folder = Path(d) / "jam" / "kit"
            self.assertEqual(out["ui"]["images"][0]["subfolder"], "jam/kit")
            m = json.loads((folder / "manifest.json").read_text())
            self.assertEqual(json.loads(manifest), m)
            self.assertEqual(m["name"], "Haunted Forest")
            self.assertEqual(Image.open(folder / "atlas.png").size, tuple(m["size"]))
            self.assertEqual(tuple(atlas.shape[1:3]), (m["size"][1], m["size"][0]))
            js = (folder / "manifest.js").read_text()
            self.assertIn('(window.ASSET_PACKS = window.ASSET_PACKS || {})["haunted_forest"] = {', js)
            self.assertEqual(json.loads(js.split(" = ", 2)[2].rstrip().rstrip(";")), m)
            for bad in ("../x", "/abs", "a/../../b"):
                with self.subTest(folder=bad), self.assertRaises(ValueError):
                    safe_folder(d, bad)
            with self.assertRaises(ValueError):
                write_pack([], d, "x")

    def test_idle_set_calls_idle_per_sprite(self):
        calls = []

        def fake(self, model, clip, image, prompt, mode, seed, frames, steps, guidance, **kw):
            calls.append((prompt, image.shape[0]))
            f = image.repeat(frames, 1, 1, 1)
            return f, 1 - f[..., 3], torch.cat(list(f), 1)[None], "body"

        with patch("pixelart.idle_nodes.IdleAnimation.animate", fake):
            frames, mask, sheet, count, modes = IdleSet().animate(None, None, sprites(3), "a\nb", "auto", 1, 4, 0, 4.0)
        self.assertEqual(calls, [("a", 1), ("b", 1), ("b", 1)])
        self.assertEqual((tuple(frames.shape), count), ((12, 32, 32, 4), 4))
        self.assertEqual(tuple(sheet.shape), (1, 96, 128, 4))
        self.assertEqual(modes.splitlines(), ["body"] * 3)
        torch.testing.assert_close(frames[4], sprites(3)[1])

    def test_recolour_skip_grey(self):
        grey = torch.zeros(2, 4, 4, 4)
        grey[..., 3] = 1
        grey[..., :3] = 0.5
        grey[1, ..., 0] = 0.9  # the second sprite is red
        with self.assertRaises(ValueError):
            rc.recolour(grey, "dominant hue")
        out, sel = rc.recolour(grey, "dominant hue", skip_grey=True)
        self.assertTrue(torch.equal(out[0], grey[0]))
        self.assertGreater(sel[1].sum().item(), 0)


class ScriptTests(unittest.TestCase):
    def test_graph_uses_existing_nodes_and_theme_links(self):
        kit = script()
        api = kit.build_api(EXAMPLE_THEME)
        for nid, node in api.items():
            ct = node["class_type"]
            if ct == "SaveImage":
                continue
            cls = NODE_CLASS_MAPPINGS[ct]
            types = cls.INPUT_TYPES()
            declared = set(types["required"]) | set(types.get("optional", {}))
            with self.subTest(node=nid):
                self.assertEqual(set(node["inputs"]) - declared, set())
                self.assertEqual(set(types["required"]) - set(node["inputs"]), set())
                for v in node["inputs"].values():
                    if kit._is_link(v):
                        self.assertIn(v[0], api)
                        self.assertLess(v[1], len(NODE_CLASS_MAPPINGS[api[v[0]]["class_type"]].RETURN_TYPES))
        self.assertEqual(api["6"]["inputs"]["prompt"], ["4", 0])
        self.assertNotIn("5", api)

    def test_tiers_come_from_enemy_tiers_then_idle(self):
        # tiers 2 and 3: Enemy Tiers on the base sprites, then their own idle loops (one set of colours per loop)
        api = script().build_api(EXAMPLE_THEME)
        for tier_id, idle_id, add_id, tier in (("10", "42", "24", "purple"), ("11", "43", "25", "gold")):
            with self.subTest(tier=tier):
                self.assertEqual(api[tier_id]["class_type"], "PixelArtEnemyTiers")
                self.assertEqual(api[tier_id]["inputs"]["image"], ["8", 0])
                self.assertEqual((api[tier_id]["inputs"]["tiers"], api[tier_id]["inputs"]["effect"]), (tier, "none"))
                self.assertEqual(api[idle_id]["class_type"], "PixelArtIdleSet")
                self.assertEqual(api[idle_id]["inputs"]["images"], [tier_id, 0])
                self.assertEqual(api[idle_id]["inputs"]["prompts"], api["9"]["inputs"]["prompts"])
                self.assertEqual(api[add_id]["inputs"]["images"], [idle_id, 0])
                self.assertEqual(api[add_id]["inputs"]["frame_count"], [idle_id, 3])
        self.assertNotIn("PixelArtRecolour", {n["class_type"] for n in api.values()})

    def test_palette_theme_adds_lock_and_snaps(self):
        kit = script()
        api = kit.build_api((THEMES / "desert-ruins.txt").read_text())
        self.assertEqual(api["5"]["inputs"]["source"], "Endesga 32")
        self.assertEqual(api["12"]["inputs"]["palette"], ["5", 0])
        self.assertEqual(api["7"]["inputs"]["image"], ["40", 0])
        self.assertEqual(api["29"]["inputs"]["images"], ["41", 0])
        self.assertEqual(api["40"]["inputs"]["image"], ["6", 0])
        with self.assertRaises(ValueError):
            kit.build_api("palette: Teletext")

    def test_execute_runs_the_graph_in_order(self):
        kit = script()
        api = {"1": {"class_type": "PixelArtBorderPreset", "inputs": {"preset": "bevel", "colour": 0x336699}},
               "2": {"class_type": "PixelArtAssetPackAdd", "inputs": {
                   "images": ["1", 0], "kind": "ninepatch", "group": "ui", "names": "button", "frame_count": 0,
                   "fps": 6.0, "suffix": "", "left": ["1", 2], "top": ["1", 3], "right": ["1", 4],
                   "bottom": ["1", 5]}},
               "3": {"class_type": "PixelArtAssetPackExport", "inputs": {
                   "pack": ["2", 0], "folder": "kit", "padding": 1, "extrude": 0, "title": "t"}}}
        with tempfile.TemporaryDirectory() as d:
            with patch("folder_paths.get_output_directory", return_value=d):
                kit.execute(api, log=lambda *a: None)
            m = json.loads((Path(d) / "kit" / "manifest.json").read_text())
        self.assertEqual(m["assets"][0]["insets"], [2, 2, 2, 2])
        self.assertEqual(m["assets"][0]["frames"][0]["w"], 5)

    def test_example_workflow_matches_the_script(self):
        kit = script()
        api = json.loads((EXAMPLES / "api" / "game-jam-kit.api.json").read_text())
        theme = api["4"]["inputs"]["theme"]
        self.assertEqual(theme, (THEMES / "haunted-forest.txt").read_text())
        self.assertEqual(api, kit.build_api(theme, folder="game-jam/haunted-forest"))
        graph = json.loads((EXAMPLES / "game-jam-kit.json").read_text())
        self.assertEqual({str(n["id"]) for n in graph["nodes"]}, set(api))
        self.assertEqual(graph, kit.canvas(api, NODE_CLASS_MAPPINGS))
        manifest = json.loads((EXAMPLES / "game-jam-kit" / "demo" / "assets" / "haunted-forest" / "manifest.json")
                              .read_text())
        kinds = {a["kind"] for a in manifest["assets"]}
        self.assertEqual(kinds, set(gj.KINDS))


if __name__ == "__main__":
    unittest.main()
