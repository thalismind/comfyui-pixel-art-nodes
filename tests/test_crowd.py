"""NPC crowds: theme parsing, the attribute grammar (independent cycles, adults, clothed, no olive skin), the
cut-off and legless checks, near-duplicates and the farthest-point pick, the skin ramp, the node with a stand-in
model, the game-jam kit's npcs key and the example workflow."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import crowd  # noqa: E402
from pixelart import gamejam as gj  # noqa: E402
from pixelart import palette as pal  # noqa: E402
from pixelart.crowd_nodes import NPCCrowd  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "example_workflows"


def person(height=28, legs=True, width=10, colour=(180, 60, 60), x0=11):
    """A standing figure: a head, a body and (legs) two legs with a gap, feet on row 30."""
    s = np.zeros((32, 32, 4), np.uint8)
    top = 31 - height
    body_end = 30 - 8 if legs else 30
    s[top:top + 6, x0 + 2:x0 + width - 2] = (230, 190, 160, 255)  # head
    s[top + 6:body_end + 1, x0:x0 + width] = (*colour, 255)          # body
    if legs:
        s[body_end + 1:31, x0 + 1:x0 + 4] = (40, 40, 60, 255)
        s[body_end + 1:31, x0 + width - 4:x0 + width - 1] = (40, 40, 60, 255)
    return s


def bust():
    """A short figure cut flat at the bottom: no legs."""
    s = np.zeros((32, 32, 4), np.uint8)
    s[5:12, 12:20] = (230, 190, 160, 255)
    s[12:28, 9:23] = (200, 200, 200, 255)
    return s


class GrammarTests(unittest.TestCase):
    def test_parse_theme(self):
        t = crowd.parse_theme("market town")
        self.assertEqual(len(t), 24)
        self.assertEqual(crowd.parse_theme("fantasy town"), t)
        own = crowd.parse_theme("# comment\nbaker: white apron | a loaf of bread; a rolling pin\nscribe\n"
                                "guard: | a spear\nharbour town")
        self.assertEqual(own[0], ("baker", "white apron", ["a loaf of bread", "a rolling pin"]))
        self.assertEqual(own[1], ("scribe", "", []))
        self.assertEqual(own[2], ("guard", "", ["a spear"]))
        self.assertEqual(len(own), 3 + len(crowd.PRESETS["harbour town"]))
        for p in crowd.PRESETS:
            self.assertGreaterEqual(len(crowd.parse_theme(p)), 12)
        self.assertRaises(ValueError, crowd.parse_theme, " \n# nothing\n")

    def test_adults_clothed_no_ethnicity(self):
        for text in ("young baker: apron | bread", "schoolgirl", "baker: nude", "baker: lingerie | bread",
                     "asian merchant"):
            with self.subTest(text=text):
                self.assertRaises(ValueError, crowd.parse_theme, text)
        self.assertRaises(ValueError, crowd.attributes, ages="adult, teenage")
        self.assertRaises(ValueError, crowd.attributes, genders="woman, girl")
        self.assertRaises(ValueError, crowd.attributes, garments="none")
        self.assertRaises(ValueError, crowd.attributes, skins="caucasian")
        # whole words only: "boyish" or "minority" contain no refused word
        crowd.check_words("boyish cut, a little drum", "test")

    def test_olive_skin_is_replaced(self):
        attrs, notes = crowd.attributes(skins="pale, olive skin, dark brown")
        self.assertEqual(attrs["skins"], ["pale skin", "light brown skin", "dark brown skin"])
        self.assertTrue(any("green" in n for n in notes))
        default, _ = crowd.attributes()
        self.assertNotIn("olive skin", default["skins"])
        self.assertIn("light brown skin", default["skins"])

    def test_specs_cycle_every_attribute_independently(self):
        t = crowd.parse_theme("market town")
        s = crowd.specs(t, 96, 3)
        self.assertEqual(len(s), 96)
        attrs, _ = crowd.attributes()
        skins = Counter(x["skin"] for x in s)
        self.assertEqual(set(skins), set(attrs["skins"]))
        self.assertLessEqual(max(skins.values()) - min(skins.values()), 1)  # 96 / 7: 13 or 14 each
        builds = Counter(x["build"] for x in s)
        self.assertEqual(set(builds.values()), {12})
        self.assertEqual(Counter(x["profession"] for x in s), Counter({p: 4 for p, _, _ in t}))
        # not tied to the profession: bakers get more than one skin, build and gender
        bakers = [x for x in s if x["profession"] == "baker"]
        self.assertGreater(len({x["skin"] for x in bakers}) + len({x["build"] for x in bakers}), 4)
        for x in s:
            self.assertTrue(x["prompt"].startswith(x["profession"] + ", "))
            self.assertIn(x["garment"], x["prompt"])  # every NPC is clothed
            self.assertTrue(x["prompt"].endswith(crowd.VIEW))
            self.assertIn(x["gender"], ("woman", "man"))
            if x["gender"] == "man":
                self.assertNotEqual(x["garment"], "dress")
            else:
                self.assertEqual(x["beard"], "")
        self.assertEqual(crowd.specs(t, 96, 3), s)  # deterministic for a seed
        self.assertNotEqual([x["prompt"] for x in crowd.specs(t, 10, 4)], [x["prompt"] for x in s[:10]])

    def test_prompt_shape(self):
        x = crowd.specs([("potter", "clay-stained apron", ["a clay pot"])], 1, 0,
                        crowd.attributes(genders="woman", ages="elderly", builds="broad-shouldered",
                                         skins="dark brown skin", hair_colours="grey", hair_styles="curly",
                                         garments="dress", garment_colours="navy",
                                         accessories="wide-brimmed hat")[0])[0]
        self.assertEqual(x["prompt"], "potter, broad-shouldered elderly woman, dark brown skin, curly grey hair, "
                         "navy dress, clay-stained apron, wide-brimmed hat, holding a clay pot, standing, front view, "
                         "facing the viewer")

    def test_names(self):
        self.assertEqual(crowd.names([{"profession": "baker"}, {"profession": "Town Guard"}, {"profession": "baker"}]),
                         ["baker_01", "town_guard_01", "baker_02"])


class CheckTests(unittest.TestCase):
    def test_cut_off(self):
        self.assertFalse(crowd.cut_off(person()))
        feet = person(height=31)  # feet on the bottom row, head on the top row: fine
        self.assertFalse(crowd.cut_off(feet))
        left = np.roll(person(), -11, axis=1)
        self.assertTrue(crowd.cut_off(left))
        hat = person()
        hat[0, 8:18] = (90, 60, 30, 255)
        self.assertTrue(crowd.cut_off(hat))

    def test_legless(self):
        self.assertFalse(crowd.legless(person()))
        self.assertFalse(crowd.legless(person(height=24)))   # short, but two feet
        self.assertFalse(crowd.legless(person(legs=False)))   # tall robe: a full figure
        self.assertTrue(crowd.legless(bust()))
        self.assertEqual(crowd.flags(bust()), ["no legs"])
        self.assertEqual(crowd.flags(bust(), full_figure=False), [])
        self.assertEqual(crowd.flags(np.zeros((32, 32, 4), np.uint8)), ["empty"])
        speck = person()
        speck[2, 2] = speck[2, 29] = speck[29, 2] = speck[29, 29] = (255, 255, 255, 255)
        self.assertIn("stray pixels", crowd.flags(speck))

    def test_duplicates_and_pick(self):
        a = person(colour=(180, 60, 60))
        twin = a.copy()
        twin[15, 13] = (170, 60, 60, 255)
        other = person(width=14, x0=9, colour=(40, 120, 200))
        third = person(height=24, colour=(60, 160, 60))
        rgba = np.stack([a, twin, other, third])
        sil, colour = crowd.model_free_distances(rgba)
        dup = crowd.duplicates(sil, colour)
        self.assertTrue(dup[0, 1] and dup[1, 0])
        self.assertFalse(dup[0, 2] or dup[0, 3] or dup[2, 3])
        emb = np.full((4, 4), 0.5)
        emb[2, 3] = emb[3, 2] = 0.01
        np.fill_diagonal(emb, np.inf)
        self.assertTrue(crowd.duplicates(sil, colour, emb)[2, 3])
        dist = np.where(np.isfinite(sil), (sil + colour) / 2, 0)
        order = crowd.pick(np.array([True] * 4), dup, dist, [0.0, 1.0, 2.0, 3.0], 4)
        self.assertEqual(order[0], 0)
        self.assertEqual(sorted(order), [0, 2, 3])      # the twin is never taken
        self.assertEqual(crowd.pick(np.array([False, True, True, True]), dup, dist, [0, 1, 2, 3], 2)[0], 1)
        self.assertEqual(crowd.pick(np.array([False] * 4), dup, dist, [0] * 4, 2), [])

    def test_skin_ramp(self):
        e32 = pal.Palette(colors=tuple(pal.parse_hex(pal.PRESETS["Endesga 32"])))
        yellow = pal.Palette(colors=((20, 16, 16), (240, 200, 60), (200, 120, 40), (60, 90, 160), (40, 120, 60)))
        self.assertEqual(crowd.skin_warning(e32), "")
        self.assertIn("yellow", crowd.skin_warning(yellow))
        ramped, note = crowd.with_skin_ramp(yellow)
        self.assertGreater(len(ramped.colors), len(yellow.colors))
        self.assertEqual(ramped.colors[:5], yellow.colors)
        self.assertEqual(crowd.skin_warning(ramped), "")
        self.assertIn("skin ramp", note)
        gb = pal.Palette(colors=tuple(pal.parse_hex(pal.PRESETS["Game Boy"])))
        self.assertIs(crowd.with_skin_ramp(gb)[0], gb)
        self.assertEqual(crowd.with_skin_ramp(None), (None, ""))


class StandIn:
    """A model whose velocity points at a target per row: the sprite for prompt i is TARGETS[profession]."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 4
    sampler = "heun"

    def __init__(self, targets):
        self.targets, self.model = targets, None

    def call(self, x, t, cond, guidance, sc):
        target = self.targets[cond[2][:, 0].long()]  # the pool's first value: the row's sprite id
        return (x - target) / max(t, 1e-3)


def to_model(rgba):
    a = torch.from_numpy(np.stack(rgba)).float().permute(0, 3, 1, 2)
    op = (a[:, 3:] > 127).float()
    return torch.cat([(a[:, :3] / 127.5 - 1) * op, op * 2 - 1], 1)


class NodeTests(unittest.TestCase):
    THEME = "baker: white apron | a loaf of bread\nguard: tabard | a spear\nfarmer: | a hoe\nscribe: robe | a book"

    def run_node(self, sprites_by_prof, **kwargs):
        profs = [p for p, _, _ in crowd.parse_theme(self.THEME)]
        model = StandIn(to_model(sprites_by_prof))

        class Encode:
            def encode(self, model, clip, text):
                i = float(profs.index(text.split(",")[0]))
                c = (torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool), torch.full((1, 1), i))
                return (("Solstice", c, c),)

        inputs = dict(theme=self.THEME, count=3, seed=5, oversample=2.0, steps=0, guidance=4.0,
                      dedupe="silhouette+colour")
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=model), patch("pixelart.crowd_nodes.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            return NPCCrowd().generate(Spec("Solstice", Path("unused.safetensors")), None, **inputs)

    def test_outputs_drop_unclean_and_duplicates(self):
        # baker and farmer draw the same figure (near-duplicates), the guard a legless bust, the scribe a figure
        a, b = person(colour=(180, 60, 60)), person(width=14, x0=9, colour=(40, 120, 200))
        sprites, transparency, prompts, names, manifest, rejected = self.run_node([a, bust(), a, b], count=4)
        m = json.loads(manifest)
        self.assertEqual(m["pool"], 8)
        self.assertEqual(m["dedupe"], "silhouette+colour")
        self.assertEqual(len(sprites), 2)                       # one of the look-alikes and the scribe
        self.assertEqual(tuple(sprites.shape[1:]), (32, 32, 4))
        torch.testing.assert_close(transparency, 1 - sprites[..., 3])
        self.assertEqual(len(prompts.splitlines()), 2)
        self.assertEqual(names.splitlines(), [n["name"] for n in m["npcs"]])
        self.assertTrue(all(n["name"].endswith("_01") for n in m["npcs"]))
        reasons = Counter(r["reasons"][0].split(" of ")[0] for r in m["rejected"])
        self.assertEqual(reasons["no legs"], 2)
        self.assertEqual(reasons["near-duplicate"], 4)          # the other 3 look-alikes and the second scribe
        self.assertEqual(len(rejected), len(m["rejected"]))
        self.assertTrue(any("only 2 of 4" in n for n in m["notes"]))
        for n in m["npcs"]:
            self.assertEqual(n["seed"], 5 + n["index"])
            self.assertIn(n["attributes"]["skin"], n["prompt"])
        np.testing.assert_array_equal((sprites[0].numpy() * 255).round().astype(np.uint8),
                                      a if m["npcs"][0]["attributes"]["profession"] in ("baker", "farmer") else b)

    def test_palette_and_batches(self):
        a, b = person(colour=(180, 60, 60)), person(width=14, x0=9, colour=(40, 120, 200))
        c, d = person(height=24, colour=(60, 160, 60)), person(width=8, x0=12, colour=(200, 200, 60))
        yellow = pal.Palette(colors=((20, 16, 16), (240, 200, 60), (200, 120, 40), (60, 90, 160), (40, 120, 60),
                                     (230, 190, 160)), mode="snap")
        sprites, _, _, _, manifest, _ = self.run_node([a, b, c, d], count=4, oversample=1.0, batch_size=3,
                                                      palette=yellow, dedupe="off", skin_ramp=True)
        m = json.loads(manifest)
        self.assertEqual(len(sprites), 4)
        self.assertTrue(any("skin ramp" in n for n in m["notes"]))
        used = {tuple(p) for p in (sprites[..., :3][sprites[..., 3] > 0.5] * 255).round().int().tolist()}
        allowed = set(yellow.colors) | set(crowd.SKIN_RAMP)
        self.assertLessEqual(used, allowed)

    def test_inputs(self):
        node = NPCCrowd()
        self.assertRaisesRegex(ValueError, "no ONNX", node.generate, Spec("Solstice", Path("x.onnx")), None,
                               "market town", 4, 0, 2.0, 0, 4.0)
        self.assertRaisesRegex(ValueError, "adults only", self.run_node, [person()] * 4, ages="adult, child")
        types = NPCCrowd.INPUT_TYPES()
        self.assertEqual(types["required"]["count"][1]["default"], 48)
        self.assertEqual(types["required"]["oversample"][1]["default"], 2.0)
        self.assertEqual(types["optional"]["dedupe"][0], list(crowd.DEDUPE))
        self.assertNotIn("olive", types["optional"]["skins"][1]["default"])
        self.assertIs(types["optional"]["skin_ramp"][1]["default"], False)  # a chosen palette stays exact
        self.assertEqual(NPCCrowd.RETURN_NAMES, ("sprites", "transparency", "prompts", "names", "manifest",
                                                 "rejected"))
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtNPCCrowd"], NPCCrowd)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtNPCCrowd"], "Pixel Art NPC Crowd")


class GameJamTests(unittest.TestCase):
    def test_npcs_key(self):
        t = gj.parse_theme("npcs: 24\nnpc_theme: harbour town")
        p = gj.prompts(t)
        self.assertEqual((p["npc_count"], p["npc_theme"]), (24, "harbour town"))
        t = gj.parse_theme("npcs: 6\nnpc_professions:\n  - baker: white apron | a loaf of bread; a rolling pin\n"
                           "  - guard: tabard | a spear\n")
        p = gj.prompts(t)
        self.assertEqual(p["npc_theme"].splitlines(), ["baker: white apron | a loaf of bread; a rolling pin",
                                                       "guard: tabard | a spear"])
        self.assertEqual(crowd.parse_theme(p["npc_theme"])[0][2], ["a loaf of bread", "a rolling pin"])
        self.assertEqual(gj.prompts(gj.parse_theme(""))["npc_count"], 0)
        for text in ("npcs: many", "npcs: 999", "npcs: -1"):
            with self.subTest(text=text), self.assertRaises(ValueError):
                gj.parse_theme(text)

    def test_kit_adds_an_npcs_group(self):
        import importlib.util

        spec = importlib.util.spec_from_file_location("game_jam_kit", ROOT / "scripts" / "game_jam_kit.py")
        kit = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(kit)
        theme = (EXAMPLES / "game-jam-kit" / "themes" / "haunted-forest.txt").read_text()
        plain = kit.build_api(theme)
        self.assertNotIn("PixelArtNPCCrowd", {n["class_type"] for n in plain.values()})
        api = kit.build_api(theme + "npcs: 12\nnpc_theme: castle\npalette: Endesga 32\n")
        self.assertEqual(api["44"]["class_type"], "PixelArtNPCCrowd")
        self.assertEqual(api["44"]["inputs"]["theme"], ["4", kit.THEME_OUT["npc_theme"]])
        self.assertEqual(api["44"]["inputs"]["count"], ["4", kit.THEME_OUT["npc_count"]])
        self.assertEqual(api["44"]["inputs"]["palette"], ["5", 0])
        self.assertEqual(api["45"]["inputs"]["group"], "npcs")
        self.assertEqual(api["45"]["inputs"]["names"], ["44", 3])
        self.assertEqual(api["32"]["inputs"]["pack"], ["45", 0])
        types = NPCCrowd.INPUT_TYPES()
        declared = set(types["required"]) | set(types["optional"])
        self.assertEqual(set(api["44"]["inputs"]) - declared, set())
        self.assertEqual(set(types["required"]) - set(api["44"]["inputs"]), set())


class ExampleTests(unittest.TestCase):
    def test_example(self):
        api = json.loads((EXAMPLES / "api" / "npc-crowd.api.json").read_text())
        (node,) = [n for n in api.values() if n["class_type"] == "PixelArtNPCCrowd"]
        self.assertEqual((node["inputs"]["count"], node["inputs"]["oversample"]), (48, 2.0))
        crowd.parse_theme(node["inputs"]["theme"])
        graph = json.loads((EXAMPLES / "npc-crowd.json").read_text())
        self.assertEqual({str(n["id"]) for n in graph["nodes"]}, set(api))
        from PIL import Image

        png = Image.open(EXAMPLES / "npc-crowd.png")
        self.assertEqual(json.loads(png.info["prompt"]), api)
        self.assertEqual(json.loads(png.info["workflow"]), graph)
        self.assertEqual(Image.open(EXAMPLES / "npc-crowd.jpg").size, (576, 576))


if __name__ == "__main__":
    unittest.main()
