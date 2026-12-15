"""Enemy tiers: the hue turn keeps shapes and protected pixels, presets and custom hues, grey tinting, effects only
on empty pixels, the node's batch / sheet, and the example workflow."""

import json
import math
import unittest
from unittest.mock import patch
from pathlib import Path

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import tiers as T  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402
from pixelart.tiers_nodes import EnemyTiers  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
GREEN, LIGHT_GREEN, DARK, WHITE, RED = (60, 160, 60), (120, 210, 100), (15, 45, 15), (250, 250, 250), (220, 40, 40)


def slime():
    """A green blob with a dark outline, two white eyes, a light-green highlight and a red gem."""
    s = np.zeros((32, 32, 4), np.uint8)
    s[10:26, 6:26] = (*GREEN, 255)
    s[10, 6:26] = s[25, 6:26] = (*DARK, 255)
    s[10:26, 6] = s[10:26, 25] = (*DARK, 255)
    s[13:16, 9:12] = (*LIGHT_GREEN, 255)
    s[17:19, 12] = s[17:19, 19] = (*WHITE, 255)
    s[21, 15] = (*RED, 255)
    return s


def skeleton():
    """Mostly greys: bone white body, dark outline."""
    s = np.zeros((32, 32, 4), np.uint8)
    s[6:28, 10:22] = (225, 222, 215, 255)
    s[6, 10:22] = s[27, 10:22] = (*DARK, 255)
    s[6:28, 10] = s[6:28, 21] = (*DARK, 255)
    s[12:14, 13:19] = (150, 150, 150, 255)
    return s


def hue(rgb):
    lab = T.oklab(torch.tensor(rgb, dtype=torch.float64) / 255)
    return math.degrees(math.atan2(float(lab[2]), float(lab[1]))) % 360


def angle(a, b):
    return abs((a - b + 180) % 360 - 180)


class RecolourTests(unittest.TestCase):
    def test_shape_and_protected_pixels_are_kept(self):
        s = slime()
        info = T.analyse(s)
        for name, spec in T.parse_tiers("five"):
            with self.subTest(tier=name):
                out = T.recolour(s, spec, info).numpy()
                np.testing.assert_array_equal(out[..., 3], s[..., 3])
                prot = ~(info["body"] | info["tint"]).numpy()
                np.testing.assert_array_equal(out[prot], s[prot])
        self.assertTrue(info["outline"][10, 6] and info["outline"][25, 20])
        self.assertTrue(info["eyes"][17, 12] and info["eyes"][18, 19])
        self.assertFalse(info["body"][21, 15])  # the red gem is another hue: an accent, kept

    def test_body_turns_to_the_tier_hue_and_keeps_its_ramp(self):
        s = slime()
        for name in ("blue", "red", "purple"):
            out = T.recolour(s, T.TIERS[name]).numpy()
            self.assertLess(angle(hue(out[16, 16, :3].tolist()), T.TIERS[name][0]), 12, name)
            light = lambda rgb: float(T.oklab(torch.tensor(rgb, dtype=torch.float64) / 255)[0])  # noqa: E731
            self.assertGreater(light(out[14, 10, :3].tolist()), light(out[16, 16, :3].tolist()), name)

    def test_same_colour_same_result(self):
        s = slime()
        out = T.recolour(s, T.TIERS["gold"]).numpy()
        body = out[11:25, 13:24][..., :3].reshape(-1, 3)
        body = body[(body != WHITE).any(1) & (body != RED).any(1)]
        self.assertLessEqual(len(np.unique(body, axis=0)), 2)

    def test_green_tier_on_a_green_sprite_is_nearly_unchanged(self):
        s = slime()
        out = T.recolour(s, T.TIERS["green"]).numpy()
        self.assertLess(np.abs(out.astype(int) - s.astype(int)).max(), 40)

    def test_grey_sprites_are_tinted(self):
        s = skeleton()
        info = T.analyse(s)
        self.assertGreater(int(info["tint"].sum()), 100)
        out = T.recolour(s, T.TIERS["blue"], info).numpy()
        self.assertLess(angle(hue(out[16, 15, :3].tolist()), 255), 15)
        np.testing.assert_array_equal(out[6, 10:22], s[6, 10:22])  # outline kept
        kept = T.recolour(s, T.TIERS["blue"], T.analyse(s, greys="keep")).numpy()
        np.testing.assert_array_equal(kept, s)

    def test_gold_lifts_a_dark_body(self):
        s = slime()
        s[11:25, 7:25] = (40, 20, 60, 255)  # a dark purple body
        out = T.recolour(s, T.TIERS["gold"]).numpy()
        lab = T.oklab(torch.tensor(out[16, 16, :3].tolist(), dtype=torch.float64) / 255)
        self.assertGreater(float(lab[0]), 0.6)

    def test_protection_can_be_turned_off(self):
        s = slime()
        info = T.analyse(s, outline_l=0, eye_px=0)
        self.assertFalse(info["outline"].any() or info["eyes"].any())
        self.assertTrue(info["body"][10, 6])  # the dark-green outline is body colour now

    def test_parse_tiers(self):
        self.assertEqual([n for n, _ in T.parse_tiers("classic")], ["green", "blue", "red", "gold"])
        self.assertEqual([n for n, _ in T.parse_tiers("normal / elite / boss")], ["green", "purple", "gold"])
        (name, spec), = T.parse_tiers("", "200:0.8:0.05")
        self.assertEqual((name, spec[:3]), ("200", (200.0, 0.8, 0.05)))
        self.assertEqual(T.parse_tiers("red, 30")[1][1][0], 30.0)
        self.assertRaisesRegex(ValueError, "unknown tier", T.parse_tiers, "chartreuse")
        self.assertRaisesRegex(ValueError, "no tiers", T.parse_tiers, " , ")

    def test_gamut(self):
        lab = torch.tensor([[0.9, 0.3, 0.3], [0.1, -0.2, 0.1], [0.6, 0.0, 0.0]], dtype=torch.float64)
        rgb = T.from_oklab(lab)
        self.assertTrue(((rgb >= 0) & (rgb <= 1)).all())
        back = T.oklab(rgb)
        torch.testing.assert_close(back[:, 0], lab[:, 0], atol=2e-3, rtol=0)  # lightness kept when chroma is cut


class EffectTests(unittest.TestCase):
    def test_effects_draw_only_on_empty_pixels(self):
        s = slime()
        opaque = s[..., 3] == 255
        for kind in T.EFFECTS:
            with self.subTest(effect=kind):
                out = T.effect(s, kind, T.TIERS["blue"], seed=3).numpy()
                np.testing.assert_array_equal(out[opaque], s[opaque])
                added = (out[..., 3] == 255) & ~opaque
                if kind == "none":
                    self.assertFalse(added.any())
                else:
                    self.assertGreater(int(added.sum()), 8)
                    self.assertTrue(set(np.unique(out[..., 3])) <= {0, 255})

    def test_effects_are_deterministic_and_seeded(self):
        s = slime()
        a = T.effect(s, "flames", seed=5).numpy()
        np.testing.assert_array_equal(a, T.effect(s, "flames", seed=5).numpy())
        self.assertFalse(np.array_equal(a, T.effect(s, "flames", seed=6).numpy()))

    def test_aura_takes_the_tier_colour(self):
        s = slime()
        out = T.effect(s, "aura", T.TIERS["red"]).numpy()
        self.assertLess(angle(hue(out[9, 16, :3].tolist()), T.TIERS["red"][0]), 15)

    def test_unknown_effect(self):
        self.assertRaisesRegex(ValueError, "unknown effect", T.effect, slime(), "lightning")


class NodeTests(unittest.TestCase):
    def test_batch_sheet_and_labels(self):
        img = torch.from_numpy(np.stack([slime(), skeleton()])).float() / 255
        tiers, transparency, sheet, labels, turned = EnemyTiers().tiers(img, "classic", "aura", 1, include_base=True)
        self.assertEqual(tiers.shape, (10, 32, 32, 4))
        self.assertEqual(turned.shape, (10, 32, 32))
        self.assertEqual(float(turned[0].sum()), 0.0)  # the base is not recoloured
        self.assertGreater(float(turned[1].sum()), 100)
        changed = (tiers[3] != img[0]).any(-1) & (img[0, ..., 3] > 0.5)  # red tier vs the sprite, inside the body
        self.assertTrue(bool((turned[3][changed] == 1).all()))
        self.assertEqual(labels, "base, green, blue, red, gold")
        torch.testing.assert_close(transparency, 1 - tiers[..., 3])
        self.assertEqual(sheet.shape[0], 1)
        self.assertEqual(sheet.shape[-1], 4)
        self.assertEqual(tuple(sheet.shape[1:3]), (12 + 2 * 128, 5 * 128))
        # the base column is the sprite with the effect; body pixels identical in every tier's alpha
        opaque = img[0, ..., 3] > 0.5
        torch.testing.assert_close(tiers[0][opaque], img[0][opaque])
        for k in range(5):
            self.assertTrue(bool((tiers[k, ..., 3][opaque] == 1).all()))

    def test_rgb_with_mask(self):
        s = slime()
        img = torch.from_numpy(s[None, ..., :3]).float() / 255
        mask = torch.from_numpy((s[None, ..., 3] == 0).astype(np.float32))
        a = EnemyTiers().tiers(img, "red", "none", 0, mask=mask)[0]
        b = EnemyTiers().tiers(torch.from_numpy(s[None]).float() / 255, "red", "none", 0)[0]
        torch.testing.assert_close(a, b)

    def test_refine_redraws_only_the_ring(self):
        s = slime()
        target = torch.from_numpy(s).float().permute(2, 0, 1)[None] / 255 * 2 - 1
        target[:, :3] = torch.tensor([1.0, -1.0, -1.0])[:, None, None]  # red everywhere, opaque everywhere
        target[:, 3] = 1.0
        prompts = []

        class Oracle:
            device = torch.device("cpu")
            guided, self_cond, steps, sampler = False, True, 4, "euler"

            def call(self, x, t, cond, guidance, sc):
                return (x - target) / max(t, 1e-3)

        class Encode:
            def encode(self, model, clip, text):
                prompts.append(text)
                c = (torch.zeros(1, 1, 1), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1))
                return (("Solstice", c, c),)

        img = torch.from_numpy(s[None]).float() / 255
        with patch("pixelart.nodes._backend", return_value=Oracle()), patch("pixelart.clip.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            out = EnemyTiers().tiers(img, "blue, gold", "aura", 0, model=Spec("Solstice", Path("x.safetensors")),
                                     clip=object(), prompt="green slime", refine=0.5)[0]
        plain = EnemyTiers().tiers(img, "blue, gold", "aura", 0)[0]
        opaque = img[0, ..., 3] > 0.5
        ring = T.ring_keep(s, 4) < 0.5
        for k in range(2):
            torch.testing.assert_close(out[k][opaque], plain[k][opaque])  # the body is exact
            self.assertTrue(bool((out[k][~opaque & ~ring] == plain[k][~opaque & ~ring]).all()))  # far pixels too
            self.assertTrue(bool((out[k][ring][:, 3] == 1).all()))  # the oracle fills the ring
        self.assertEqual(sorted(set(prompts)), ["green slime, surrounded by a glowing blue aura",
                                                "green slime, surrounded by a glowing gold aura"])
        no_model = EnemyTiers().tiers(img, "blue", "aura", 0, refine=0.5)[0]  # no model: procedural only
        torch.testing.assert_close(no_model[0], plain[0])

    def test_registered(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtEnemyTiers"], EnemyTiers)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtEnemyTiers"], "Pixel Art Enemy Tiers")
        types = EnemyTiers.INPUT_TYPES()
        self.assertEqual(types["required"]["effect"][1]["default"], "none")
        self.assertIn("No model", EnemyTiers.DESCRIPTION)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "enemy-tiers.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtEnemyTiers"]
        self.assertEqual([n for n, _ in T.parse_tiers(node["inputs"]["tiers"])], ["green", "blue", "red", "purple",
                                                                                 "gold"])
        self.assertIn(node["inputs"]["effect"], T.EFFECTS)


if __name__ == "__main__":
    unittest.main()
