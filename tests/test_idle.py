"""Idle animation: masks, shifts, blink fallback, palette lock, the masked sampler, the node and Save GIF, with
stand-in models."""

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
from pixelart import idle  # noqa: E402
from pixelart.idle_nodes import IdleAnimation, SaveGif, gif_frames  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, Spec  # noqa: E402


def condition(value, n=1):
    return (torch.full((n, 1, 1), float(value)), torch.ones(n, 1, dtype=torch.bool), torch.full((n, 1), float(value)))


class Oracle:
    """A model whose velocity (x - target) / t points straight at `target`: every solver lands on it."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 6
    sampler = "heun"

    def __init__(self, target):
        self.target = target
        self.calls = 0

    def call(self, x, t, cond, guidance, sc):
        self.calls += 1
        return (x - self.target) / max(t, 1e-3)


def blank():
    return np.zeros((32, 32, 4), np.uint8)


def block(colour=(90, 140, 60), box=(8, 24, 10, 22)):
    """A filled rectangle sprite: rows y0:y1, columns x0:x1."""
    s = blank()
    y0, y1, x0, x1 = box
    s[y0:y1, x0:x1] = (*colour, 255)
    return s


def face():
    """A skin-coloured head with a dark outline and two dark 1x2 eyes."""
    s = block((230, 190, 150), (6, 26, 8, 24))
    s[6, 8:24] = s[25, 8:24] = (20, 20, 20, 255)
    s[6:26, 8] = s[6:26, 23] = (20, 20, 20, 255)
    s[11, 12:14] = s[11, 18:20] = (20, 20, 20, 255)
    return s


class PromptTests(unittest.TestCase):
    def test_pick_mode(self):
        self.assertEqual(idle.pick_mode("wooden torch with a burning orange flame"), "flame")
        self.assertEqual(idle.pick_mode("round glass potion bottle with green liquid"), "liquid")
        self.assertEqual(idle.pick_mode("green leafy plant in a terracotta pot"), "sway")
        self.assertEqual(idle.pick_mode("white ghost with two black eyes, floating"), "float")
        self.assertEqual(idle.pick_mode("orange fox, sitting"), "body")
        self.assertEqual(idle.pick_mode(""), "body")

    def test_closed_prompt(self):
        self.assertEqual(idle.closed_prompt_for("black cat with yellow eyes, sitting, front view"),
                         "black cat with closed eyes, sitting, front view")
        self.assertEqual(idle.closed_prompt_for("knight in silver armour, standing, front view"),
                         "knight in silver armour, standing, eyes closed, front view")
        self.assertEqual(idle.closed_prompt_for("red slime"), "red slime, eyes closed")


class SpriteTests(unittest.TestCase):
    def test_transparent_is_mid_grey(self):
        """Training encodes transparency as RGB 0 (mid grey) with alpha -1, never black."""
        s = block((255, 0, 0))
        x = idle.to_model(s)
        self.assertEqual(tuple(x.shape), (1, 4, 32, 32))
        torch.testing.assert_close(x[0, :, 0, 0], torch.tensor([0.0, 0.0, 0.0, -1.0]))
        torch.testing.assert_close(x[0, :, 10, 12], torch.tensor([1.0, -1.0, -1.0, 1.0]))
        np.testing.assert_array_equal(idle.to_rgba(x)[0], s)

    def test_shifts(self):
        s = block()
        split = idle.split_row(s, 0.45)
        self.assertEqual(split, 24 - round(0.45 * 16))
        sq = idle.shift_rows(s, split, 1)
        self.assertEqual(idle.bbox(sq)[0], 9)        # the top moved down 1 px
        self.assertEqual(idle.bbox(sq)[2], 23)       # the feet stayed
        up = idle.shift_all(s, -1)
        self.assertEqual(idle.bbox(up)[:3:2], (7, 22))
        left = idle.shift_all(s, 0, -1)
        self.assertEqual(idle.bbox(left)[1], 9)

    def test_flame_mask_skips_the_handle(self):
        s = block((120, 80, 40), (16, 30, 14, 18))          # brown wooden handle
        s[8:16, 13:19] = (255, 140, 20, 255)                # orange flame
        s[10:14, 15:17] = (255, 230, 80, 255)               # yellow core
        m = idle.flame_mask(s, 1)
        self.assertTrue(m[8:16, 13:19].all())
        self.assertTrue(m[6:8, 14:18].any())                # room to grow upward
        self.assertFalse(m[20:30, 14:18].any())             # the handle stays

    def test_liquid_mask(self):
        m = idle.liquid_mask(block((80, 160, 80), (4, 28, 8, 24)))
        self.assertFalse(m[:12].any())                      # top 35 % (cork, neck) stays
        self.assertTrue(m[12:26, 10:22].all())
        self.assertFalse(m[:, :10].any())                   # 2 px in from the outline

    def test_blink_fallback(self):
        s = face()
        eyes = idle.find_eyes(s)
        self.assertEqual(len(eyes), 2)
        closed = idle.close_eyes(s, eyes)
        self.assertFalse((closed[11, 12:14, :3] == 20).all(-1).any())   # 1 px eyes become a lid line
        self.assertTrue((closed != s).any())
        self.assertEqual(idle.find_eyes(block()), [])

    def test_deboil(self):
        base = block()
        f = base.copy()
        f[10, 12] = (255, 255, 255, 255)                    # a lone speck: reverted
        f[14:16, 12:14] = (255, 0, 0, 255)                  # a 4 px blob: kept
        f[18:22, 12:16, 0] += 10                            # a faint shift: reverted
        out = idle.deboil(f, base)
        np.testing.assert_array_equal(out[10, 12], base[10, 12])
        np.testing.assert_array_equal(out[14:16, 12:14], f[14:16, 12:14])
        np.testing.assert_array_equal(out[18:22, 12:16], base[18:22, 12:16])

    def test_snap_to_sprite(self):
        base = block((200, 40, 40))
        base[10:12, 10:22] = (40, 40, 200, 255)
        f = base.copy()
        f[14, 14] = (210, 50, 30, 255)
        f[0, 0] = (5, 5, 5, 0)
        out = idle.snap_to_sprite(f[None], base)[0]
        np.testing.assert_array_equal(out[14, 14], [200, 40, 40, 255])
        np.testing.assert_array_equal(out[0, 0], [0, 0, 0, 0])

    def test_loop_noise(self):
        base = idle.seeded_noise(3, 1, "cpu")
        same = idle.loop_noise(base, 3, 4, 0.0, "cpu")
        torch.testing.assert_close(same, base.expand(4, -1, -1, -1))
        loop = idle.loop_noise(base, 3, 4, 0.8, "cpu")
        self.assertFalse(torch.equal(loop[1], loop[2]))
        self.assertAlmostEqual(float(loop.std()), 1.0, delta=0.1)


class StubContext:
    """closed_frame's context: flowedit returns a fixed frame and records the guidance it was given."""

    guidance = 4.0

    def __init__(self, result):
        self.result, self.calls = result, []

    def flowedit(self, base, source, target, seed, n_max=0.8, n_avg=2, guidance=None):
        self.calls.append(guidance)
        return self.result.copy()


class BlinkTests(unittest.TestCase):
    def test_settings(self):
        regular, turbo = Oracle(None), Oracle(None)
        turbo.guided = True
        self.assertEqual(idle.blink_settings(regular, 4.0), (4.0, False))
        self.assertEqual(idle.blink_settings(regular, 5.5, 0.0, "auto"), (5.5, False))
        self.assertEqual(idle.blink_settings(turbo, 4.0), (8.0, True))
        self.assertEqual(idle.blink_settings(turbo, 10.0), (10.0, True))       # never lower than the guidance
        self.assertEqual(idle.blink_settings(turbo, 4.0, 6.0, "off"), (6.0, False))
        self.assertEqual(idle.blink_settings(regular, 4.0, 7.0, "on"), (7.0, True))
        self.assertRaises(ValueError, idle.blink_settings, regular, 4.0, 0.0, "maybe")

    def test_check_closes_eyes_left_open(self):
        """FlowEdit changed the head (a mouth) but left the eyes open: off keeps that frame, on closes the eyes."""
        s = face()
        smear = s.copy()
        smear[16:18, 14:18] = (150, 40, 40, 255)            # a 2x4 mouth, kept by deboil
        ctx = StubContext(smear)
        out = idle.closed_frame(ctx, s, "face with black eyes", 0, "face with closed eyes", guidance=8.0)
        np.testing.assert_array_equal(out, smear)
        self.assertEqual(ctx.calls, [8.0])
        out = idle.closed_frame(ctx, s, "face with black eyes", 0, "face with closed eyes", check=True)
        self.assertEqual(ctx.calls[-1], None)                # None: the context's guidance
        np.testing.assert_array_equal(out[16:18, 14:18], smear[16:18, 14:18])
        np.testing.assert_array_equal(out, idle.close_eyes(smear, idle.find_eyes(s)))
        self.assertFalse((out[11, 12:14, :3] == 20).all(-1).any())

    def test_check_keeps_flowedit_closed_eyes(self):
        """Eyes FlowEdit already closed (one of them here) are not touched; only the open one is closed by hand."""
        s = face()
        lid = (150, 110, 80, 255)                            # a 4 px lid stroke (deboil drops blobs under 3 px)
        one = s.copy()
        one[11, 11:15] = lid                                # left eye closed by the "model"
        out = idle.closed_frame(StubContext(one), s, "face", 0, "face, eyes closed", check=True)
        np.testing.assert_array_equal(out[11, 11:15], one[11, 11:15])
        self.assertFalse((out[11, 18:20, :3] == 20).all(-1).any())
        both = s.copy()
        both[11, 11:15] = both[11, 17:21] = lid
        out = idle.closed_frame(StubContext(both), s, "face", 0, "face, eyes closed", check=True)
        np.testing.assert_array_equal(out, both)


class SamplerTests(unittest.TestCase):
    def test_keep_mask(self):
        target = torch.full((2, 4, 32, 32), 0.25)
        model = Oracle(target)
        x = idle.to_model(block()).expand(2, -1, -1, -1).contiguous()
        keep = torch.zeros(2, 1, 32, 32)
        keep[:, :, :16] = 1
        out = idle.masked_sample(model, condition(1), condition(0), torch.randn(2, 4, 32, 32), x, 0.5, keep, 6, 1.0)
        torch.testing.assert_close(out[:, :, :16], x[:, :, :16])
        torch.testing.assert_close(out[:, :, 16:], target[:, :, 16:], atol=1e-3, rtol=0)
        self.assertEqual(model.calls, 2 * 3 - 1)            # 3 Heun steps from t = 0.5, the last one Euler


class NodeTests(unittest.TestCase):
    def run_node(self, image, **kwargs):
        x = image if image.shape[-1] == 4 else torch.cat([image, torch.ones_like(image[..., :1])], -1)
        target = (x[..., :3] * 2 - 1).permute(0, 3, 1, 2)
        target = torch.cat([target * (x[..., 3:] > 0.5).permute(0, 3, 1, 2), (x[..., 3:] > 0.5).permute(0, 3, 1, 2)
                            * 2.0 - 1], 1)
        model = Oracle(target)  # every redraw returns the input sprite

        class Encode:
            def encode(self, model, clip, text):
                return (("Solstice", condition(1), condition(0)),)

        inputs = dict(prompt="red block", mode="body", seed=0, frames=4, steps=0, guidance=4.0)
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=model), patch("pixelart.idle_nodes.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            return IdleAnimation().animate(Spec("Solstice", Path("unused.safetensors")), None, image, **inputs)

    def test_body_loop(self):
        s = block((220, 30, 30))
        img = torch.from_numpy(s).float()[None] / 255
        frames, transparency, sheet, mode = self.run_node(img)
        self.assertEqual(mode, "body")
        self.assertEqual(tuple(frames.shape), (4, 32, 32, 4))
        self.assertEqual(tuple(transparency.shape), (4, 32, 32))
        self.assertEqual(tuple(sheet.shape), (1, 32, 128, 4))
        torch.testing.assert_close(frames[0], img[0])
        torch.testing.assert_close(frames[1], img[0])
        sq = torch.from_numpy(idle.shift_rows(s, idle.split_row(s, 0.45), 1)).float() / 255
        torch.testing.assert_close(frames[2], sq)
        torch.testing.assert_close(frames[3], sq)             # no eyes, nothing for the model to close
        torch.testing.assert_close(sheet[0, :, 64:96], frames[2])
        torch.testing.assert_close(transparency, 1 - frames[..., 3])

    def test_modes_and_frames(self):
        s = block((220, 30, 30))
        img = torch.from_numpy(s).float()[None] / 255
        frames, _, sheet, mode = self.run_node(img, prompt="white ghost, floating", mode="auto", frames=2)
        self.assertEqual(mode, "float")
        self.assertEqual(tuple(sheet.shape), (1, 32, 64, 4))
        torch.testing.assert_close(frames[1], torch.from_numpy(idle.shift_all(s, -1)).float() / 255)
        frames, _, _, mode = self.run_node(img, mode="sway", frames=3)
        self.assertEqual((mode, frames.shape[0]), ("sway", 3))
        moves = torch.zeros(1, 32, 32)
        moves[0, 10:14] = 1
        frames, _, _, mode = self.run_node(img, mode="flame", motion_mask=moves)
        self.assertEqual(mode, "flame")
        torch.testing.assert_close(frames, img.expand(4, -1, -1, -1))  # the oracle redraws the same pixels
        frames, _, _, mode = self.run_node(img[..., :3], mode="liquid", mask=1 - img[..., 3])
        torch.testing.assert_close(frames[..., 3], img[..., 3].expand(4, -1, -1))

    def test_blink_settings_per_model(self):
        """The node hands closed_frame guidance 4 / no check on a Regular model and 8 / check on a Turbo model."""
        s = face()
        img = torch.from_numpy(s).float()[None] / 255
        seen = []

        def spy(ctx, base, prompt, seed, closed_prompt, n_max=0.8, head_frac=0.6, guidance=None, check=False):
            seen.append((ctx.guidance, guidance, check))
            return None

        with patch("pixelart.idle.closed_frame", spy):
            self.run_node(img, prompt="face with black eyes")
            self.run_node(img, prompt="face with black eyes", blink_guidance=6.0, blink_check="on")
            Oracle.guided = True
            try:
                self.run_node(img, prompt="face with black eyes")
                self.run_node(img, prompt="face with black eyes", guidance=9.0, blink_check="off")
            finally:
                Oracle.guided = False
        self.assertEqual(seen, [(4.0, 4.0, False), (4.0, 6.0, True), (4.0, 8.0, True), (9.0, 9.0, False)])

    def test_inputs(self):
        self.assertRaisesRegex(ValueError, "32x32", self.run_node, torch.zeros(1, 48, 32, 4))
        self.assertRaisesRegex(ValueError, "safetensors Solstice", IdleAnimation().animate,
                               Spec("Nyx", Path("x.safetensors")), None, torch.zeros(1, 32, 32, 4), "x", "body", 0, 4,
                               0, 4.0)
        spec = IdleAnimation.INPUT_TYPES()
        self.assertEqual(spec["required"]["mode"][0], list(idle.MODES))
        self.assertEqual((spec["required"]["frames"][1]["min"], spec["required"]["frames"][1]["max"]), (2, 4))
        self.assertIs(spec["optional"]["palette_lock"][1]["default"], True)
        self.assertIn("PixelArtIdleAnimation", NODE_CLASS_MAPPINGS)


class GifTests(unittest.TestCase):
    def test_save_gif(self):
        frames = torch.zeros(3, 32, 32, 4)
        frames[:, 8:24, 8:24] = torch.tensor([1.0, 0.5, 0.0, 1.0])
        frames[1, 8:24, 8:24, 1] = 0.25
        with tempfile.TemporaryDirectory() as d, patch("folder_paths.get_output_directory", return_value=d):
            ui = SaveGif().save(frames, "idle/test", 6.0, 2)["ui"]
            path = Path(d) / ui["images"][0]["subfolder"] / ui["images"][0]["filename"]
            with Image.open(path) as gif:
                self.assertEqual((gif.size, gif.n_frames, gif.info["loop"]), ((64, 64), 3, 0))
                self.assertEqual(gif.info["transparency"], 0)
                gif.seek(1)
                self.assertEqual(gif.convert("RGBA").getpixel((32, 32))[3], 255)
                self.assertEqual(gif.convert("RGBA").getpixel((0, 0))[3], 0)
        rgb = gif_frames(frames[..., :3], 1 - frames[..., 3])
        self.assertEqual(np.array(rgb[0])[0, 0], 0)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        root = Path(__file__).resolve().parents[1] / "example_workflows"
        graph = json.loads((root / "api" / "idle-animation.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtIdleAnimation"]
        self.assertEqual((node["inputs"]["mode"], node["inputs"]["frames"]), ("auto", 4))
        self.assertIn("PixelArtSaveGif", [n["class_type"] for n in graph.values()])


if __name__ == "__main__":
    unittest.main()
