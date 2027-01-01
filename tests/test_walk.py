"""Walk cycles: leg geometry, kind and view picking, the cycle with stand-in models, and the node."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import idle, walk  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402
from pixelart.walk_nodes import WalkCycle  # noqa: E402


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
        self.target, self.calls, self.model = target, 0, None

    def call(self, x, t, cond, guidance, sc):
        self.calls += 1
        target = self.target if self.target.shape[0] == x.shape[0] else self.target[:1].expand_as(x)
        return (x - target) / max(t, 1e-3)


def figure(apart=False):
    """A red body (rows 6-21, columns 12-19) on two blue legs (rows 22-29), together or a stride apart."""
    s = np.zeros((32, 32, 4), np.uint8)
    s[6:22, 12:20] = (200, 40, 40, 255)
    if apart:
        s[22:30, 10:14] = (40, 40, 200, 255)
        s[22:30, 18:22] = (60, 60, 220, 255)
    else:
        s[22:30, 12:16] = (40, 40, 200, 255)
        s[22:30, 16:20] = (60, 60, 220, 255)
    return s


def blob():
    s = np.zeros((32, 32, 4), np.uint8)
    s[16:30, 8:24] = (60, 200, 60, 255)
    return s


def ctx_for(model):
    encode = lambda text: (condition(1), condition(0))  # noqa: E731
    return idle.Context(model, encode, 6, 4.0, "heun")


def model_target(frames):
    return idle.to_model(np.stack(frames))


class PickTests(unittest.TestCase):
    def test_kind_and_view(self):
        self.assertEqual(walk.pick_kind("orange tabby cat, walking, side view"), "quadruped")
        self.assertEqual(walk.pick_kind("green slime with big eyes"), "hop")
        self.assertEqual(walk.pick_kind("knight in silver armour, walking"), "biped")
        self.assertEqual(walk.pick_kind("cat warrior in leather armour"), "biped")
        self.assertEqual(walk.pick_view("knight, walking, front view, facing the viewer"), "front")
        self.assertEqual(walk.pick_view("knight, back view, facing away"), "back")
        self.assertEqual(walk.pick_view("knight, walking"), "side")


class GeometryTests(unittest.TestCase):
    def test_feet_and_groups(self):
        together, apart = figure(), figure(True)
        split = walk.leg_split(together, "biped")
        self.assertEqual(split, 30 - round(0.3 * 24))
        self.assertEqual(walk.foot_runs(together, split), [(12, 19)])
        self.assertEqual(walk.leg_groups(together, split, "biped"), ([(12, 19)], False))
        self.assertEqual(walk.leg_groups(apart, split, "biped"), ([(10, 21)], True))

    def test_spread_moves_only_the_legs(self):
        s = figure()
        split = walk.leg_split(s, "biped")
        out = walk.spread(s, split, 2, [(12, 19)])
        np.testing.assert_array_equal(out[:split], s[:split])        # everything above the hips stays
        self.assertEqual(idle.bbox(out)[1::2], (10, 21))             # the feet moved 2 px out each way
        self.assertEqual(walk.stride(out, split), 2 + 2 + 4 + 4)    # a gap opens towards the feet (bottom 4 rows)
        self.assertEqual(walk.stride(s, split), 0)
        back = walk.spread(out, split, -2, [(10, 21)])
        self.assertEqual(idle.bbox(back)[1::2], (12, 19))            # squeezed together again
        swap = walk.spread(s, split, 0, [(12, 19)], swap=True)
        np.testing.assert_array_equal(swap, s)                       # no shift, no overlap: the same sprite

    def test_side_cycle(self):
        s = figure()
        frames, split, groups = walk.side_frames(s, "biped", 4)
        self.assertEqual(len(frames), 4)
        self.assertGreater(walk.stride(frames[0], split), 0)        # contact: legs apart
        np.testing.assert_array_equal(frames[1], idle.shift_rows(s, split, -1))  # passing: together, body up
        self.assertEqual(idle.bbox(frames[1])[0], 5)
        self.assertEqual(idle.bbox(frames[1])[2], 29)                # the feet stay on the ground
        frames, split, _ = walk.side_frames(figure(True), "biped", 4)
        np.testing.assert_array_equal(frames[0], figure(True))       # drawn mid-stride: that is the contact
        self.assertLess(walk.stride(frames[1], split), walk.stride(frames[0], split))
        for n in (6, 8):
            frames, _, _ = walk.side_frames(s, "biped", n)
            self.assertEqual(len(frames), n)
            self.assertEqual(idle.bbox(frames[1])[0], 7)             # the "down" frame after the contact

    def test_front_cycle(self):
        s = figure()
        frames, split, _ = walk.front_frames(s, "biped", 4)
        np.testing.assert_array_equal(frames[0], s)
        np.testing.assert_array_equal(frames[2], s)
        self.assertEqual(frames[1][29, 12:16, 3].max(), 0)           # left foot raised
        self.assertEqual(frames[1][29, 16:20, 3].min(), 255)
        self.assertEqual(frames[3][29, 16:20, 3].max(), 0)           # then the right
        self.assertEqual(len(walk.front_frames(s, "biped", 8)[0]), 8)

    def test_hop(self):
        frames = walk.hop_frames(blob(), 4)
        y0, x0, y1, x1 = idle.bbox(frames[0])
        self.assertEqual(y1, 29)                                     # squash: on the ground, wider, lower
        self.assertGreater(x1 - x0, 15)
        self.assertEqual(idle.bbox(frames[2])[2], 25)                # airborne 4 px up
        self.assertEqual(len(walk.hop_frames(blob(), 6)), 6)
        # rows are repeated or dropped in the middle, so a 1 px outline stays 1 px
        self.assertEqual(walk._resize_index(10, 12).tolist(), [0, 1, 2, 3, 4, 4, 5, 5, 6, 7, 8, 9])
        self.assertEqual(walk._resize_index(10, 8).tolist(), [0, 1, 2, 3, 6, 7, 8, 9])
        tall = blob()
        tall[4:30] = tall[16]
        self.assertEqual(idle.bbox(walk.rescale(tall, 1.15, 1.0, 4))[0], 0)  # kept on the canvas

    def test_legs_keep(self):
        s = figure()
        split = walk.leg_split(s, "biped")
        keep = walk.legs_keep(s, split, [(12, 19)])
        self.assertTrue((keep[:split - 1] == 1).all())
        self.assertTrue((keep[split:30, 12:20] == 0).all())
        self.assertTrue((keep[:, :9] == 1).all())                     # far from the legs: frozen

    def test_pick_strides(self):
        s = figure()
        split = walk.leg_split(s, "biped")
        cands = [walk.spread(s, split, a, [(12, 19)]) for a in (0, 3, 1, 2)]
        out = walk.pick_strides(cands, s, split, 4)
        np.testing.assert_array_equal(out[0], cands[1])              # the widest stride
        np.testing.assert_array_equal(out[2], cands[3])              # the next one for the other step
        np.testing.assert_array_equal(out[1], idle.shift_rows(cands[0], split, -1))  # the narrowest, raised


class CycleTests(unittest.TestCase):
    def test_shear_repair_keeps_the_frames(self):
        s = figure()
        geo, _, _ = walk.side_frames(s, "biped", 4)
        model = Oracle(model_target(geo))               # the repair lands on the procedural frames themselves
        out, info = walk.walk(ctx_for(model), s, "red figure, walking, side view", window_end=0)
        self.assertEqual(info, "side, biped, shear")
        for a, b in zip(out, geo):
            np.testing.assert_array_equal(a, b)
        self.assertGreater(model.calls, 0)
        model = Oracle(model_target(geo))
        walk.walk(ctx_for(model), s, "red figure", repair=0)
        self.assertEqual(model.calls, 0)                # repair 0: pixel moves only

    def test_palette_lock(self):
        s = figure()
        geo, _, _ = walk.side_frames(s, "biped", 4)
        off = [f.copy() for f in geo]
        for f in off:
            f[25, 13] = (50, 30, 190, 255)              # an off-palette blue the model "drew"
        out, _ = walk.walk(ctx_for(Oracle(model_target(off))), s, "x", window_end=0)
        self.assertEqual(tuple(out[0][25, 13, :3]), (40, 40, 200))

    def test_redraw_and_fallbacks(self):
        s = figure()
        split = walk.leg_split(s, "biped")
        model = Oracle(model_target([walk.spread(s, split, 2, [(12, 19)])]))
        out, info = walk.walk(ctx_for(model), s, "x", "side", "biped", 4, method="redraw", candidates=4,
                              window_end=0)
        self.assertEqual((info, len(out)), ("side, biped, redraw", 4))
        _, info = walk.walk(ctx_for(model), s, "x", "front", "biped", 4, method="redraw", window_end=0)
        self.assertEqual(info, "front, biped, shear")
        out, info = walk.walk(ctx_for(Oracle(model_target([blob()]))), blob(), "green slime", repair=0)
        self.assertEqual((info, len(out)), ("side, hop, shear", 4))
        self.assertRaisesRegex(ValueError, "frames", walk.walk, ctx_for(model), s, "x", frames=5)
        self.assertRaisesRegex(ValueError, "view", walk.walk, ctx_for(model), s, "x", view="top")


class NodeTests(unittest.TestCase):
    def run_node(self, image, model, **kwargs):
        class Encode:
            def encode(self, model, clip, text):
                return (("Solstice", condition(1), condition(0)),)

        inputs = dict(prompt="red figure, walking, side view", view="auto", kind="auto", frames=4, seed=0, steps=0,
                      guidance=4.0, window_end=0.0)
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=model), patch("pixelart.walk_nodes.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            return WalkCycle().animate(Spec("Solstice", Path("unused.safetensors")), None, image=image, **inputs)

    def test_outputs(self):
        s = figure()
        geo, _, _ = walk.side_frames(s, "biped", 6)
        img = torch.from_numpy(s).float()[None] / 255
        frames, transparency, sheet, info = self.run_node(img, Oracle(model_target(geo)), frames=6)
        self.assertEqual(info, "side, biped, shear")
        self.assertEqual(tuple(frames.shape), (6, 32, 32, 4))
        self.assertEqual(tuple(sheet.shape), (1, 32, 192, 4))
        torch.testing.assert_close(transparency, 1 - frames[..., 3])
        torch.testing.assert_close(frames[2], torch.from_numpy(geo[2]).float() / 255)
        torch.testing.assert_close(sheet[0, :, 64:96], frames[2])
        frames, _, _, _ = self.run_node(img[..., :3], Oracle(model_target(geo)), mask=1 - img[..., 3], frames=6)
        torch.testing.assert_close(frames[..., 3], torch.from_numpy(np.stack(geo)[..., 3]).float() / 255)

    def test_fireflow_repair_with_input_image(self):
        s = figure()
        model = Oracle(model_target([s]))
        self.run_node(torch.from_numpy(s).float()[None] / 255, model, solver="pixel_art_fireflow",
                      steps=8, repair=.5, guidance=1.)
        self.assertEqual(model.calls, 5)  # four steps, not the checkpoint's seven Heun calls

    def test_draws_the_sprite_without_an_image(self):
        s = figure()
        model = Oracle(model_target([s]))
        frames, _, _, info = self.run_node(None, model, repair=0.0)
        geo, _, _ = walk.side_frames(s, "biped", 4)
        torch.testing.assert_close(frames, torch.from_numpy(np.stack(geo)).float() / 255)

    def test_inputs(self):
        node = WalkCycle()
        for spec in (Spec("Nyx", Path("x.safetensors")), Spec("Solstice", Path("bf16.onnx"))):
            self.assertRaisesRegex(ValueError, "no ONNX", node.animate, spec, None, "x", "auto", "auto", 4, 0, 0,
                                   4.0)
        self.assertRaisesRegex(ValueError, "32x32", self.run_node, torch.zeros(1, 48, 32, 4), Oracle(None))
        self.assertRaisesRegex(ValueError, "image or a prompt", self.run_node, None, Oracle(None), prompt=" ")
        types = WalkCycle.INPUT_TYPES()
        self.assertEqual(types["required"]["view"][0], list(walk.VIEWS))
        self.assertEqual(types["optional"]["method"][1]["default"], "shear")
        self.assertEqual(types["optional"]["repair"][1]["default"], 0.35)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtWalkCycle"], "Pixel Art Walk Cycle")
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtWalkCycle"], WalkCycle)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        root = Path(__file__).resolve().parents[1] / "example_workflows"
        graph = json.loads((root / "api" / "walk-cycle.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtWalkCycle"]
        self.assertIn(node["inputs"]["frames"], walk.FRAMES)
        self.assertIn("PixelArtSaveGif", [n["class_type"] for n in graph.values()])


if __name__ == "__main__":
    unittest.main()
