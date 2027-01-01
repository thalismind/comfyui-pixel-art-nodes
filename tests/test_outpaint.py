"""Outpainting: canvas, side prompts per window, the known region kept, and the node, with a stand-in model."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import outpaint as O  # noqa: E402
from pixelart.nodes import Outpaint, Spec  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"


def condition(value):
    return torch.full((1, 1, 1), float(value)), torch.ones(1, 1, dtype=torch.bool), torch.full((1, 1), float(value))


class Probe:
    """A model whose velocity, x - token, reveals which prompt each window got."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
    sampler = "heun"

    def __init__(self):
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append((tuple(x.shape), t, cond[0][:, 0, 0].tolist(), None if sc is None else sc.clone()))
        return x - cond[0][:, 0].reshape(-1, 1, 1, 1)


def sprite():
    img = torch.zeros(1, 32, 32, 4)
    img[0, 8:24, 8:24] = torch.tensor([1.0, 0.0, 0.0, 1.0])  # an opaque red square on transparency
    return img


class CanvasTests(unittest.TestCase):
    def test_canvas_and_windows(self):
        known, mask, side = O.canvas(sprite(), (32, 32, 0, 0))
        self.assertEqual(known.shape, (1, 4, 32, 96))
        self.assertEqual(float(mask.sum()), 32 * 32)
        torch.testing.assert_close(known[0, :, 16, 48], torch.tensor([1.0, -1.0, -1.0, 1.0]))
        torch.testing.assert_close(known[0, :, 0, 0], torch.tensor([0.0, 0.0, 0.0, -1.0]))
        # windows at x = 0, 16, ..., 64: the left pad, mostly left, the sprite, mostly right, the right pad
        self.assertEqual([(x, k) for _, x, k in O.windows(side)], [(0, 1), (16, 1), (32, 0), (48, 2), (64, 2)])
        _, _, side = O.canvas(sprite(), (0, 0, 0, 32))
        self.assertEqual([(y, k) for y, _, k in O.windows(side)], [(0, 0), (16, 4), (32, 4)])
        self.assertRaisesRegex(ValueError, "multiple of 16", O.canvas, sprite(), (8, 0, 0, 0))


def run_node(probe, **kwargs):
    prompts = []

    def encode(model, clip, prompt):
        prompts.append(prompt)
        return (("Solstice", condition(len(prompts) - 1), condition(-1)),)

    inputs = dict(
        image=sprite(),
        prompt="cottage between two trees",
        left_prompt="green tree",
        right_prompt="pine tree",
        top_prompt="",
        bottom_prompt="",
        pad_left=32,
        pad_right=32,
        pad_top=0,
        pad_bottom=0,
        seed=7,
        steps=0,
        guidance=4.0,
        preview_every=3,
    )
    inputs.update(kwargs)
    with patch("pixelart.nodes._backend", return_value=probe), patch(
        "pixelart.nodes.ClipEncode.encode", side_effect=encode
    ), patch("comfy.utils.ProgressBar") as bar, patch("comfy.model_management.throw_exception_if_processing_interrupted"):
        out = Outpaint().generate(Spec("Solstice", Path("unused.safetensors")), None, **inputs)
    return out, prompts, bar


class NodeTests(unittest.TestCase):
    def test_outpaint(self):
        probe = Probe()
        (image, mask), prompts, bar = run_node(probe)
        self.assertEqual(
            prompts, ["cottage between two trees", "green tree", "pine tree", "cottage between two trees",
                      "cottage between two trees"]
        )
        self.assertEqual(image.shape, (1, 32, 96, 4))
        self.assertEqual(mask.shape, (1, 32, 96))
        torch.testing.assert_close(image[0, :, 32:64], sprite()[0])  # the sprite is unchanged
        self.assertEqual(probe.calls[0][0], (5, 4, 32, 32))  # every window in one call, each step
        self.assertEqual(probe.calls[0][2], [1, 1, 0, 2, 2])
        # self-conditioning keeps the known pixels: the sprite's own encoding under the middle window
        sc = probe.calls[1][3]
        torch.testing.assert_close(sc[2, :, 16, 16], torch.tensor([1.0, -1.0, -1.0, 1.0]))
        self.assertEqual(bar.return_value.update_absolute.call_args_list[-1].args[2][1].size, (512, 171))

    def test_fireflow(self):
        probe = Probe()
        (image, _), _, _ = run_node(probe, steps=2, guidance=1., solver="pixel_art_fireflow")
        self.assertEqual([c[1] for c in probe.calls], [1, .75, .25])
        torch.testing.assert_close(image[0, :, 32:64], sprite()[0])

    def test_rgb_with_mask(self):
        rgb = sprite()[..., :3]
        mask = 1 - sprite()[..., 3]
        (image, _), _, _ = run_node(Probe(), image=rgb, mask=mask)
        torch.testing.assert_close(image[0, :, 32:64], sprite()[0])

    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "outpaint-cottage.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtOutpaint"]
        self.assertEqual((node["inputs"]["pad_left"], node["inputs"]["pad_right"]), (32, 32))
        self.assertIn("tree", node["inputs"]["left_prompt"])


if __name__ == "__main__":
    unittest.main()
