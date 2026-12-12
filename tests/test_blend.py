"""Prompt blends: condition mixing, the Prompt Blend node and batched sampling from one noise, with a stand-in model."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import blend as B  # noqa: E402
from pixelart.nodes import PromptBlend, Sampler, Spec  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"


def condition(value, length=1):
    """A (tokens, mask, pool) condition whose tokens and pool carry `value`; `length` unmasked tokens of 2."""
    mask = torch.zeros(1, 2, dtype=torch.bool)
    mask[:, :length] = True
    return torch.full((1, 2, 1), float(value)) * mask[..., None], mask, torch.full((1, 1), float(value))


class Probe:
    """A model whose velocity, x - token, reveals which condition each row got."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
    sampler = "heun"

    def __init__(self):
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append((tuple(x.shape), t, cond[0][:, 0, 0].tolist()))
        return x - cond[0][:, 0].reshape(-1, 1, 1, 1)


class Still(Probe):
    def call(self, x, t, cond, guidance, sc):
        return torch.zeros_like(x)


def run_sampler(backend, conditioning):
    with patch("pixelart.nodes._backend", return_value=backend), patch("comfy.utils.ProgressBar"), patch(
        "comfy.model_management.throw_exception_if_processing_interrupted"
    ):
        return Sampler().generate(Spec("Solstice", Path("unused.safetensors")), conditioning, 7, 0, 4.0, 0)


class MixTests(unittest.TestCase):
    def test_mix_and_blend(self):
        a, b = condition(0, 1), condition(4, 2)
        tokens, mask, pool = B.mix([a, b], [0.75, 0.25])
        torch.testing.assert_close(tokens[0, :, 0], torch.tensor([1.0, 1.0]))  # a's padding fades into b's token
        self.assertTrue(mask.all())
        torch.testing.assert_close(pool, torch.tensor([[1.0]]))
        tokens, mask, pool = B.blend(a, b, 5)
        self.assertEqual(tokens.shape, (5, 2, 1))
        torch.testing.assert_close(pool[:, 0], torch.tensor([0.0, 1.0, 2.0, 3.0, 4.0]))
        self.assertEqual(mask[0].tolist(), [True, False])  # frame 1 is exactly the start prompt
        torch.testing.assert_close(tuple(v[-1:] for v in (tokens, mask, pool)), b)
        _, _, pool = B.blend(a, b, 5, condition(10))
        torch.testing.assert_close(pool[:, 0], torch.tensor([0.0, 5.0, 10.0, 7.0, 4.0]))
        self.assertRaises(ValueError, B.blend, a, b, 1)


class BlendNodeTests(unittest.TestCase):
    def test_blend_and_batched_sampler(self):
        start, end = ("Solstice", condition(0), condition(-1)), ("Solstice", condition(6), condition(-1))
        (blend,) = PromptBlend().blend(start, end, 4)
        self.assertEqual(blend[1][2][:, 0].tolist(), [0, 2, 4, 6])
        self.assertIs(blend[2], start[2])
        self.assertRaisesRegex(ValueError, "family", PromptBlend().blend, start, ("Nyx", *end[1:]), 4)
        self.assertRaisesRegex(ValueError, "single", PromptBlend().blend, blend, end, 4)

        probe = Probe()
        image, _ = run_sampler(probe, blend)
        self.assertEqual(image.shape, (4, 32, 32, 4))
        self.assertEqual({c[0] for c in probe.calls}, {(4, 4, 32, 32)})
        self.assertEqual(probe.calls[0][2], [0, 2, 4, 6])  # one row per frame
        self.assertIn([-1] * 4, [c[2] for c in probe.calls])  # the empty prompt, batched for CFG

    def test_shared_noise(self):
        start, end = ("Solstice", condition(0), condition(-1)), ("Solstice", condition(6), condition(-1))
        (blend,) = PromptBlend().blend(start, end, 3)
        frames, _ = run_sampler(Still(), blend)
        single, _ = run_sampler(Still(), start)
        for i in range(3):
            self.assertTrue(torch.equal(frames[i], single[0]))

    def test_onnx_rejected(self):
        start, end = ("Solstice", condition(0), condition(-1)), ("Solstice", condition(6), condition(-1))
        (blend,) = PromptBlend().blend(start, end, 3)
        with patch("pixelart.nodes._backend", return_value=Still()), patch("comfy.utils.ProgressBar"), patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ):
            self.assertRaisesRegex(
                ValueError, "ONNX", Sampler().generate, Spec("Solstice", Path("fp32.onnx")), blend, 7, 0, 4.0, 0
            )


class ExampleTests(unittest.TestCase):
    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "seasons-gradient.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtPromptBlend"]
        self.assertEqual(node["inputs"]["frames"], 8)
        self.assertIn("middle", node["inputs"])


if __name__ == "__main__":
    unittest.main()
