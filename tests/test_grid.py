"""Region grids: layout, window conditions, window fusion and the node, with a stand-in model."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import grid as G  # noqa: E402
from pixelart.nodes import GridSampler, Spec  # noqa: E402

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


class LayoutTests(unittest.TestCase):
    def test_windows(self):
        w = G.layout(2, 2, "blend")
        # 4 cells, then the 5 windows of the 16 px grid that straddle a border
        self.assertEqual([(y, x) for y, x, _ in w[:4]], [(0, 0), (0, 32), (32, 0), (32, 32)])
        self.assertEqual([(y, x) for y, x, _ in w[4:]], [(0, 16), (16, 0), (16, 16), (16, 32), (32, 16)])
        self.assertEqual(w[1][2], [0, 1, 0, 0])
        self.assertEqual(w[4][2], [0.5, 0.5, 0, 0])  # top seam: half spring, half summer
        self.assertEqual(w[6][2], [0.25] * 4)  # the center window covers all four cells
        for _, _, share in w:
            self.assertAlmostEqual(sum(share), 1)
        self.assertEqual(len(G.layout(2, 2, "none")), 4)
        self.assertEqual([s for _, _, s in G.layout(2, 2, "global")[4:]], [None] * 5)
        self.assertEqual(len(G.layout(3, 1, "blend")), 3 + 2)
        self.assertRaises(ValueError, G.layout, 2, 2, "other")

    def test_window_mean(self):
        probe = Probe()
        w = G.layout(2, 2, "blend")
        cells = [condition(v) for v in (1, 2, 3, 4)]
        cond = G.window_conditions(w, cells, condition(9))
        v = G.grid_call(probe, w, 4)(torch.zeros(1, 4, 64, 64), 0.5, cond, 1.0)
        self.assertEqual(probe.calls[0][0], (9, 4, 32, 32))
        self.assertEqual(probe.calls[0][2], [1, 2, 3, 4, 1.5, 2.0, 2.5, 3.0, 3.5])
        near = dict(atol=0.02, rtol=0)
        torch.testing.assert_close(v[0, 0, 16, 16], torch.tensor(-1.0), **near)  # a cell's window decides its center
        torch.testing.assert_close(v[0, 0, 16, 32], torch.tensor(-1.5), **near)  # the seam window its border
        torch.testing.assert_close(v[0, 0, 32, 32], torch.tensor(-2.5), **near)  # the center window the middle
        # A lower seam weight moves pixels between a cell's center and its border toward the cell prompt.
        lo = G.grid_call(probe, w, 4, 0.25)(torch.zeros(1, 4, 64, 64), 0.5, cond, 1.0)
        self.assertGreater(float(lo[0, 0, 8, 24]), float(v[0, 0, 8, 24]))
        torch.testing.assert_close(lo[0, 0, 16, 32], torch.tensor(-1.5), **near)


def run_grid(probe, **kwargs):
    prompts = []

    def encode(model, clip, prompt):
        prompts.append(prompt)
        return (("Solstice", condition(len(prompts) - 1), condition(-1)),)

    inputs = dict(
        prompt="tree",
        cell_prompts="in spring\nin summer\n\nin autumn\nin winter\n",
        columns=2,
        rows=2,
        seams="blend",
        seam_weight=1.0,
        seed=7,
        steps=0,
        guidance=4.0,
        preview_every=3,
    )
    inputs.update(kwargs)
    with patch("pixelart.nodes._backend", return_value=probe), patch(
        "pixelart.nodes.ClipEncode.encode", side_effect=encode
    ), patch("comfy.utils.ProgressBar") as bar, patch("comfy.model_management.throw_exception_if_processing_interrupted"):
        out = GridSampler().generate(Spec("Solstice", Path("unused.safetensors")), None, **inputs)
    return out, prompts, bar


class GridNodeTests(unittest.TestCase):
    def test_grid(self):
        probe = Probe()
        (image, mask, cells), prompts, bar = run_grid(probe)
        self.assertEqual(prompts, ["tree", "tree in spring", "tree in summer", "tree in autumn", "tree in winter"])
        self.assertEqual(image.shape, (1, 64, 64, 4))
        self.assertEqual(mask.shape, (1, 64, 64))
        self.assertEqual(cells.shape, (4, 32, 32, 4))
        self.assertTrue(torch.equal(cells[1], image[0, :32, 32:]))
        self.assertTrue(torch.equal(cells[2], image[0, 32:, :32]))
        self.assertEqual({c[0] for c in probe.calls}, {(9, 4, 32, 32)})
        self.assertEqual(bar.return_value.update_absolute.call_args_list[-1].args[2][1].size, (512, 512))

    def test_wide_grid_and_errors(self):
        probe = Probe()
        (image, _, cells), _, bar = run_grid(probe, columns=3, rows=1, cell_prompts="a\nb\nc", seams="none")
        self.assertEqual(image.shape, (1, 32, 96, 4))
        self.assertEqual(cells.shape, (3, 32, 32, 4))
        self.assertEqual({c[0] for c in probe.calls}, {(3, 4, 32, 32)})
        self.assertEqual(bar.return_value.update_absolute.call_args_list[-1].args[2][1].size, (512, 171))
        self.assertRaisesRegex(ValueError, "3 lines", run_grid, Probe(), cell_prompts="a\nb\nc")

    def test_canvas_noise(self):
        """The canvas starts from the seed's noise at canvas size."""

        class Still(Probe):
            def call(self, x, t, cond, guidance, sc):
                return torch.zeros_like(x)

        (image, _, _), _, _ = run_grid(Still(), seams="none")
        noise = torch.randn((1, 4, 64, 64), generator=torch.Generator().manual_seed(7))
        from pixelart.nodes import rgba

        self.assertTrue(torch.equal(image, rgba(noise, "Solstice").float() / 255))


class ExampleTests(unittest.TestCase):
    def test_examples(self):
        graph = json.loads((EXAMPLES / "api" / "seasons-village.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtGridSampler"]
        self.assertEqual(len(node["inputs"]["cell_prompts"].strip().splitlines()), node["inputs"]["columns"] * node["inputs"]["rows"])


if __name__ == "__main__":
    unittest.main()
