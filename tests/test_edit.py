"""Edits: SDEdit start and grid, RF-Inversion forward and reverse controllers, and the node, with stand-in models."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import edit as E  # noqa: E402
from pixelart.nodes import Edit, Spec  # noqa: E402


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
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append(round(t, 4))
        return (x - self.target) / max(t, 1e-3)  # the inversion starts at t = 0


def sprite(n=1):
    x = torch.full((n, 4, 32, 32), -1.0)
    x[:, :, 8:24, 8:24] = torch.tensor([0.8, -0.6, -0.6, 1.0])[:, None, None]
    return x


class GridTests(unittest.TestCase):
    def test_time_grid(self):
        self.assertEqual(E.time_grid(4), [1.0, 0.75, 0.5, 0.25, 0.0])
        self.assertEqual(E.time_grid(4, 0.5), [0.5, 0.25, 0.0])
        g = E.time_grid(4, 0.6)
        self.assertAlmostEqual(g[0], 0.6)
        self.assertEqual(g[1:], [0.5, 0.25, 0.0])


class SampleTests(unittest.TestCase):
    def test_sdedit_starts_at_strength_and_lands(self):
        target = torch.zeros(1, 4, 32, 32)
        model = Oracle(target)
        out = E.sample(model, sprite(), condition(1), condition(0), 6, 1.0, 0, "sdedit", strength=0.5)
        torch.testing.assert_close(out, target, atol=1e-3, rtol=0)
        self.assertEqual(model.calls[0], 0.5)
        self.assertEqual(len(model.calls), 2 * 3 - 1)  # 3 steps from 0.5, Heun with a last Euler step

    def test_rf_eta_one_returns_the_input(self):
        """eta 1 on every step is the straight line back to the input, whatever the model says."""
        model = Oracle(torch.zeros(1, 4, 32, 32))
        x = sprite()
        out = E.sample(model, x, condition(1), condition(0), 6, 1.0, 0, "rf_inversion", eta=1.0, eta_steps=6)
        torch.testing.assert_close(out, x, atol=1e-3, rtol=0)
        # the inversion runs up from t = 0 first, then the edit down from t = 1
        self.assertEqual(model.calls[0], 0.0)
        self.assertIn(1.0, model.calls)

    def test_rf_eta_zero_follows_the_model(self):
        target = torch.full((1, 4, 32, 32), 0.3)
        out = E.sample(Oracle(target), sprite(), condition(1), condition(0), 6, 1.0, 0, "rf_inversion", eta=0.0)
        torch.testing.assert_close(out, target, atol=1e-3, rtol=0)

    def test_gamma_one_inverts_to_the_noise(self):
        """gamma 1 steers the inversion straight to the run's noise, so the edit starts from eps."""
        starts = []

        class Spy(Oracle):
            def call(self, x, t, cond, guidance, sc):
                if t == 1.0 and not starts:
                    starts.append(x.clone())
                return super().call(x, t, cond, guidance, sc)

        E.sample(Spy(torch.zeros(1, 4, 32, 32)), sprite(), condition(1), condition(0), 6, 1.0, 5, "rf_inversion",
                 gamma=1.0, sampler="euler")
        eps = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(5))
        torch.testing.assert_close(starts[0], eps, atol=1e-3, rtol=0)

    def test_mode_check(self):
        self.assertRaises(ValueError, E.sample, Oracle(None), sprite(), condition(1), condition(0), 4, 1.0, 0, "other")


class NodeTests(unittest.TestCase):
    def run_node(self, image, **kwargs):
        model = Oracle(torch.zeros(1, 4, 32, 32))
        inputs = dict(mode="rf_inversion", strength=0.7, eta=1.0, eta_steps=6, gamma=0.5, seed=0, steps=0, guidance=4.0,
                      preview_every=0)
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=model), patch("comfy.utils.ProgressBar"), patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ):
            return Edit().edit(Spec("Solstice", Path("unused.safetensors")), ("Solstice", condition(1), condition(0)),
                               image, **inputs)

    def test_rgba_round_trip_and_inputs(self):
        img = torch.zeros(1, 32, 32, 4)
        img[0, 8:24, 8:24] = torch.tensor([1.0, 0.0, 0.0, 1.0])
        out, mask = self.run_node(img)  # eta 1 everywhere: the sprite comes back unchanged
        torch.testing.assert_close(out, img)
        self.assertEqual(mask.shape, (1, 32, 32))
        out, _ = self.run_node(img[..., :3], mask=1 - img[..., 3])
        torch.testing.assert_close(out, img)
        self.assertRaisesRegex(ValueError, "32x32", self.run_node, torch.zeros(1, 48, 32, 4))
        spec = Edit.INPUT_TYPES()
        self.assertEqual(spec["required"]["mode"][1]["default"], "rf_inversion")
        self.assertEqual((spec["required"]["eta"][1]["default"], spec["required"]["eta_steps"][1]["default"]), (0.9, 3))
        self.assertEqual(spec["optional"]["palette"][0], "PALETTE")


class ExampleTests(unittest.TestCase):
    def test_examples(self):
        import json

        root = Path(__file__).resolve().parents[1] / "example_workflows"
        for name, lora in (("edit", None), ("edit-gradients", "gradients.safetensors")):
            graph = json.loads((root / "api" / f"{name}.api.json").read_text())
            (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtEdit"]
            self.assertEqual((node["inputs"]["mode"], node["inputs"]["eta"], node["inputs"]["eta_steps"]),
                             ("rf_inversion", 0.9, 3))
            adapters = [n["inputs"]["adapter"] for n in graph.values() if n["class_type"] == "PixelArtLoRA"]
            self.assertEqual(adapters, [lora] if lora else [])


if __name__ == "__main__":
    unittest.main()
