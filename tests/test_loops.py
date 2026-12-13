import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart.backend import CATALOG, set_core_loops
from pixelart.nodes import Sampler, Spec
from pixelart.solstice import SolsticeGenerator

ROOT = Path(__file__).resolve().parents[1] / "pixelart"


def tiny(core_loops):
    torch.manual_seed(0)
    model = SolsticeGenerator(
        text_dim=16, pool_dim=16, text_tokens=4, cond_dim=32, outer_blocks=1, core_blocks=1,
        outer_dim=32, core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32,
        stem=16, pred="x0", self_cond=True, pix_blocks=1, pix_hidden=32, core_loops=core_loops,
    ).eval()
    with torch.no_grad():  # zero-initialised gates would make the core an identity
        for p in model.parameters():
            p.normal_(0, 0.2)
    return model


def run(model):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 32, 32, generator=g)
    tokens = torch.randn(1, 4, 16, generator=g)
    return model(x, torch.tensor([0.5]), torch.randn(1, 16, generator=g), tokens, torch.ones(1, 4, dtype=torch.bool))


class LoopTests(unittest.TestCase):
    @torch.no_grad()
    def test_trained_count_is_unchanged(self):
        model = tiny(3)
        expected = run(model)
        set_core_loops(model, 3)
        torch.testing.assert_close(run(model), expected, rtol=0, atol=0)

    @torch.no_grad()
    def test_loop_count_changes_passes(self):
        model = tiny(3)
        weight = model.loop_emb.weight.clone()
        base = run(model)
        for loops, rows in [(1, [0]), (2, [0, 1]), (5, [0, 1, 2, 2, 2])]:
            m = tiny(3)
            set_core_loops(m, loops)
            self.assertEqual(m.core_loops, loops)
            torch.testing.assert_close(m.loop_emb.weight, weight[rows])
            self.assertFalse(torch.allclose(run(m), base))
        calls = []
        m = tiny(3)
        set_core_loops(m, 5)
        m.bottleneck[0].register_forward_hook(lambda *a: calls.append(1))
        run(m)
        self.assertEqual(len(calls), 5)

    def test_unlooped_model_rejects_loops(self):
        self.assertRaisesRegex(ValueError, "looped-core", set_core_loops, tiny(1), 2)

    def test_l62_release(self):
        config = json.loads((ROOT / "configs/s-l62-1204.json").read_text())
        self.assertEqual(config["constructor"]["core_loops"], 3)
        for variant, defaults in [
            ("teacher", [30, "heun"]),
            ("guidance-40-step", [40, "euler"]),
            ("student-20-step", [20, "euler"]),
            ("student-10-step", [10, "euler"]),
            ("student-5-step", [5, "euler"]),
        ]:
            self.assertEqual(CATALOG[f"pytorch/l62-1204/{variant}.safetensors"], defaults)
            for precision in ["fp32", "bf16", "bf16w", "int8_dynamic"]:
                self.assertEqual(CATALOG[f"onnx/l62-1204/{variant}/{precision}.onnx"], defaults)

    def test_sampler_input(self):
        kind, options = Sampler.INPUT_TYPES()["optional"]["core_loops"]
        self.assertEqual((kind, options["default"], options["min"]), ("INT", 0, 0))
        # saved workflows list widget values in order: core_loops stays the last of the 0.1 widgets and new widgets
        # (batch_size) only go after it; the palette and guides sockets take no widget value
        optional = Sampler.INPUT_TYPES()["optional"]
        widgets = [k for k, v in optional.items() if v[0] not in ("PALETTE", "PIXEL_GUIDE")]
        self.assertEqual(widgets[-2:], ["core_loops", "batch_size"])
        self.assertEqual(list(optional)[-3:], ["palette", "guides", "batch_size"])
        sampler = Sampler()
        with patch("comfy.utils.ProgressBar"):
            for spec, cond, match in [
                (Spec("Solstice", Path("fp32.onnx")), ("Solstice", (), ()), "ONNX"),
                (Spec("Nyx", Path("nyx.safetensors")), ("Nyx", (), ()), "Nyx"),
            ]:
                self.assertRaisesRegex(
                    ValueError, match, sampler.generate, spec, cond, 0, 0, 4.0, 0, core_loops=4
                )
        with patch("pixelart.nodes.Native") as native, patch("comfy.utils.ProgressBar"), patch(
            "pixelart.nodes.sample", return_value=torch.zeros(1, 4, 32, 32)
        ):
            native.return_value.steps, native.return_value.sampler = 3, "heun"
            native.return_value.device = torch.device("cpu")
            sampler.generate(
                Spec("Solstice", Path("teacher.safetensors")),
                ("Solstice", (torch.zeros(1),), (torch.zeros(1),)),
                0, 0, 4.0, 0, core_loops=4,
            )
            self.assertEqual(native.call_args.args[-1], 4)
