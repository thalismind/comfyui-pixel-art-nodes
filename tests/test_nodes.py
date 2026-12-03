"""CPU/offline tests. Put a ComfyUI checkout on PYTHONPATH."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
import torch
from safetensors.torch import save_file
from comfy.cli_args import args

args.cpu = True
from pixelart.backend import merge
from pixelart.nodes import Adapter, Loader, Sampler, Spec


class NodeTests(unittest.TestCase):
    def test_lora(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "lora.safetensors"
            model = torch.nn.Sequential(torch.nn.Linear(2, 3))
            w = model[0].weight.detach().clone()
            save_file(
                {
                    "0.lora_A.weight": torch.ones(1, 2),
                    "0.lora_B.weight": torch.ones(3, 1),
                },
                str(p),
                metadata={"alpha": "2"},
            )
            merge(model, p, 0)
            self.assertTrue(torch.equal(w, model[0].weight))
            merge(model, p, 0.5)
            torch.testing.assert_close(model[0].weight, w + 1)
            save_file({"bad.A": torch.ones(1, 2)}, str(p))
            self.assertRaises(ValueError, merge, model, p, 1.0)
            with patch("folder_paths.get_full_path_or_raise", return_value=str(p)):
                base = Spec("Nyx", Path("base.safetensors"))
                branch = Adapter().apply(base, "x", 0.4)[0]
                stack = Adapter().apply(branch, "x", 1.0)[0]
                self.assertEqual(
                    [len(s.adapters) for s in (base, branch, stack)], [0, 1, 2]
                )
                self.assertRaises(
                    ValueError,
                    Adapter().apply,
                    Spec("Solstice", Path("fp32.onnx")),
                    "x",
                    1.0,
                )

    def test_provider(self):
        self.assertIn("CUDA", Loader.VALIDATE_INPUTS("bf16.onnx"))
        self.assertIs(Loader.VALIDATE_INPUTS("bf16w.onnx"), True)

    def test_seed_widget(self):
        kind, options = Sampler.INPUT_TYPES()["required"]["seed"]
        self.assertEqual(kind, "INT")
        self.assertIs(options["control_after_generate"], True)

    def test_sampler(self):
        model = Spec("Nyx", Path("unused"))
        cond = ("Nyx", (torch.tensor([1.0]),), (torch.tensor([0.0]),))
        sampler = Sampler()
        with patch("pixelart.nodes.Native") as native, patch(
            "comfy.utils.ProgressBar"
        ) as bar, patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ) as stop:
            b = native.return_value
            b.steps = 3
            b.sampler = "heun"
            b.device = torch.device("cpu")
            b.guided = False
            b.self_cond = False
            b.call.side_effect = lambda x, *args: torch.zeros_like(x)
            img, mask = sampler.generate(model, cond, 42, 0, 1.0, 2)
            self.assertEqual(img.shape, (1, 32, 32, 4))
            self.assertTrue(torch.equal(mask, 1 - img[..., 3]))
            updates = bar.return_value.update_absolute.call_args_list
            self.assertEqual([c.args[0] for c in updates], [1, 2, 3])
            self.assertIsNone(updates[0].args[2])
            self.assertEqual(updates[1].args[2][1].size, (256, 256))
            self.assertEqual(updates[1].args[2][0], "PNG")
            self.assertEqual(stop.call_count, 5)
            self.assertTrue(
                torch.equal(b.call.call_args_list[0].args[2][0], cond[1][0])
            )
            preview = updates[-1].args[2][1]
            self.assertEqual(
                preview.tobytes(),
                (img[0] * 255)
                .byte()
                .repeat_interleave(8, 0)
                .repeat_interleave(8, 1)
                .numpy()
                .tobytes(),
            )
            img2, _ = sampler.generate(model, cond, 42, 0, 1.0, 0)
            self.assertTrue(torch.equal(img, img2))
            stop.side_effect = InterruptedError
            self.assertRaises(
                InterruptedError, sampler.generate, model, cond, 42, 0, 1.0, 0
            )
            self.assertRaisesRegex(
                ValueError,
                "families",
                sampler.generate,
                model,
                ("Solstice", (), ()),
                42,
                0,
                1.0,
                0,
            )


class SchedulerDefaultTests(unittest.TestCase):
    def test_sampler_defaults_are_exact_upstream(self):
        optional = Sampler.INPUT_TYPES()["optional"]
        self.assertEqual(optional["solver"][0][0], "checkpoint")
        self.assertEqual(optional["scheduler"][1]["default"], "pixel_art_uniform")
        import inspect

        params = inspect.signature(Sampler.generate).parameters
        self.assertEqual(params["scheduler"].default, "pixel_art_uniform")
        self.assertEqual(params["solver"].default, "checkpoint")
