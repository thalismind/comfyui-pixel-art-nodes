"""Pixel Art Flare: the node registers, refuses what Flare cannot draw (or passes the model through), works without
the solstice_flare package, keeps its options on the spec through LoRA nodes and in the generator cache key. Runs
on a CPU with a stand-in engine; the real engine is checked by eye on a Blackwell card (see the pull request)."""

import sys
import tempfile
import types
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import MagicMock, patch

import torch
from comfy.cli_args import args
from safetensors.torch import save_file

args.cpu = True
from pixelart import flare as fl  # noqa: E402
from pixelart.nodes import (  # noqa: E402
    NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Adapter, FlareNode, Spec, _backend, _checked_backend,
)

ERROR, FALLBACK = fl.FlareOptions(fl.ERROR), fl.FlareOptions(fl.FALLBACK)


def checkpoint(folder, guided):
    path = Path(folder) / ("turbo.safetensors" if guided else "regular.safetensors")
    save_file({"w": torch.zeros(1)}, str(path), metadata={"guidance_distilled": "true" if guided else "false"})
    return path


def fake_native(guided=True):
    native = MagicMock()
    native.return_value.guided, native.return_value.self_cond = guided, False
    native.return_value.steps, native.return_value.sampler = 5, "euler"
    native.return_value.device = torch.device("cuda")
    native.return_value.family = "Solstice"
    return native


class FakeEngine:
    def __init__(self, model, steps=None, graphs=True):
        self.model, self.steps, self.graphs, self.calls = model, steps, graphs, 0

    def call(self, x, t, condition, guidance, sc=None):
        self.calls += 1
        return torch.full_like(x, 7.0)


class FlareTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.turbo = Spec("Solstice", checkpoint(self.tmp.name, True))
        self.regular = Spec("Solstice", checkpoint(self.tmp.name, False))

    def tearDown(self):
        self.tmp.cleanup()

    def test_registered(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtFlare"], FlareNode)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtFlare"], "Pixel Art Flare")
        options = FlareNode.INPUT_TYPES()["required"]["if_unsupported"]
        self.assertEqual(options[0], ["error", "use standard sampler"])
        self.assertEqual(options[1]["default"], "error")

    def test_model_refusals(self):
        cases = {
            "ONNX": Spec("Solstice", Path("d62-1211/turbo-5/bf16.onnx")),
            "Nyx": Spec("Nyx", Path("nyx.safetensors")),
            "heads": replace(self.regular, head=(Path("head.safetensors"), "head64")),
            "Regular model": self.regular,
        }
        for word, spec in cases.items():
            with self.subTest(word):
                self.assertIn(word, fl.model_reason(spec))
                with self.assertRaisesRegex(ValueError, word):
                    FlareNode().apply(spec, fl.ERROR)
                with self.assertLogs("pixelart.flare", "WARNING"):
                    (out,) = FlareNode().apply(replace(spec, flare=ERROR), fl.FALLBACK)
                self.assertIsNone(out.flare)  # passed through: the samplers draw as before
                self.assertEqual(out, replace(spec, flare=None))
        self.assertIsNone(fl.model_reason(self.turbo))

    def test_package_missing(self):
        with patch("importlib.util.find_spec", return_value=None):
            self.assertFalse(fl.installed())
            with self.assertRaisesRegex(ValueError, "solstice_flare package is not installed"):
                FlareNode().apply(self.turbo, fl.ERROR)
            with self.assertLogs("pixelart.flare", "WARNING"):
                (out,) = FlareNode().apply(self.turbo, fl.FALLBACK)
            self.assertIsNone(out.flare)

    def test_device_refusals(self):
        self.assertIn("CUDA", fl.device_reason("cpu"))
        with patch("torch.cuda.get_device_capability", return_value=(8, 6)), patch(
            "torch.cuda.get_device_name", return_value="NVIDIA RTX A6000"
        ):
            self.assertIn("compute capability 8.6", fl.device_reason("cuda"))
        for cap in [(10, 0), (12, 0)]:
            with patch("torch.cuda.get_device_capability", return_value=cap):
                self.assertIsNone(fl.device_reason("cuda"))
        with patch.object(fl, "installed", return_value=True):  # the package is there, the CPU is not enough
            with self.assertRaisesRegex(ValueError, "CUDA"):
                FlareNode().apply(self.turbo, fl.ERROR)

    def accept(self, spec, mode=fl.ERROR):
        with patch.object(fl, "node_reason", return_value=None):
            return FlareNode().apply(spec, mode)[0]

    def test_spec_field_survives_lora_nodes(self):
        lora = (Path("a.safetensors"), 0.7)
        on = self.accept(self.turbo)
        self.assertEqual(on.flare, ERROR)
        with patch("folder_paths.get_full_path_or_raise", return_value=lora[0]):
            after = Adapter().apply(on, "a.safetensors", 0.7)[0]  # LoRA after the Flare node
            before = self.accept(Adapter().apply(self.turbo, "a.safetensors", 0.7)[0])  # LoRA before it
        self.assertEqual(after, before)
        self.assertEqual((after.flare, after.adapters), (ERROR, (lora,)))
        self.assertNotEqual(on, self.turbo)  # a different spec, so Comfy's cache tells them apart
        self.assertEqual(self.accept(self.turbo, fl.FALLBACK).flare, FALLBACK)

    def test_cache_key_has_flare_options(self):
        on = self.accept(self.turbo)
        with patch("pixelart.nodes.Native") as native, patch.object(fl, "build", return_value="flare") as build:
            self.assertEqual(_backend(on, "cpu", 0, False), "flare")
            self.assertEqual(_backend(on, "cpu", 0, False), "flare")
            self.assertEqual(build.call_count, 1)  # cached on the spec
            self.assertEqual(list(on.loaded), [(0, False, "cpu", ERROR)])
            native.assert_not_called()
            off = replace(on, flare=None)
            _backend(off, "cpu", 0, False)
            self.assertEqual(list(off.loaded), [(0, False, "cpu", None)])
            native.assert_called_once()

    def test_cuda_graph_ignored(self):
        on = self.accept(self.turbo)
        with patch("pixelart.nodes._backend", return_value="b") as backend:
            _checked_backend(on, 0, True)  # cuda_graph on a CPU raises without Flare
            self.assertFalse(backend.call_args.args[3])
            with self.assertRaisesRegex(ValueError, "cuda_graph needs a CUDA device"):
                _checked_backend(self.turbo, 0, True)

    def test_build_refuses_at_draw(self):
        for mode in (ERROR, FALLBACK):
            spec = replace(self.turbo, flare=mode)
            with self.subTest(mode.if_unsupported), patch.object(fl, "node_reason", return_value=None):
                native = fake_native()
                if mode == ERROR:
                    with self.assertRaisesRegex(ValueError, "core_loops"):
                        fl.build(spec, "cuda", 2, False, native)
                    with self.assertRaisesRegex(ValueError, "Regular"):
                        fl.build(spec, "cuda", 0, False, fake_native(guided=False))
                else:
                    with self.assertLogs("pixelart.flare", "WARNING"):
                        out = fl.build(spec, "cuda", 2, False, native)
                    self.assertIs(out, native.return_value)
                    native.assert_called_once_with("Solstice", spec.path, "cuda", (), 2, cuda_graph=False, controls=())

    def test_flare_backend(self):
        package = types.ModuleType("solstice_flare")
        package.Engine, package.unsupported = FakeEngine, lambda model, device: None
        spec = replace(self.turbo, flare=ERROR, adapters=((Path("a.safetensors"), 0.5),))
        native = fake_native()
        with patch.dict(sys.modules, solstice_flare=package), patch.object(fl, "node_reason", return_value=None), \
                patch.object(fl, "device_reason", return_value=None):
            with patch("torch.cuda.get_allocator_backend", return_value="cudaMallocAsync"), \
                    self.assertLogs("pixelart.flare", "WARNING") as logs:
                self.assertFalse(fl.build(spec, "cuda", 0, False, fake_native()).engine.graphs)
            self.assertIn("--disable-cuda-malloc", logs.output[0])
            with patch("torch.cuda.get_allocator_backend", return_value="native"):
                backend = fl.build(spec, "cuda", 0, False, native)
        self.assertTrue(backend.engine.graphs)
        native.assert_called_once_with("Solstice", spec.path, "cuda", spec.adapters)  # LoRAs merged first
        self.assertIs(backend.engine.model, native.return_value.model)
        self.assertEqual((backend.steps, backend.guided, backend.self_cond, backend.cuda_graph), (5, True, False, False))
        cond = (torch.zeros(1, 8, 4), torch.ones(1, 8), torch.zeros(1, 4))
        self.assertEqual(backend.call(torch.zeros(1, 4, 32, 32), 0.5, cond, 1.0).max().item(), 7.0)
        self.assertEqual(backend.engine.calls, 1)
        # attention patches would be skipped by the engine's kernels: refused, or the merged eager model
        with self.assertRaisesRegex(ValueError, "reference attention"):
            fl.eager(backend, "reference attention")
        with self.assertRaisesRegex(ValueError, "64x64"):
            backend.call(torch.zeros(1, 4, 64, 64), 0.5, cond, 1.0)
        backend.options = FALLBACK
        with self.assertLogs("pixelart.flare", "WARNING"):
            self.assertIs(fl.eager(backend, "reference attention"), native.return_value)
        self.assertIs(fl.eager(native.return_value, "reference attention"), native.return_value)  # not Flare

    def test_head_sampler_refuses(self):
        from pixelart.head_nodes import head_backend

        with self.assertRaisesRegex(ValueError, "heads"):
            head_backend(replace(self.regular, flare=ERROR, head=(Path("h.safetensors"), "head64")))


if __name__ == "__main__":
    unittest.main()
