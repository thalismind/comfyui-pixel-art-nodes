"""The sampler keeps the loaded generator on the model spec, so ComfyUI's node cache decides its lifetime, and
ComfyUI's "Unload models" (/free) releases it."""

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from comfy import model_management as mm  # noqa: E402
from pixelart.nodes import Sampler, Spec  # noqa: E402

COND = ("Solstice", (torch.zeros(1),), (torch.zeros(1),))


class BackendCacheTests(unittest.TestCase):
    def run_sampler(self, spec, native, **kw):
        native.return_value.steps, native.return_value.sampler = 3, "euler"
        native.return_value.device = torch.device("cpu")
        Sampler().generate(spec, COND, 0, 0, 4.0, 0, **kw)

    def test_reuse_reload_and_free(self):
        with patch("pixelart.nodes.Native") as native, patch("comfy.utils.ProgressBar"), patch(
            "pixelart.nodes.sample", return_value=torch.zeros(1, 4, 32, 32)
        ):
            spec = Spec("Solstice", Path("student.safetensors"))
            self.run_sampler(spec, native)
            self.run_sampler(spec, native)  # new seed or prompt, same cached spec: no reload
            self.assertEqual(native.call_count, 1)

            self.run_sampler(spec, native, core_loops=2)  # different sampler settings replace it
            self.assertEqual(native.call_count, 2)
            self.assertEqual(len(spec.loaded), 1)

            lora = replace(spec, adapters=((Path("a.safetensors"), 1.0),))  # what the LoRA node returns
            self.assertEqual(lora.loaded, {})
            self.run_sampler(lora, native)
            self.assertEqual(native.call_count, 3)

            mm.unload_all_models()  # what /free calls for "Unload models" and "Free model and node cache"
            self.assertEqual((spec.loaded, lora.loaded), ({}, {}))
            self.run_sampler(spec, native)
            self.assertEqual(native.call_count, 4)

    def test_hook_installed_once(self):
        import pixelart.nodes as nodes

        hooked = mm.unload_all_models
        nodes._hook_unload()
        self.assertIs(mm.unload_all_models, hooked)
        self.assertTrue(hooked._pixel_art)


if __name__ == "__main__":
    unittest.main()
