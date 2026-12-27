"""bf16 and weight-only fp8 image-model files: dequantising on load (as the Solstice generate.py does) and the
"safetensors bf16" / "safetensors fp8" picker rows.

The real-file checks run only when PIXEL_ART_FP8_FILE names a published fp8 file (for example
pytorch/d62-1224/fp8/student-2-step.safetensors from the model repository); with SOLSTICE_REFERENCE set to a
checkout of the Solstice 62M model repository, the dequantised weights are also compared with its generate.py."""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args
from safetensors.torch import save_file

args.cpu = True
from pixelart import fp8
from pixelart.backend import CATALOG, SAFETENSORS_PRECISIONS, Native, precision_entries
from pixelart.nodes import ModelPicker
from pixelart.picker import catalog_key, choices, release_files, rows

FP8 = "fp8_e4m3fn_rowscale"


def rows_fp8(weight):
    """The reference quantiser (Solstice generate.py _fp8_rows): one bf16 scale per output row, rounded before
    dividing, shaped [out, 1] for a matrix and [out, 1, 1, 1] for a conv kernel."""
    fmax = torch.finfo(torch.float8_e4m3fn).max
    amax = weight.float().abs().flatten(1).amax(1).view(-1, *[1] * (weight.dim() - 1))
    scale = (amax / fmax).clamp(min=1e-12).to(torch.bfloat16)
    return (weight.float() / scale.float()).clamp(-fmax, fmax).to(torch.float8_e4m3fn), scale


class DequantiseTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        g = torch.Generator().manual_seed(0)
        self.linear = torch.randn(6, 5, generator=g)
        self.conv = torch.randn(4, 3, 3, 3, generator=g)
        lw, ls = rows_fp8(self.linear)
        cw, cs = rows_fp8(self.conv)
        self.state = {
            "a.weight": lw, "a.weight_scale": ls, "a.bias": torch.randn(6, generator=g).bfloat16(),
            "c.weight": cw, "c.weight_scale": cs,
            "norm.weight": torch.ones(5),
        }
        self.expected = {"a.weight": lw.float() * ls.float(), "c.weight": cw.float() * cs.float()}

    def save(self, state, metadata):
        path = Path(self.tmp.name) / "model.safetensors"
        save_file(state, str(path), metadata=metadata)
        return path

    def test_dequantises_linear_and_conv_rows(self):
        out = fp8.load_generator_state(self.save(self.state, {"weight_dtype": FP8}))
        self.assertEqual(set(out), {"a.weight", "a.bias", "c.weight", "norm.weight"})
        for key, want in self.expected.items():
            self.assertEqual(out[key].dtype, torch.float32)
            self.assertTrue(torch.equal(out[key], want), key)
        self.assertEqual(out["a.bias"].dtype, torch.bfloat16)  # every other tensor as stored
        self.assertTrue(torch.equal(out["norm.weight"], torch.ones(5)))
        # close to the fp32 weights (e4m3: 3 mantissa bits, so within 1/16 of each row's largest weight)
        for key, ref in (("a.weight", self.linear), ("c.weight", self.conv)):
            err = (out[key] - ref).abs().flatten(1).amax(1)
            self.assertTrue((err <= ref.abs().flatten(1).amax(1) / 16 + 1e-6).all(), key)
        # quantising the dequantised weights again gives the same bytes (the scale is rounded before dividing)
        again, scale = rows_fp8(out["a.weight"])
        self.assertTrue(torch.equal(again.view(torch.uint8), self.state["a.weight"].view(torch.uint8)))
        self.assertTrue(torch.equal(scale, self.state["a.weight_scale"]))

    def test_plain_and_bf16_files_load_as_stored(self):
        plain = {"a.weight": self.linear, "a.bias": torch.zeros(6)}
        out = fp8.load_generator_state(self.save(plain, {"dtype": "bf16"}))
        self.assertTrue(torch.equal(out["a.weight"], self.linear))

    def test_errors(self):
        with self.assertRaisesRegex(ValueError, "unknown weight_dtype"):
            fp8.load_generator_state(self.save({"a.weight": self.linear}, {"weight_dtype": "int4"}))
        missing = {k: v for k, v in self.state.items() if k != "c.weight_scale"}
        with self.assertRaisesRegex(ValueError, "no c.weight_scale"):
            fp8.load_generator_state(self.save(missing, {"weight_dtype": FP8}))
        orphan = {"a.weight_scale": self.state["a.weight_scale"]}
        with self.assertRaisesRegex(ValueError, "has no a.weight"):
            fp8.dequantise_state(orphan)
        with patch.object(fp8, "torch", type("T", (), {"__version__": "2.0.1"})), self.assertRaisesRegex(
            RuntimeError, "PyTorch 2.1"
        ):
            fp8.need_float8()


class CatalogTests(unittest.TestCase):
    def test_precision_entries(self):
        self.assertEqual(SAFETENSORS_PRECISIONS, {"d62-1224": ("bf16", "fp8"), "d62-1211": ("bf16",)})
        for release, precisions in SAFETENSORS_PRECISIONS.items():
            fp32 = [p for p in CATALOG if p.startswith(f"pytorch/{release}/") and p.count("/") == 2]
            self.assertTrue(fp32)
            for path in fp32:
                variant = path.rsplit("/", 1)[1]
                for precision in precisions:
                    # same steps and solver as the fp32 file
                    self.assertEqual(CATALOG[f"pytorch/{release}/{precision}/{variant}"], CATALOG[path])
        self.assertNotIn("pytorch/d62-1211/fp8/teacher.safetensors", CATALOG)  # not published
        self.assertFalse([p for p in CATALOG if p.startswith(("pytorch/l62-1204/", "pytorch/r80-1202/")) and p.count("/") == 3])
        # only the listed variants: d62-1224's 10/5-step students are not in the menu in any precision
        self.assertNotIn("pytorch/d62-1224/bf16/student-10-step.safetensors", CATALOG)
        self.assertEqual(
            precision_entries({"pytorch/x/teacher.safetensors": [30, "heun"], "onnx/x/teacher/fp32.onnx": [30, "heun"]},
                              {"x": ("bf16",)}),
            {"pytorch/x/bf16/teacher.safetensors": [30, "heun"]},
        )

    def test_catalog_keys(self):
        self.assertEqual(catalog_key("pytorch/d62-1224/teacher.safetensors"),
                         ("Solstice", "d62-1224", "safetensors", "teacher"))
        self.assertEqual(catalog_key("pytorch/d62-1224/bf16/student-20-step.safetensors"),
                         ("Solstice", "d62-1224", "safetensors bf16", "student-20-step"))
        self.assertEqual(catalog_key("pytorch/d62-1224/fp8/student-2-step.safetensors"),
                         ("Solstice", "d62-1224", "safetensors fp8", "student-2-step"))
        self.assertEqual(catalog_key("pytorch/d62-1211/bf16/guidance-40-step.safetensors"),
                         ("Solstice", "d62-1211", "safetensors bf16", "guidance-40-step"))
        self.assertEqual(catalog_key("onnx/d62-1224/student-20-step/bf16.onnx"),
                         ("Solstice", "d62-1224", "bf16", "student-20-step"))
        files = release_files()
        self.assertEqual(files[("Solstice", "d62-1224", "safetensors fp8", "teacher")],
                         "pytorch/d62-1224/fp8/teacher.safetensors")
        self.assertEqual(len(set(files.values())), len(files))  # no two choices share a file

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_menu_rows_and_order(self, _):
        listed = rows()
        weights = ModelPicker.INPUT_TYPES()["required"]["weight"][0]
        self.assertEqual(weights[:3], ["safetensors", "safetensors bf16", "safetensors fp8"])
        self.assertEqual(set(weights[3:]), {"fp32", "bf16", "bf16w", "int8_dynamic"})
        d1224 = [(r[2], r[3]) for r in listed if r[1] == "d62-1224" and r[2].startswith("safetensors")]
        variants = ["teacher", "guidance-40-step", "student-20-step", "student-8-step", "student-4-step", "student-2-step"]
        self.assertEqual(d1224, [(w, v) for w in ("safetensors", "safetensors bf16", "safetensors fp8") for v in variants])
        d1211 = {r[2] for r in listed if r[1] == "d62-1211"}
        self.assertIn("safetensors bf16", d1211)
        self.assertNotIn("safetensors fp8", d1211)
        for release, weight, variant in [("d62-1224", "safetensors fp8", "student-2-step"),
                                         ("d62-1211", "safetensors bf16", "teacher")]:
            self.assertIs(ModelPicker.VALIDATE_INPUTS("Solstice", release, weight, variant), True)
        self.assertIsNot(ModelPicker.VALIDATE_INPUTS("Solstice", "d62-1211", "safetensors fp8", "teacher"), True)

    @patch(
        "folder_paths.get_filename_list",
        return_value=[
            "pytorch/d62-1224/student-20-step.safetensors",
            "pytorch/d62-1224/bf16/student-20-step.safetensors",
            "mine/pytorch/d62-1224/fp8/student-20-step.safetensors",
        ],
    )
    def test_installed_precisions_are_separate_rows(self, _):
        installed = choices()
        self.assertEqual(installed[("Solstice", "d62-1224", "safetensors", "student-20-step")],
                         "pytorch/d62-1224/student-20-step.safetensors")
        self.assertEqual(installed[("Solstice", "d62-1224", "safetensors bf16", "student-20-step")],
                         "pytorch/d62-1224/bf16/student-20-step.safetensors")
        self.assertEqual(installed[("Solstice", "d62-1224", "safetensors fp8", "student-20-step")],
                         "mine/pytorch/d62-1224/fp8/student-20-step.safetensors")

    def test_fetch_uses_pinned_release_path(self):
        from pixelart.picker import SOURCES

        calls = []
        with tempfile.TemporaryDirectory() as tmp, patch("folder_paths.get_folder_paths", return_value=[tmp]), patch(
            "pixelart.download.download", side_effect=lambda *a, **k: calls.append(a[:4])
        ):
            from pixelart.download import fetch

            fetch(("Solstice", "d62-1224", "safetensors fp8", "student-2-step"))
            repo, revision = SOURCES["Solstice"]
            rel = "pytorch/d62-1224/fp8/student-2-step.safetensors"
            self.assertEqual(calls, [(repo, revision, rel, Path(tmp) / rel)])

    def test_a1111_defaults_for_precision_files(self):
        from pixelart.a1111 import checkpoint_defaults, model_name

        path = Path("/m/pixel_art/pytorch/d62-1224/fp8/student-8-step.safetensors")
        self.assertEqual(checkpoint_defaults(path, CATALOG), (8, "euler"))
        self.assertEqual(checkpoint_defaults(Path("/m/pytorch/d62-1211/bf16/teacher.safetensors"), CATALOG),
                         (30, "heun"))
        self.assertEqual(model_name(path), "d62-1224-fp8-student-8-step")


@unittest.skipUnless(os.environ.get("PIXEL_ART_FP8_FILE"), "set PIXEL_ART_FP8_FILE to a published fp8 file")
class RealFileTests(unittest.TestCase):
    def test_matches_reference_and_loads(self):
        path = Path(os.environ["PIXEL_ART_FP8_FILE"])
        state = fp8.load_generator_state(path)
        reference = os.environ.get("SOLSTICE_REFERENCE")
        if reference:
            sys.path.insert(0, reference)
            try:
                import generate
            finally:
                sys.path.remove(reference)
            want = generate.load_generator_state(path)
            self.assertEqual(set(state), set(want))
            for key, value in want.items():
                self.assertEqual(state[key].dtype, value.dtype, key)
                self.assertTrue(torch.equal(state[key], value), key)
        native = Native("Solstice", path, "cpu")
        loaded = native.model.state_dict()
        for key, value in state.items():
            self.assertTrue(torch.equal(loaded[key], value.float()), key)
