from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from comfy.cli_args import args

args.cpu = True
from pixelart.nodes import ModelPicker
from pixelart.picker import choices
from pixelart.clip import ClipEncode


class PickerTests(TestCase):
    @patch(
        "folder_paths.get_filename_list",
        return_value=[
            "a/pytorch/s80-1201/student-5-step.safetensors",
            "onnx/r80-1202/teacher/bf16w.onnx",
            "nyx-image-36m.safetensors",
            "other.safetensors",
        ],
    )
    def test_installed_combinations(self, _):
        rows = choices()
        self.assertEqual(len(rows), 3)
        self.assertIn(("Solstice", "s80-1201", "safetensors", "student-5-step"), rows)
        self.assertIn(("Nyx", "36m", "safetensors", "base"), rows)
        self.assertIsNot(
            ModelPicker.VALIDATE_INPUTS("Nyx", "36m", "bf16w", "base"), True
        )
        self.assertIs(
            ModelPicker.VALIDATE_INPUTS("Solstice", "r80-1202", "bf16w", "teacher"),
            True,
        )

    def test_wrong_clip_family(self):
        with self.assertRaisesRegex(ValueError, "family"):
            ClipEncode().encode(
                SimpleNamespace(family="Solstice"),
                SimpleNamespace(cond_stage_model=SimpleNamespace(family="Nyx")),
                "cat",
            )


class DownloadTests(TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = patch("folder_paths.get_folder_paths", return_value=[self.tmp.name])
        self.paths.start()
        self.addCleanup(self.paths.stop)

    def _fake_hub(self, payload, etag):
        import hashlib
        import io

        meta = SimpleNamespace(size=len(payload), etag=etag or hashlib.sha256(payload).hexdigest(), location="https://cdn.invalid/x")
        return (
            patch("huggingface_hub.get_hf_file_metadata", return_value=meta),
            patch("huggingface_hub.hf_hub_url", return_value="https://hub.invalid/x"),
            patch("urllib.request.urlopen", return_value=io.BytesIO(payload)),
        )

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_missing_files_are_selectable(self, _):
        from pixelart.picker import rows

        listed = rows()
        self.assertIn(["Solstice", "r80-1202", "safetensors", "teacher", False], listed)
        self.assertIn(["Nyx", "36m", "safetensors", "base", False], listed)
        self.assertIs(ModelPicker.VALIDATE_INPUTS("Solstice", "r80-1202", "fp32", "teacher"), True)
        self.assertIsNot(ModelPicker.VALIDATE_INPUTS("Nyx", "36m", "fp32", "base"), True)

    def test_fetch_verifies_and_places_release_path(self):
        from pathlib import Path
        from pixelart.download import fetch

        seen = []
        hub = self._fake_hub(b"weights" * 100, None)
        with hub[0], hub[1], hub[2]:
            path = fetch(("Solstice", "r80-1202", "fp32", "teacher"), lambda d, t: seen.append((d, t)))
        self.assertEqual(path, Path(self.tmp.name) / "onnx/r80-1202/teacher/fp32.onnx")
        self.assertEqual(path.read_bytes(), b"weights" * 100)
        self.assertEqual(seen[-1], (700, 700))

    def test_fetch_rejects_bad_checksum(self):
        from pathlib import Path
        from pixelart.download import fetch

        hub = self._fake_hub(b"weights", "0" * 64)
        with hub[0], hub[1], hub[2], self.assertRaisesRegex(IOError, "SHA-256"):
            fetch(("Nyx", "36m", "safetensors", "base"))
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_load_downloads_missing_file(self, _):
        from pathlib import Path

        target = Path(self.tmp.name) / "nyx-image-36m.safetensors"
        with patch("pixelart.nodes.fetch", return_value=target) as fetch:
            (spec,) = ModelPicker().load("Nyx", "36m", "safetensors", "base")
        self.assertEqual(fetch.call_args.args[0], ("Nyx", "36m", "safetensors", "base"))
        self.assertEqual((spec.family, spec.path), ("Nyx", target))
