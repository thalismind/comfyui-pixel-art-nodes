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
    def test_defaults_to_d62_turbo_20(self, _):
        import json
        from pathlib import Path
        from pixelart.picker import DEFAULT_KEY, FIELDS, release_files

        self.assertEqual(DEFAULT_KEY, ("Solstice", "d62-1211", "safetensors", "student-20-step"))
        self.assertIn(DEFAULT_KEY, release_files())
        required = ModelPicker.INPUT_TYPES()["required"]
        self.assertEqual(tuple(required[f][1]["default"] for f in FIELDS), DEFAULT_KEY)
        examples = Path(__file__).resolve().parents[1] / "example_workflows"
        for path in [*examples.glob("*.json"), *examples.glob("api/*.json")]:
            graph = json.loads(path.read_text())
            if "nodes" in graph:
                picks = [n["widgets_values"] for n in graph["nodes"] if n["type"] == "PixelArtModelPicker"]
            else:
                picks = [[n["inputs"][f] for f in FIELDS] for n in graph.values() if n["class_type"] == "PixelArtModelPicker"]
            for pick in picks:
                family, release, _weight, student = pick
                if family != "Solstice":
                    continue
                # Examples use d62-1211. The LoRA and tileset examples use the
                # Regular model, which their LoRAs were trained on, and the seasons,
                # outpaint, jungle, knight, palette, idle animation, doodle, equipment, turnaround, enemy tiers, game-jam kit, walk cycle, expression sheet and NPC crowd examples use it as their
                # research runs did (the kit's turnaround, idle loops and tileset LoRA are all tuned on the Regular model).
                # shape-first draws 32 sprites with Turbo 10-step for the reranker.
                self.assertEqual(release, "d62-1211", path.name)
                self.assertIn(tuple(pick), release_files(), path.name)
                if path.name.startswith(("tileset.", "tileset-compose.", "lora.", "lora-", "seasons-", "outpaint-", "jungle-", "knight-", "palette.", "lospec.", "edit", "idle-", "doodle-", "equipment-", "turnaround.", "enemy-tiers.", "game-jam-", "walk-cycle.", "expression-sheet.", "npc-crowd.")):
                    self.assertEqual(student, "teacher", path.name)
                elif path.name.startswith("shape-first."):  # Turbo 10-step x 32 + rerank, as in the research run
                    self.assertEqual(student, "student-10-step", path.name)
                else:
                    self.assertEqual(student, DEFAULT_KEY[3], path.name)

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_missing_files_are_selectable(self, _):
        from pixelart.picker import rows

        listed = rows()
        self.assertIn(["Solstice", "r80-1202", "safetensors", "teacher", False], listed)
        self.assertIn(["Nyx", "36m", "safetensors", "base", False], listed)
        self.assertEqual(listed[0][1], "d62-1211")
        self.assertEqual(sum(r[1] == "d62-1211" for r in listed), 30)
        self.assertIn(["Solstice", "d62-1211", "safetensors", "student-2-step", False], listed)
        l62 = [r[3] for r in listed if r[1] == "l62-1204" and r[2] == "safetensors"]
        self.assertEqual(
            l62,
            ["teacher", "guidance-40-step", "student-20-step", "student-10-step", "student-5-step"],
        )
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
