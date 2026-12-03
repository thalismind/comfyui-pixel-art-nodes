from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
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
