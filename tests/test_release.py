import json
import unittest
from pathlib import Path
from comfy.cli_args import args

args.cpu = True  # Sampler.INPUT_TYPES lists Comfy samplers
from pixelart.backend import CATALOG
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS

# Built-in ComfyUI nodes the examples use: (required inputs, RETURN_TYPES).
CORE_NODES = {
    "SaveImage": ({"images": ("IMAGE",)}, ()),
    "PreviewImage": ({"images": ("IMAGE",)}, ()),
    "LoadImage": ({"image": ("STRING",)}, ("IMAGE", "MASK")),
}


def node_spec(class_type, optional=False):
    if class_type in CORE_NODES:
        return CORE_NODES[class_type]
    cls = NODE_CLASS_MAPPINGS[class_type]
    types = cls.INPUT_TYPES()
    inputs = {**types["required"], **types.get("optional", {})} if optional else types["required"]
    return inputs, cls.RETURN_TYPES


class ReleaseTests(unittest.TestCase):
    def test_published_variants(self):
        for release, variants in [
            ("s80-1201", ["teacher", "student-5-step", "student-10-step"]),
            (
                "r80-1202",
                ["teacher", "student-5-step", "student-10-step", "student-20-step"],
            ),
        ]:
            for variant in variants:
                for precision in ["fp32", "bf16", "bf16w", "int8_dynamic"]:
                    defaults = CATALOG[f"onnx/{release}/{variant}/{precision}.onnx"]
                    expected = (
                        ([30, "heun"] if release == "r80-1202" else [40, "euler"])
                        if variant == "teacher"
                        else [int(variant.split("-")[1]), "euler"]
                    )
                    self.assertEqual(defaults, expected)

    def test_nodes_and_examples(self):
        self.assertEqual(NODE_CLASS_MAPPINGS.keys(), NODE_DISPLAY_NAME_MAPPINGS.keys())
        for cls in NODE_CLASS_MAPPINGS.values():
            self.assertTrue(callable(getattr(cls, cls.FUNCTION)))
            self.assertTrue(cls.INPUT_TYPES()["required"])
        for path in (Path(__file__).resolve().parents[1] / "example_workflows" / "api").glob(
            "*.api.json"
        ):
            graph = json.loads(path.read_text())
            self.assertIn("SaveImage", [n["class_type"] for n in graph.values()])
            for n in graph.values():
                spec, _ = node_spec(n["class_type"])
                self.assertLessEqual(spec.keys(), n["inputs"].keys())
                spec, _ = node_spec(n["class_type"], optional=True)
                for name, value in n["inputs"].items():
                    if isinstance(value, list):
                        _, returns = node_spec(graph[value[0]]["class_type"])
                        self.assertEqual(returns[value[1]], spec[name][0], path.name)

    def test_workflow_templates(self):
        """ComfyUI's Templates browser lists example_workflows/*.json and shows NAME.jpg beside each."""
        root = Path(__file__).resolve().parents[1] / "example_workflows"
        templates = sorted(root.glob("*.json"))
        self.assertEqual(len(templates), len(list((root / "api").glob("*.api.json"))))
        for path in templates:
            self.assertIn("nodes", json.loads(path.read_text()), path.name)  # canvas format, not API
            self.assertTrue(path.with_suffix(".jpg").is_file(), path.name)
            self.assertTrue((root / "api" / f"{path.stem}.api.json").is_file(), path.name)
