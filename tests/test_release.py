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
    "SolidMask": ({"value": ("FLOAT",), "width": ("INT",), "height": ("INT",)}, ("MASK",)),
    "MaskComposite": ({"destination": ("MASK",), "source": ("MASK",), "x": ("INT",), "y": ("INT",), "operation": ("COMBO",)},
                      ("MASK",)),
}


def node_spec(class_type, optional=False):
    if class_type in CORE_NODES:
        return CORE_NODES[class_type]
    cls = NODE_CLASS_MAPPINGS[class_type]
    types = cls.INPUT_TYPES()
    inputs = {**types["required"], **types.get("optional", {})} if optional else types["required"]
    return inputs, cls.RETURN_TYPES


class ReleaseTests(unittest.TestCase):
    def test_d62_1224_release(self):
        """Solstice 62M 1.0: Regular (30 Heun), Guidance 40, Turbo 20 and the recommended chain only."""
        from pixelart import backend

        chain = backend.RECOMMENDED_CHAIN_1224
        self.assertEqual(chain, ("student-8-step", "student-4-step", "student-2-step"))
        self.assertEqual(chain[-1], "student-2-step")  # the 2-step file name is the same for either chain
        for variant, defaults in [("teacher", [30, "heun"]), ("guidance-40-step", [40, "euler"]),
                                  ("student-20-step", [20, "euler"]), ("student-8-step", [8, "euler"]),
                                  ("student-4-step", [4, "euler"]), ("student-2-step", [2, "euler"])]:
            self.assertEqual(CATALOG[f"pytorch/d62-1224/{variant}.safetensors"], defaults)
            for precision in ["fp32", "bf16", "bf16w", "int8_dynamic"]:
                self.assertEqual(CATALOG[f"onnx/d62-1224/{variant}/{precision}.onnx"], defaults)
        for variant in ["student-10-step", "student-5-step"]:
            self.assertNotIn(f"pytorch/d62-1224/{variant}.safetensors", CATALOG)
        # flipping the constant back to the beta-style ladder lists 10/5/2 instead
        ladder = backend.release_1224_entries(("student-10-step", "student-5-step", "student-2-step"))
        self.assertEqual(ladder["pytorch/d62-1224/student-5-step.safetensors"], [5, "euler"])
        self.assertNotIn("pytorch/d62-1224/student-8-step.safetensors", ladder)
        self.assertEqual(len(ladder), 6 * 5)
        config = json.loads((backend.ROOT / "configs/s-d62-1224.json").read_text())
        beta = json.loads((backend.ROOT / "configs/s-d62-1211.json").read_text())
        self.assertEqual(config["constructor"], beta["constructor"])  # same architecture as d62-1211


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
            self.assertTrue({"SaveImage", "PixelArtSaveImage"} & {n["class_type"] for n in graph.values()}, path.name)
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

    def test_onnx_cuda_provider_failure_message(self):
        """A CUDA provider that fails to load (onnxruntime-gpu built for another CUDA) falls back to the CPU, where a
        bf16 graph has no kernels: the error names the CUDA provider and the fix, not only ONNX Runtime's own error."""
        import sys
        import types
        from unittest.mock import patch

        import torch
        from pixelart.backend import CUDA_EP_HINT, Graph

        def session(fail):
            class Session:
                def __init__(self, *a, **k):
                    if fail:
                        raise RuntimeError("NOT_IMPLEMENTED : Could not find an implementation for Expand(13)")

                def get_providers(self):
                    return ["CPUExecutionProvider"]

            return Session

        for fail, expected in ((True, "could not open bf16.onnx with CUDAExecutionProvider"),
                               (False, "failed to initialize CUDAExecutionProvider")):
            ort = types.SimpleNamespace(
                get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
                SessionOptions=lambda: types.SimpleNamespace(intra_op_num_threads=1),
                InferenceSession=session(fail),
            )
            with self.subTest(fail=fail), patch.dict(sys.modules, onnxruntime=ort):
                with self.assertRaises(RuntimeError) as caught:
                    Graph("onnx/d62-1224/student-20-step/bf16.onnx", torch.device("cuda"))
                self.assertIn(expected, str(caught.exception))
                self.assertIn(CUDA_EP_HINT, str(caught.exception))
