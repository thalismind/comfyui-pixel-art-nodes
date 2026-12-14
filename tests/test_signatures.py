"""Every input a node declares must be a parameter of its FUNCTION: ComfyUI passes each widget by name, so a missing
parameter fails only when a workflow runs (GridSampler once lacked the Sampler's shift and batch_size)."""

import inspect
import unittest

from comfy.cli_args import args

args.cpu = True
from pixelart.nodes import NODE_CLASS_MAPPINGS  # noqa: E402


class SignatureTests(unittest.TestCase):
    def test_every_input_is_a_parameter(self):
        for name, cls in NODE_CLASS_MAPPINGS.items():
            with self.subTest(node=name):
                types = cls.INPUT_TYPES()
                declared = set(types.get("required", {})) | set(types.get("optional", {}))
                params = inspect.signature(getattr(cls, cls.FUNCTION)).parameters
                if any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params.values()):
                    continue
                self.assertEqual(declared - set(params), set(), f"{name}.{cls.FUNCTION} lacks these inputs")


if __name__ == "__main__":
    unittest.main()
