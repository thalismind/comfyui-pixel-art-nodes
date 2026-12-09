"""The sampler's optional cuda_graph switch: refused where it cannot apply, and identical to eager mode where it can
(the CUDA test is skipped without a GPU)."""

import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart.backend import Native  # noqa: E402  (after args.cpu, as in the other tests)
from pixelart.nodes import Sampler  # noqa: E402

Spec = lambda family, path: SimpleNamespace(family=family, path=path, adapters=())  # noqa: E731


class Tiny(torch.nn.Module):
    """Stands in for a generator: same call signature, a few layers, self-conditioning input optional."""

    def __init__(self):
        super().__init__()
        self.a, self.b = torch.nn.Linear(4 + 2304, 32), torch.nn.Linear(32, 4)

    def forward(self, x, t, pool, tokens, mask, w=None, sc=None):
        h = x.flatten(2).transpose(1, 2)                                    # [B, 1024, 4]
        g = pool[:, None].expand(-1, h.shape[1], -1) * t[:, None, None]
        if sc is not None:
            h = h + sc.flatten(2).transpose(1, 2)
        y = self.b(torch.tanh(self.a(torch.cat([h, g], -1))))
        return y.transpose(1, 2).reshape(x.shape) * (1 if w is None else w[:, None, None, None])


def tiny_native(device, cuda_graph):
    n = Native.__new__(Native)
    n.device, n.family, n.guided, n.self_cond = torch.device(device), "Solstice", True, False
    n.use_bf16, n.cuda_graph, n.graphs = False, cuda_graph, {}
    n.model = Tiny().to(device).eval()
    return n


class CudaGraphTests(unittest.TestCase):
    def test_refused_for_onnx_and_cpu(self):
        sampler = Sampler()
        cond = ("Solstice", (torch.zeros(1),), (torch.zeros(1),))
        self.assertRaisesRegex(ValueError, "ONNX", sampler.generate,
                               Spec("Solstice", Path("fp32.onnx")), cond, 0, 0, 4.0, 0, cuda_graph=True)
        self.assertRaisesRegex(ValueError, "CUDA device", sampler.generate,
                               Spec("Solstice", Path("student.safetensors")), cond, 0, 0, 4.0, 0, cuda_graph=True)

    def test_native_needs_cuda(self):
        self.assertRaisesRegex(ValueError, "CUDA device", Native, "Solstice", Path("x.safetensors"), "cpu",
                               cuda_graph=True)

    def test_off_by_default(self):
        self.assertFalse(Sampler.INPUT_TYPES()["optional"]["cuda_graph"][1]["default"])
        with patch("pixelart.nodes.Native") as native, patch("comfy.utils.ProgressBar"), patch(
            "pixelart.nodes.sample", return_value=torch.zeros(1, 4, 32, 32)
        ):
            native.return_value.steps, native.return_value.sampler = 3, "euler"
            native.return_value.device = torch.device("cpu")
            Sampler().generate(Spec("Solstice", Path("student.safetensors")),
                               ("Solstice", (torch.zeros(1),), (torch.zeros(1),)), 0, 0, 4.0, 0)
            self.assertFalse(native.call_args.kwargs["cuda_graph"])

    @unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
    def test_replay_matches_eager(self):
        torch.manual_seed(0)
        eager, graph = tiny_native("cuda", False), tiny_native("cuda", True)
        graph.model.load_state_dict(eager.model.state_dict())
        g = torch.Generator(device="cuda").manual_seed(1)
        cond = (torch.randn(1, 64, 2304, device="cuda", generator=g), torch.ones(1, 64, dtype=torch.bool, device="cuda"),
                torch.randn(1, 2304, device="cuda", generator=g))
        x = torch.randn(1, 4, 32, 32, device="cuda", generator=g)
        with torch.inference_mode():
            for t, sc in [(1.0, None), (0.7, x * 0.5), (0.3, x * 0.25)]:   # with and without self-conditioning
                a = eager.call(x, t, cond, 4.0, sc)
                b = graph.call(x, t, cond, 4.0, sc)
                self.assertTrue(torch.equal(a, b))
                kept = b
                graph.call(x * 2, t, cond, 4.0, sc)                        # a later replay must not change `kept`
                self.assertTrue(torch.equal(kept, a))
        self.assertEqual(len(graph.graphs), 2)                             # sc=None and sc given capture separately


if __name__ == "__main__":
    unittest.main()
