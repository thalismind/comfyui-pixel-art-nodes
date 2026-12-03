"""Run from the repo: python -m scripts.check_matrix /path/to/solstice-80m [cpu|cuda]."""

import sys
from pathlib import Path
import torch
from pixelart.backend import CATALOG, Graph, Native
from pixelart.sampling import native, sample


def main(root, device):
    torch.set_num_threads(2)
    failed = False
    for path, defaults in CATALOG.items():
        try:
            p = root / path
            if path.endswith("/bf16.onnx") and device.type != "cuda":
                assert p.is_file()
                print("CUDA REQUIRED (not executed)", path, flush=True)
                continue
            b = (
                Graph(p, device)
                if path.endswith(".onnx")
                else Native("Solstice", p, device)
            )
            assert [b.steps, b.sampler] == defaults
            cond = (
                torch.zeros(1, 64, 2304, device=b.device),
                torch.ones(1, 64, dtype=torch.bool, device=b.device),
                torch.zeros(1, 2304, device=b.device),
            )
            out = sample(b, cond, cond, 2, 4.0, 42, native(b.sampler))
            assert out.shape == (1, 4, 32, 32) and out.isfinite().all()
            print("PASS", path, flush=True)
            del b
        except Exception as exc:
            print("NOT VERIFIED", path, exc, flush=True)
            failed = True
    return failed


if __name__ == "__main__":
    sys.exit(
        main(
            Path(sys.argv[1]), torch.device(sys.argv[2] if len(sys.argv) > 2 else "cpu")
        )
    )
