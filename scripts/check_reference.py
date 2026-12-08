"""Offline parity check. Put ComfyUI and pinned upstream repos on PYTHONPATH;
set SOL and NYX to the local upstream release roots. Run python -m scripts.check_reference.
"""

import os
from pathlib import Path
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart.nodes import Encode, Spec, rgba
from pixelart.backend import Native
from pixelart.sampling import native, sample
import generate as sol
from nyx_v2 import text as nt, sampler as ns


@torch.inference_mode()
def main():
    device = torch.device("cpu")
    prompt = "golden crown with rubies"
    solroot = Path(os.environ["SOL"])
    nyxroot = Path(os.environ["NYX"])
    for family in ["Solstice", "Nyx"]:
        tag, pos, neg = Encode().encode(Spec(family, Path(".")), prompt)[0]
        if family == "Solstice":
            expected = sol.TextEncoder(sol.TEXT_ENCODER, device).encode(prompt)
            paths = [
                solroot / "pytorch" / release / name
                for release in ["l62-1204", "r80-1202"]
                for name in ["teacher.safetensors", "student-20-step.safetensors"]
            ]
        else:
            features = nt.SiglipTextEncoder().encode([nt.wrap_prompt(prompt), ""])
            expected = [
                tuple(
                    x[i : i + 1]
                    for x in (features.tokens, features.mask, features.pool)
                )
                for i in range(2)
            ]
            paths = [nyxroot / "nyx-image-36m.safetensors"]
        for c, r in zip([pos, neg], expected):
            for x, y in zip(c, r):
                torch.testing.assert_close(x, y, rtol=0, atol=0)
        print(
            "PASS",
            family,
            "conditional and unconditional encoder outputs (exact)",
            flush=True,
        )
        for path in paths:
            b = Native(family, path, device)
            steps = b.steps
            x = sample(b, pos, neg, steps, 4.0, 42, native(b.sampler))
            if family == "Solstice":
                ref = sol.sample(
                    sol.TorchBackend(path, device), *expected, steps, 4.0, 42, b.sampler
                )
                torch.testing.assert_close(x, ref, rtol=0, atol=0)
            else:
                ref = ns.sample_sprites(
                    b.model,
                    pos[2],
                    pos[0],
                    pos[1],
                    neg[2],
                    neg[0],
                    neg[1],
                    generator=torch.Generator().manual_seed(42),
                )
                torch.testing.assert_close(x, ref, rtol=1e-4, atol=1e-4)
                assert (ns.to_rgba_u8(ref) == rgba(x, family).numpy()).all()
            print(
                "PASS",
                family,
                path.name,
                steps,
                b.sampler,
                "reference trajectory; max abs diff",
                float((x - ref).abs().max()),
                flush=True,
            )


if __name__ == "__main__":
    main()
