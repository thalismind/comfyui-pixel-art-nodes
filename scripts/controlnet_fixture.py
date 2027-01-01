"""Write tests/data/controlnet_tiny.npz: maps and a tiny random ControlNet's output, both from the upstream code (offline
parity fixture for tests/test_controlnet.py).

    python scripts/controlnet_fixture.py --solstice path/to/solstice-62m

Uses research/controlnet of the Solstice repository on the CPU in fp32: maps.py for the maps, and controlnet.py, joined to
model.py by its hooks, for the model's output.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "controlnet_tiny.npz"
TINY = dict(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=32, outer_blocks=1, core_blocks=1, outer_dim=32,
            core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32, stem=16, pred="x0",
            self_cond=True, pix_blocks=1, pix_heads=2, pix_hidden=16, core_loops=2, dec_loops=2)
STRENGTH = 0.7


def sprites(g):
    """Two blocky random shapes in a few colours, RGBA uint8."""
    coarse = torch.rand(2, 4, 8, 8, generator=g)
    coarse[:, 3, 0] = 0  # some of the edge stays clear
    big = coarse.repeat_interleave(4, 2).repeat_interleave(4, 3)
    alpha = big[:, 3:] > 0.35
    rgb = (big[:, :3] * 4).floor() / 4 * alpha
    return (torch.cat([rgb, alpha], 1) * 255).round().to(torch.uint8).permute(0, 2, 3, 1)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solstice", type=Path, required=True)
    a = p.parse_args()
    sys.path[:0] = [str((a.solstice / d).resolve()) for d in ("research/controlnet", ".")]
    import controlnet as C
    import maps as M
    from PIL import Image
    from model import SolsticeGenerator

    g = torch.Generator().manual_seed(1)
    source = sprites(g)
    x0 = torch.cat([C.G.init_from_image(Image.fromarray(s.numpy())) for s in source])
    joints = torch.cat([torch.rand(2, 15, 2, generator=g) * 32, torch.randint(0, 3, (2, 15, 1), generator=g) / 2], -1)
    regions = torch.randint(0, 9, (2, 32, 32), generator=g)
    arrays = {"source": source, "edge": M.edge(x0), "scribble": M.scribble(x0), "joints": joints, "pose": M.draw_pose(joints),
              "regions": regions, "segmentation": M.region_colours(regions), "strength": torch.tensor(STRENGTH)}

    inputs = {"x": torch.randn(2, 4, 32, 32, generator=g), "t": torch.tensor([0.6, 0.6]), "pool": torch.randn(2, 16, generator=g),
              "tokens": torch.randn(2, 8, 16, generator=g), "mask": torch.rand(2, 8, generator=g) > 0.3,
              "sc": torch.randn(2, 4, 32, 32, generator=g)}
    arrays.update({f"in/{k}": v for k, v in inputs.items()})
    model = SolsticeGenerator(**TINY, guidance=True).eval()
    control = C.attach(model)
    with torch.inference_mode():
        for prm in [*model.parameters(), *control.branch.parameters()]:  # no zero layers, so every path matters
            prm.copy_((torch.randn(prm.shape, generator=g) * 0.1).half().float())
        arrays["plain"] = model(**inputs, w=torch.full((2,), 4.0))
        control.map, control.strength = arrays["edge"], STRENGTH
        arrays["drawn"] = model(**inputs, w=torch.full((2,), 4.0))
    arrays.update({f"model/{k}": v.half() for k, v in model.state_dict().items()})
    arrays.update({f"branch/{k}": v.half() for k, v in control.branch.state_dict().items()})
    np.savez_compressed(OUT, **{k: v.numpy() for k, v in arrays.items()})
    print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes; the net changes the output by up to "
          f"{float((arrays['drawn'] - arrays['plain']).abs().max()):.3f}")


if __name__ == "__main__":
    main()
