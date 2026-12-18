"""Write tests/data/head16_tiny.npz: a tiny random Solstice model and 16 px head, and the pixels the upstream code draws
with them (offline parity fixture for tests/test_head16.py).

    python scripts/head16_fixture.py --solstice path/to/solstice-62m --head-repo path/to/solstice-62m-head16-experimental

Uses the upstream model.py (Solstice repository), head16.py and sample16.py (head repository): the same steps as
sample16.main, on the CPU in fp32. The starting noise is drawn as sample16.py draws it: eps16 then z from one
generator; the 32 px sprite starts from eps32 = up(eps16) / 2 + z.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "head16_tiny.npz"
TINY = dict(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=32, outer_blocks=1, core_blocks=1, outer_dim=32,
            core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32, stem=16, pred="x0",
            self_cond=True, pix_blocks=1, pix_heads=2, pix_hidden=16, core_loops=2, dec_loops=2)
SEED, STEPS = 4, 6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solstice", required=True)
    p.add_argument("--head-repo", required=True)
    a = p.parse_args()
    sys.path[:0] = [str(Path(x).resolve()) for x in (a.solstice, a.head_repo)]
    import sample16 as C
    from head16 import Head16, block_noise
    from model import SolsticeGenerator

    torch.manual_seed(0)
    trunk = SolsticeGenerator(**TINY).eval()
    model = Head16(trunk, 16, 1).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for prm in model.parameters():   # trunk and head: no zero-initialised layers, so every path matters
            prm.copy_(torch.randn(prm.shape, generator=g) * 0.1)
        model.trunk.out_conv.weight.mul_(10)   # sprites with both clear and opaque pixels
        model.out.weight.mul_(5)
        model.trunk.out_conv.bias[3] -= 1.5   # the tiny model leans opaque: centre alpha so both kinds of pixel occur
        for prm in model.parameters():   # stored as float16: the fixture holds exactly the weights it ran with
            prm.copy_(prm.half().float())
    tokens = torch.randn(2, 8, 16, generator=g).half().float()
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, :5] = True
    mask[1, :1] = True
    pool = torch.randn(2, 16, generator=g).half().float()
    cond, unc = (tokens[:1], mask[:1], pool[:1]), (tokens[1:], mask[1:], pool[1:])
    device = torch.device("cpu")

    gen = torch.Generator(device=device).manual_seed(SEED)   # as sample16.main
    e16 = torch.randn((1, 4, 16, 16), generator=gen, device=device)
    z = block_noise((1, 4, 16, 16), device, gen)
    e32 = F.interpolate(e16, scale_factor=2, mode="nearest") / 2 + z

    def head_fn(x, t, pool, tok, mask, sc=None):
        return model(x, t, pool, tok, mask, sc=sc, z=z if len(x) == len(z) else torch.cat([z, z]))

    with torch.inference_mode():
        trunk_fn = lambda x, t, pool, tok, mask, sc=None: model.trunk(x, t, pool, tok, mask, sc=sc)  # noqa: E731
        s32 = C.to_u8(C.heun(trunk_fn, e32, cond, unc, 4.0, STEPS))[0]
        raw = C.to_u8(C.heun(head_fn, e16, cond, unc, 4.0, STEPS))[0]
    final = C.merge_near(raw, 8.0)
    arrays = {"seed": np.array(SEED), "steps": np.array(STEPS), "final": final, "raw": raw, "s32": s32}
    arrays.update({f"cond{i}": v.numpy() for i, v in enumerate(cond)})
    arrays.update({f"unc{i}": v.numpy() for i, v in enumerate(unc)})
    for k, v in model.state_dict().items():
        arrays[("trunk/" + k[6:]) if k.startswith("trunk.") else ("head/" + k)] = v.half().numpy()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **arrays)
    alpha = raw[..., 3] > 0
    print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes; opaque {alpha.mean():.2f}, "
          f"{len(np.unique(raw[alpha][:, :3], axis=0))} raw colours, {len(np.unique(final[alpha][:, :3], axis=0))} "
          "merged", flush=True)


if __name__ == "__main__":
    main()
