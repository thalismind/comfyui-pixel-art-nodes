"""Write tests/data/head64_tiny.npz: a tiny random Solstice model and 64 px head, and the pixels the head repository's
own cascade64.py functions draw with them (offline parity fixture for tests/test_heads.py).

    python scripts/head64_fixture.py --solstice path/to/solstice-62m --head-repo path/to/solstice-62m-head64-experimental

Uses the upstream model.py (Solstice repository), head64.py and cascade64.py (head repository): the same steps as
cascade64.main, on the CPU in fp32.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "head64_tiny.npz"
TINY = dict(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=32, outer_blocks=1, core_blocks=1, outer_dim=32,
            core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32, stem=16, pred="x0",
            self_cond=True, pix_blocks=1, pix_heads=2, pix_hidden=16, core_loops=2, dec_loops=2)
SEED, STEPS = 4, 6


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solstice", required=True)
    p.add_argument("--head-repo", required=True)
    a = p.parse_args()
    sys.path[:0] = [str(Path(a.solstice).resolve()), str(Path(a.head_repo).resolve())]
    import cascade64 as C
    from head64 import Head64
    from model import SolsticeGenerator

    torch.manual_seed(0)
    trunk = SolsticeGenerator(**TINY).eval()
    model = Head64(trunk, 16, 1).eval()
    g = torch.Generator().manual_seed(1)
    with torch.no_grad():
        for prm in model.parameters():   # trunk and head: no zero-initialised layers, so every path matters
            prm.copy_(torch.randn(prm.shape, generator=g) * 0.1)
        model.trunk.out_conv.weight.mul_(10)   # sprites with both clear and opaque pixels
        model.out.weight.mul_(5)
        for prm in model.parameters():   # stored as float16: the fixture holds exactly the weights it ran with
            prm.copy_(prm.half().float())
    tokens = torch.randn(2, 8, 16, generator=g).half().float()
    mask = torch.zeros(2, 8, dtype=torch.bool)
    mask[0, :5] = True
    mask[1, :1] = True
    pool = torch.randn(2, 16, generator=g).half().float()
    cond, unc = (tokens[:1], mask[:1], pool[:1]), (tokens[1:], mask[1:], pool[1:])
    device = torch.device("cpu")

    def run(seed, init32=None, snap="merge"):
        noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device=device).manual_seed(seed), device=device)
        with torch.inference_mode():
            if init32 is None:
                fn = lambda x, t, pool, tok, mask, sc=None: model.trunk(x, t, pool, tok, mask, sc=sc)  # noqa: E731
                s32 = C.to_u8(C.heun(fn, F.avg_pool2d(noise, 2) * 2, cond, unc, 4.0, STEPS))[0]
            else:
                s32 = init32
            x = C.heun(model, noise.clone(), cond, unc, 3.0, STEPS, anchor=C.to_x0(s32[None], device),
                       anchor_until=0.25)
        raw = C.to_u8(x)[0]
        # as cascade64.main --snap
        final = raw if snap == "none" else C.snap(raw, C.sprite_palette(s32)) if snap == "palette" else C.clean_merge(raw)
        return final, s32

    final, s32 = run(SEED)
    palette, _ = run(SEED, snap="palette")
    raw, _ = run(SEED, snap="none")
    init32 = np.zeros((32, 32, 4), np.uint8)   # a hand-made sprite: a two-colour disc with a dark outline
    yy, xx = np.mgrid[:32, :32]
    r = np.hypot(yy - 15.5, xx - 15.5)
    init32[r < 11] = (30, 20, 40, 255)
    init32[r < 10] = (200, 60, 50, 255)
    init32[(r < 6) & (yy < 14)] = (240, 180, 90, 255)
    init_final, _ = run(SEED, init32=init32)
    arrays = {"seed": np.array(SEED), "steps": np.array(STEPS), "final": final, "palette": palette, "raw": raw,
              "s32": s32, "init32": init32, "init_final": init_final}
    arrays.update({f"cond{i}": v.numpy() for i, v in enumerate(cond)})
    arrays.update({f"unc{i}": v.numpy() for i, v in enumerate(unc)})
    for k, v in model.state_dict().items():
        arrays[("trunk/" + k[6:]) if k.startswith("trunk.") else ("head/" + k)] = v.half().numpy()
    # The tiny model's output is too noisy for the despeckle to act, so its clean-up also gets a speckled sprite:
    # flat bands with near-duplicate shades, lone pixels, a transparent corner (cascade64.clean_merge's output).
    g2 = np.random.default_rng(5)
    speckle = np.zeros((64, 64, 4), np.uint8)
    speckle[..., 3] = 255
    bands = np.array([(40, 90, 160), (200, 60, 50), (240, 220, 120), (20, 20, 30)])[np.arange(64) // 16]
    speckle[..., :3] = bands[:, None, :]
    speckle[..., :3] = np.clip(speckle[..., :3].astype(int) + g2.integers(-4, 5, (64, 64, 3)), 0, 255)
    lone = g2.random((64, 64)) < 0.06
    speckle[lone, :3] = g2.integers(0, 256, (lone.sum(), 3))
    speckle[:10, :10] = 0
    arrays["speckle"], arrays["speckle_merge"] = speckle, C.clean_merge(speckle)
    assert not (arrays["speckle_merge"] == C.merge_near(speckle, 8.0)).all(), "the despeckle must act on it"
    OUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(OUT, **arrays)
    alpha = final[..., 3] > 0
    print(f"wrote {OUT.name}: {OUT.stat().st_size} bytes; opaque {alpha.mean():.2f}, "
          f"{len(np.unique(final[alpha][:, :3], axis=0))} colours", flush=True)


if __name__ == "__main__":
    main()
