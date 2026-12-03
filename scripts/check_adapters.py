"""Exercise published Solstice adapters and a known rank-one Nyx linear update."""

import os, tempfile
from pathlib import Path
import torch
from safetensors import safe_open
from safetensors.torch import save_file
from pixelart.backend import Native, merge


def main():
    sol = Path(os.environ["SOL"])
    nyx = Path(os.environ["NYX"])
    base = Native("Solstice", sol / "pytorch/r80-1202/teacher.safetensors", "cpu")
    paths = sorted(sol.glob("loras/r80-1202/*/lora.safetensors"))
    assert len(paths) == 6
    for p in paths:
        with safe_open(str(p), framework="pt") as f:
            name = next(k[:-2] for k in f.keys() if k.endswith(".A"))
            a = f.get_tensor(name + ".A").float()
            b = f.get_tensor(name + ".B").float()
            scale = float(f.metadata()["alpha"]) / a.shape[0]
        weight = base.model.get_submodule(name).weight
        orig = weight.clone()
        merge(base.model, p, 0.5)
        torch.testing.assert_close(weight, orig + (0.5 * scale) * (b @ a))
        assert not torch.equal(weight, orig)
        print("PASS Solstice", p.parent.name)
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "adapter.safetensors"
        base = Native("Nyx", nyx / "nyx-image-36m.safetensors", "cpu")
        layer = base.model.pool_mlp[0]
        w = layer.weight.clone()
        save_file(
            {
                "pool_mlp.0.A": torch.ones(1, layer.in_features),
                "pool_mlp.0.B": torch.ones(layer.out_features, 1),
            },
            str(p),
        )
        branch = Native("Nyx", nyx / "nyx-image-36m.safetensors", "cpu", [(p, 0.25)])
        torch.testing.assert_close(branch.model.pool_mlp[0].weight, w + 0.25)
        assert torch.equal(w, base.model.pool_mlp[0].weight)
        print("PASS Nyx native adapter; branch isolation and strength")


if __name__ == "__main__":
    main()
