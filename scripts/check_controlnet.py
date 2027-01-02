"""Compare the ControlNet nodes with the Solstice repository's own draw_controlnet.py: same source, prompt, seeds and
strength, for all eight nets, on Turbo and on Regular. Inpaint redraws --box; palette takes the source's own main colours;
rough reads the source as if it were a placeholder. --kinds: only these. --pairs: also two nets at once, such as edge+rough, with
two ControlNet nodes in a chain. Put a ComfyUI checkout on PYTHONPATH.

    PYTHONPATH=path/to/ComfyUI:. python scripts/check_controlnet.py --solstice path/to/solstice-62m \
        --nets path/to/solstice-62m-controlnet --source sprite.png --prompt "ship made of pink flowers, side view" \
        --checkpoints turbo.safetensors regular.safetensors --out out/

It runs draw_controlnet.compare on one side and Pixel Art ControlNet Map, ControlNet, Text Encode and Sampler on the other, and
prints how far apart the maps and the sprites are. --map-models: a folder with local copies of the three map models, named as on
Hugging Face without the owner. --cpu: fp32 on the CPU. --out: one sheet per checkpoint (source and maps, then the sprites).
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from PIL import Image

STRENGTHS = {"inpaint": 0.6, "edge": 0.6, "depth": 0.6, "segmentation": 1.2, "scribble": 1.2, "pose": 1.0, "palette": 1.2,
             "rough": 1.2}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--solstice", type=Path, required=True)
    p.add_argument("--nets", type=Path, required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--prompt", required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--box", type=int, nargs=4, default=(0, 0, 32, 13), help="inpaint's area: left, top, right, bottom")
    p.add_argument("--kinds", nargs="+", choices=STRENGTHS, default=list(STRENGTHS))
    p.add_argument("--pairs", nargs="*", default=[])
    p.add_argument("--map-models", type=Path)
    p.add_argument("--encoder", default="Solstice Prism 60M")
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--cpu", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    from comfy.cli_args import args

    args.cpu = a.cpu
    from pixelart.clip import ClipEncode, ClipLoader
    from pixelart.control_maps import MODELS, _pil, check_map
    from pixelart.controlnet_nodes import ControlNetApply, ControlNetMap
    from pixelart.nodes import Sampler, Spec, free_loaded

    sys.path[:0] = [str((a.solstice / d).resolve()) for d in ("research/controlnet", "research/factorized-diffusion", ".")]
    import controlnet as C
    import draw_controlnet as D
    import estimate as E
    import maps as M
    from transformers import AutoImageProcessor

    # The Solstice repository doesn't install torchvision, so its depth maps, and the nets, come from the Pillow processor. With
    # torchvision, as in ComfyUI, its script would pick the other one, up to 1 level of 255 away.
    E.Depth.__init__ = lambda self, name, device, make=E.Depth.__init__: pillow(make, self, name, device)

    def pillow(make, *given):
        plain = AutoImageProcessor.from_pretrained
        with patch.object(AutoImageProcessor, "from_pretrained", lambda name: plain(name, **_pil())):
            make(*given)

    device = torch.device("cpu" if a.cpu else "cuda")
    local = {k: str(a.map_models / repo.split("/")[1]) if a.map_models else "" for k, (repo, _) in MODELS.items()}
    E.MODELS.update({k: v for k, v in local.items() if v})
    with Image.open(a.source) as image:
        image = image.convert("RGBA")
    pixels = torch.from_numpy(np.asarray(image, np.float32) / 255)[None]
    source = D.G.init_from_image(image).to(device)
    clip = ClipLoader().load(a.encoder)[0]
    u8 = lambda x: np.stack([np.asarray(s.convert("RGBA")) for s in D.G.to_images(x)])  # noqa: E731

    def show(label, got, want):
        """got: a node's IMAGE. want: the same sprites as upstream writes them, uint8."""
        got = (got * 255).round().to(torch.uint8).numpy().astype(int)
        gap = np.abs(got - want.astype(int)).max(-1)
        print(f"  {label:20s} identical pixels {100 * (gap == 0).mean():6.2f}%  over 8 levels {100 * (gap > 8).mean():5.2f}%  "
              f"largest {gap.max()} of 255", flush=True)

    class Encoder:  # the nodes' own text, so that the comparison is of the image model
        def encode_many(self, prompts):
            return [tuple(x.to(device) for x in c) for c in condition[1:]]

    area = torch.zeros(1, 1, 32, 32, device=device)
    left, top, right, bottom = a.box
    area[..., top:bottom, left:right] = 1

    def upstream(kind):
        with torch.inference_mode():
            if kind == "inpaint":
                return M.inpaint(source, area)
            if kind == "palette":
                return M.palette(*M.colours_of(source, torch.tensor([16])))
            if kind == "rough":
                return M.drawing(source)
            return D.map_of(kind, image, source)

    maps = {}
    for kind in a.kinds:
        more = {"edit_mask": area[0].cpu()} if kind == "inpaint" else {}
        (maps[kind],) = ControlNetMap().build(pixels, kind, map_model=local.get(kind, ""), **more)
        gap = (check_map(kind, maps[kind]) - upstream(kind).cpu()).abs()
        print(f"map {kind:13s} largest difference {255 * float(gap.max()):.2f} of 255, {int((gap > 1e-6).any(1).sum())} pixels differ")
    for path in a.checkpoints:
        spec = Spec("Solstice", path)
        condition = ClipEncode().encode(spec, clip, a.prompt)[0]
        backend = D.G.TorchBackend(str(path), device)
        print(f"{path.stem}: {backend.steps} steps, {backend.sampler}")
        rows = [torch.cat([pixels, *[torch.cat([m, torch.ones_like(m[..., :4 - m.shape[-1]])], -1) for m in maps.values()]])]
        for name in [*a.kinds, *a.pairs]:
            *before, kind = name.split("+")
            others, model = [], spec
            for k in before:
                others.append(C.load(backend.model, a.nets / f"{k}.safetensors"))
                others[-1].map, others[-1].strength = upstream(k).expand(a.seeds, -1, -1, -1), STRENGTHS[k]
            control = C.load(backend.model, a.nets / f"{kind}.safetensors")
            more = {"area": area} if kind == "inpaint" else {}
            drawn = D.compare(backend, Encoder(), control, a.prompt, source, upstream(kind), a.seeds, 0, strength=STRENGTHS[kind], **more)
            for net in (control, *others):
                net.remove()
            with patch("folder_paths.get_full_path_or_raise", side_effect=lambda _, name: str(a.nets / name)):
                for k in (*before, kind):
                    (model,) = ControlNetApply().apply(model, f"{k}.safetensors", maps[k], STRENGTHS[k])
            draw = lambda m: Sampler().generate(m, condition, 0, 0, 4.0, 0, batch_size=a.seeds)[0]  # noqa: E731
            if len(rows) == 1:
                plain = draw(spec)
                show("no net", plain, u8(drawn["plain prompt"]))
                rows.append(plain)
            image_ = draw(model)
            show(name, image_, u8(drawn["ControlNet"]))
            rows.append(image_)
            free_loaded()
        if a.out:
            width = max(len(r) for r in rows)
            page = Image.new("RGB", (width * 132, len(rows) * 132), (24, 28, 48))
            for y, row in enumerate(rows):
                for x, s in enumerate(row):
                    s = Image.fromarray((s * 255).round().to(torch.uint8).numpy(), "RGBA").resize((128, 128), Image.Resampling.NEAREST)
                    page.paste(s, (x * 132 + 2, y * 132 + 2), s)
            a.out.mkdir(parents=True, exist_ok=True)
            page.save(a.out / f"{path.stem}.png")


if __name__ == "__main__":
    main()
