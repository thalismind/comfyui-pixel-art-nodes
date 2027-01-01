"""Pixel Art Head Loader and Head Sampler (heads.py, head_nodes.py). Put a ComfyUI checkout on PYTHONPATH.

The offline tests use a tiny random Solstice model and head. HeadFixtureTests compares the cascade with pixels drawn by
the head repository's own cascade64.py code on that tiny model (tests/data/head64_tiny.npz, made by
scripts/head64_fixture.py). Head64ReferenceTests runs the real d62-1224 Regular model and 64 px head through the nodes
and through cascade64.py on the CPU and needs SOLSTICE_REPO (a Solstice 62M clone with the d62-1224 teacher) and
HEAD64_REPO (a clone of the head repository); it is skipped without them.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from safetensors.torch import save_file
from comfy.cli_args import args

args.cpu = True
from pixelart import heads  # noqa: E402
from pixelart.head_nodes import BUILTIN, HeadLoader, HeadSampler, hub_path  # noqa: E402
from pixelart.nodes import Adapter, Sampler, Spec  # noqa: E402
from pixelart.solstice import SolsticeGenerator  # noqa: E402

DATA = Path(__file__).with_name("data")

# The tiny model the fixture was drawn with (scripts/head64_fixture.py builds the same one from the upstream code).
TINY = dict(text_dim=16, pool_dim=16, text_tokens=8, cond_dim=32, outer_blocks=1, core_blocks=1, outer_dim=32,
            core_dim=32, outer_heads=2, core_heads=2, outer_hidden=32, core_hidden=32, stem=16, pred="x0",
            self_cond=True, pix_blocks=1, pix_heads=2, pix_hidden=16, core_loops=2, dec_loops=2)


def tiny_trunk():
    return SolsticeGenerator(**TINY).eval()


def tiny_head_state(width=16, blocks=1, seed=1):
    trunk = tiny_trunk()
    head = heads.Head64(trunk, width, blocks)
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(v.shape, generator=g) * 0.1 for k, v in head.state_dict().items() if not k.startswith("trunk.")}


def save_head(path, state, kind="head64", release="d62-1211"):
    meta = {"model_kind": kind} if kind else {}
    if release:
        meta["modelspec.architecture"] = f"solstice-{release}/{kind}"
    save_file(state, str(path), metadata=meta)


class HeadFileTests(unittest.TestCase):
    def test_kind_dispatch_and_errors(self):
        state = tiny_head_state()
        with tempfile.TemporaryDirectory() as d:
            good, none, ckpt, unknown = (Path(d) / f"{n}.safetensors" for n in ("good", "none", "ckpt", "unknown"))
            save_head(good, state)
            save_head(none, state, kind=None)
            save_file(state, str(ckpt), metadata={"model_kind": "teacher"})
            save_head(unknown, state, kind="head96")
            self.assertEqual(heads.head_kind(good)[0], "head64")
            for path, words in ((none, "no model_kind"), (ckpt, "'teacher'"), (unknown, "'head96'")):
                with self.subTest(path=path.name), self.assertRaises(ValueError) as e:
                    heads.head_kind(path)
                self.assertIn(words, str(e.exception))
            # same kind, another width and block count (a retrained head): read from the tensors
            wide = Path(d) / "wide.safetensors"
            save_head(wide, tiny_head_state(width=24, blocks=2))
            head, kind, _ = heads.load_head(tiny_trunk(), wide)
            self.assertEqual((kind, head.stem.out_channels, len(head.enc)), ("head64", 24, 2))
            with self.assertRaises(ValueError):  # trained on another release
                heads.load_head(tiny_trunk(), good, {"checkpoint": "l62-1204"})
            broken = dict(state)
            broken.pop("out.weight")
            save_head(good, broken)
            with self.assertRaises(ValueError):
                heads.load_head(tiny_trunk(), good)

    def test_hub_path(self):
        with tempfile.TemporaryDirectory() as d, patch("folder_paths.get_folder_paths", return_value=[d]):
            p = hub_path(heads.HUB_REVISION, heads.HUB_FILE)
            self.assertEqual(p, Path(d) / "solstice-62m-head64-experimental" / heads.HUB_REVISION / heads.HUB_FILE)
            for rev, name in (("", heads.HUB_FILE), ("a/b", heads.HUB_FILE), ("main", "../x.safetensors"),
                              ("main", "/x.safetensors"), ("main", "head64.bin")):
                with self.subTest(rev=rev, name=name), self.assertRaises(ValueError):
                    hub_path(rev, name)


class LoaderTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        d = Path(self.dir.name)
        self.trunk = d / "teacher.safetensors"
        save_file({"x": torch.zeros(1)}, str(self.trunk), metadata={"checkpoint": "d62-1211"})
        self.turbo = d / "student.safetensors"
        save_file({"x": torch.zeros(1)}, str(self.turbo), metadata={"guidance_distilled": "true"})
        self.other = d / "l62.safetensors"
        save_file({"x": torch.zeros(1)}, str(self.other), metadata={"checkpoint": "l62-1204"})
        self.head = d / "head.safetensors"
        save_head(self.head, tiny_head_state())

    def tearDown(self):
        self.dir.cleanup()

    def load(self, model, name="mine.safetensors", **kw):
        with patch("folder_paths.get_full_path_or_raise", return_value=str(self.head)):
            return HeadLoader().load(model, name, **kw)[0]

    def test_attach_and_stack_with_loras(self):
        base = Spec("Solstice", self.trunk)
        headed = self.load(base)
        self.assertEqual(headed.head, (self.head, "head64"))
        self.assertIsNone(base.head)
        with patch("folder_paths.get_full_path_or_raise", return_value="lora.safetensors"):
            after = Adapter().apply(headed, "x", 0.5)[0]       # LoRA after the head keeps it
            before = Adapter().apply(base, "x", 0.5)[0]        # LoRA before the head
        self.assertEqual(after.head, headed.head)
        self.assertEqual(self.load(before).adapters, after.adapters)
        with self.assertRaises(ValueError):
            self.load(headed)                                  # one head at a time

    def test_refusals(self):
        for model in (Spec("Nyx", self.trunk), Spec("Solstice", Path("fp32.onnx")), Spec("Solstice", self.turbo),
                      Spec("Solstice", self.other)):
            with self.subTest(model=model.path.name, family=model.family), self.assertRaises(ValueError):
                self.load(model)

    def test_builtin_downloads_pinned_revision(self):
        with tempfile.TemporaryDirectory() as root, patch("folder_paths.get_folder_paths", return_value=[root]), \
                patch("pixelart.download.download") as download, patch("comfy.utils.ProgressBar"):
            def fake(repo, revision, filename, dest, progress, check):
                Path(dest).parent.mkdir(parents=True)
                Path(dest).write_bytes(self.head.read_bytes())
                return Path(dest)

            download.side_effect = fake
            spec = HeadLoader().load(Spec("Solstice", self.trunk), BUILTIN)[0]
            repo, revision, filename, dest = download.call_args.args[:4]
            self.assertEqual((repo, revision, filename), (heads.HUB_REPO, heads.HUB_REVISION, heads.HUB_FILE))
            self.assertEqual(spec.head, (dest, "head64"))
            HeadLoader().load(Spec("Solstice", self.trunk), BUILTIN)   # present: no second download
            self.assertEqual(download.call_count, 1)
            HeadLoader().load(Spec("Solstice", self.trunk), BUILTIN, hub_revision="abc123")
            self.assertEqual(download.call_args.args[1], "abc123")
            self.assertIn("abc123", str(download.call_args.args[3]))

    def test_builtin_64_and_the_model_release(self):
        """Workflows saved with the d62-1211 head keep it; a head and model that do not match say what to set."""
        new = Path(self.dir.name) / "d62-1224.safetensors"
        save_file({"x": torch.zeros(1)}, str(new), metadata={"checkpoint": "d62-1224"})
        new_head = Path(self.dir.name) / "head-1224.safetensors"
        save_head(new_head, tiny_head_state(), release="d62-1224")
        files = {heads.HUB_REVISION: new_head, heads.HUB_REVISION_1211: self.head}
        old_model, new_model = Spec("Solstice", self.trunk), Spec("Solstice", new)
        with patch.object(HeadLoader, "fetch", side_effect=lambda revision, *_: files[revision]):
            load = HeadLoader().load
            self.assertEqual(load(new_model, BUILTIN)[0].head, (new_head, "head64"))
            self.assertEqual(load(new_model, BUILTIN, "", "")[0].head, (new_head, "head64"))
            self.assertEqual(load(old_model, BUILTIN, heads.HUB_FILE, heads.HUB_REVISION_1211)[0].head,
                             (self.head, "head64"))
            with self.assertRaisesRegex(ValueError, f"set hub_revision to {heads.HUB_REVISION_1211}"):
                load(old_model, BUILTIN)
            with self.assertRaisesRegex(ValueError, "clear hub_revision"):
                load(new_model, BUILTIN, heads.HUB_FILE, heads.HUB_REVISION_1211)

    def test_plain_samplers_refuse_a_headed_model(self):
        headed = self.load(Spec("Solstice", self.trunk))
        cond = ("Solstice", (torch.zeros(1),), (torch.zeros(1),))
        with self.assertRaises(ValueError) as e:
            Sampler().generate(headed, cond, 0, 1, 1.0, 0)
        self.assertIn("Head Sampler", str(e.exception))


class TinyBackend:
    def __init__(self, trunk):
        self.model, self.device, self.use_bf16, self.guided = trunk, torch.device("cpu"), False, False


def randomize(module, seed):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.1)
    return module


class HeadFixtureTests(unittest.TestCase):
    """The cascade against pixels drawn by cascade64.py's own functions (scripts/head64_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        f = np.load(DATA / "head64_tiny.npz")
        cls.f = f
        trunk = tiny_trunk()
        prefix = "trunk/"
        trunk.load_state_dict({k[len(prefix):]: torch.from_numpy(f[k]).float() for k in f.files if k.startswith(prefix)})
        state = {k[5:]: torch.from_numpy(f[k]).float() for k in f.files if k.startswith("head/")}
        cls.head = heads.Head64.build(trunk, state).eval()
        cls.cond = tuple(torch.from_numpy(f[f"cond{i}"]) for i in range(3))
        cls.unc = tuple(torch.from_numpy(f[f"unc{i}"]) for i in range(3))
        cls.trunk = trunk

    def run_node(self, image=None, snap="merge", anchor_until=0.25):
        model = Spec("Solstice", Path("tiny.safetensors"), head=(Path("head.safetensors"), "head64"))
        cond = ("Solstice", self.cond, self.unc)   # (tokens, mask, pool), as cascade64 and the pack's encoders
        with patch("pixelart.head_nodes.head_backend", return_value=(TinyBackend(self.trunk), self.head)), \
                patch("comfy.utils.ProgressBar"):
            return HeadSampler().generate(model, cond, int(self.f["seed"]), int(self.f["steps"]), 3.0, 4.0,
                                          anchor_until, snap, 1, image=image)

    def assertPixels(self, got, want):
        """uint8 RGBA from float images against the fixture. CPU kernels differ between machines (CI runners with
        other SIMD paths moved up to ~0.2% of values by up to 42 levels through 30 sampler steps), so this allows a
        few outliers but no drift: under 0.5% of values more than 2 levels off and a mean error under 0.5 levels."""
        got = (got[0].numpy() * 255).round().astype(int)
        want = want.astype(int)
        self.assertEqual(got.shape, want.shape)
        diff = np.abs(got - want)
        self.assertTrue((diff > 2).mean() < 0.005 and diff.mean() < 0.5,
                        f"max {diff.max()}, {(diff > 2).sum()} values > 2, mean {diff.mean():.3f}")

    def test_prompt(self):
        rgba, transparency, s32 = self.run_node()
        self.assertEqual(tuple(rgba.shape), (1, 64, 64, 4))
        self.assertEqual(tuple(s32.shape), (1, 32, 32, 4))
        self.assertTrue(torch.equal(transparency, 1 - rgba[..., 3]))
        self.assertPixels(s32, self.f["s32"])
        # The merge clean-up picks between near-tied colours, so a 1-level CPU-kernel difference in the raw output can
        # flip a whole merged colour (CI: max 11 on 60 values). Check the wiring instead: the node's merge output is
        # exactly clean_up(merge) of its own raw output; raw-vs-fixture is test_raw_and_palette, and clean_merge itself
        # is pinned exactly by test_merge_clean_up.
        raw = (self.run_node(snap="none")[0][0].numpy() * 255).round().astype(np.uint8)
        want = heads.clean_up(raw, None, "merge")
        np.testing.assert_array_equal((rgba[0].numpy() * 255).round().astype(np.uint8), want)
        self.assertTrue(0 < self.f["final"][..., 3].mean() < 255, "the fixture has both clear and opaque pixels")

    def test_raw_and_palette(self):
        self.assertPixels(self.run_node(snap="none")[0], self.f["raw"])
        self.assertPixels(self.run_node(snap="palette")[0], self.f["palette"])

    def test_merge_clean_up(self):
        """cascade64.clean_merge (merge at radius 8, then despeckle) on a speckled sprite, exactly."""
        np.testing.assert_array_equal(heads.clean_up(self.f["speckle"], None, "merge"), self.f["speckle_merge"])

    def test_saved_switch_values(self):
        """Workflows saved while palette_snap was an on/off switch: true runs merge, false runs none."""
        from pixelart.head_nodes import snap_mode

        self.assertEqual((snap_mode(True), snap_mode(False), snap_mode("palette")), ("merge", "none", "palette"))
        self.assertIs(HeadSampler.VALIDATE_INPUTS(True), True)
        self.assertIs(HeadSampler.VALIDATE_INPUTS("merge"), True)
        self.assertIsInstance(HeadSampler.VALIDATE_INPUTS("flat"), str)
        self.assertTrue(torch.equal(self.run_node(snap=True)[0], self.run_node()[0]))
        source = (Path(__file__).resolve().parents[1] / "web" / "migrate.js").read_text()
        from test_workflows import widgets

        slot = int(__import__("re").search(r"type: 'PixelArtHeadSampler', slot: (\d+)", source).group(1))
        self.assertEqual([w for w, _ in widgets(HeadSampler)][slot], "palette_snap")

    def test_upscale(self):
        init = torch.from_numpy(self.f["init32"]).float()[None] / 255
        rgba, _, s32 = self.run_node(image=init)
        self.assertTrue(torch.equal(s32, init))
        self.assertPixels(rgba, self.f["init_final"])
        s32_rgb = self.run_node(image=init[..., :3])[2]   # RGB without a mask: every pixel opaque
        self.assertTrue(torch.equal(s32_rgb[..., 3], torch.ones_like(s32_rgb[..., 3])))

    def test_batch_of_sprites_uses_seed_plus_i(self):
        init = torch.from_numpy(self.f["init32"]).float()[None] / 255
        two = self.run_node(image=init.repeat(2, 1, 1, 1))[0]
        self.assertEqual(tuple(two.shape), (2, 64, 64, 4))
        self.assertPixels(two[:1], self.f["init_final"])

    def test_snap_uses_sprite_palette(self):
        rgba, _, s32 = self.run_node(snap="palette")
        px = (rgba[0].numpy() * 255).round().astype(np.uint8)
        pal = heads.sprite_palette((s32[0].numpy() * 255).round().astype(np.uint8))
        opaque = px[..., 3] > 127
        self.assertTrue(set(map(tuple, px[opaque][:, :3])) <= set(map(tuple, pal)))


def _reference_env():
    sol, head = os.environ.get("SOLSTICE_REPO"), os.environ.get("HEAD64_REPO")
    if not sol or not head:
        return None
    return Path(sol), Path(head)


@unittest.skipUnless(_reference_env(), "set SOLSTICE_REPO and HEAD64_REPO to run against cascade64.py")
class Head64ReferenceTests(unittest.TestCase):
    """The nodes with the real d62-1224 Regular model and 64 px head against cascade64.py, on the CPU in fp32.

    Synthetic conditioning (fixed random tokens) stands in for the text encoder, which the pack's other parity checks
    cover; HEAD64_PROMPT=1 also runs cascade64.py itself from the command line with a real prompt."""

    STEPS = 30

    @classmethod
    def setUpClass(cls):
        sol, head = _reference_env()
        sys.path[:0] = [str(sol), str(head)]
        import cascade64 as C
        import generate as G
        from head64 import Head64

        cls.C, cls.G, cls.Head64 = C, G, Head64
        cls.sol, cls.head_repo = sol, head
        cls.teacher = sol / "pytorch/d62-1224/teacher.safetensors"
        cls.head_file = head / "head64.safetensors"
        g = torch.Generator().manual_seed(7)
        tokens = torch.randn(2, 64, 2304, generator=g)
        mask = torch.zeros(2, 64, dtype=torch.bool)
        mask[0, :12] = True
        mask[1, :1] = True
        pool = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        cls.cond = (tokens[:1], mask[:1], pool[:1])
        cls.unc = (tokens[1:], mask[1:], pool[1:])

    def reference(self, seed, init32=None, lora=None, snap="merge", anchor_until=0.25):
        """cascade64.main's sampling, line for line, on the CPU."""
        C, G = self.C, self.G
        from safetensors.torch import load_file

        device = torch.device("cpu")
        backend = G.TorchBackend(self.teacher, device)
        if lora:
            G.merge_lora(backend.model, lora, 1.0)
        model = self.Head64(backend.model, 128, 4)
        model.load_state_dict(load_file(str(self.head_file)), strict=False)
        model = model.to(device).eval()
        noise = torch.randn((1, 4, 64, 64), generator=torch.Generator(device=device).manual_seed(seed), device=device)
        with torch.inference_mode():
            if init32 is None:
                trunk = lambda x, t, pool, tok, mask, sc=None: model.trunk(x, t, pool, tok, mask, sc=sc)  # noqa: E731
                s32 = C.to_u8(C.heun(trunk, torch.nn.functional.avg_pool2d(noise, 2) * 2, self.cond, self.unc, 4.0,
                                     self.STEPS))[0]
            else:
                s32 = init32
            x = C.heun(model, noise.clone(), self.cond, self.unc, 3.0, self.STEPS, anchor=C.to_x0(s32[None], device),
                       anchor_until=anchor_until)
        raw = C.to_u8(x)[0]
        final = raw if snap == "none" else C.snap(raw, C.sprite_palette(s32)) if snap == "palette" else C.clean_merge(raw)
        return final, s32

    def node(self, seed, image=None, adapters=(), snap="merge", anchor_until=0.25, keep=False):
        spec = Spec("Solstice", self.teacher, adapters=adapters)
        with patch("folder_paths.get_full_path_or_raise", return_value=str(self.head_file)):
            spec = HeadLoader().load(spec, "head64.safetensors")[0]
        cond = ("Solstice", self.cond, self.unc)
        with patch("comfy.utils.ProgressBar"):
            rgba, _, s32 = HeadSampler().generate(spec, cond, seed, self.STEPS, 3.0, 4.0, anchor_until, snap, 0,
                                                  image=image)
        u8 = lambda t: (t[0].numpy() * 255).round().astype(np.uint8)  # noqa: E731
        return (u8(rgba), u8(s32), spec) if keep else (u8(rgba), u8(s32))

    def test_prompt_exact(self):
        for seed in (3, 11):
            with self.subTest(seed=seed):
                want, want32 = self.reference(seed)
                got, got32 = self.node(seed)
                np.testing.assert_array_equal(got32, want32)
                np.testing.assert_array_equal(got, want)

    def test_snap_modes_and_anchor_exact(self):
        for snap in ("none", "palette"):
            with self.subTest(snap=snap):
                want, _ = self.reference(5, snap=snap, anchor_until=0.5)
                got, _ = self.node(5, snap=snap, anchor_until=0.5)
                np.testing.assert_array_equal(got, want)

    def test_upscale_exact(self):
        _, init = self.reference(3)   # a 32 px sprite from another seed, upscaled from seed 2's noise
        want, _ = self.reference(2, init32=init)
        got, got32 = self.node(2, image=torch.from_numpy(init).float()[None] / 255)
        np.testing.assert_array_equal(got32, init)
        np.testing.assert_array_equal(got, want)

    def test_lora_under_the_head(self):
        """A LoRA (Pixel Art LoRA before or after the Head Loader) is merged into the frozen model the head wraps."""
        lora = Path(os.environ.get("SOLSTICE_LORA", self.sol / "loras/d62-1224/ghost/lora.safetensors"))
        if not lora.exists():
            self.skipTest("set SOLSTICE_LORA to a d62-1224 LoRA file (e.g. spectral.safetensors)")
        want, _ = self.reference(3, lora=lora)
        got, _, spec = self.node(3, adapters=((str(lora), 1.0),), keep=True)
        native, head = next(iter(spec.loaded.values()))
        self.assertIs(head.trunk, native.model)
        plain = self.G.TorchBackend(self.teacher, torch.device("cpu")).model
        name = "bottleneck.0.self_attn.qkv.weight"
        self.assertFalse(torch.equal(head.trunk.state_dict()[name], plain.state_dict()[name]), "the LoRA is merged")
        # generate.merge_lora and the pack's merge round differently; the pixels agree almost everywhere
        self.assertLess((got != want).any(-1).mean(), 0.02)

    @unittest.skipUnless(os.environ.get("HEAD64_PROMPT"), "set HEAD64_PROMPT=1 to run cascade64.py with a prompt")
    def test_cascade64_command_line(self):
        """cascade64.py itself (T5Gemma-2b on the CPU) against Text Encode -> Head Loader -> Head Sampler."""
        import subprocess
        from PIL import Image

        from pixelart.nodes import Encode

        prompt = "red potion bottle with a cork, front view"
        with tempfile.TemporaryDirectory() as d:
            out, out32 = Path(d) / "c64.png", Path(d) / "c32.png"
            subprocess.run([sys.executable, str(self.head_repo / "cascade64.py"), "--solstice", str(self.sol),
                            "--prompt", prompt, "--seed", "11", "--output", str(out), "--save-32", str(out32),
                            "--device", "cpu"], check=True, timeout=1800)
            want = np.asarray(Image.open(out))
            want32 = np.asarray(Image.open(out32))
        with patch("comfy.model_management.text_encoder_device", return_value=torch.device("cpu")):
            cond = Encode().encode(Spec("Solstice", self.teacher), prompt)[0]
        spec = Spec("Solstice", self.teacher)
        with patch("folder_paths.get_full_path_or_raise", return_value=str(self.head_file)):
            spec = HeadLoader().load(spec, "head64.safetensors")[0]
        with patch("comfy.utils.ProgressBar"):
            rgba, _, s32 = HeadSampler().generate(spec, cond, 11, 30, 3.0, 4.0, 0.25, "merge", 0)
        np.testing.assert_array_equal((s32[0].numpy() * 255).round().astype(np.uint8), want32)
        np.testing.assert_array_equal((rgba[0].numpy() * 255).round().astype(np.uint8), want)
        lora = Path(os.environ.get("SOLSTICE_LORA", self.sol / "loras/d62-1224/ghost/lora.safetensors"))
        if lora.exists():   # the LoRA's trigger changes the sprite in both stages
            with patch("comfy.model_management.text_encoder_device", return_value=torch.device("cpu")):
                cond = Encode().encode(Spec("Solstice", self.teacher), "spectral style, " + prompt)[0]
            ghost = Spec("Solstice", self.teacher, adapters=((str(lora), 1.0),))
            with patch("folder_paths.get_full_path_or_raise", return_value=str(self.head_file)):
                ghost = HeadLoader().load(ghost, "head64.safetensors")[0]
            with patch("comfy.utils.ProgressBar"):
                g64, _, g32 = HeadSampler().generate(ghost, cond, 11, 30, 3.0, 4.0, 0.25, "merge", 0)
            self.assertGreater((g64 != rgba).any(-1).float().mean().item(), 0.05)
            save = os.environ.get("HEAD64_SAVE")   # a folder to keep the sprites in, to look at them
            for name, img in (("ghost64.png", g64), ("ghost32.png", g32), ("potion64.png", rgba)) if save else ():
                Path(save).mkdir(parents=True, exist_ok=True)
                Image.fromarray((img[0].numpy() * 255).round().astype(np.uint8), "RGBA").save(Path(save) / name)


if __name__ == "__main__":
    unittest.main()
