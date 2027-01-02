"""The 16 px head (heads.Head16, heads.sample16, Pixel Art 16 px Head Sampler). Put a ComfyUI checkout on PYTHONPATH.

The offline tests use a tiny random Solstice model and 16 px head. Head16FixtureTests compares the node with pixels drawn
by the head repository's own head16.py and sample16.py on that tiny model (tests/data/head16_tiny.npz, made by
scripts/head16_fixture.py). Head16ReferenceTests runs the real d62-1224 Regular model and 16 px head through the node and
through sample16.py's functions on the CPU and needs SOLSTICE_REPO (a Solstice 62M clone with the d62-1224 teacher) and
HEAD16_REPO (a clone of ThalisAI/solstice-62m-head16); it is skipped without them.
"""

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
import torch.nn.functional as F
from comfy.cli_args import args

args.cpu = True
from pixelart import heads  # noqa: E402
from pixelart.head_nodes import (BUILTIN, BUILTIN16, BUILTIN16_ATLAS, Head16Sampler, HeadLoader,  # noqa: E402
                                 HeadSampler, builtin_source, hub_path)
from pixelart.nodes import Spec  # noqa: E402
from test_heads import TinyBackend, save_head, tiny_trunk  # noqa: E402

DATA = Path(__file__).with_name("data")


def tiny_head16_state(width=16, blocks=1, seed=1):
    head = heads.Head16(tiny_trunk(), width, blocks)
    g = torch.Generator().manual_seed(seed)
    return {k: torch.randn(v.shape, generator=g) * 0.1 for k, v in head.state_dict().items() if not k.startswith("trunk.")}


class Head16FileTests(unittest.TestCase):
    def test_kind_and_shape(self):
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "head16.safetensors"
            save_head(path, tiny_head16_state(width=24, blocks=2), kind="head16")
            head, kind, meta = heads.load_head(tiny_trunk(), path)
            self.assertIsInstance(head, heads.Head16)
            self.assertEqual((kind, head.stem.out_channels, len(head.enc)), ("head16", 24, 2))
            self.assertEqual(heads.head_size(meta, kind), 16)
            self.assertEqual(heads.head_size({}, "head64"), 64)
            # a 16 px file labelled as a 64 px head does not fit (the up / down layers are transposed; at width 24
            # they differ from the tiny model's 16-channel stem)
            save_head(path, tiny_head16_state(width=24), kind="head64")
            with self.assertRaises(ValueError):
                heads.load_head(tiny_trunk(), path)

    def test_lift_is_a_valid_32px_state(self):
        """lift(x16_t, t, z) equals the rectified-flow state of nearest-2x(x0) at t' = 2t/(1+t) with noise
        eps32 = up(eps16)/2 + z, whose entries have unit variance."""
        g = torch.Generator().manual_seed(0)
        x0, e16 = torch.randn(2, 4, 16, 16, generator=g), torch.randn(2, 4, 16, 16, generator=g)
        z = heads.block_noise((2, 4, 16, 16), generator=g)
        self.assertLess(F.avg_pool2d(z, 2).abs().max().item(), 1e-5)
        t = torch.tensor([0.3, 0.8])
        x16 = (1 - t)[:, None, None, None] * x0 + t[:, None, None, None] * e16
        x32, t2 = heads.lift(x16, t, z)
        up = lambda v: F.interpolate(v, scale_factor=2, mode="nearest")  # noqa: E731
        eps32 = up(e16) / 2 + z
        want = (1 - t2)[:, None, None, None] * up(x0) + t2[:, None, None, None] * eps32
        torch.testing.assert_close(x32, want, atol=1e-5, rtol=1e-5)
        big = heads.block_noise((64, 4, 16, 16), generator=g)
        self.assertAlmostEqual(float((up(torch.randn(64, 4, 16, 16, generator=g)) / 2 + big).var()), 1.0, delta=0.03)


class Head16LoaderTests(unittest.TestCase):
    def test_builtin_source(self):
        self.assertEqual(builtin_source(BUILTIN, heads.HUB_FILE, heads.HUB_REVISION),
                         (heads.HUB_REVISION, heads.HUB_FILE, heads.HUB_REPO))
        pins = (heads.HUB16_REVISION, heads.HUB16_FILE, heads.HUB16_REPO)
        self.assertEqual(builtin_source(BUILTIN16, heads.HUB_FILE, heads.HUB_REVISION), pins)   # untouched widgets
        self.assertEqual(builtin_source(BUILTIN16, "", ""), pins)
        # a 16 px workflow saved before the 64 px pin moved holds the earlier 64 px default
        self.assertEqual(builtin_source(BUILTIN16, heads.HUB_FILE, heads.HUB_REVISION_1211), pins)
        self.assertEqual(builtin_source(BUILTIN, heads.HUB_FILE, heads.HUB_REVISION_1211),
                         (heads.HUB_REVISION_1211, heads.HUB_FILE, heads.HUB_REPO))
        self.assertEqual(builtin_source(BUILTIN16, "head16-bf16.safetensors", "abc123"),
                         ("abc123", "head16-bf16.safetensors", heads.HUB16_REPO))

    def test_two_16px_heads(self):
        """Both are in the menu by name, with the earlier entry where it was; each name gives its own file, also in a
        saved workflow that still holds the other head's pins."""
        menu = HeadLoader.INPUT_TYPES()["required"]["head"]
        self.assertEqual(menu[0][:3], [BUILTIN, BUILTIN16, BUILTIN16_ATLAS])
        self.assertEqual(menu[1]["default"], BUILTIN)
        self.assertIs(HeadLoader.VALIDATE_INPUTS(BUILTIN16_ATLAS), True)
        pins = {BUILTIN: (heads.HUB_REVISION, heads.HUB_FILE, heads.HUB_REPO),
                BUILTIN16: (heads.HUB16_REVISION, heads.HUB16_FILE, heads.HUB16_REPO),
                BUILTIN16_ATLAS: (heads.HUB16_ATLAS_REVISION, heads.HUB16_ATLAS_FILE, heads.HUB16_REPO)}
        for name, want in pins.items():
            self.assertEqual(len(want[0]), 40)   # a commit, not a branch
            self.assertEqual(builtin_source(name, "", ""), want)
            for revision, file, _ in pins.values():
                self.assertEqual(builtin_source(name, file, revision), want)
        for revision in heads.HUB16_EARLIER:   # a workflow from an earlier release keeps its head, and can switch
            self.assertEqual(builtin_source(BUILTIN16, heads.HUB16_FILE, revision),
                             (revision, heads.HUB16_FILE, heads.HUB16_REPO))
            self.assertEqual(builtin_source(BUILTIN16_ATLAS, heads.HUB16_FILE, revision), pins[BUILTIN16_ATLAS])
        self.assertEqual(builtin_source(BUILTIN16_ATLAS, "head16-atlas-bf16.safetensors", ""),
                         (heads.HUB16_ATLAS_REVISION, "head16-atlas-bf16.safetensors", heads.HUB16_REPO))

    def test_builtin16_downloads_its_own_repo(self):
        with tempfile.TemporaryDirectory() as root:
            trunk = Path(root) / "teacher.safetensors"
            from safetensors.torch import save_file

            save_file({"x": torch.zeros(1)}, str(trunk), metadata={"checkpoint": "d62-1211"})
            src = Path(root) / "src.safetensors"
            save_head(src, tiny_head16_state(), kind="head16")
            with patch("folder_paths.get_folder_paths", return_value=[root]), \
                    patch("pixelart.download.download") as download, patch("comfy.utils.ProgressBar"):
                def fake(repo, revision, filename, dest, progress, check):
                    Path(dest).parent.mkdir(parents=True, exist_ok=True)
                    Path(dest).write_bytes(src.read_bytes())
                    return Path(dest)

                download.side_effect = fake
                spec = HeadLoader().load(Spec("Solstice", trunk), BUILTIN16)[0]
                repo, revision, filename, dest = download.call_args.args[:4]
                self.assertEqual((repo, revision, filename), (heads.HUB16_REPO, heads.HUB16_REVISION, heads.HUB16_FILE))
                self.assertEqual(Path(dest), hub_path(heads.HUB16_REVISION, heads.HUB16_FILE, heads.HUB16_REPO))
                self.assertIn("solstice-62m-head16", str(dest))
                self.assertEqual(spec.head, (dest, "head16"))

    def test_earlier_menu_name(self):
        """Workflows saved when the 16 px entry was called experimental still load the built-in head."""
        old = "Solstice 62M 16 px head (Hugging Face, experimental)"
        self.assertNotIn(old, HeadLoader.INPUT_TYPES()["required"]["head"][0])
        for name in (old, BUILTIN16, BUILTIN):
            self.assertIs(HeadLoader.VALIDATE_INPUTS(name), True)
        self.assertIn("missing.safetensors", HeadLoader.VALIDATE_INPUTS("missing.safetensors"))
        with tempfile.TemporaryDirectory() as root:
            from safetensors.torch import save_file

            trunk, head = Path(root) / "teacher.safetensors", Path(root) / "head16.safetensors"
            save_file({"x": torch.zeros(1)}, str(trunk), metadata={"checkpoint": "d62-1224"})
            save_head(head, tiny_head16_state(), kind="head16", release="d62-1224")
            with patch.object(HeadLoader, "fetch", return_value=head) as fetch:
                HeadLoader().load(Spec("Solstice", trunk), old)
            fetch.assert_called_once_with(heads.HUB16_REVISION, heads.HUB16_FILE, heads.HUB16_REPO)

    def test_samplers_refuse_the_other_head(self):
        cond = ("Solstice", (torch.zeros(1),), (torch.zeros(1),))
        with self.assertRaises(ValueError) as e:
            HeadSampler().generate(Spec("Solstice", Path("t.safetensors"), head=(Path("h"), "head16")), cond, 0, 1,
                                   3.0, 4.0, 0.25, "merge", 0)
        self.assertIn("16 px Head Sampler", str(e.exception))
        with self.assertRaises(ValueError) as e:
            Head16Sampler().generate(Spec("Solstice", Path("t.safetensors"), head=(Path("h"), "head64")), cond, 0, 1,
                                     4.0, True, True, 0)
        self.assertIn("Head Sampler for the 64 px head", str(e.exception))
        with self.assertRaises(ValueError):
            Head16Sampler().generate(Spec("Solstice", Path("t.safetensors")), cond, 0, 1, 4.0, True, True, 0)


class Head16FixtureTests(unittest.TestCase):
    """The node against pixels drawn by the upstream head16.py and sampler (scripts/head16_fixture.py)."""

    @classmethod
    def setUpClass(cls):
        f = np.load(DATA / "head16_tiny.npz")
        cls.f = f
        trunk = tiny_trunk()
        trunk.load_state_dict({k[6:]: torch.from_numpy(f[k]).float() for k in f.files if k.startswith("trunk/")})
        state = {k[5:]: torch.from_numpy(f[k]).float() for k in f.files if k.startswith("head/")}
        cls.head = heads.Head16.build(trunk, state).eval()
        cls.cond = tuple(torch.from_numpy(f[f"cond{i}"]) for i in range(3))
        cls.unc = tuple(torch.from_numpy(f[f"unc{i}"]) for i in range(3))
        cls.trunk = trunk

    def run_node(self, merge=True, draw_32=True):
        model = Spec("Solstice", Path("tiny.safetensors"), head=(Path("head16.safetensors"), "head16"))
        cond = ("Solstice", self.cond, self.unc)
        with patch("pixelart.head_nodes.head_backend", return_value=(TinyBackend(self.trunk), self.head)), \
                patch("comfy.utils.ProgressBar"):
            return Head16Sampler().generate(model, cond, int(self.f["seed"]), int(self.f["steps"]), 4.0, merge,
                                            draw_32, 1)

    def assertPixels(self, got, want):
        """Allows a few CPU-kernel outliers between machines but no drift (as test_heads.assertPixels)."""
        got = (got[0].numpy() * 255).round().astype(int)
        want = want.astype(int)
        self.assertEqual(got.shape, want.shape)
        diff = np.abs(got - want)
        self.assertTrue((diff > 2).mean() < 0.005 and diff.mean() < 0.5,
                        f"max {diff.max()}, {(diff > 2).sum()} values > 2, mean {diff.mean():.3f}")

    def test_prompt(self):
        rgba, transparency, s32 = self.run_node()
        self.assertEqual(tuple(rgba.shape), (1, 16, 16, 4))
        self.assertEqual(tuple(s32.shape), (1, 32, 32, 4))
        self.assertTrue(torch.equal(transparency, 1 - rgba[..., 3]))
        self.assertEqual(set(np.unique((rgba[..., 3].numpy() * 255).round())) - {0.0, 255.0}, set(), "binary alpha")
        self.assertPixels(s32, self.f["s32"])
        raw = self.run_node(merge=False)[0]
        self.assertPixels(raw, self.f["raw"])
        raw_u8 = (raw[0].numpy() * 255).round().astype(np.uint8)
        np.testing.assert_array_equal((rgba[0].numpy() * 255).round().astype(np.uint8), heads.merge_near(raw_u8, 8.0))
        self.assertTrue(0 < self.f["raw"][..., 3].mean() < 255, "the fixture has both clear and opaque pixels")

    def test_without_32px(self):
        rgba, _, s32 = self.run_node(draw_32=False)
        self.assertEqual(float(s32.abs().sum()), 0.0)
        self.assertTrue(torch.equal(rgba, self.run_node()[0]), "the 32 px sprite does not change the 16 px sprite")


def _reference_env():
    env = [os.environ.get(k) for k in ("SOLSTICE_REPO", "HEAD16_REPO")]
    return [Path(p) for p in env] if all(env) else None


@unittest.skipUnless(_reference_env(), "set SOLSTICE_REPO and HEAD16_REPO to run against sample16.py")
class Head16ReferenceTests(unittest.TestCase):
    """The node with the real d62-1224 Regular model and 16 px head against the upstream code, on the CPU in fp32
    (synthetic conditioning: fixed random tokens)."""

    STEPS = 30

    @classmethod
    def setUpClass(cls):
        sol, h16 = _reference_env()
        sys.path[:0] = [str(sol), str(h16)]
        import generate as G
        import sample16 as C
        from head16 import Head16, block_noise

        cls.C, cls.G, cls.Head16, cls.block_noise = C, G, Head16, staticmethod(block_noise)
        cls.teacher = sol / "pytorch/d62-1224/teacher.safetensors"
        cls.head_file = h16 / "head16.safetensors"
        g = torch.Generator().manual_seed(7)
        tokens = torch.randn(2, 64, 2304, generator=g)
        mask = torch.zeros(2, 64, dtype=torch.bool)
        mask[0, :12] = True
        mask[1, :1] = True
        pool = (tokens * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
        cls.cond, cls.unc = (tokens[:1], mask[:1], pool[:1]), (tokens[1:], mask[1:], pool[1:])

    def reference(self, seed, lora=None):
        """sample16.main's sampling, line for line, on the CPU."""
        from safetensors.torch import load_file

        C, device = self.C, torch.device("cpu")
        backend = self.G.TorchBackend(self.teacher, device)
        if lora:
            self.G.merge_lora(backend.model, lora, 1.0)
        model = self.Head16(backend.model, 128, 4)
        model.load_state_dict(load_file(str(self.head_file)), strict=False)
        model = model.eval()
        gen = torch.Generator(device=device).manual_seed(seed)
        e16 = torch.randn((1, 4, 16, 16), generator=gen, device=device)
        z = self.block_noise((1, 4, 16, 16), device, gen)
        fn = lambda x, t, p, tok, m, sc=None: model(x, t, p, tok, m, sc=sc, z=z if len(x) == 1 else torch.cat([z, z]))  # noqa: E731,E501
        with torch.inference_mode():
            return C.merge_near(C.to_u8(C.heun(fn, e16, self.cond, self.unc, 4.0, self.STEPS))[0], 8.0)

    def node(self, seed, adapters=()):
        spec = Spec("Solstice", self.teacher, adapters=adapters)
        with patch("folder_paths.get_full_path_or_raise", return_value=str(self.head_file)):
            spec = HeadLoader().load(spec, "head16.safetensors")[0]
        with patch("comfy.utils.ProgressBar"):
            rgba = Head16Sampler().generate(spec, ("Solstice", self.cond, self.unc), seed, self.STEPS, 4.0, True,
                                            False, 0)[0]
        return (rgba[0].numpy() * 255).round().astype(np.uint8), spec

    def test_prompt_exact(self):
        np.testing.assert_array_equal(self.node(11)[0], self.reference(11))

    def test_lora_under_the_head(self):
        """A LoRA (Pixel Art LoRA before or after the Head Loader) is merged into the frozen model the head wraps."""
        lora = _reference_env()[0] / "loras/d62-1211/ghost/lora.safetensors"
        if not lora.exists():
            self.skipTest("no d62-1211 LoRA in SOLSTICE_REPO")
        got, spec = self.node(3, adapters=((str(lora), 1.0),))
        native, head = next(iter(spec.loaded.values()))
        self.assertIs(head.trunk, native.model)
        self.assertIsInstance(head, heads.Head16)
        plain = self.G.TorchBackend(self.teacher, torch.device("cpu")).model
        name = "bottleneck.0.self_attn.qkv.weight"
        self.assertFalse(torch.equal(head.trunk.state_dict()[name], plain.state_dict()[name]), "the LoRA is merged")
        want = self.reference(3, lora=lora)
        # generate.merge_lora and the pack's merge round differently; the pixels agree almost everywhere
        self.assertLess((got != want).any(-1).mean(), 0.05)


if __name__ == "__main__":
    unittest.main()
