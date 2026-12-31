"""Pixel Art 48 px Sampler (large.py), on a tiny random Solstice model. Put a ComfyUI checkout on PYTHONPATH."""

import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import a1111, large  # noqa: E402
from pixelart.backend import CATALOG, Native  # noqa: E402
from pixelart.large import DIRECT, HIRES, METHODS, PARTIAL, LargeSampler  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, Sampler, Spec  # noqa: E402
from pixelart.solstice import Rotary2D, SolsticeGenerator  # noqa: E402
from test_heads import TINY, randomize  # noqa: E402

SPEC = dict(family="Solstice", path=Path("t.safetensors"))


def backend(guided=False, **changes):
    """A Native backend around the tiny model, without a file."""
    b = Native.__new__(Native)
    b.model = randomize(SolsticeGenerator(**{**TINY, **changes, "guidance": guided}), 3).eval()
    b.device, b.family, b.use_bf16, b.cuda_graph, b.graphs = torch.device("cpu"), "Solstice", False, False, {}
    b.guided, b.self_cond = guided, not guided
    b.steps, b.sampler = (5, "euler") if guided else (4, "heun")
    return b


def text(rows=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, 8, 16, generator=g), torch.ones(rows, 8, dtype=torch.bool),
            torch.randn(rows, 16, generator=g))


CONDITION = ("Solstice", text(), text(seed=1))


def run(b, node=LargeSampler, condition=CONDITION, **kw):
    """A node's image as uint8, drawn with backend b."""
    common = dict(seed=5, steps=0, guidance=4.0, preview_every=0)
    if node is LargeSampler:
        common.update(method=DIRECT, size=48, switch_level=0.6)
    with patch("pixelart.nodes._checked_backend", return_value=b), patch("comfy.utils.ProgressBar"):
        image, mask = node().generate(Spec(**SPEC), condition, **{**common, **kw})
    torch.testing.assert_close(mask, 1 - image[..., 3])
    return (image * 255).round().to(torch.uint8)


def sprite(rows=1):
    """RGBA sprites [rows, 32, 32, 4]: a dark outline around a fill, transparent outside."""
    x = torch.zeros(rows, 32, 32, 4)
    x[:, 6:26, 8:22] = torch.tensor([0.1, 0.1, 0.1, 1.0])
    for i in range(rows):
        x[i, 7:25, 9:21, :3] = torch.tensor([0.9, 0.2 + 0.1 * i, 0.2])
    return x


class PositionTests(unittest.TestCase):
    def test_stretched_positions(self):
        """The rows and columns of the 32 px range spread evenly over the larger grid, centres aligned."""
        rope, own = Rotary2D(24, 24, 16, span=16), Rotary2D(16, 16, 16)
        angle = torch.atan2(rope.sin_row[:, 0], rope.cos_row[:, 0]).reshape(24, 24)[:, 0]
        want = (torch.arange(24) + 0.5) * 16 / 24 - 0.5
        torch.testing.assert_close(torch.remainder(angle - want + 1, 2 * torch.pi), torch.ones(24), atol=1e-5, rtol=0)
        same = Rotary2D(16, 16, 16, span=16)
        for name in ("cos_row", "sin_row", "cos_col", "sin_col"):
            torch.testing.assert_close(getattr(same, name), getattr(own, name), atol=1e-6, rtol=0)

    def test_canvas_sizes(self):
        """Any multiple of 4 fits the model, with and without its full-resolution attention."""
        for blocks in (0, 1):
            b = backend(pix_blocks=blocks)
            for size in (36, 48, 64):
                x = torch.randn(1, 4, size, size)
                out = b.call(x, 0.5, CONDITION[1], 4.0, ropes=b.model.stretched_ropes(size))
                self.assertEqual(out.shape, x.shape)

    def test_cuda_graph_backend_runs_the_canvas_eagerly(self):
        b = backend()
        x = torch.randn(1, 4, 48, 48)
        want = b.call(x, 0.5, CONDITION[1], 4.0, ropes=b.model.stretched_ropes(48))
        b.cuda_graph = True  # capturing a graph would fail here without CUDA
        self.assertTrue(torch.equal(b.call(x, 0.5, CONDITION[1], 4.0, ropes=b.model.stretched_ropes(48)), want))


class SharedModelTests(unittest.TestCase):
    """The loaded model is shared with the other nodes: a 32 px draw is the same before and after."""

    def state(self, b):
        return {k: v.clone() for k, v in (*b.model.state_dict().items(), *b.model.named_buffers())}

    def test_normal_draw_is_unchanged(self):
        for guided in (False, True):
            b = backend(guided)
            before, state = run(b, Sampler), self.state(b)
            for method in METHODS:
                with self.subTest(guided=guided, method=method):
                    self.assertEqual(run(b, method=method).shape, (1, 48, 48, 4))
                    self.assertTrue(torch.equal(run(b, Sampler), before))
            after = self.state(b)
            self.assertTrue(all(torch.equal(after[k], v) for k, v in state.items()))

    def test_after_an_interrupt_or_an_error(self):
        b = backend()
        before = run(b, Sampler)
        for method in METHODS:
            for where in ("comfy.model_management.throw_exception_if_processing_interrupted",
                          "pixelart.backend.Native._forward"):
                with self.subTest(method=method, where=where):
                    calls, forward = [], Native._forward

                    def stop(*a, **kw):
                        calls.append(1)
                        if len(calls) > 9:
                            raise RuntimeError("stopped")
                        return forward(*a, **kw) if a else None

                    with patch(where, stop if "backend" not in where else lambda self, *a, **kw: stop(self, *a, **kw)):
                        with self.assertRaisesRegex(RuntimeError, "stopped"):
                            run(b, method=method, steps=8)
                    self.assertTrue(torch.equal(run(b, Sampler), before))


class MethodTests(unittest.TestCase):
    def test_direct_is_the_plain_sampler_on_the_stretched_canvas(self):
        """The same loop, written out: Euler from the seed's 48x48 noise."""
        b = backend(guided=True)
        x = torch.randn((1, 4, 48, 48), generator=torch.Generator().manual_seed(5))
        ropes = b.model.stretched_ropes(48)
        grid = torch.linspace(1, 0, 6).tolist()
        with torch.inference_mode():
            for t0, t1 in zip(grid, grid[1:]):
                x = x + (t1 - t0) * b.model(x, torch.tensor([t0]), CONDITION[1][2], *CONDITION[1][:2],
                                            torch.tensor([4.0]), ropes=ropes)
        from pixelart.nodes import rgba

        self.assertTrue(torch.equal(run(b), rgba(x, "Solstice")))

    def test_hires_fix_takes_an_existing_sprite(self):
        """The seed's own 32 px sprite on the image input gives what hires fix draws by itself."""
        for guided in (False, True):
            b = backend(guided)
            small = run(b, Sampler).float() / 255
            with patch("pixelart.large.source_sprite", lambda image, *a, **kw: image[0]):  # random pixels have no shape
                self.assertTrue(torch.equal(run(b, method=HIRES, image=small), run(b, method=HIRES)))

    def test_model_calls(self):
        """Each pass runs at its own size, for its share of the steps, from its own noise level."""
        b, calls = backend(guided=True), []
        call = b.call
        b.call = lambda x, t, *a, **kw: calls.append((x.shape[-1], round(t, 3))) or call(x, t, *a, **kw)
        first = [(32, 1.0), (32, 0.8)]
        rest = [(48, 0.6), (48, 0.4), (48, 0.2)]
        whole = [(32, t) for t in (1.0, 0.8, 0.6, 0.4, 0.2)]
        for method, kw, want in ((DIRECT, {}, [(48, t) for _, t in whole]), (HIRES, {}, whole + rest),
                                 (HIRES, {"image": sprite()}, rest), (PARTIAL, {}, first + rest)):
            calls.clear()
            run(b, method=method, **kw)
            self.assertEqual(calls, want, method)

    def test_partial_pass_hands_over_self_conditioning(self):
        b, seen = backend(), []
        call = b.call
        b.call = lambda x, t, c, g, sc=None, **kw: seen.append((x.shape[-1], sc)) or call(x, t, c, g, sc, **kw)
        run(b, method=PARTIAL)
        first = next(sc for size, sc in seen if size == 48)
        self.assertEqual(first.shape, (1, 4, 48, 48))
        self.assertIsNone(seen[0][1])

    def test_batches_redraw_alone(self):
        """Row i of a batch, or image i, is what seed + i draws alone."""
        b = backend(guided=True)
        for method in METHODS:
            batch = run(b, method=method, batch_size=2)
            self.assertLessEqual(int((batch[1:].int() - run(b, method=method, seed=6).int()).abs().max()), 1, method)
        images = sprite(2)
        batch = run(b, method=HIRES, image=images)
        self.assertLessEqual(int((batch[1:].int() - run(b, method=HIRES, seed=6, image=images[1:]).int()).abs().max()), 1)
        self.assertEqual(run(b, method=HIRES, image=images[:1], batch_size=3).shape[0], 3)
        blend = ("Solstice", text(3), CONDITION[2])
        self.assertEqual(run(b, condition=blend, method=PARTIAL).shape, (3, 48, 48, 4))

    def test_largest_seed(self):
        for method in METHODS:
            run(backend(guided=True), method=method, seed=2**64 - 1, batch_size=2)


class EnlargeTests(unittest.TestCase):
    def test_enlarge_keeps_colours_and_shape(self):
        s = (sprite()[0] * 255).round().to(torch.uint8).numpy()
        for size in (36, 40, 48, 56, 64):
            out = large.enlarge(s, size)
            self.assertEqual((out.shape, out.dtype), ((size, size, 4), np.uint8))
            self.assertLessEqual({tuple(c) for c in out.reshape(-1, 4)}, {tuple(c) for c in s.reshape(-1, 4)})
            self.assertAlmostEqual((out[..., 3] > 0).mean(), (s[..., 3] > 0).mean(), delta=0.03)
        self.assertFalse(large.enlarge(np.zeros((32, 32, 4), np.uint8), 48).any())

    def test_spread_noise_is_white(self):
        """Variance 1, no correlation between neighbours, and the coarse shape of the noise it came from."""
        e = torch.randn(64, 4, 32, 32, generator=torch.Generator().manual_seed(0))
        for size in (40, 48, 64):
            out = large.spread_noise(e, size, list(range(64)))
            self.assertEqual(out.shape, (64, 4, size, size))
            self.assertAlmostEqual(float(out.var()), 1.0, delta=0.02)
            for a, b in ((out[..., 1:], out[..., :-1]), (out[..., 1:, :], out[..., :-1, :])):
                self.assertAlmostEqual(float((a * b).mean()), 0.0, delta=0.01)
            pool = torch.nn.functional.adaptive_avg_pool2d
            coarse = torch.stack([pool(e, 8).flatten(), pool(out, 8).flatten()])
            self.assertGreater(float(torch.corrcoef(coarse)[0, 1]), 0.95)


class InputTests(unittest.TestCase):
    def refuses(self, message, spec=None, **kw):
        with self.assertRaisesRegex(ValueError, message):
            if spec is None:
                run(backend(), **kw)
            else:
                LargeSampler().generate(Spec(**{**SPEC, **spec}), CONDITION, DIRECT, 48, 0.6, 0, 0, 4.0, 0)

    def test_models(self):
        self.refuses("not with a head", {"head": (Path("h"), "head16")})
        self.refuses("not Nyx", {"family": "Nyx"})
        self.refuses("fixed at 32x32", {"path": Path("fp32.onnx")})

    def test_settings(self):
        self.refuses("multiple of 4", size=50)
        self.refuses("36 to 64", size=96)
        self.refuses("method must be one of", method="patches")
        self.refuses("between 0 and 1", method=HIRES, switch_level=1.0)
        self.refuses("Encoder and generator", condition=("Nyx", text(), text()))

    def test_images(self):
        for method in (DIRECT, PARTIAL):
            self.refuses("image input is for hires fix", method=method, image=sprite())
        self.refuses("no transparent pixels", method=HIRES, image=torch.ones(1, 32, 32, 3))  # a tile
        wide = torch.zeros(1, 32, 64, 4)
        wide[:, 4:28, 4:60] = torch.rand(1, 24, 56, 4) / 2 + 0.5
        self.refuses("this picture is 64x32", method=HIRES, image=wide)  # an outpainted canvas
        self.refuses("one kind of batch", method=HIRES, image=sprite(2), batch_size=2)
        self.refuses("one kind of batch", condition=("Solstice", text(2), CONDITION[2]), batch_size=2)
        self.refuses("mask batch 3", method=HIRES, image=sprite(2)[..., :3], mask=torch.zeros(3, 32, 32))

    def test_mask_and_enlarged_png(self):
        """RGB with Load Image's mask, and a sprite saved at 8x, are read as the 32x32 sprite."""
        b, s = backend(guided=True), sprite()
        want = run(b, method=HIRES, image=s)
        self.assertTrue(torch.equal(run(b, method=HIRES, image=s[..., :3], mask=1 - s[..., 3]), want))
        big = s.repeat_interleave(8, 1).repeat_interleave(8, 2)
        self.assertTrue(torch.equal(run(b, method=HIRES, image=big), want))


class DownstreamTests(unittest.TestCase):
    """What the other nodes do with a 48x48 batch."""

    def node(self, name, **kw):
        cls = NODE_CLASS_MAPPINGS[name]
        spec = cls.INPUT_TYPES()
        for key, value in {**spec["required"], **spec.get("optional", {})}.items():
            options = value[1] if len(value) > 1 else {}
            if key not in kw and key in spec["required"]:
                kw[key] = options["default"] if "default" in options else value[0][0]
        return getattr(cls(), cls.FUNCTION)(**kw)

    def setUp(self):
        self.x = torch.nn.functional.pad(sprite(2), (0, 0, 8, 8, 8, 8))

    def test_picture_nodes_take_it(self):
        x = self.x
        self.assertEqual(self.node("PixelArtUpscale", image=x)[0].shape, (2, 96, 96, 4))
        self.assertEqual(self.node("PixelArtAtlas", images=x)[0].shape[-1], 4)
        palette = self.node("PixelArtPalette")[0]
        self.assertEqual(self.node("PixelArtPaletteSnap", image=x, palette=palette)[0].shape, x.shape)
        self.assertEqual(self.node("PixelArtSpriteComposite", sprite=x, background=torch.rand(1, 48, 48, 3), width=48,
                                   height=48)[0].shape[1:3], (48, 48))

    def test_metadata(self):
        """Pixel Art Save Image writes the size, the method and each row's seed."""
        def lines(count, **inputs):
            graph = {
                "1": {"class_type": "PixelArtModelPicker", "inputs": {"family": "Solstice", "release": "d62-1224",
                                                                      "student": "student-20-step"}},
                "2": {"class_type": "PixelArtClipEncode", "inputs": {"prompt": "red fox, sitting", "clip": ["9", 0]}},
                "3": {"class_type": "PixelArtLargeSampler", "inputs": {
                    "model": ["1", 0], "conditioning": ["2", 0], "method": DIRECT, "size": 48, "switch_level": 0.6,
                    "seed": 7, "steps": 0, "guidance": 4.0, **inputs}},
                "4": {"class_type": "PixelArtSaveImage", "inputs": {"images": ["3", 0]}}}
            texts = a1111.graph_parameters(graph, "4", count, (48, 48), lambda *a: Path(
                "pytorch/d62-1224/student-20-step.safetensors"), lambda n: None, CATALOG, hash_cache=None)
            return [a1111.parse_a1111_parameters(t) for t in texts]

        (p,) = lines(1)
        self.assertEqual((p["Size"], p["Method"], p["Steps"], p["Seed"]), ("48x48", "direct", "20", "7"))
        self.assertNotIn("Switch level", p)
        p = lines(2, method=PARTIAL, batch_size=2)
        self.assertEqual((p[1]["Method"], p[1]["Switch level"], p[1]["Seed"]), (PARTIAL, "0.6", "8"))
        self.assertEqual([p["Seed"] for p in lines(2, method=HIRES, image=["8", 0])], ["7", "8"])


if __name__ == "__main__":
    unittest.main()
