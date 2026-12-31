"""Sampler guides: symmetry projection, structure guide, outline fill, presets, chaining, autoguidance and the
Sampler wiring (guides, batch_size), with stand-in models."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import guides as gd  # noqa: E402
from pixelart.guide_nodes import AutoguidanceNode, ShadingGuide, StructureGuide, SymmetryGuide  # noqa: E402
from pixelart.nodes import Sampler, Spec  # noqa: E402
from pixelart.sampling import sample  # noqa: E402
from pixelart.to_sprite import source_sprite  # noqa: E402


class SymmetryTests(unittest.TestCase):
    def test_full_strength_is_exactly_symmetric(self):
        x = torch.randn(3, 4, 32, 32, generator=torch.Generator().manual_seed(0))
        out = gd.symmetry_hook(1.0, 0.5, 1.0)(x, 0.7)
        torch.testing.assert_close(out, torch.flip(out, [-1]), atol=0, rtol=0)
        # the projection is idempotent and keeps the symmetric part: (x + flip x) / 2
        torch.testing.assert_close(out, (x + torch.flip(x, [-1])) / 2)
        torch.testing.assert_close(gd.symmetry_hook(1.0, 0.5, 1.0)(out, 0.7), out)

    def test_window_and_strength(self):
        x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(1))
        hook = gd.symmetry_hook(0.5, 0.5, 1.0)
        self.assertIs(hook(x, 0.3), x)  # outside the window: untouched
        half = hook(x, 0.75)
        torch.testing.assert_close(half, x + 0.5 * ((x + torch.flip(x, [-1])) / 2 - x))
        vert = gd.symmetry_hook(1.0, 0.0, 1.0, "vertical")(x, 0.5)
        torch.testing.assert_close(vert, torch.flip(vert, [-2]), atol=0, rtol=0)


class StructureTests(unittest.TestCase):
    def test_silhouette_pull(self):
        sil = gd.preset("circle")
        hook = gd.structure_hook(sil, None, 1.0, 0.2, exact=False)
        x = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(2))
        out = hook(x, 1.0)  # ramp weight 1 at t = 1: alpha becomes the mask exactly, RGB outside it 0
        torch.testing.assert_close(out[:, 3], (sil.float() * 2 - 1).expand(2, -1, -1))
        self.assertTrue(torch.equal(out[:, :3][:, :, ~sil], torch.zeros_like(out[:, :3][:, :, ~sil])))
        torch.testing.assert_close(out[:, :3][:, :, sil], x[:, :3][:, :, sil])
        self.assertIs(hook(x, 0.1), x)  # below t_end: off
        mid = hook(x, 0.6)  # ramp: lam = (0.6 - 0.2) / 0.8 = 0.5
        torch.testing.assert_close(mid[:, 3], x[:, 3] + 0.5 * ((sil.float() * 2 - 1) - x[:, 3]))
        exact = gd.structure_hook(sil, None, 1.0, 0.2, exact=True)(x, 0.3)
        torch.testing.assert_close(exact[:, 3], (sil.float() * 2 - 1).expand(2, -1, -1))

    def test_layout_moves_block_means_only(self):
        layout = torch.zeros(1, 32, 32, 4)
        layout[0, :16, :, :] = torch.tensor([1.0, 0.0, 0.0, 1.0])
        target = gd.layout_target(layout)
        hook = gd.structure_hook(None, target, 1.0, 0.2, exact=True, block=4)
        x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(3))
        out = hook(x, 0.5)
        torch.testing.assert_close(gd.block_project(out, 4), gd.block_project(target, 4))
        # detail below the block size is untouched
        torch.testing.assert_close(out - gd.block_project(out, 4), x - gd.block_project(x, 4))
        # transparent layout areas pull alpha to -1 and RGB to 0
        self.assertTrue(torch.equal(target[0, 3, 16:], -torch.ones(16, 32)))
        self.assertTrue(torch.equal(target[0, :3, 16:], torch.zeros(3, 16, 32)))

    def test_fill_closed_outline(self):
        square = torch.zeros(32, 32, dtype=torch.bool)
        square[8, 8:24] = square[23, 8:24] = square[8:24, 8] = square[8:24, 23] = True
        filled = gd.fill_closed(square)
        want = torch.zeros(32, 32, dtype=torch.bool)
        want[8:24, 8:24] = True
        self.assertTrue(torch.equal(filled, want))
        # a diamond of diagonal (8-connected) steps still closes
        diamond = torch.zeros(32, 32, dtype=torch.bool)
        for i in range(8):
            for y, x in ((8 + i, 16 + i), (8 + i, 15 - i), (23 - i, 16 + i), (23 - i, 15 - i)):
                diamond[y, x] = True
        filled = gd.fill_closed(diamond)
        self.assertTrue(filled[15, 15] and filled[16, 16] and filled[12, 16] and not filled[0, 0])
        self.assertTrue(torch.equal(filled & diamond, diamond))
        self.assertTrue(torch.equal(filled, torch.flip(filled, [1])))
        self.assertFalse(filled[8, 12] or filled[20, 26])  # outside the diamond
        # an open line fills nothing beyond itself
        line = torch.zeros(32, 32, dtype=torch.bool)
        line[16, 4:28] = True
        self.assertTrue(torch.equal(gd.fill_closed(line), line))

    def test_presets_and_canvas(self):
        for name in gd.PRESETS:
            m = gd.preset(name)
            self.assertEqual(m.shape, (32, 32))
            self.assertTrue(20 < int(m.sum()) < 700, name)
        big = gd.preset("shield").float().repeat_interleave(8, 0).repeat_interleave(8, 1)
        self.assertTrue(torch.equal(gd.to_canvas(big[None]), gd.preset("shield")))


def sprite():
    """A 12x12 red square with a black outline and a bright pixel, on the 32x32 canvas. RGBA [1, 32, 32, 4]."""
    x = torch.zeros(1, 32, 32, 4)
    x[0, 10:22, 10:22, 3] = 1
    x[0, 11:21, 11:21, 0] = 0.9
    x[0, 12, 12, :3] = 1
    return x


class SourceSpriteTests(unittest.TestCase):
    def test_reads_what_people_have(self):
        want = sprite()[0]
        load = (sprite()[..., :3], 1 - sprite()[..., 3])  # as Load Image gives a transparent PNG
        self.assertTrue(torch.equal(source_sprite(sprite()), want))
        self.assertTrue(torch.equal(source_sprite(*load), want))
        big = sprite().repeat_interleave(8, 1).repeat_interleave(8, 2)  # saved at 8x: read back exactly
        self.assertTrue(torch.equal(source_sprite(big), want))
        frame = torch.zeros(1, 48, 64, 4)  # a sprite that fits 32x32, somewhere on a larger canvas
        frame[0, 30:42, 40:52] = sprite()[0, 10:22, 10:22]
        self.assertTrue(torch.equal(source_sprite(frame), want))
        small = sprite()[:, 9:23, 9:23]  # 14x14: centred, not enlarged
        self.assertTrue(torch.equal(source_sprite(small), want))
        coarse = torch.zeros(1, 32, 32, 4)  # drawn in 2x2 blocks at 32x32: already on the grid, left alone
        coarse[0, 10:22, 10:22] = 1
        self.assertTrue(torch.equal(source_sprite(coarse), coarse[0]))
        photo = torch.zeros(1, 300, 200, 4)
        photo[0, 20:280, 30:170] = torch.rand(260, 140, 4) * 0.2 + 0.8
        out = source_sprite(photo)
        self.assertEqual(out.shape, (32, 32, 4))
        self.assertEqual(set(out[..., 3].unique().tolist()), {0.0, 1.0})
        self.assertEqual(int((out[..., 3] > 0).any(1).sum()), 28)
        self.assertTrue(torch.equal(source_sprite(torch.cat([sprite(), torch.ones(1, 32, 32, 4)])), want))

    def test_unusable_pictures_are_errors(self):
        rgb = torch.rand(1, 40, 40, 3)
        self.assertRaisesRegex(ValueError, "Shading Guide.*no transparent pixels", ShadingGuide().build, rgb, 0.7)
        self.assertRaisesRegex(ValueError, "no transparent", ShadingGuide().build, rgb, 0.7,
                               source_mask=torch.zeros(1, 64, 64))  # Load Image's mask for a PNG without alpha
        self.assertRaisesRegex(ValueError, "Structure Guide.*completely transparent.*inverted", StructureGuide().build,
                               "mask", 1.0, 0.2, True, False, source=rgb, source_mask=torch.ones(1, 40, 40))


class ShadingTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(5)) * 0.3
        self.src = gd.model_space(sprite()[0])
        self.m = self.src[:, 3:] > 0

    def test_holds_shape_and_brightness_not_colour(self):
        out = gd.shading_hook(self.src, 1.0, 0.2, match_brightness=False)(self.x, 0.5)
        torch.testing.assert_close(out[:, 3:], self.src[:, 3:].expand(2, -1, -1, -1))
        self.assertTrue((out[:, :3][:, :, ~self.m[0, 0]] == 0).all())
        mean = lambda v: (v[:, :3].mean(1, keepdim=True) * self.m)  # noqa: E731
        torch.testing.assert_close(mean(out), mean(self.src).expand(2, -1, -1, -1), atol=1e-6, rtol=0)
        # what is left of each pixel once its brightness is taken out is the estimate's own
        colour = lambda v: (v[:, :3] - v[:, :3].mean(1, keepdim=True)) * self.m  # noqa: E731
        torch.testing.assert_close(colour(out), colour(self.x), atol=1e-6, rtol=0)

    def test_window_and_strength(self):
        hook = gd.shading_hook(self.src, 0.7, 0.2, match_brightness=False)
        self.assertIs(hook(self.x, 0.1), self.x)
        full = gd.shading_hook(self.src, 1.0, 0.2, match_brightness=False)(self.x, 0.2)
        none = gd.shading_hook(self.src, 0.0, 0.2, match_brightness=False)(self.x, 0.2)
        torch.testing.assert_close(none[:, :3], self.x[:, :3] * self.m)  # strength 0: the silhouette only
        torch.testing.assert_close(none[:, 3:], full[:, 3:])
        torch.testing.assert_close(hook(self.x, 0.2), none + 0.7 * (full - none))

    def test_matched_brightness_follows_the_estimate(self):
        """A dark source under a pale estimate is lightened as a whole; its black outline stays black."""
        dark = sprite()[0]
        dark[..., :3] *= 0.4
        pale = torch.full((1, 4, 32, 32), 0.6)  # brightness 0.8
        out = gd.shading_hook(gd.model_space(dark), 1.0, 0.2, match_brightness=True)(pale, 0.5)
        y = (out[:, :3].mean(1) + 1) / 2
        src_y = dark[..., :3].mean(-1)[None]
        torch.testing.assert_close(y[:, 11:21, 13:21], (6 * src_y[:, 11:21, 13:21]).clamp(max=1))  # gain capped at 6
        self.assertTrue((y[:, 10, 10:22].abs() < 1e-6).all())
        same = gd.shading_hook(gd.model_space(dark), 1.0, 0.2, match_brightness=False)(pale, 0.5)
        torch.testing.assert_close((same[:, :3].mean(1) + 1) / 2 * self.m[:, 0], src_y)

    def test_near_black_source_is_brightened_up_to_six_times(self):
        src = torch.zeros(32, 32, 4)
        src[8:24, 8:24] = torch.tensor([0.1, 0.1, 0.1, 1.0])
        for grey, want in ((0.5, 0.5), (0.9, 0.6)):  # 5x is reached, 9x stops at 6x
            asked = src.clone()
            asked[8:24, 8:24, :3] = grey
            out = gd.shading_hook(gd.model_space(src), 1.0, 0.2)(gd.model_space(asked), 0.5)
            self.assertAlmostEqual(float((out[0, :3, 16, 16].mean() + 1) / 2), want, places=4)

    def test_node(self):
        spec = ShadingGuide.INPUT_TYPES()
        self.assertEqual(spec["required"]["strength"][1]["default"], 0.7)
        self.assertEqual((spec["optional"]["t_end"][1]["default"], spec["optional"]["match_brightness"][1]["default"]),
                         (0.2, True))
        (first,) = SymmetryGuide().build(1.0, 0.5, 1.0, "horizontal")
        guides, used = ShadingGuide().build(sprite(), 0.7, guides=first)
        self.assertEqual([g.kind for g in guides], ["symmetry", "shading"])
        self.assertTrue(torch.equal(used, sprite()))
        self.assertTrue(torch.equal(gd.silhouette(guides), sprite()[0, ..., 3] > 0))


class StructureSourceTests(unittest.TestCase):
    def test_source_gives_the_shape_and_keeps_its_outline(self):
        x = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(6))
        guides, sil = StructureGuide().build("mask", 1.0, 0.2, True, False, source=sprite())
        self.assertTrue(torch.equal(sil[0] > 0, sprite()[0, ..., 3] > 0))
        out = guides[0].hook(x, 0.2)
        torch.testing.assert_close(out[:, 3], (sil * 2 - 1).expand(2, -1, -1))
        torch.testing.assert_close(out[:, :3, 10, 10:22], torch.full((2, 3, 12), -1.0))  # the black outline
        torch.testing.assert_close(out[:, :3, 11:21, 11:21], x[:, :3, 11:21, 11:21])  # the inside is the prompt's
        self.assertIs(guides[0].hook(x, 0.1), x)

    def test_only_a_dark_edge_is_held(self):
        flat = sprite()
        flat[0, 10:22, 10:22, :3] = torch.tensor([0.9, 0.5, 0.1])  # no outline: held, it would leave an orange rim
        x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(7))
        held = StructureGuide().build("mask", 1.0, 0.2, True, False, source=flat)[0][0].hook(x, 0.5)
        plain = StructureGuide().build("mask", 1.0, 0.2, True, False, mask=flat[..., 3])[0][0].hook(x, 0.5)
        torch.testing.assert_close(held, plain)

    def test_a_connected_mask_or_preset_wins_over_the_source_shape(self):
        x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(8))
        for shape, mask in (("mask", gd.preset("circle").float()[None]), ("circle", None)):
            guides, sil = StructureGuide().build(shape, 1.0, 0.2, True, False, mask=mask, source=sprite())
            self.assertTrue(torch.equal(sil[0] > 0, gd.preset("circle")))
        self.assertTrue(torch.equal(guides[0].hook(x, 0.5)[:, 3] > 0, gd.preset("circle")[None]))

    def test_inner_edge(self):
        sq = torch.zeros(6, 6, dtype=torch.bool)
        sq[2:6, 1:5] = True  # touches the bottom of the canvas, which counts as outside
        want = sq.clone()
        want[3:5, 2:4] = False
        self.assertTrue(torch.equal(gd.inner_edge(sq), want))


class ChainTests(unittest.TestCase):
    def test_nodes_chain_in_order(self):
        calls = []

        def spy(name):
            def hook(x0, t):
                calls.append(name)
                return x0 + 1
            return hook

        g = gd.chain(None, gd.X0Guide("a", spy("a")))
        g = gd.chain(g, gd.X0Guide("b", spy("b")))
        out = gd.x0_hook(g, spy("palette"))(torch.zeros(1), 0.5)
        self.assertEqual(calls, ["a", "b", "palette"])
        self.assertEqual(float(out), 3.0)
        self.assertIsNone(gd.x0_hook(None, None))

        guides, sil = StructureGuide().build("shield", 1.0, 0.2, False, False)
        self.assertTrue(torch.equal(sil[0].bool(), gd.preset("shield")))
        (guides,) = SymmetryGuide().build(1.0, 0.5, 1.0, "horizontal", guides)
        (guides,) = AutoguidanceNode().build(0.5, 0.4, 1.0, None, guides)
        self.assertEqual([g.kind for g in guides], ["structure", "symmetry", "autoguidance"])
        self.assertTrue(gd.symmetric(guides))
        self.assertTrue(torch.equal(gd.silhouette(guides), gd.preset("shield")))
        self.assertEqual(gd.autoguidance(guides).scale, 0.5)
        self.assertRaisesRegex(ValueError, "mask", StructureGuide().build, "mask", 1.0, 0.2, False, False)
        # an outline drawn in a Load Image mask (1 = transparent) is inverted, filled, and reduced to 32x32
        drawn = torch.ones(1, 64, 64)
        drawn[0, 16, 16:48] = drawn[0, 47, 16:48] = drawn[0, 16:48, 16] = drawn[0, 16:48, 47] = 0
        _, sil = StructureGuide().build("outline (filled)", 1.0, 0.2, False, True, mask=drawn)
        want = torch.zeros(32, 32)
        want[8:24, 8:24] = 1
        self.assertTrue(torch.equal(sil[0], want))


class Probe:
    device = torch.device("cpu")
    guided = False
    self_cond = False

    def __init__(self, value=0.0):
        self.value = value
        self.calls = []

    def call(self, x, t, cond, guidance, sc=None):
        self.calls.append(t)
        return torch.full_like(x, self.value)


class AutoguideTests(unittest.TestCase):
    def test_autoguidance_adds_the_weak_difference_in_window(self):
        strong, weak = Probe(1.0), Probe(0.25)
        base = sample(strong, 2.0, 1.0, 4, 1.0, 0, "pixel_art_euler")
        out = sample(Probe(1.0), 2.0, 1.0, 4, 1.0, 0, "pixel_art_euler", autoguide=(weak.call, 2.0, 0.5, 1.0))
        # t = 1.0 and 0.75 and 0.5 are in the window: v = 1 + 2 (1 - 0.25) = 2.5 for those three steps of 0.25
        torch.testing.assert_close(out, base - 3 * 0.25 * 1.5)
        self.assertEqual(weak.calls, [1.0, 0.75, 0.5])


class SamplerWiringTests(unittest.TestCase):
    def run_sampler(self, backend, **kw):
        with patch("pixelart.nodes._backend", return_value=backend), patch("comfy.utils.ProgressBar"), patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ):
            cond = ("Solstice", (torch.ones(1, 2, 3), torch.ones(1, 2, dtype=torch.bool), torch.ones(1, 3)),
                    (torch.zeros(1, 2, 3), torch.ones(1, 2, dtype=torch.bool), torch.zeros(1, 3)))
            return Sampler().generate(Spec("Solstice", Path("m.safetensors")), cond, 7, 4, 1.0, 0, **kw)

    def test_guides_reach_the_sampler(self):
        class Oracle(Probe):
            steps, sampler = 4, "euler"

            def call(self, x, t, cond, guidance, sc=None):
                return (x - torch.zeros_like(x)) / max(t, 1e-3)  # lands on all zeros (half grey, alpha 0)

        (guides,) = SymmetryGuide().build(1.0, 0.0, 1.0, "horizontal")
        guides, _ = StructureGuide().build("circle", 1.0, 0.0, True, False, guides=guides)
        img, mask = self.run_sampler(Oracle(), guides=guides)
        self.assertTrue(torch.equal(img[0, ..., 3] > 0, gd.preset("circle")))
        torch.testing.assert_close(img, torch.flip(img, [2]))

    def test_batch_size_rows_are_their_own_seeds(self):
        class Echo(Probe):
            steps, sampler = 1, "euler"

            def call(self, x, t, cond, guidance, sc=None):
                return x * 0  # x stays the noise: the output shows the start

        from pixelart.nodes import rgba

        img, _ = self.run_sampler(Echo(), batch_size=3)
        self.assertEqual(img.shape, (3, 32, 32, 4))
        for i in range(3):  # row i is what seed 7 + i draws alone
            noise = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(7 + i))
            torch.testing.assert_close(img[i : i + 1], rgba(noise, "Solstice").float() / 255)
        one, _ = self.run_sampler(Echo())
        torch.testing.assert_close(img[:1], one)
        self.assertFalse(torch.equal(img[0], img[1]))

    def test_autoguidance_needs_the_teacher(self):
        class Guided(Probe):
            guided = True
            steps, sampler = 2, "euler"

        (guides,) = AutoguidanceNode().build(1.0, 0.4, 1.0)
        self.assertRaisesRegex(ValueError, "Regular", self.run_sampler, Guided(), guides=guides)
        teacher = Probe(0.0)
        teacher.steps, teacher.sampler = 2, "euler"
        weak = Probe(0.5)
        with patch("pixelart.nodes.Native", return_value=weak) as native:
            self.run_sampler(teacher, guides=guides)
        self.assertEqual(native.call_args.args[4], 1)  # loops1: the same model with its core run once
        self.assertEqual(weak.calls, [1.0, 0.75, 0.5])  # 4 steps; t = 0.25 is outside [0.4, 1]


if __name__ == "__main__":
    unittest.main()
