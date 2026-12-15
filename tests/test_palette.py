"""Palettes: presets and hex lists, colour extraction and reduction, swatches, guidance and snapping in the samplers."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import palette as P  # noqa: E402
from pixelart.nodes import GridSampler, Outpaint, PaletteNode, PaletteSnap, Sampler, Spec  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
RED, GREEN, BLUE, BLACK = (255, 0, 0), (0, 160, 0), (0, 0, 255), (0, 0, 0)


def image(counts, size=10, alpha=True):
    """A [1, size, size, 4] IMAGE with `counts[colour]` pixels of each colour, the rest transparent."""
    px = np.zeros((size * size, 4), np.uint8)
    i = 0
    for color, n in counts.items():
        px[i : i + n, :3] = color
        px[i : i + n, 3] = 255
        i += n
    x = torch.from_numpy(px.reshape(size, size, 4)).float()[None] / 255
    return x if alpha else x[..., :3]


def build(**kwargs):
    args = dict(source="PICO-8", custom_hex="", mode="guide+snap", strength=1.0, t_max=0.3, distance="oklab",
                max_colors=8, method="most_common", bits=0, merge=0.0, min_share=0.0, sort="frequency",
                keep_darkest=False, ignore_background=False, alpha_threshold=0.5, fit_to_image=False)
    args.update(kwargs)
    return PaletteNode().build(**args)


class SourceTests(unittest.TestCase):
    def test_presets_and_hex(self):
        self.assertEqual(len(P.parse_hex(P.PRESETS["PICO-8"])), 16)
        self.assertEqual(len(P.parse_hex(P.PRESETS["Game Boy"])), 4)
        self.assertEqual(P.parse_hex("#ff0000, 00a000\n#ff0000"), (RED, GREEN))
        self.assertRaises(ValueError, P.parse_hex, "#fff")
        self.assertRaises(ValueError, P.parse_hex, " , ")
        self.assertEqual(P.to_hex((RED, GREEN)), "#ff0000, #00a000")

    def test_swatch_is_a_preview_image(self):
        sw = P.swatch((RED, GREEN, BLUE), block=8, gap=2)
        self.assertEqual(sw.shape, (1, 2 + 8 + 2, 2 + 3 * 10, 3))
        self.assertEqual(sw.dtype, torch.float32)
        torch.testing.assert_close(sw[0, 4, 4], torch.tensor([1.0, 0.0, 0.0]))
        torch.testing.assert_close(sw[0, 4, 14], torch.tensor([0.0, 160 / 255, 0.0]))
        torch.testing.assert_close(sw[0, 0, 0], torch.tensor([0.2, 0.2, 0.2]))
        self.assertEqual(P.swatch(tuple((i, i, i) for i in range(20)), block=4, per_row=16, gap=1).shape, (1, 11, 81, 3))


class ExtractionTests(unittest.TestCase):
    def px(self, counts):
        return P.pixels(image(counts))

    def test_pixels(self):
        self.assertEqual(len(self.px({RED: 5, GREEN: 3})), 8)  # transparent pixels ignored
        rgb = image({RED: 5, GREEN: 3}, alpha=False)  # RGB: the black ground is opaque unless masked
        self.assertEqual(len(P.pixels(rgb)), 100)
        self.assertEqual(len(P.pixels(rgb, ignore_background=True)), 8)
        mask = (image({RED: 5, GREEN: 3})[0, ..., 3] < 0.5).float()[None]
        self.assertEqual(len(P.pixels(rgb, mask)), 8)

    def test_most_common_bits_and_share(self):
        near = (250, 3, 3)
        px = self.px({RED: 40, near: 20, GREEN: 30, BLUE: 9, BLACK: 1})
        cols, counts = P.reduce(px, 3, bits=0, merge=0)
        self.assertEqual(cols, (RED, GREEN, near))
        cols, counts = P.reduce(px, 3, bits=5, merge=0)  # red and near-red share a 5-bit bucket
        self.assertEqual(len(cols), 3)
        self.assertEqual(int(counts[0]), 60)
        cols, _ = P.reduce(px, 8, bits=0, merge=0, min_share=0.05)
        self.assertNotIn(BLACK, cols)
        cols, _ = P.reduce(px, 3, bits=0, merge=0.05)  # near-red merges into red after picking
        self.assertEqual(cols[:2], (RED, GREEN))
        self.assertNotIn(near, cols)

    def test_keep_darkest_and_sort(self):
        px = self.px({RED: 40, GREEN: 30, BLUE: 9, BLACK: 1})
        cols, _ = P.reduce(px, 2, bits=0, merge=0, keep_darkest=True)
        self.assertEqual(cols, (RED, BLACK))
        cols, _ = P.reduce(px, 4, bits=0, merge=0, sort="luminance")
        self.assertEqual(cols[0], BLACK)

    def test_methods(self):
        px = self.px({RED: 30, (200, 0, 0): 10, GREEN: 30, (0, 120, 0): 10, BLUE: 20})
        for method in P.METHODS:
            cols, counts = P.reduce(px, 3, method, bits=0, merge=0)
            self.assertLessEqual(len(cols), 3, method)
            self.assertEqual(int(np.sum(counts)) if method != "most_common" else 80, 100 if method != "most_common" else 80)
            hues = {int(np.argmax(c)) for c in cols}
            self.assertEqual(hues, {0, 1, 2}, method)  # one red, one green, one blue
        # k-means is deterministic and returns real colours of the image
        a, _ = P.reduce(px, 3, "k_means", bits=0, merge=0)
        b, _ = P.reduce(px, 3, "k_means", bits=0, merge=0)
        self.assertEqual(a, b)
        self.assertLessEqual(set(a), {RED, (200, 0, 0), GREEN, (0, 120, 0), BLUE})
        self.assertRaises(ValueError, P.reduce, px, 3, "other")

    def test_fit_preset_to_image(self):
        px = self.px({(250, 10, 60): 50, (20, 220, 60): 30})
        colors = P.fit(P.parse_hex(P.PRESETS["PICO-8"]), px, 2)
        self.assertEqual(colors, ((0xFF, 0x00, 0x4D), (0x00, 0xE4, 0x36)))


class SnapTests(unittest.TestCase):
    def test_quantize_keeps_alpha_and_transparency(self):
        pal = P.Palette((RED, BLUE))
        x = torch.tensor([[0.8, -0.9, -0.7, 1.0], [-0.9, -0.8, 0.9, 1.0], [0.3, 0.3, 0.3, -1.0]]).T.reshape(1, 4, 1, 3)
        q = P.quantize(x, pal)
        torch.testing.assert_close(q[0, :, 0, 0], torch.tensor([1.0, -1.0, -1.0, 1.0]))
        torch.testing.assert_close(q[0, :, 0, 1], torch.tensor([-1.0, -1.0, 1.0, 1.0]))
        torch.testing.assert_close(q[0, :, 0, 2], x[0, :, 0, 2])  # transparent: untouched
        self.assertTrue(torch.equal(P.snap(x, P.Palette((RED,), mode="guide")), x))  # guide alone does not snap

    def test_oklab_keeps_reds_red(self):
        """Dark red: plain RGB picks PICO-8's brown, OKLab with doubled colour axes its red."""
        pico = P.parse_hex(P.PRESETS["PICO-8"])
        x = torch.tensor([200 / 127.5 - 1, 40 / 127.5 - 1, 50 / 127.5 - 1, 1.0]).reshape(1, 4, 1, 1)
        ok = P.nearest(x, P.Palette(pico, distance="oklab"))
        rgb = P.nearest(x, P.Palette(pico, distance="rgb"))
        to8 = lambda v: tuple(int(round(float(c))) for c in (v[0, :3, 0, 0] + 1) * 127.5)  # noqa: E731
        self.assertEqual(to8(ok), (0xFF, 0x00, 0x4D))
        self.assertEqual(to8(rgb), (0xAB, 0x52, 0x36))

    def test_snap_node(self):
        (palette, _, _) = build(source="custom", custom_hex="#ff0000 #0000ff")
        img = image({(200, 30, 30): 4, (20, 20, 220): 4})
        (out,) = PaletteSnap().snap(img, palette)
        self.assertEqual(out.shape, img.shape)
        torch.testing.assert_close(out[0, 0, 0], torch.tensor([1.0, 0.0, 0.0, 1.0]))
        torch.testing.assert_close(out[0, 0, 5], torch.tensor([0.0, 0.0, 1.0, 1.0]))
        torch.testing.assert_close(out[0, 9, 9], img[0, 9, 9])
        (rgb,) = PaletteSnap().snap(img[..., :3], palette)
        self.assertEqual(rgb.shape[-1], 3)


class LockTests(unittest.TestCase):
    def sprite(self, seed=0, b=2):
        x = torch.rand((b, 4, 16, 16), generator=torch.Generator().manual_seed(seed)) * 2 - 1
        x[:, 3] = torch.where(x[:, 3] > -0.5, 1.0, -1.0)
        return x

    def test_weight_schedules(self):
        ramp = P.Palette((RED, BLUE), t_max=0.5)
        self.assertEqual((P.weight(ramp, 0.6), P.weight(ramp, 0.5)), (0.0, 0.0))
        self.assertAlmostEqual(P.weight(ramp, 0.25), 0.5)
        self.assertAlmostEqual(P.weight(ramp, 0.0), 1.0)
        flat = P.Palette((RED, BLUE), t_max=0.5, schedule="flat", strength=0.7)
        self.assertEqual((P.weight(flat, 0.6), P.weight(flat, 0.4)), (0.0, 0.7))

    def test_tone_match(self):
        gb = P.parse_hex(P.PRESETS["Game Boy"])
        self.assertTrue(P.tone_palette(gb))
        self.assertTrue(P.tone_palette((BLACK, (255, 255, 255))))
        self.assertFalse(P.tone_palette(P.parse_hex(P.PRESETS["PICO-8"])))
        # all-dark greys: colour match puts every pixel on the dark entry, tone match spreads them over both
        x = torch.cat([torch.linspace(-0.8, -0.2, 16).view(1, 1, 1, 16).expand(1, 3, 16, 16),
                       torch.ones(1, 1, 16, 16)], 1)
        duo = ((27, 31, 59), (232, 227, 211))
        self.assertTrue((P.assign(x, P.Palette(duo, match="colour")) == 0).all())
        share = P.assign(x, P.Palette(duo)).float().mean()   # auto: tone for two colours
        self.assertTrue(0.3 < share < 0.7)

    def test_sprite_colors_outline_dither(self):
        x = self.sprite()
        pal = P.Palette(P.parse_hex(P.PRESETS["PICO-8"]), sprite_colors=3)
        q = P.quantize(x, pal)
        for row in q:
            px = row[:3].permute(1, 2, 0)[row[3] > 0]
            self.assertLessEqual(len(torch.unique(px, dim=0)), 3)
        torch.testing.assert_close(q[:, 3], x[:, 3])
        light = P.Palette(((200, 200, 200), (255, 240, 220)), outline=0.3, match="colour")
        out = P.quantize(x, light)
        dark = P._dark(x, 0.3)
        self.assertTrue(dark.any())
        self.assertTrue((out[:, :3][dark.expand(-1, 3, -1, -1)] == -1).all())   # black, not in the palette
        dith = P.quantize(x, P.Palette((BLACK, (255, 255, 255))), dither=0.2)
        torch.testing.assert_close(dith[:, 3], x[:, 3])
        self.assertFalse(torch.equal(dith, P.quantize(x, P.Palette((BLACK, (255, 255, 255))))))

    def test_scheme(self):
        x = torch.ones(1, 4, 1, 3)
        x[0, :3, 0, 0] = torch.tensor([0.35, 0.6, 0.35]) * 2 - 1   # green -> turned red
        x[0, :3, 0, 1] = 0.0                                     # grey stays
        x[0, 3, 0, 2] = -1.0                                     # transparent stays
        pal = P.Palette((RED, (0, 0, 0)), mode="scheme", strength=0.6, t_max=0.6)
        out = P.snap(x, pal)
        r, g, b = ((out[0, :3, 0, 0] + 1) / 2).tolist()
        self.assertTrue(r > g and r > b)
        torch.testing.assert_close(out[0, :, 0, 1:], x[0, :, 0, 1:], atol=1e-3, rtol=0)
        hook = P.guide(pal)
        self.assertTrue(torch.equal(hook(x, 0.9), x))
        half = hook(x, 0.3)
        self.assertFalse(torch.allclose(half, x))
        self.assertIsNone(P.guide(P.Palette((RED,), mode="snap")))

    def test_guide_hook_keeps_alpha_and_transparent_pixels(self):
        x = self.sprite(3)
        hook = P.guide(P.Palette(P.parse_hex(P.PRESETS["NES"]), sprite_colors=4))
        y = hook(x, 0.1)
        torch.testing.assert_close(y[:, 3], x.clamp(-1, 1)[:, 3])
        clear = (x[:, 3:] <= 0).expand(-1, 3, -1, -1)
        torch.testing.assert_close(y[:, :3][clear], x[:, :3][clear])
        self.assertTrue(torch.equal(hook(x, 0.9), x))


class NodeTests(unittest.TestCase):
    def test_palette_node(self):
        palette, swatch, hex_ = build(source="Game Boy")
        self.assertEqual(len(palette.colors), 4)
        self.assertEqual((palette.mode, palette.t_max, palette.distance), ("guide+snap", 0.3, "oklab"))
        self.assertEqual(swatch.shape[-1], 3)
        self.assertEqual(hex_.count("#"), 4)
        ref = image({RED: 40, GREEN: 30, BLUE: 9, BLACK: 1})
        palette, _, hex_ = build(source="reference image", image=ref, max_colors=2)
        self.assertEqual(palette.colors, (RED, GREEN))
        palette, _, _ = build(source="PICO-8", image=ref, fit_to_image=True, max_colors=3)
        self.assertEqual(len(palette.colors), 3)
        self.assertRaisesRegex(ValueError, "image input", build, source="reference image")
        defaults = {k: v[1].get("default") for k, v in PaletteNode.INPUT_TYPES()["required"].items()}
        self.assertEqual((defaults["method"], defaults["max_colors"], defaults["bits"]), ("most_common", 8, 5))

    def test_lock_defaults_and_options(self):
        opt = PaletteNode.INPUT_TYPES()["optional"]
        req = PaletteNode.INPUT_TYPES()["required"]
        self.assertEqual((req["t_max"][1]["default"], opt["schedule"][1]["default"], opt["match"][1]["default"]),
                         (0.5, "ramp", "auto"))
        self.assertIn("Endesga 32", req["source"][0])
        self.assertIn("scheme", req["mode"][0])
        # new inputs are optional (after every saved widget), so older workflows keep their widget order
        self.assertEqual(list(req)[-1], "fit_to_image")
        palette, _, _ = build(source="Endesga 32", schedule="flat", match="colour", sprite_colors=6, outline=0.2,
                              dither=0.1)
        self.assertEqual(len(palette.colors), 32)
        self.assertEqual((palette.schedule, palette.match, palette.sprite_colors, palette.outline, palette.dither),
                         ("flat", "colour", 6, 0.2, 0.1))
        self.assertEqual(build()[0].schedule, "ramp")   # old workflows without the optional inputs get the defaults

    def test_optional_palette_input(self):
        for cls in (Sampler, GridSampler, Outpaint):
            self.assertEqual(cls.INPUT_TYPES()["optional"]["palette"][0], "PALETTE")


class Probe:
    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
    sampler = "heun"

    def call(self, x, t, cond, guidance, sc):
        return x - cond[0].reshape(-1, 1, 1, 1) * 0.1


def condition(value):
    return torch.full((1, 1, 1), float(value)), torch.ones(1, 1, dtype=torch.bool), torch.full((1, 1), float(value))


class SamplerTests(unittest.TestCase):
    def run_sampler(self, **kwargs):
        with patch("pixelart.nodes._backend", return_value=Probe()), patch("comfy.utils.ProgressBar"), patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ):
            return Sampler().generate(Spec("Solstice", Path("unused.safetensors")),
                                      ("Solstice", condition(3), condition(0)), 7, 0, 4.0, 0, **kwargs)[0]

    def test_unconnected_is_unchanged_and_palette_applies(self):
        plain = self.run_sampler()
        self.assertTrue(torch.equal(plain, self.run_sampler(palette=None)))
        (palette, _, _) = build(source="Game Boy")
        out = self.run_sampler(palette=palette)
        allowed = {tuple(round(v / 255, 6) for v in c) for c in palette.colors}
        opaque = out[0][out[0, ..., 3] > 0.5]
        self.assertTrue(len(opaque))
        self.assertLessEqual({tuple(round(float(v), 6) for v in p[:3]) for p in opaque}, allowed)
        # transparency is decided by the model, not the palette
        self.assertTrue(torch.equal(out[..., 3], plain[..., 3]))
        guide_only = self.run_sampler(palette=build(source="Game Boy", mode="guide")[0])
        self.assertEqual(guide_only.shape, plain.shape)

    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "palette.api.json").read_text())
        kinds = [n["class_type"] for n in graph.values()]
        self.assertIn("PixelArtPalette", kinds)
        self.assertIn("LoadImage", kinds)
        self.assertIn("PreviewImage", kinds)
        sources = {n["inputs"]["source"] for n in graph.values() if n["class_type"] == "PixelArtPalette"}
        self.assertIn("reference image", sources)


if __name__ == "__main__":
    unittest.main()
