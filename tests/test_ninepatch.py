"""9-patch borders: slicing, tiling and stretching, inside and expand canvases, alpha, batches and presets."""

import unittest

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import ninepatch as np9  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402
from pixelart.sprite_tools import BorderPreset, NinePatch  # noqa: E402


def numbered(h=5, w=6):
    """An opaque border whose red channel is the pixel's index (y * w + x) / 255: every pixel is distinct."""
    b = torch.zeros(h, w, 4)
    b[..., 0] = torch.arange(h * w).reshape(h, w) / 255
    b[..., 3] = 1
    return b


def ids(x):
    return (x[..., 0] * 255).round().long()


def sprite(n=1, h=32, w=32):
    g = torch.Generator().manual_seed(3)
    x = torch.rand(n, h, w, 4, generator=g)
    x[..., 3] = (x[..., 3] > 0.5).float()
    return x


class SliceTests(unittest.TestCase):
    def test_corners_are_copied_and_edges_tile(self):
        b = numbered()  # 6 wide, 5 high; insets left 2, top 1, right 1, bottom 2: the middle is 3 wide, 2 high
        out = np9.nine_slice(b, 13, 9, (2, 1, 1, 2), "tile")
        self.assertEqual(out.shape, (9, 13, 4))
        self.assertTrue(torch.equal(out[:1, :2], b[:1, :2]))
        self.assertTrue(torch.equal(out[:1, -1:], b[:1, -1:]))
        self.assertTrue(torch.equal(out[-2:, :2], b[-2:, :2]))
        self.assertTrue(torch.equal(out[-2:, -1:], b[-2:, -1:]))
        self.assertEqual(ids(out[0, 2:12]).tolist(), [2, 3, 4, 2, 3, 4, 2, 3, 4, 2])  # top edge, cropped at the end
        self.assertEqual(ids(out[1:7, 0]).tolist(), [6, 12, 6, 12, 6, 12])  # left edge
        self.assertEqual(ids(out[1:7, 2:5]).tolist(), [[8, 9, 10], [14, 15, 16]] * 3)  # centre
        same = np9.nine_slice(b, 6, 5, (2, 1, 1, 2), "stretch")
        self.assertTrue(torch.equal(same, b))  # the border's own size: the border itself

    def test_stretch_is_nearest(self):
        b = numbered()
        out = np9.nine_slice(b, 12, 9, (2, 1, 1, 2), "stretch")
        self.assertEqual(ids(out[0, 2:11]).tolist(), [2, 2, 2, 3, 3, 3, 4, 4, 4])
        self.assertEqual(ids(out[1:7, 0]).tolist(), [6, 6, 6, 12, 12, 12])
        self.assertTrue(torch.equal(out[:1, :2], b[:1, :2]))
        self.assertTrue(torch.equal(out[-2:, -1:], b[-2:, -1:]))
        narrow = np9.nine_slice(b, 4, 5, (2, 1, 1, 2), "stretch")  # 3 middle columns into 1: the middle one
        self.assertEqual(ids(narrow[0]).tolist(), [0, 1, 3, 5])
        for fill in np9.FILLS:  # only border pixels, whatever the size
            big = np9.nine_slice(torch.rand(7, 7, 4), 40, 23, (3, 2, 1, 3), fill)
            self.assertEqual(big.shape, (23, 40, 4))
        soft = torch.rand(4, 4, 4)
        values = set(soft.flatten().tolist())
        self.assertLessEqual(set(np9.nine_slice(soft, 19, 11, (1, 1, 1, 1), "stretch").flatten().tolist()), values)

    def test_centre_and_scale(self):
        b = numbered()
        out = np9.nine_slice(b, 10, 8, (2, 1, 1, 2), "tile", centre=False)
        self.assertEqual(float(out[1:6, 2:9].abs().sum()), 0)
        self.assertEqual(float(out[..., 3].sum()), 10 * 8 - 5 * 7)
        self.assertTrue(torch.equal(out[0], np9.nine_slice(b, 10, 8, (2, 1, 1, 2), "tile")[0]))
        double = np9.nine_slice(b, 20, 16, (2, 1, 1, 2), "tile", scale=2)
        self.assertTrue(torch.equal(double[:2, :4], b[:1, :2].repeat_interleave(2, 0).repeat_interleave(2, 1)))
        self.assertTrue(torch.equal(double[::2, ::2], np9.nine_slice(b, 10, 8, (2, 1, 1, 2), "tile")))
        self.assertTrue(torch.equal(double[::2, ::2], double[1::2, 1::2]))

    def test_target_too_small_and_bad_insets(self):
        b = numbered()
        exact = np9.nine_slice(b, 3, 3, (2, 1, 1, 2), "tile")  # just the four corners
        self.assertEqual(ids(exact).tolist(), [[0, 1, 5], [18, 19, 23], [24, 25, 29]])
        self.assertRaisesRegex(ValueError, "2 px wide.*corners", np9.nine_slice, b, 2, 9, (2, 1, 1, 2))
        self.assertRaisesRegex(ValueError, "2 px high.*corners", np9.nine_slice, b, 9, 2, (2, 1, 1, 2))
        self.assertRaisesRegex(ValueError, "corners", np9.nine_slice, b, 7, 9, (2, 1, 1, 2), "tile", True, 3)
        self.assertRaisesRegex(ValueError, "do not fit", np9.nine_slice, b, 9, 9, (4, 1, 3, 2))
        self.assertRaisesRegex(ValueError, "do not fit", np9.nine_slice, b, 9, 9, (-1, 1, 1, 2))
        self.assertRaisesRegex(ValueError, "no edge", np9.nine_slice, b, 9, 9, (3, 1, 3, 2))
        self.assertEqual(np9.nine_slice(b, 6, 9, (3, 1, 3, 2)).shape, (9, 6, 4))  # no middle to fill: fine
        self.assertRaisesRegex(ValueError, "fill", np9.nine_slice, b, 9, 9, (1, 1, 1, 1), "bilinear")
        self.assertRaisesRegex(ValueError, "scale", np9.nine_slice, b, 9, 9, (1, 1, 1, 1), "tile", True, 0)
        whole = np9.nine_slice(b, 12, 10, (0, 0, 0, 0), "tile")  # no insets: the whole image tiles
        self.assertTrue(torch.equal(whole, b.repeat(2, 2, 1)))


class ApplyTests(unittest.TestCase):
    def test_expand_keeps_every_sprite_pixel(self):
        x = sprite()
        b = numbered()[None]
        out = np9.apply(x, b, (2, 1, 1, 2), "expand")
        self.assertEqual(out.shape, (1, 35, 35, 4))
        self.assertTrue(torch.equal(out[0, 1:33, 2:34], x[0]))
        self.assertTrue(torch.equal(out[0, :1, :2], b[0, :1, :2]))
        self.assertTrue(torch.equal(out[0, -2:, -1:], b[0, -2:, -1:]))
        self.assertEqual(float(out[0, 0, :, 3].sum()), 35)  # the border is all around
        padded = np9.apply(x, b, (2, 1, 1, 2), "expand", scale=2, padding=3)
        self.assertEqual(padded.shape, (1, 32 + 6 + 6, 32 + 6 + 6, 4))
        self.assertTrue(torch.equal(padded[0, 5:37, 7:39], x[0]))
        self.assertEqual(float(padded[0, 2:5, 4:-2].abs().sum()), 0)  # the padding, with the centre off
        tall = np9.apply(sprite(1, 16, 24), b, (2, 1, 1, 2), "expand")
        self.assertEqual(tall.shape, (1, 19, 27, 4))

    def test_inside_keeps_the_canvas(self):
        x = sprite()
        x[..., 3] = 1
        frame, insets = np9.preset("outline")
        out = np9.apply(x, frame, insets, "inside")
        self.assertEqual(out.shape, x.shape)
        self.assertTrue(torch.equal(out[0, 1:31, 1:31], x[0, 1:31, 1:31]))
        self.assertTrue(torch.equal(out[0, 0], frame[0, 0, :1].expand(32, 4)))
        under = np9.apply(x, frame, insets, "inside", order="sprite over border")
        self.assertTrue(torch.equal(under, x))  # an opaque sprite covers the border
        clipped = np9.apply(x, frame, insets, "inside", order="sprite over border", fit="clip", padding=2)
        self.assertTrue(torch.equal(clipped[0, 3:29, 3:29], x[0, 3:29, 3:29]))
        self.assertTrue(torch.equal(clipped[0, 0], out[0, 0]))
        self.assertEqual(float(clipped[0, 1:3, 1:31].abs().sum()), 0)
        shrunk = np9.apply(x, frame, insets, "inside", order="sprite over border", fit="shrink")
        self.assertTrue(torch.equal(shrunk[0, 0], out[0, 0]))
        self.assertTrue(torch.equal(shrunk[0, 1:31, 1:31], np9.shrink(x[0], 30, 30)))
        colours = {tuple(v) for v in x[0].reshape(-1, 4).tolist()}
        self.assertLessEqual({tuple(v) for v in shrunk[0, 1:31, 1:31].reshape(-1, 4).tolist()}, colours)
        self.assertRaisesRegex(ValueError, "corners", np9.apply, sprite(1, 4, 4), frame, insets, "inside", scale=3)
        self.assertEqual(np9.apply(sprite(1, 4, 4), frame, insets, "expand", scale=3).shape, (1, 10, 10, 4))
        for name, value in (("mode", "outside"), ("order", "above"), ("fit", "squash")):
            self.assertRaisesRegex(ValueError, name, np9.apply, x, frame, insets, **{name: value})

    def test_shrink_keeps_the_aspect(self):
        s = numbered(4, 8)
        out = np9.shrink(s, 4, 4)
        self.assertEqual(ids(out[1:3]).tolist(), [[1 + 8, 3 + 8, 5 + 8, 7 + 8], [1 + 24, 3 + 24, 5 + 24, 7 + 24]])
        self.assertEqual(float(out[0].abs().sum() + out[3].abs().sum()), 0)
        self.assertTrue(torch.equal(np9.shrink(s, 8, 4), s))
        self.assertEqual(np9.shrink(s, 0, 3).shape, (3, 0, 4))

    def test_alpha(self):
        x = torch.zeros(1, 8, 8, 4)
        x[0, 3:5, 3:5] = torch.tensor([0.2, 0.4, 0.6, 1.0])
        x[0, 0, 0] = torch.tensor([0.9, 0.1, 0.1, 1.0])
        frame, insets = np9.preset("outline")
        out = np9.apply(x, frame, insets, "inside")
        self.assertTrue(torch.equal(out[0, 0, 0], frame[0, 0, 0]))  # border over sprite
        self.assertTrue(torch.equal(out[0, 1:7, 1:7], x[0, 1:7, 1:7]))  # the transparent centre shows the sprite
        self.assertEqual(float(out[0, 1, 1, 3]), 0)
        out = np9.apply(x, frame, insets, "inside", order="sprite over border")
        self.assertTrue(torch.equal(out[0, 0, 0], x[0, 0, 0]))
        self.assertTrue(torch.equal(out[0, 0, 1], frame[0, 0, 1]))
        panel, insets = np9.preset("panel")
        filled = np9.apply(x, panel, insets, "inside", order="sprite over border", centre=True)
        self.assertEqual(float(filled[..., 3].min()), 1)
        self.assertTrue(torch.equal(filled[0, 3, 3], x[0, 3, 3]))
        self.assertTrue(torch.equal(filled[0, 2, 5], panel[0, 2, 2]))
        self.assertEqual(float(np9.apply(x, panel, insets, "inside")[0, 2, 5, 3]), 0)  # centre off by default
        half = torch.tensor([[[[1.0, 0.0, 0.0, 0.5]]]])
        mixed = np9.over(half, torch.tensor([[[[0.0, 0.0, 1.0, 1.0]]]]))
        torch.testing.assert_close(mixed, torch.tensor([[[[0.5, 0.0, 0.5, 1.0]]]]))
        alone = np9.over(half, torch.zeros(1, 1, 1, 4))
        torch.testing.assert_close(alone, half)

    def test_rgb_with_masks(self):
        x = sprite()
        mask = 1 - x[..., 3]
        self.assertTrue(torch.equal(np9.rgba(x[..., :3], mask), x))
        self.assertTrue(torch.equal(np9.rgba(x[..., :3])[..., 3], torch.ones(1, 32, 32)))
        self.assertTrue(torch.equal(np9.rgba(x[..., :3], torch.zeros(1, 64, 64))[..., 3], torch.ones(1, 32, 32)))
        self.assertTrue(torch.equal(np9.rgba(x, torch.ones(1, 32, 32)), x))  # RGBA: the mask is ignored
        self.assertIsNot(np9.rgba(x), x)
        self.assertRaisesRegex(ValueError, "MASK is", np9.rgba, x[..., :3], torch.ones(1, 64, 64))
        self.assertRaisesRegex(ValueError, "MASK batch", np9.rgba, x[..., :3], torch.zeros(3, 32, 32))
        self.assertRaisesRegex(ValueError, "IMAGE", np9.rgba, x[0])

    def test_batches(self):
        xs = sprite(3)
        b = numbered()[None]
        out = np9.apply(xs, b, (2, 1, 1, 2), "expand")
        self.assertEqual(out.shape, (3, 35, 35, 4))
        for i in range(3):
            self.assertTrue(torch.equal(out[i], np9.apply(xs[i : i + 1], b, (2, 1, 1, 2), "expand")[0]))
        borders = torch.stack([numbered(), numbered().flip(0), numbered().flip(1)])
        each = np9.apply(xs, borders, (1, 1, 1, 1), "expand")
        one = np9.apply(xs[:1], borders, (1, 1, 1, 1), "expand")  # one sprite, a border each
        self.assertEqual(one.shape, (3, 34, 34, 4))
        for i in range(3):
            self.assertTrue(torch.equal(each[i, 0, 0], borders[i, 0, 0]))
            self.assertTrue(torch.equal(one[i, 0, 0], borders[i, 0, 0]))
            self.assertTrue(torch.equal(each[i, 1:33, 1:33], xs[i]))
            self.assertTrue(torch.equal(one[i, 1:33, 1:33], xs[0]))
        self.assertRaisesRegex(ValueError, "batches", np9.apply, xs, borders[:2], (1, 1, 1, 1))


class PresetTests(unittest.TestCase):
    def test_presets(self):
        sizes = dict(outline=(3, 1), bevel=(5, 2), rounded=(7, 3), panel=(5, 2))
        self.assertEqual(set(np9.PRESETS), set(sizes))
        for name, (size, inset) in sizes.items():
            with self.subTest(preset=name):
                image, insets = np9.preset(name)
                self.assertEqual(image.shape, (1, size, size, 4))
                self.assertEqual(insets, (inset,) * 4)
                self.assertTrue(torch.equal(image, np9.preset(name)[0]))  # deterministic
                self.assertTrue(torch.equal(image, image.flip(1).flip(2)) or name in ("bevel", "panel"))
                self.assertEqual(set(image[..., 3].flatten().tolist()) - {0.0, 1.0}, set())
                self.assertTrue(torch.equal(image * 255, (image * 255).round()))  # whole 8-bit colours
                self.assertEqual(float(image[0, size // 2, size // 2, 3]), float(name == "panel"))
                out = np9.apply(sprite(2), image, insets, "expand", scale=2)
                self.assertEqual(out.shape, (2, 32 + 4 * inset, 32 + 4 * inset, 4))
        red, _ = np9.preset("outline", 0xFF0000)
        self.assertEqual(red[0, 0, 0].tolist(), [1.0, 0.0, 0.0, 1.0])
        self.assertEqual(float(red[0, 1, 1, 3]), 0)
        round_, _ = np9.preset("rounded")
        self.assertEqual(round_[0, :3, :3, 3].tolist(), [[0, 0, 1], [0, 1, 0], [1, 0, 0]])
        bevel, _ = np9.preset("bevel")
        self.assertGreater(float(bevel[0, 1, 1, 0]), float(bevel[0, 3, 3, 0]))  # light top left, shade bottom right
        self.assertRaisesRegex(ValueError, "preset", np9.preset, "ornate")


class NodeTests(unittest.TestCase):
    def test_nodes(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtNinePatch"], NinePatch)
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtBorderPreset"], BorderPreset)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtNinePatch"], "Pixel Art 9-Patch Border")
        xs = sprite(2)
        spec = NinePatch.INPUT_TYPES()
        defaults = {k: v[1]["default"] for k, v in spec["required"].items() if k != "image"}
        self.assertEqual((defaults["mode"], defaults["fill"], defaults["fit"]), ("inside", "tile", "keep"))
        out, mask = NinePatch().apply(xs, **defaults)  # no border connected: the outline preset
        self.assertEqual(out.shape, xs.shape)
        self.assertTrue(torch.equal(mask, 1 - out[..., 3]))
        self.assertEqual(float(mask[:, 0].sum()), 0)
        self.assertTrue(torch.equal(out[:, 1:31, 1:31], xs[:, 1:31, 1:31]))
        border, transparency, left, top, right, bottom = BorderPreset().make("bevel", 0x1A1C2C)
        self.assertEqual((left, top, right, bottom), (2, 2, 2, 2))
        self.assertTrue(torch.equal(transparency, 1 - border[..., 3]))
        args_ = dict(defaults, mode="expand", left=left, top=top, right=right, bottom=bottom)
        wired, _ = NinePatch().apply(xs, **args_, border=border)
        preset, _ = NinePatch().apply(xs, **dict(args_, preset="bevel", left=0, top=0, right=0, bottom=0))
        self.assertEqual(wired.shape, (2, 36, 36, 4))
        self.assertTrue(torch.equal(wired, preset))
        rgb, _ = NinePatch().apply(xs[..., :3], **args_, border=border[..., :3], mask=1 - xs[..., 3],
                                   border_mask=transparency)
        self.assertTrue(torch.equal(rgb[..., 3], wired[..., 3]))
        self.assertTrue(torch.equal(rgb[:, 2:34, 2:34, 3], xs[..., 3]))
        self.assertRaisesRegex(ValueError, "corners", NinePatch().apply, sprite(1, 3, 3), **dict(defaults, scale=2))


if __name__ == "__main__":
    unittest.main()
