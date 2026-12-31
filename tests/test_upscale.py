"""Upscale: each scaler's rules on small patterns worked out by hand, NumPy and PyTorch giving the same pixels, symmetry,
edges, transparency, batches, the no-new-colours promise and the node's errors."""

import unittest
from fractions import Fraction

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import upscale as up  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS  # noqa: E402

COLOURS = {".": up.CLEAR, "#": 0x000000, "w": 0xFFFFFF, "r": 0xC03020, "g": 0x30A040, "y": 0xE0D020}
LETTERS = {v: k for k, v in COLOURS.items()}
EVERY = [("nearest", 1), ("nearest", 3)] + [(m, s) for m, sizes in up.SCALES.items() for s in sizes]
EXACT = [(m, s) for m, s in EVERY if m != "xBR"]  # the methods that never add a colour


def art(text):
    return np.array([[COLOURS[c] for c in row] for row in text.split()], np.int32)[None]


def text(codes):
    return "\n".join("".join(LETTERS.get(int(v), "?") for v in row) for row in codes[0])


def run(c, method, scale, **kw):
    """The method in NumPy, checked against PyTorch."""
    out, alpha = up.scale_codes(np, c, c, method, scale, **kw)
    t = torch.from_numpy(np.ascontiguousarray(c))
    tout, talpha = up.scale_codes(torch, t, t, method, scale, **kw)
    np.testing.assert_array_equal(out, tout.numpy())
    if alpha is not None:
        np.testing.assert_array_equal(alpha, talpha.numpy())
    return out


def noise(n=6, h=13, w=10, colours=".#wr", seed=0):
    """Random sprites with few colours, so every rule fires often."""
    pick = np.random.default_rng(seed).integers(0, len(colours), (n, h, w))
    return np.array([COLOURS[c] for c in colours], np.int32)[pick]


def image(c):
    """Codes -> a ComfyUI IMAGE."""
    return up.decode(torch.from_numpy(np.ascontiguousarray(c)))


class RuleTests(unittest.TestCase):
    def same(self, codes, expected):
        self.assertEqual(text(codes), "\n".join(expected.split()))

    def test_nearest(self):
        self.same(run(art("#w .r"), "nearest", 2), "##ww ##ww ..rr ..rr")

    def test_scale2x_corner(self):
        # the middle pixel's upper and left neighbours agree and differ from the opposite ones: one corner turns
        self.same(run(art("w#w #ww www"), "Scale2x", 2)[:, 2:4, 2:4], "#w ww")
        # a plain cross of equal neighbours has up == down: nothing changes
        self.same(run(art("w#w #w# w#w"), "Scale2x", 2)[:, 2:4, 2:4], "ww ww")

    def test_scale2x_and_3x_against_the_rule_table(self):
        c = noise(4, 9, 7)
        two, three = run(c, "Scale2x", 2), run(c, "Scale3x", 3)
        for n in range(4):
            p = np.pad(c[n], 1, mode="edge")
            for y in range(9):
                for x in range(7):
                    A, B, C, D, E, F, G, H, I = (int(v) for v in p[y : y + 3, x : x + 3].ravel())
                    a, b = D == B and B != F and D != H, B == F and B != D and F != H
                    d, e = D == H and D != B and H != F, H == F and D != H and B != F
                    self.assertEqual(two[n, 2 * y : 2 * y + 2, 2 * x : 2 * x + 2].ravel().tolist(),
                                     [D if a else E, F if b else E, D if d else E, F if e else E])
                    self.assertEqual(
                        three[n, 3 * y : 3 * y + 3, 3 * x : 3 * x + 3].ravel().tolist(),
                        [D if a else E, B if (a and E != C) or (b and E != A) else E, F if b else E,
                         D if (a and E != G) or (d and E != A) else E, E, F if (b and E != I) or (e and E != C) else E,
                         D if d else E, H if (d and E != I) or (e and E != G) else E, F if e else E])

    def test_scale3x_edge_cells(self):
        # corner rule at the top left; the top edge follows because the centre differs from the top right pixel, the
        # left edge does not because the centre equals the bottom left pixel
        self.same(run(art("w#r #ww www"), "Scale3x", 3)[:, 3:6, 3:6], "##w www www")

    def test_4x_is_twice_2x(self):
        c = noise()
        for method in ("Scale2x", "MMPX"):
            np.testing.assert_array_equal(run(c, method, 4), run(run(c, method, 2), method, 2))

    def test_mmpx_one_to_one_edge(self):
        # a 1 px diagonal: only the light side's corners fill, on both sides of the line
        self.same(run(art("wwwww w#www ww#ww www#w wwwww"), "MMPX", 2),
                  "wwwwwwwwww wwwwwwwwww ww##wwwwww ww###wwwww www###wwww wwww###www wwwww###ww wwwwww##ww wwwwwwwwww "
                  "wwwwwwwwww")

    def test_mmpx_keeps_square_corners(self):
        c = art("...... .####. .####. .####. ......")
        np.testing.assert_array_equal(run(c, "MMPX", 2), run(c, "nearest", 2))
        self.assertGreater((run(c, "Scale2x", 2) != run(c, "nearest", 2)).sum(), 0)  # EPX rounds them

    def test_mmpx_keeps_a_one_pixel_bump(self):
        c = art("wwwwwww wwwwwww www#www ####### wwwwwww wwwwwww")
        np.testing.assert_array_equal(run(c, "MMPX", 2), run(c, "nearest", 2))

    def test_mmpx_intersection(self):
        # the middle pixel is background with two more to its left; above, right and below it a line bends round it.
        # Its right half joins the line
        c = art("wwwwwww wwwwwww www#www wwww#ww www#www wwwwwww wwwwwww")
        self.same(run(c, "MMPX", 2)[:, 6:8, 6:8], "w# w#")
        c[0, 3, 6] = COLOURS["#"]  # line colour again three pixels to the right: a checkerboard, left alone
        self.same(run(c, "MMPX", 2)[:, 6:8, 6:8], "ww ww")

    def test_mmpx_triangle_tip(self):
        # the tip of a white triangle with three other colours around it: its upper half takes the darker colour above
        c = art("ggggggg ggggggg ggy#rgg ggrwygg ggwwwgg gwwwwwg wwwwwww")
        self.same(run(c, "MMPX", 2)[:, 6:8, 6:8], "## ww")
        c[0, 2, 3] = COLOURS["w"] - 1  # the pixel above still differs from the triangle, and is still darker
        self.assertEqual(run(c, "MMPX", 2)[0, 6, 6], COLOURS["w"] - 1)
        c[c == COLOURS["w"]] = COLOURS["#"]  # a black triangle: what is above it is brighter, no change
        self.same(run(c, "MMPX", 2)[:, 6:8, 6:8], "## ##")

    def test_mmpx_two_to_one_edge(self):
        # a line that steps every two pixels: the 1:1 rule fills the pixel beside a step and the 2:1 rule the next one,
        # which leaves runs of six that step by two on every row
        c = art("wwwwwwww wwwwwwww wwwwww## wwww##ww ww##wwww ##wwwwww wwwwwwww wwwwwwww")
        self.same(run(c, "MMPX", 2)[:, 6:10],
                  "wwwwwwww######ww wwwwww######wwww wwww######wwwwww ww######wwwwwwww")

    def test_xbr_coverage(self):
        """The areas under the lines, worked out by hand."""
        rows, whole = up.coverage(2)
        part = [[Fraction(v, whole) for v in row] for row in rows]
        self.assertEqual(part[1], [0, 0, 0, Fraction(1, 2)])
        self.assertEqual(part[2], [0, 0, Fraction(1, 4), Fraction(3, 4)])
        self.assertEqual(part[3], [0, Fraction(1, 4), 0, Fraction(3, 4)])
        self.assertEqual(part[4], [0, Fraction(1, 4), Fraction(1, 4), Fraction(5, 6)])
        rows, whole = up.coverage(3)
        self.assertEqual([Fraction(v, whole) for v in rows[1]],
                         [0, 0, 0, 0, 0, Fraction(1, 8), 0, Fraction(1, 8), Fraction(7, 8)])
        for s in (2, 3, 4):  # the regions' whole areas, in source pixels: 1/8, 1/4, 1/4 and 1/3
            rows, whole = up.coverage(s)
            self.assertEqual([Fraction(sum(row), whole * s * s) for row in rows],
                             [0, Fraction(1, 8), Fraction(1, 4), Fraction(1, 4), Fraction(1, 3)])

    def test_xbr_diagonal(self):
        # white over black along a 45 degree edge: the two half-cut pixels at each step turn mid grey, nothing else
        y, x = np.mgrid[:12, :12]
        c = np.where(x + y < 12, 0xFFFFFF, 0).astype(np.int32)[None]
        expected = run(c, "nearest", 2)[0]
        for i in range(12):
            if i < 11:
                expected[2 * i + 1, 2 * (11 - i) + 1] = 0x808080  # the last white pixel's lower right corner
            if i:
                expected[2 * i, 2 * (12 - i)] = 0x808080  # the first black pixel's upper left corner
        inside = np.s_[6:-6, 6:-6]  # away from the repeated edge pixels
        np.testing.assert_array_equal(run(c, "xBR", 2)[0][inside], expected[inside])

    def test_xbr_leaves_straight_edges(self):
        c = art("wwww wwww #### ####")
        for s in (2, 3, 4):
            np.testing.assert_array_equal(run(c, "xBR", s), run(c, "nearest", s))

    def test_xbr_snap(self):
        c = noise(colours=".#wrgy")
        for s in (2, 3, 4):
            out = run(c, "xBR", s, snap_palette=True)
            for source, sprite in zip(c, out):
                self.assertLessEqual(set(np.unique(sprite)), set(np.unique(source)) | {up.CLEAR})

    def test_thin_outline_is_one_pixel(self):
        c = art("......... .#######. .#rrrrr#. .#rrrrr#. .#rrrrr#. .#######. .........")
        for s in (2, 3):
            out = run(c, up.THIN, s)[0]
            scaled = run(c, "Scale2x" if s == 2 else "Scale3x", s)[0]
            np.testing.assert_array_equal(out == up.CLEAR, scaled == up.CLEAR)  # the silhouette is the scaler's
            middle = out[out.shape[0] // 2]
            self.assertEqual("".join(LETTERS[int(v)] for v in middle), "." * s + "#" + "r" * (7 * s - 2) + "#" + "." * s)
            self.assertEqual((out[:, out.shape[1] // 2] == 0).sum(), 2)

    def test_thin_inner_line(self):
        c = art("rrrrrrrrr rrrrrrrrr rrrrrrrrr ######### rrrrrrrrr rrrrrrrrr rrrrrrrrr")
        for s in (2, 3):
            out = run(c, up.THIN, s)[0]
            self.assertTrue(((out == 0)[:, s:-s].sum(0) == 1).all())
        self.assertTrue((run(c, up.THIN, 3)[0, 10, 3:-3] == 0).all())  # 3x: the middle of the three rows

    def test_thin_keeps_marks_and_fills(self):
        mark = art("rrrrrrr rrrrrrr rrr#rrr rrr#rrr rrrrrrr rrrrrrr")  # a two-pixel eye
        fill = art("rrrrrrr rr###rr rr###rr rr###rr rrrrrrr rrrrrrr")
        for c in (mark, fill):
            for s, scaler in ((2, "Scale2x"), (3, "Scale3x")):
                np.testing.assert_array_equal(run(c, up.THIN, s), run(c, scaler, s))

    def test_thin_all_dark(self):
        """No lighter colour to take: the sprite stays as scaled."""
        c = art("..... .###. .....")
        np.testing.assert_array_equal(run(c, up.THIN, 2), run(c, "Scale2x", 2))


class SharedTests(unittest.TestCase):
    def test_numpy_and_torch_agree(self):
        photo = np.random.default_rng(3).integers(0, 1 << 24, (2, 11, 17)).astype(np.int32)
        for c in (noise(), noise(colours=".#wrgy", seed=1), noise(colours="#w", seed=2), photo):
            for method, scale in EVERY:
                with self.subTest(method=method, scale=scale):
                    run(c, method, scale)
            run(c, "xBR", 3, hard_alpha=False)
            run(c, "xBR", 2, snap_palette=True)

    def test_the_node_picks_a_path_by_size(self):
        """Small and large batches give the same sprites."""
        c = noise(8, 32, 32)
        many = np.concatenate([c] * 7)
        self.assertGreaterEqual(many.size, up.TORCH_FROM)
        self.assertLess(c.size, up.TORCH_FROM)
        for method, scale in EVERY:
            torch.testing.assert_close(up.upscale(image(many), method, scale)[:8], up.upscale(image(c), method, scale),
                                       atol=0, rtol=0)

    def test_symmetry(self):
        c = noise(8, 12, 12, "#wrg" + ".")
        flips = (lambda x: x[:, ::-1], lambda x: x[:, :, ::-1], lambda x: x.swapaxes(1, 2))
        for method, scale in EVERY:
            if method == up.THIN:
                continue  # an even line has no middle: thinning has to pick a side
            with self.subTest(method=method, scale=scale):
                turned = np.rot90(c, axes=(1, 2)).copy()
                np.testing.assert_array_equal(run(turned, method, scale), np.rot90(run(c, method, scale), axes=(1, 2)))
                if method == "xBR":
                    continue  # its choice between two equally near colours is not mirrored
                for flip in flips:
                    np.testing.assert_array_equal(run(flip(c).copy(), method, scale), flip(run(c, method, scale)))

    def test_xbr_flips_without_ties(self):
        """With one foreground colour there is no such choice, and xBR mirrors too."""
        c = noise(8, 12, 12, "#w")
        for s in (2, 3, 4):
            np.testing.assert_array_equal(run(c[:, :, ::-1].copy(), "xBR", s), run(c, "xBR", s)[:, :, ::-1])

    def test_no_new_colours(self):
        for c in (noise(), noise(colours=".#wrgy", seed=4)):
            for method, scale in EXACT:
                for match in (True, False):
                    out = up.encode(up.upscale(image(c), method, scale, match)).numpy()
                    for source, sprite in zip(c, out):
                        self.assertLessEqual(set(np.unique(sprite)), set(np.unique(source)) | {up.CLEAR}, method)

    def test_sizes_edges_and_flat_images(self):
        for h, w in ((1, 1), (1, 5), (4, 1), (2, 3), (24, 40)):
            for method, scale in EVERY:
                flat = np.full((2, h, w), COLOURS["r"], np.int32)
                out = up.upscale(image(flat), method, scale)
                self.assertEqual(tuple(out.shape), (2, h * scale, w * scale, 4))
                torch.testing.assert_close(out, image(np.full((2, h * scale, w * scale), COLOURS["r"], np.int32)),
                                           atol=0, rtol=0)
                empty = up.upscale(torch.zeros(1, h, w, 4), method, scale)
                self.assertEqual(float(empty.abs().sum()), 0)

    def test_batches_are_independent(self):
        c = noise(5, 9, 9, ".#wrgy", 5)
        for method, scale in EVERY:
            together = up.upscale(image(c), method, scale)
            for n in range(5):
                torch.testing.assert_close(together[n : n + 1], up.upscale(image(c[n : n + 1]), method, scale),
                                           atol=0, rtol=0)


class TransparencyTests(unittest.TestCase):
    def test_hidden_colours_do_not_matter(self):
        x = image(noise(4, 12, 12, "..#wr", 6))
        messy = x.clone()
        clear = x[..., 3] == 0
        messy[clear] = torch.cat([torch.rand(int(clear.sum()), 3), torch.zeros(int(clear.sum()), 1)], -1)
        for method, scale in EVERY:
            for hard in (True, False):
                torch.testing.assert_close(up.upscale(messy, method, scale, True, hard),
                                           up.upscale(x, method, scale, True, hard), atol=0, rtol=0)

    def test_alpha_stays_hard(self):
        x = image(noise(4, 12, 12, "..#wr", 7))
        for method, scale in EVERY:
            self.assertLessEqual(set(up.upscale(x, method, scale)[..., 3].unique().tolist()), {0.0, 1.0})

    def test_xbr_soft_alpha_has_no_fringe(self):
        x = image(noise(4, 12, 12, "..r", 8))
        out = up.upscale(x, "xBR", 4, hard_alpha=False)
        soft = (out[..., 3] > 0) & (out[..., 3] < 1)
        self.assertTrue(soft.any())
        shown = out[out[..., 3] > 0][:, :3]  # one colour in, the same colour at every opacity
        torch.testing.assert_close(shown, image(art("r"))[0, 0, :, :3].expand_as(shown), atol=0, rtol=0)

    def test_soft_input_is_cut(self):
        x = torch.full((1, 5, 5, 4), 0.8)
        x[0, 1:4, 1:4, 3] = 0.3
        for method, scale in EVERY:
            alpha = up.upscale(x, method, scale)[0, ..., 3]
            self.assertEqual((float(alpha[0, 0]), float(alpha[(5 * scale) // 2, (5 * scale) // 2])), (1.0, 0.0))


class SimilarTests(unittest.TestCase):
    def test_near_colours_count_as_one(self):
        c = art("w#w #ww www")
        c[0, 0, 1] = 0x040302  # almost the black of its neighbour
        on, off = (up.encode(up.upscale(image(c), "Scale2x", 2, match)).numpy() for match in (True, False))
        self.assertEqual(on[0, 2, 2], 0x000000)  # the corner turned, in a colour of the source
        self.assertEqual(off[0, 2, 2], 0xFFFFFF)
        self.assertIn(0x040302, on)  # and the near colour itself is still there

    def test_radius_and_order(self):
        c = np.array([[[0, 0, 0, 8, 9, up.CLEAR]]], np.int32)
        self.assertEqual(up.similar(c)[0, 0].tolist(), [0, 0, 0, 0, 9, up.CLEAR])
        white = np.array([[[0xFFFFFF, 0xFFFFFF, up.CLEAR]]], np.int32)
        self.assertEqual(up.similar(white).tolist(), white.tolist())


class NodeTests(unittest.TestCase):
    def test_registered(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtUpscale"], up.Upscale)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtUpscale"], "Pixel Art Upscale")

    def test_outputs(self):
        x = image(noise(2, 16, 24))
        out, mask = up.Upscale().upscale(x, "Scale3x", 3, True, True, False)
        self.assertEqual((out.shape, mask.shape), ((2, 48, 72, 4), (2, 48, 72)))
        self.assertEqual(out.dtype, torch.float32)
        torch.testing.assert_close(mask, 1 - out[..., 3])

    def test_load_image_mask(self):
        x = image(noise(2, 8, 8))
        with_mask = up.Upscale().upscale(x[..., :3], "MMPX", 2, True, True, False, mask=1 - x[..., 3])[0]
        torch.testing.assert_close(with_mask, up.Upscale().upscale(x, "MMPX", 2, True, True, False)[0])
        opaque = up.Upscale().upscale(x[..., :3], "MMPX", 2, True, True, False)[1]
        self.assertEqual(float(opaque.sum()), 0)

    def test_errors_name_the_sizes(self):
        x = image(noise(1, 4, 4))
        for method, scale, message in (("Scale2x", 3, r"Scale2x scales by 2x or 4x, not 3x.*Scale3x, xBR, thin lines"),
                                       ("Scale3x", 2, r"Scale3x scales by 3x, not 2x"),
                                       ("MMPX", 3, r"MMPX scales by 2x or 4x"),
                                       ("xBR", 5, r"xBR scales by 2x or 3x or 4x, not 5x. For 5x use: nearest"),
                                       (up.THIN, 4, r"thin lines .* scales by 2x or 3x"),
                                       ("nearest", 0, r"from 1 to 32"), ("hq2x", 2, "method must be one of")):
            with self.assertRaisesRegex(ValueError, message):
                up.upscale(x, method, scale)

    def test_every_method_is_listed(self):
        spec = up.Upscale.INPUT_TYPES()["required"]
        self.assertEqual(spec["method"][0], list(up.METHODS))
        self.assertEqual(len(up.METHODS), 6)


if __name__ == "__main__":
    unittest.main()
