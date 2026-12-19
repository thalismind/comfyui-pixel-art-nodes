"""Sprite Composite: pixel-exact alpha-over, placement (centre, bottom, as drawn, offsets, scale, clipping), masks,
the protect modes, and the cohesion pass through Pixel Art Inpaint with a stand-in model."""

import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import composite as cp  # noqa: E402
from pixelart.composite import SpriteComposite  # noqa: E402
from pixelart.equip_nodes import Inpaint  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402

RED, BLUE, GREEN = torch.tensor([1.0, 0, 0]), torch.tensor([0, 0, 1.0]), torch.tensor([0, 1.0, 0])


def sprite(size=32, box=(10, 20, 12, 18), colour=RED):
    """A transparent size x size RGBA sprite with one opaque rectangle rows box[0]:box[1], columns box[2]:box[3]."""
    x = torch.zeros(1, size, size, 4)
    y0, y1, x0, x1 = box
    x[0, y0:y1, x0:x1, :3] = colour
    x[0, y0:y1, x0:x1, 3] = 1
    return x


def background(size=32, colour=BLUE, rgb=True):
    x = torch.zeros(1, size, size, 3 if rgb else 4)
    x[..., :3] = colour
    if not rgb:
        x[..., 3] = 1
    return x


def run(node_sprite, node_bg, width=32, height=32, resize="nearest", anchor="centre", scale=1, offset_x=0,
        offset_y=0, protect="edge ring", outside=2, inside=1, **kw):
    return SpriteComposite().composite(node_sprite, node_bg, width, height, resize, anchor, scale, offset_x, offset_y,
                                       protect, outside, inside, **kw)


def box_of(mask):
    """(top, bottom, left, right) of the 1s in a [H, W] mask, exclusive ends."""
    ys, xs = mask.nonzero(as_tuple=True)
    return ys.min().item(), ys.max().item() + 1, xs.min().item(), xs.max().item() + 1


class CompositeMathTests(unittest.TestCase):
    def test_alpha_over_is_exact(self):
        out, _, mask = run(sprite(), background(), anchor="as drawn")
        self.assertEqual(out.shape, (1, 32, 32, 4))
        inside = mask[0].bool()
        torch.testing.assert_close(out[0][inside][:, :3], RED.expand(int(inside.sum()), 3), atol=0, rtol=0)
        torch.testing.assert_close(out[0][~inside][:, :3], BLUE.expand(int((~inside).sum()), 3), atol=0, rtol=0)
        self.assertTrue(torch.all(out[..., 3] == 1))  # an RGB background is opaque
        self.assertEqual(set(out.unique().tolist()), {0.0, 1.0})  # no blended colours anywhere

    def test_soft_alpha_is_cut_not_blended(self):
        s = sprite()
        s[0, 10:20, 12:18, 3] = 0.6  # above the cut: opaque, its colour pasted as it is
        s[0, 10:12, 12:18, 3] = 0.4  # below the cut: transparent
        out, _, mask = run(s, background(), anchor="as drawn")
        self.assertEqual(int(mask.sum()), 8 * 6)
        torch.testing.assert_close(out[0, 15, 14, :3], RED)
        torch.testing.assert_close(out[0, 10, 14, :3], BLUE)

    def test_as_drawn_keeps_position(self):
        _, _, mask = run(sprite(), background(), anchor="as drawn")
        self.assertEqual(box_of(mask[0]), (10, 20, 12, 18))

    def test_centre_centres_the_visible_pixels(self):
        _, _, mask = run(sprite(box=(0, 6, 0, 4)), background(), anchor="centre")
        self.assertEqual(box_of(mask[0]), (13, 19, 14, 18))  # 6x4 centred in 32x32

    def test_bottom_anchor_and_offsets(self):
        _, _, mask = run(sprite(), background(), anchor="bottom")
        self.assertEqual(box_of(mask[0]), (22, 32, 13, 19))  # lowest opaque row on row 31
        _, _, mask = run(sprite(), background(), anchor="bottom", offset_x=-5, offset_y=-2)
        self.assertEqual(box_of(mask[0]), (20, 30, 8, 14))
        _, _, mask = run(sprite(), background(), anchor="centre", offset_x=3, offset_y=4)
        self.assertEqual(box_of(mask[0]), (15, 25, 16, 22))

    def test_offsets_clip_at_the_edge(self):
        _, _, mask = run(sprite(), background(), anchor="centre", offset_x=14)
        top, bottom, left, right = box_of(mask[0])
        self.assertEqual((left, right), (27, 32))  # 6 wide from column 27: one column cut off
        self.assertEqual(int(mask.sum()), 10 * 5)
        _, _, mask = run(sprite(), background(), anchor="centre", offset_x=100)
        self.assertEqual(int(mask.sum()), 0)

    def test_integer_scale_is_nearest(self):
        s = sprite(box=(0, 2, 0, 2))
        s[0, 0, 0, :3] = GREEN  # one green corner pixel becomes a 3x3 block
        out, _, mask = run(s, background(), anchor="centre", scale=3)
        self.assertEqual(box_of(mask[0]), (13, 19, 13, 19))
        torch.testing.assert_close(out[0, 13:16, 13:16, :3], GREEN.expand(3, 3, 3), atol=0, rtol=0)
        torch.testing.assert_close(out[0, 16:19, 16:19, :3], RED.expand(3, 3, 3), atol=0, rtol=0)

    def test_rgb_sprite_with_mask(self):
        s = sprite()[..., :3].clone()
        s[...] = RED  # the whole RGB tile is red; the mask cuts it out
        transparency = torch.ones(1, 32, 32)
        transparency[0, 4:8, 4:10] = 0
        _, _, mask = run(s, background(), anchor="as drawn", sprite_mask=transparency)
        self.assertEqual(box_of(mask[0]), (4, 8, 4, 10))
        _, _, mask = run(s, background(), anchor="as drawn")  # no mask: an RGB sprite is opaque
        self.assertEqual(int(mask.sum()), 32 * 32)

    def test_background_alpha_is_the_union(self):
        bg = background(rgb=False)
        bg[0, :, :16, 3] = 0
        bg[0, :, :16, :3] = 0
        out, _, _ = run(sprite(), bg, anchor="as drawn")
        self.assertEqual(out[0, 0, 0, 3].item(), 0.0)
        self.assertEqual(out[0, 15, 14, 3].item(), 1.0)  # sprite over a transparent background pixel
        self.assertEqual(out[0, 0, 20, 3].item(), 1.0)

    def test_background_resize(self):
        big = torch.zeros(1, 64, 64, 3)
        big[0, :, :32] = RED
        big[0, :, 32:] = BLUE
        big[0, ::2, ::2] = GREEN  # a 2x2 checker on every cell: nearest picks one, area averages
        near = cp.fit(cp.to_rgba(big), 32, 32, "nearest")
        area = cp.fit(cp.to_rgba(big), 32, 32, "area")
        self.assertEqual(near.shape, (1, 32, 32, 4))
        self.assertEqual(set(near[..., :3].unique().tolist()), {0.0, 1.0})
        torch.testing.assert_close(area[0, 0, 0, :3], torch.tensor([0.75, 0.25, 0.0]))
        torch.testing.assert_close(area[0, 0, 31, :3], torch.tensor([0.0, 0.25, 0.75]))
        small = background(16)
        out, _, _ = run(sprite(), small, anchor="as drawn")
        self.assertEqual(out.shape, (1, 32, 32, 4))  # 16 -> 32 upscales
        out, _, mask = run(sprite(), background(), width=48, height=40, anchor="bottom")
        self.assertEqual(out.shape, (1, 40, 48, 4))
        self.assertEqual(box_of(mask[0])[1], 40)

    def test_batches_broadcast(self):
        sprites = torch.cat([sprite(), sprite(colour=GREEN)])
        out, _, mask = run(sprites, background(), anchor="as drawn")
        self.assertEqual(out.shape[0], 2)
        torch.testing.assert_close(out[1, 15, 14, :3], GREEN)
        bgs = torch.cat([background(), background(), background()])
        self.assertRaisesRegex(ValueError, "batch", run, sprites, bgs)

    def test_empty_sprite(self):
        out, redraw, mask = run(torch.zeros(1, 32, 32, 4), background())
        self.assertEqual(int(mask.sum()), 0)
        self.assertTrue(torch.all(out[..., 2] == 1))


class ProtectTests(unittest.TestCase):
    def test_modes(self):
        _, none, mask = run(sprite(), background(), anchor="as drawn", protect="none")
        self.assertTrue(torch.all(none == 1))
        _, keep, _ = run(sprite(), background(), anchor="as drawn", protect="keep sprite")
        torch.testing.assert_close(keep, 1 - mask)
        _, ring, _ = run(sprite(), background(), anchor="as drawn", protect="edge ring", outside=2, inside=1)
        # rows 8:22, columns 10:20 grown by 2; minus rows 11:19, columns 13:17 (eroded by 1)
        expected = torch.zeros(1, 32, 32)
        expected[0, 8:22, 10:20] = 1
        expected[0, 11:19, 13:17] = 0
        torch.testing.assert_close(ring, expected)

    def test_ring_inside_zero_keeps_the_whole_sprite(self):
        _, ring, mask = run(sprite(), background(), anchor="as drawn", protect="edge ring", outside=1, inside=0)
        self.assertEqual(float((ring * mask).sum()), 0.0)
        self.assertEqual(int(ring.sum()), 12 * 8 - 10 * 6)

    def test_ring_at_the_canvas_edge(self):
        _, ring, mask = run(sprite(box=(22, 32, 12, 18)), background(), anchor="as drawn", outside=2, inside=1)
        self.assertEqual(ring.shape, (1, 32, 32))
        self.assertEqual(ring[0, 31, 12].item(), 1.0)  # the sprite's bottom-left corner is on its edge
        self.assertEqual(ring[0, 31, 14].item(), 0.0)  # the canvas edge is not an edge of the sprite

    def test_unknown_mode(self):
        self.assertRaises(ValueError, cp.redraw_mask, torch.zeros(1, 32, 32), "blur")


def condition(value, n=1):
    return (torch.full((n, 1, 1), float(value)), torch.ones(n, 1, dtype=torch.bool), torch.full((n, 1), float(value)))


class Oracle:
    """Velocity (x - target) / t: every solver lands on the target (as in test_equip)."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 6
    sampler = "heun"

    def __init__(self, target):
        self.target = target
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append(round(t, 4))
        return (x - self.target) / max(t, 1e-3)


class CohesionPassTests(unittest.TestCase):
    """The workflow's cohesion pass: Sprite Composite -> Pixel Art Inpaint (strength 0.3, edit_mask = redraw_mask)."""

    def cohesion(self, protect, strength=0.3, keep_silhouette=True):
        out, redraw, mask = run(sprite(), background(), anchor="as drawn", protect=protect)
        target = torch.zeros(1, 4, 32, 32)  # a grey, opaque tile: what the 'model' pulls every pixel toward
        target[:, 3] = 1
        model = Oracle(target)
        with patch("pixelart.nodes._backend", return_value=model), patch("comfy.utils.ProgressBar"), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            result, transparency = Inpaint().inpaint(
                Spec("Solstice", Path("unused.safetensors")), ("Solstice", condition(1), condition(0)), out, redraw,
                1, strength, keep_silhouette, 0, 0, 4.0, 0)
        return out, redraw, mask, result, model

    def test_strength_limits_the_steps(self):
        _, _, _, _, model = self.cohesion("none")
        self.assertLessEqual(max(model.calls), 0.3 + 1e-4)  # starts from the composite noised to t = 0.3

    def test_none_changes_the_sprite_too(self):
        out, _, mask, result, _ = self.cohesion("none")
        self.assertGreater((result - out)[..., :3].abs()[mask.bool()].max().item(), 0.1)
        self.assertTrue(torch.all(result[..., 3] == 1))

    def test_keep_sprite_is_pixel_exact(self):
        out, redraw, mask, result, _ = self.cohesion("keep sprite")
        inside = mask.bool()
        torch.testing.assert_close(result[inside], out[inside], atol=1 / 255, rtol=0)
        self.assertGreater((result - out)[..., :3].abs()[~inside].max().item(), 0.1)  # the background moved

    def test_edge_ring_changes_only_the_ring(self):
        out, redraw, _, result, _ = self.cohesion("edge ring")
        fixed = ~redraw.bool()
        torch.testing.assert_close(result[fixed], out[fixed], atol=1 / 255, rtol=0)
        self.assertGreater((result - out)[..., :3].abs()[redraw.bool()].max().item(), 0.1)


class RegistrationTests(unittest.TestCase):
    def test_registered(self):
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtSpriteComposite"], SpriteComposite)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtSpriteComposite"], "Pixel Art Sprite Composite")
        self.assertEqual(SpriteComposite.CATEGORY, "Pixel Art")
        for name, spec in SpriteComposite.INPUT_TYPES()["required"].items():
            if name not in ("sprite", "background"):
                self.assertIn("tooltip", spec[1], name)


if __name__ == "__main__":
    unittest.main()
