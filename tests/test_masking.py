import unittest
import torch
from pixelart.masking import CornerKey, SilhouetteMasks


class MaskTests(unittest.TestCase):
    def test_diagonal_and_enclosed_key(self):
        p = torch.ones(2, 7, 7, 4)
        p[:, 0, 0, :3] = 0
        p[:, 1, 1, :3] = 0
        p[:, 4, 4, :3] = 0
        p[:, 4, 4, 3] = 0.4
        source = p.clone()
        for mode, expected in [("4-neighbor", 0.0), ("8-neighbor", 1.0)]:
            rgba, m = CornerKey().key(p, "top_left", 1, 0.0, mode)
            self.assertTrue((m[:, 0, 0] == 1).all())
            self.assertTrue((m[:, 1, 1] == expected).all())
            torch.testing.assert_close(rgba[:, 4, 4], source[:, 4, 4])
            self.assertTrue(torch.equal(source, p))

    def test_key_tolerance_and_invalid_patch(self):
        p = torch.zeros(1, 3, 4, 3)
        p[0, 0, 1, 0] = 10 / 255
        p[0, 0, 2, 0] = 11 / 255
        _, mask = CornerKey().key(p, "top_left", 1, 10.0, "4-neighbor")
        self.assertEqual(mask[0, 0, 1], 1)
        self.assertEqual(mask[0, 0, 2], 0)
        self.assertRaises(ValueError, CornerKey().key, p, "all", 4, 0.0, "8-neighbor")

    def test_trainer_threshold_ring_and_mask(self):
        rgb = torch.ones(2, 7, 7, 3)
        alpha = torch.full((1, 7, 7), 127 / 255)
        alpha[:, 2:5, 2:5] = 128 / 255
        out, fg, ring, trans = SilhouetteMasks().convert(rgb, 1 - alpha)
        self.assertEqual(fg.sum(), 18)
        expect = torch.zeros_like(fg)
        expect[:, 1:6, 1:6] = 1
        expect[:, 3, 3] = 0
        self.assertTrue(torch.equal(ring, expect))
        self.assertTrue(torch.equal(fg, 1 - trans))
        self.assertTrue((out == fg[..., None]).all())
