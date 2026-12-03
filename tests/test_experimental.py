import unittest
import torch
from pixelart.experimental import BorderRepair, GridDownsample, OutlineBox


class PixelTests(unittest.TestCase):
    def test_grid_methods(self):
        tile = torch.tensor([[0, 0], [1, 1]], dtype=torch.float32)[
            None, :, :, None
        ].expand(2, -1, -1, 3)
        mask = torch.zeros(1, 2, 2)
        for method, expected in [
            ("color vote", 1.0),
            ("center", 1.0),
            ("median", 127 / 255),
        ]:
            result, m = GridDownsample().reduce(tile, 2, method, mask)
            self.assertEqual(result.shape, (2, 1, 1, 4))
            torch.testing.assert_close(result[..., 0], torch.full_like(m, expected))
            self.assertFalse(m.any())
        self.assertRaises(ValueError, GridDownsample().reduce, tile, 3, "center")
        self.assertRaises(
            ValueError, GridDownsample().reduce, tile, 2, "center", torch.ones(4, 5)
        )

    def test_diagonal_border(self):
        # Hole at (5,5); the light pixel at (6,6) touches it ONLY diagonally.
        image = torch.zeros(2, 15, 15, 4)
        image[:, 1:-1, 1:-1, 3] = 1
        image[:, 2:-2, 2:-2, :3] = 0.8
        image[:, 4:7, 4:7, :3] = 0
        image[:, 5, 5, 3] = 0
        image[:, 6, 6, :3] = 0.8
        before = image.clone()
        for mode, expected in [("4-neighbor", 0.8), ("8-neighbor", 0.0)]:
            out, mask = BorderRepair().fix(image, mode)
            self.assertAlmostEqual(out[0, 6, 6, 0].item(), expected)
            self.assertTrue(torch.equal(mask, 1 - image[..., 3]))
            self.assertTrue(torch.equal(out[0], out[1]))
            self.assertTrue(torch.equal(image, before))

    def test_missing_and_double(self):
        image = torch.zeros(1, 12, 12, 4)
        image[:, 1:11, 1:11, 3] = 1
        image[:, 2:10, 2:10, :3] = 0.8
        image[:, 1, 4, :3] = 0.8
        image[:, 2, 7, :3] = 0
        out, _ = BorderRepair().fix(image, "4-neighbor")
        self.assertEqual(out[0, 1, 4, 0].item(), 0.0)
        self.assertAlmostEqual(out[0, 2, 7, 0].item(), 0.8)

    def test_outline_box(self):
        p = torch.ones(1, 8, 8, 3)
        mask = torch.ones(1, 8, 8)
        mask[:, 2:6, 2:6] = 0
        out, m = OutlineBox().reduce(p, 2, mask)
        self.assertEqual(out.shape, (1, 6, 6, 4))
        self.assertEqual((m == 0).sum(), 4)
        self.assertTrue((out[..., 0] == out[..., 3]).all())
