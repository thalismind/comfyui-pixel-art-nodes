import json
import unittest
from pathlib import Path

import torch

from pixelart.to_sprite import ImageToSprite

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"


def run(image, cells=28, alpha_cut=0.5, mask=None):
    return ImageToSprite().convert(image, cells, alpha_cut, mask)


class ImageToSpriteTests(unittest.TestCase):
    def test_sprite_size_passes_through_pixel_for_pixel(self):
        img = torch.rand(1, 32, 32, 4)
        img[..., 3] = (img[..., 3] > 0.5).float()
        out, transparency = run(img)
        opaque = img[..., 3:] > 0
        torch.testing.assert_close(out[..., :3], img[..., :3] * opaque)
        torch.testing.assert_close(out[..., 3], img[..., 3])
        torch.testing.assert_close(transparency, 1 - img[..., 3])

    def test_small_picture_is_centred(self):
        img = torch.zeros(1, 10, 6, 4)
        img[..., 0] = 1
        img[..., 3] = 1
        out, _ = run(img)
        self.assertEqual(out.shape, (1, 32, 32, 4))
        opaque = out[0, ..., 3] > 0
        ys, xs = opaque.nonzero(as_tuple=True)
        self.assertEqual((ys.min().item(), ys.max().item(), xs.min().item(), xs.max().item()), (11, 20, 13, 18))

    def test_large_picture_is_cropped_and_scaled_to_28_cells(self):
        img = torch.zeros(1, 400, 400, 4)
        img[0, 100:300, 150:250] = torch.tensor([0.2, 0.4, 0.6, 1.0])  # 200 high x 100 wide
        out, _ = run(img)
        opaque = out[0, ..., 3] > 0
        ys, xs = opaque.nonzero(as_tuple=True)
        self.assertEqual((ys.max() - ys.min() + 1).item(), 28)
        self.assertEqual((xs.max() - xs.min() + 1).item(), 14)
        self.assertEqual((ys.min().item(), xs.min().item()), (2, 9))
        torch.testing.assert_close(out[0][opaque][:, :3], torch.tensor([0.2, 0.4, 0.6]).expand(int(opaque.sum()), 3))
        self.assertTrue((out[0][~opaque] == 0).all())

    def test_alpha_is_binary_and_edge_cells_are_cut(self):
        img = torch.zeros(1, 64, 64, 4)
        img[0, :, :, 3] = 1
        img[0, :, 40:, 3] = 0.4   # partly covered columns drop below the cut
        img[0, :, :, :3] = 0.5
        out, _ = run(img)
        self.assertTrue(set(out[..., 3].unique().tolist()) <= {0.0, 1.0})
        self.assertTrue((out[..., 3].sum(1).sum(1) > 0).all())

    def test_rgb_with_load_image_mask(self):
        rgb = torch.full((1, 64, 64, 3), 0.8)
        mask = torch.ones(1, 64, 64)       # LoadImage: 1 = transparent
        mask[:, 16:48, 8:56] = 0
        out, transparency = run(rgb, mask=mask)
        ys, xs = (out[0, ..., 3] > 0).nonzero(as_tuple=True)
        self.assertEqual(((ys.max() - ys.min() + 1).item(), (xs.max() - xs.min() + 1).item()), (19, 28))
        torch.testing.assert_close(transparency, 1 - out[..., 3])

    def test_rgb_without_mask_is_a_filled_rectangle(self):
        out, _ = run(torch.full((1, 64, 32, 3), 0.3))
        self.assertEqual(int((out[0, ..., 3] > 0).sum()), 28 * 14)

    def test_example_workflow_uses_sdedit_from_the_grid(self):
        graph = json.loads((EXAMPLES / "api" / "doodle-to-sprite.api.json").read_text())
        by_type = {}
        for node_id, n in graph.items():
            by_type.setdefault(n["class_type"], []).append((node_id, n))
        (edit_id, edit), = by_type["PixelArtEdit"]
        self.assertEqual((edit["inputs"]["mode"], edit["inputs"]["strength"]), ("sdedit", 0.85))
        (grid_id, _), = by_type["PixelArtImageToSprite"]
        self.assertEqual(edit["inputs"]["image"][0], grid_id)
        (_, lora), = by_type["PixelArtLoRA"]
        self.assertEqual((lora["inputs"]["adapter"], lora["inputs"]["strength"]), ("doodle.safetensors", 0.6))


if __name__ == "__main__":
    unittest.main()
