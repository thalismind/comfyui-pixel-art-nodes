"""Joint tileset sampling: layout, windows, seam tying and the node, with a stand-in model."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import tileset as T
from pixelart.nodes import Spec, TilesetSampler

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def edges_match(tiles, seam):
    """Tiles with the same edge type share that edge's `seam` pixels, so any legal map joins as the sheet does."""
    for i in range(16):
        for j in range(16):
            a, b = T.corners(i), T.corners(j)  # top-left, top-right, bottom-right, bottom-left
            for same, edge in (
                ((a[0], a[1]) == (b[0], b[1]), (..., slice(None, seam), slice(None))),  # top
                ((a[1], a[2]) == (b[1], b[2]), (..., slice(None), slice(-seam, None))),  # right
                ((a[3], a[2]) == (b[3], b[2]), (..., slice(-seam, None), slice(None))),  # bottom
                ((a[0], a[3]) == (b[0], b[3]), (..., slice(None), slice(None, seam))),  # left
            ):
                if same:
                    torch.testing.assert_close(tiles[i][edge], tiles[j][edge])


class LayoutTests(unittest.TestCase):
    def test_sheet_holds_every_tile_once(self):
        self.assertEqual(sorted(i for row in T.sheet_tiles() for i in row), list(range(16)))
        # Shifted windows are full tiles of their center vertex's material.
        self.assertEqual(set(T.windows()[16:]), {0, 15})

    def test_prompts(self):
        """The LoRA's prompt format, as the 16-sampler tileset example used it."""
        prompts = [T.prompt(i, "gold coins", "red velvet fabric") for i in range(16)]
        self.assertEqual(prompts[0], "tileset, all red velvet fabric")
        self.assertEqual(prompts[15], "tileset, all gold coins")
        self.assertEqual(
            prompts[1], "tileset, gold coins top-left, red velvet fabric top-right and bottom-right and bottom-left"
        )
        self.assertEqual(prompts[10], "tileset, gold coins top-right and bottom-left, red velvet fabric top-left and bottom-right")
        self.assertEqual(prompts[13], "tileset, gold coins top-left and bottom-right and bottom-left, red velvet fabric top-right")

    def test_example(self):
        graph = json.loads((EXAMPLES / "tileset.api.json").read_text())
        (sampler,) = [n for n in graph.values() if n["class_type"] == "PixelArtTilesetSampler"]
        self.assertEqual(sampler["inputs"]["seam_px"], 4)

    def test_split_join_cut(self):
        x = torch.randn(1, 4, T.SIZE, T.SIZE)
        for shift in (0, 16):
            self.assertTrue(torch.equal(T.join(T.split(x, shift), shift), x))
        w = T.split(x, 16)
        self.assertTrue(torch.equal(w[0], x[0, :, 16:48, 16:48]))
        self.assertTrue(torch.equal(w[15, :, :16, :16], x[0, :, -16:, -16:]))
        tiles = T.cut(x)
        for r, row in enumerate(T.sheet_tiles()):
            for c, i in enumerate(row):
                self.assertTrue(torch.equal(tiles[i], x[0, :, 32 * r : 32 * r + 32, 32 * c : 32 * c + 32]))

    def test_tie(self):
        ids = T.seam_classes(4)
        # Each of the 2 x 4 edge types (24 x 8 pixels) appears 4 times on the sheet, each 8 x 8 corner 8 times.
        self.assertEqual(Counter(Counter(ids[ids >= 0].tolist()).values()), {4: 2 * 4 * 24 * 8, 8: 2 * 8 * 8})
        self.assertTrue((T.seam_classes(0) < 0).all())
        self.assertRaises(ValueError, T.seam_classes, 17)
        x = torch.randn(1, 4, T.SIZE, T.SIZE)
        tie = T.Tie(4, "cpu")
        tied = tie.copy(x)
        torch.testing.assert_close(tie.mean(tied), tied)
        edges_match(T.cut(tied), 4)
        edges_match(T.cut(tie.mean(x)), 4)
        # Interior pixels are untouched.
        self.assertTrue(torch.equal(tied[..., 4:28, 4:28], x[..., 4:28, 4:28]))


class Probe:
    """A model whose velocity reveals which prompt each window got."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
    sampler = "heun"

    def __init__(self):
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append((tuple(x.shape), cond))
        return x - cond[0].reshape(1, 1, 1, 1)


class SheetTests(unittest.TestCase):
    def test_window_mean(self):
        probe = Probe()
        conds = [(torch.tensor(float(i)),) for i in range(32)]
        x = torch.zeros(1, 4, T.SIZE, T.SIZE)
        v = T.sheet_call(probe, T.Tie(0, "cpu"))(x, 0.5, conds, 1.0)
        self.assertEqual({c[0] for c in probe.calls}, {(1, 4, 32, 32)})
        self.assertEqual(len(probe.calls), 32)
        # Tile (0, 0) is window 0; its top-left quarter also lies in shifted window 15 (condition 31), its
        # bottom-right quarter in shifted window 0 (condition 16).
        self.assertEqual(float(v[0, 0, 0, 0]), -(0 + 31) / 2)
        self.assertEqual(float(v[0, 0, 31, 31]), -(0 + 16) / 2)

    def test_node(self):
        probe = Probe()
        prompts = []

        def encode(model, clip, prompt):
            prompts.append(prompt)
            index = len(prompts) - 1
            return (("Solstice", (torch.tensor(float(index)),), (torch.tensor(-1.0),)),)

        with patch("pixelart.nodes._backend", return_value=probe), patch(
            "pixelart.nodes.ClipEncode.encode", side_effect=encode
        ), patch("comfy.utils.ProgressBar") as bar, patch(
            "comfy.model_management.throw_exception_if_processing_interrupted"
        ):
            tiles, sheet = TilesetSampler().generate(
                Spec("Solstice", Path("unused.safetensors")), None, "gold", "sand", 7, 0, 4.0, 3
            )
        self.assertEqual(tiles.shape, (16, 32, 32, 4))
        self.assertEqual(sheet.shape, (1, 128, 128, 4))
        self.assertEqual(sorted(prompts), sorted(T.prompt(i, "gold", "sand") for i in range(16)))
        self.assertEqual(bar.return_value.update_absolute.call_args_list[-1].args[2][1].size, (512, 512))
        for r, row in enumerate(T.sheet_tiles()):
            for c, i in enumerate(row):
                self.assertTrue(torch.equal(tiles[i], sheet[0, 32 * r : 32 * r + 32, 32 * c : 32 * c + 32]))
        edges_match(tiles.permute(0, 3, 1, 2), 4)


class ExampleTests(unittest.TestCase):
    def test_inputs(self):
        spec = TilesetSampler.INPUT_TYPES()
        self.assertEqual(list(spec["required"])[:4], ["model", "clip", "first_material", "second_material"])
        self.assertNotIn("conditioning", spec["required"])
        self.assertEqual(spec["required"]["seam_px"][1]["default"], 4)


if __name__ == "__main__":
    unittest.main()
