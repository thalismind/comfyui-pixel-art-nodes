"""Joint tileset sampling: layout, windows, seam tying and the node, with a stand-in model."""

import json
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import tileset as T
from pixelart.nodes import Spec, TilesetSampler, rgba

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"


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
        # Shifted window (r, c) is centered on vertex (r + 1, c + 1) and takes that material's "all" prompt.
        self.assertEqual(T.windows()[:16], [i for row in T.sheet_tiles() for i in row])
        self.assertEqual(
            T.windows()[16:], [15 if T.vertex(r + 1, c + 1) else 0 for r in range(4) for c in range(4)]
        )
        self.assertEqual(T.windows()[16:].count(15), 8)

    def test_tile_noise(self):
        """Every tile starts from the same noise, which also satisfies the seam ties."""
        noise = T.tile_noise(torch.randn(1, 4, T.SIZE, T.SIZE))
        tiles = T.split(noise, 0)
        for i in range(1, 16):
            self.assertTrue(torch.equal(tiles[i], tiles[0]))
        self.assertTrue(torch.equal(T.Tie(4, "cpu").copy(noise), noise))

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
        for name, mode in (("tileset", "sheet"), ("tileset-compose", "compose")):
            graph = json.loads((EXAMPLES / "api" / f"{name}.api.json").read_text())
            (sampler,) = [n for n in graph.values() if n["class_type"] == "PixelArtTilesetSampler"]
            self.assertEqual(sampler["inputs"]["mode"], mode)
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


def condition(value):
    """A (tokens, mask, pool) condition whose tokens carry `value`."""
    return torch.full((1, 1), float(value)), torch.ones(1, 1, dtype=torch.bool), torch.zeros(1, 1)


class Probe:
    """A model whose velocity, x - value, reveals which prompt each row got."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
    sampler = "heun"

    def __init__(self):
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append((tuple(x.shape), t))
        return x - cond[0].reshape(-1, 1, 1, 1)


class SheetTests(unittest.TestCase):
    def test_window_mean(self):
        probe = Probe()
        x = torch.zeros(1, 4, T.SIZE, T.SIZE)
        v = T.sheet_call(probe, T.Tie(0, "cpu"))(x, 0.5, [condition(i) for i in range(32)], 1.0)
        self.assertEqual([c[0] for c in probe.calls], [(32, 4, 32, 32)])
        wa, ws = T.taper("cpu")
        torch.testing.assert_close(wa + ws, torch.ones_like(wa))
        self.assertGreater(float(wa[0, 0, 16, 16]), 0.99)  # a tile's own window decides its center
        self.assertGreater(float(ws[0, 0, 0, 0]), 0.99)  # the shifted window its corners
        # Tile (0, 0) is window 0. Its top-left corner lies in shifted window 15 (condition 31), its bottom-right
        # corner in shifted window 0 (condition 16), the middle of its left edge in shifted window 3 (condition 19).
        for y, x_, shifted in ((0, 0, 31), (31, 31, 16), (16, 0, 19)):
            expected = -(0 * wa[0, 0, y, x_] + shifted * ws[0, 0, y, x_])
            torch.testing.assert_close(v[0, 0, y, x_], expected)


def run_node(probe, mode, **kwargs):
    prompts = []

    def encode(model, clip, prompt):
        prompts.append(prompt)
        return (("Solstice", condition(len(prompts) - 1), condition(-1)),)

    with patch("pixelart.nodes._backend", return_value=probe), patch(
        "pixelart.nodes.ClipEncode.encode", side_effect=encode
    ), patch("comfy.utils.ProgressBar") as bar, patch("comfy.model_management.throw_exception_if_processing_interrupted"):
        out = TilesetSampler().generate(
            Spec("Solstice", Path("unused.safetensors")), None, "gold", "sand", mode, 7, 0, 4.0, 3, **kwargs
        )
    return out, prompts, bar


class NodeTests(unittest.TestCase):
    def check_outputs(self, tiles, sheet, prompts):
        self.assertEqual(tiles.shape, (16, 32, 32, 4))
        self.assertEqual(sheet.shape, (1, 128, 128, 4))
        self.assertEqual(prompts, [T.prompt(i, "gold", "sand") for i in range(16)])
        for r, row in enumerate(T.sheet_tiles()):
            for c, i in enumerate(row):
                self.assertTrue(torch.equal(tiles[i], sheet[0, 32 * r : 32 * r + 32, 32 * c : 32 * c + 32]))

    def test_sheet(self):
        (tiles, sheet, seed), prompts, bar = run_node(Probe(), "sheet")
        self.check_outputs(tiles, sheet, prompts)
        self.assertEqual(seed, 7)
        self.assertEqual(bar.return_value.update_absolute.call_args_list[-1].args[2][1].size, (512, 512))
        edges_match(tiles.permute(0, 3, 1, 2), 4)

    def test_plain_shares_one_noise(self):
        class Still(Probe):
            def call(self, x, t, cond, guidance, sc):
                self.calls.append((tuple(x.shape), t))
                return torch.zeros_like(x)

        probe = Still()
        (tiles, sheet, seed), prompts, _ = run_node(probe, "plain")
        self.check_outputs(tiles, sheet, prompts)
        self.assertEqual({c[0] for c in probe.calls}, {(16, 4, 32, 32)})
        # Heun, 3 steps, the last an Euler step: 5 evaluations, CFG on t <= 0.75 only.
        self.assertEqual([round(c[1], 4) for c in probe.calls], [1.0] + [0.6667] * 4 + [0.3333] * 4)
        noise = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(7))
        expected = rgba(noise, "Solstice")[0].float() / 255
        for i in range(16):
            self.assertTrue(torch.equal(tiles[i], expected))

    def test_compose(self):
        probe = Probe()
        (tiles, sheet, seed), prompts, _ = run_node(probe, "compose")
        self.check_outputs(tiles, sheet, prompts)
        self.assertEqual({c[0] for c in probe.calls}, {(18, 4, 32, 32)})  # tile0 and tile15 once more, rolled
        u8 = (tiles * 255).round().to(torch.uint8).numpy()
        allowed = {tuple(p) for k in (0, 15) for p in u8[k].reshape(-1, 4)}
        allowed |= {(*(np.array(p[:3], float) * T.SHADOW).astype(np.uint8), p[3]) for p in allowed}
        for k in range(1, 15):
            self.assertLessEqual({tuple(p) for p in u8[k].reshape(-1, 4)}, allowed)

    def test_compose_redraws_with_next_seed(self):
        with patch("pixelart.tileset.upper_share", side_effect=[0.0, 0.9, 0.5]):
            (_, _, seed), _, _ = run_node(Probe(), "compose")
        self.assertEqual(seed, 9)
        with patch("pixelart.tileset.upper_share", return_value=0.0):
            (_, _, seed), _, _ = run_node(Probe(), "compose", tries=2)
        self.assertEqual(seed, 8)  # out of tries: the last seed's set

    def test_fireflow_sheet_only(self):
        probe = Probe()
        run_node(probe, "sheet", solver="pixel_art_fireflow")
        self.assertEqual([round(t, 4) for _, t in probe.calls], [1, .8333, .5, .5, .1667, .1667])
        for mode in ("compose", "plain"):
            with self.assertRaisesRegex(ValueError, "sheet mode"):
                run_node(Probe(), mode, solver="pixel_art_fireflow")

    def test_rejects_other_solvers(self):
        for mode in ("compose", "plain"):
            self.assertRaisesRegex(ValueError, "pixel_art", run_node, Probe(), mode, solver="dpmpp_2m")
        self.assertRaisesRegex(ValueError, "mode", run_node, Probe(), "other")


class ComposeTests(unittest.TestCase):
    def test_bands_and_colors(self):
        rng = np.random.default_rng(0)
        tiles = rng.integers(0, 256, (16, 32, 32, 4), dtype=np.uint8)
        tiles[..., 3] = 255
        tiles[15, ..., :3] = (200, 160, 40)
        tiles[0, ..., :3] = (120, 20, 30)
        out = T.compose(tiles)
        self.assertTrue(np.array_equal(out[[0, 15]], tiles[[0, 15]]))
        colors = {(200, 160, 40), (120, 20, 30), tuple((np.array([120, 20, 30]) * T.SHADOW).astype(np.uint8))}
        self.assertLessEqual({tuple(p) for p in out[1:15, ..., :3].reshape(-1, 3)}, colors)
        # The band's inner row can take a shadow from the tile's interior; the rows outside it are shared.
        edges_match(torch.from_numpy(out).permute(0, 3, 1, 2), T.STUB - 1)
        self.assertGreaterEqual(T.upper_share(out), 0.0)

class ExampleTests(unittest.TestCase):
    def test_inputs(self):
        spec = TilesetSampler.INPUT_TYPES()
        self.assertEqual(
            list(spec["required"])[:5], ["model", "clip", "first_material", "second_material", "mode"]
        )
        self.assertEqual(spec["required"]["mode"][0], ["sheet", "compose", "plain"])
        self.assertNotIn("conditioning", spec["required"])
        self.assertEqual(spec["required"]["seam_px"][1]["default"], 4)


if __name__ == "__main__":
    unittest.main()
