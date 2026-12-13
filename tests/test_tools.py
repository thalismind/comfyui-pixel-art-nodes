"""Item set shared attention, reranker scores, recolour, atlas and FlowEdit, on the CPU without weights."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import atlas, itemset, recolour as rc, rerank as rr  # noqa: E402
from pixelart import edit as E  # noqa: E402
from pixelart.guide_nodes import Reranker, StructureGuide, SymmetryGuide  # noqa: E402
from pixelart.solstice import SolsticeGenerator  # noqa: E402
from pixelart.sprite_tools import Atlas, AtlasSplit, Recolour  # noqa: E402


def tiny():
    torch.manual_seed(0)
    m = SolsticeGenerator(text_dim=8, pool_dim=8, text_tokens=4, cond_dim=16, outer_blocks=1, core_blocks=1,
                          outer_dim=16, core_dim=16, outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16,
                          stem=8, pred="x0", self_cond=True)
    for p in m.parameters():  # leave the zero-initialised identity start, so attention changes show
        torch.nn.init.normal_(p, std=0.2)
    return m.eval()


def inputs(n):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 32, 32, generator=g).expand(n, -1, -1, -1)
    tokens = torch.randn(n, 4, 8, generator=g)
    return x, torch.full((n,), 0.6), torch.randn(n, 8, generator=g), tokens, torch.ones(n, 4, dtype=torch.bool)


class ItemSetTests(unittest.TestCase):
    def test_anchor_row_is_the_plain_sample_and_patch_is_removed(self):
        m = tiny()
        x, t, pool, tokens, mask = inputs(3)
        with torch.no_grad():
            plain = m(x, t, pool, tokens, mask)
            with itemset.shared(m, "enc,dec", 1.0) as mods:
                self.assertEqual(len(mods), 2)
                shared = m(x, t, pool, tokens, mask)
                alone = m(x[:1], t[:1], pool[:1], tokens[:1], mask[:1])
            after = m(x, t, pool, tokens, mask)
        torch.testing.assert_close(shared[:1], plain[:1], atol=1e-5, rtol=0)  # the anchor attends only to itself
        torch.testing.assert_close(alone, plain[:1], atol=1e-5, rtol=0)  # batch 1 is unchanged
        self.assertGreater(float((shared[1:] - plain[1:]).abs().max()), 1e-3)  # the other rows see the anchor
        torch.testing.assert_close(after, plain)  # the patch is gone
        self.assertTrue(all("forward" not in mod.__dict__ for mod in itemset.attention_modules(m, "enc,core,dec")))
        with itemset.shared(m, "enc,dec", 0.0) as mods:  # weight 0: off
            self.assertEqual(mods, [])
        self.assertEqual(itemset.attention_modules(m, "off"), [])

    def test_anchor_attention_reduces_to_plain_for_a_copy(self):
        """A row identical to the anchor sees each key twice at equal weight: the softmax is unchanged."""
        q, k, v = (torch.randn(1, 2, 5, 4, generator=torch.Generator().manual_seed(i)) for i in range(3))
        out = itemset.anchor_attention(q.expand(2, -1, -1, -1), k.expand(2, -1, -1, -1), v.expand(2, -1, -1, -1))
        ref = torch.nn.functional.scaled_dot_product_attention(q, k, v)
        torch.testing.assert_close(out, ref.expand(2, -1, -1, -1), atol=1e-5, rtol=0)


def clean_sprite():
    x = np.zeros((32, 32, 4), np.uint8)
    x[8:24, 10:22] = (200, 60, 60, 255)
    x[8:24, 10] = x[8:24, 21] = x[8, 10:22] = x[23, 10:22] = (20, 10, 10, 255)  # outline
    return x


class RerankTests(unittest.TestCase):
    def test_metrics(self):
        x = clean_sprite()
        m = rr.structure_metrics(x)
        self.assertEqual((m["components"], m["fragment_px"], m["stray"], m["holes"], m["edge_touch"]), (1, 0, 0, 0, 0))
        self.assertAlmostEqual(m["outline_cov"], 1.0)
        self.assertAlmostEqual(m["sym_iou"], 1.0)
        bad = x.copy()
        bad[2, 2] = bad[29, 30] = (200, 200, 200, 255)  # two stray specks
        bad[14:16, 14:16, 3] = 0  # a hole
        mb = rr.structure_metrics(bad)
        self.assertEqual((mb["components"], mb["fragment_px"], mb["stray"], mb["holes"]), (3, 2, 2, 4))
        self.assertLess(rr.badness(m), rr.badness(mb))
        self.assertEqual(rr.structure_metrics(np.zeros((32, 32, 4), np.uint8))["empty"], 1)

    def test_plan(self):
        self.assertEqual(rr.plan("auto", "red apple", True), {"structure", "siglip"})
        self.assertEqual(rr.plan("auto", "open hand, five fingers", True), {"structure", "siglip", "self-loss"})
        self.assertEqual(rr.plan("auto", "open hand", False), {"structure", "siglip"})
        self.assertEqual(rr.plan("structure+siglip", "", False), {"structure", "siglip"})
        self.assertEqual(rr.plan("self-loss", "", True), {"self-loss"})

    def test_node_ranks_clean_first_and_skips_siglip(self):
        good = clean_sprite()
        bad = good.copy()
        bad[0:3, 0:3] = (90, 200, 90, 255)  # a fragment on the canvas edge
        worse = bad.copy()
        worse[29:32, 28:32] = (90, 90, 200, 255)
        batch = torch.from_numpy(np.stack([worse, good, bad])).float() / 255
        missing = (None, "SigLIP skipped (OSError: not cached)")
        with patch("pixelart.rerank.siglip_scores", return_value=missing):
            top, mask, ranked, report = Reranker().rank(batch, "auto", 2, "red box")
        self.assertTrue(torch.equal(ranked, batch[[1, 2, 0]]))
        self.assertTrue(torch.equal(top, batch[[1, 2]]))
        self.assertTrue(torch.equal(mask, 1 - top[..., 3]))
        self.assertIn("SigLIP skipped", report)
        with patch("pixelart.rerank.siglip_scores", return_value=missing):  # siglip alone falls back to structure
            _, _, ranked, report = Reranker().rank(batch, "siglip", 1, "red box")
        self.assertTrue(torch.equal(ranked, batch[[1, 2, 0]]))
        self.assertIn("structure instead", report)
        with patch("pixelart.rerank.siglip_scores", return_value=(np.array([0.9, 0.1, 0.5]), None)):
            _, _, ranked, _ = Reranker().rank(batch, "siglip", 1, "red box")
        self.assertTrue(torch.equal(ranked, batch[[0, 2, 1]]))  # siglip alone: highest similarity first
        self.assertRaisesRegex(ValueError, "model", Reranker().rank, batch, "self-loss", 1, "")

    def test_guides_add_mask_iou_and_symmetry(self):
        a = np.zeros((32, 32, 4), np.uint8)
        a[8:24, 8:24] = (120, 120, 120, 255)
        b = np.zeros((32, 32, 4), np.uint8)
        b[4:28, 12:20] = (120, 120, 120, 255)
        batch = torch.from_numpy(np.stack([b, a])).float() / 255
        mask = torch.zeros(1, 32, 32)
        mask[0, 8:24, 8:24] = 1
        guides, _ = StructureGuide().build("mask", 1.0, 0.2, False, False, mask=mask)
        (guides,) = SymmetryGuide().build(1.0, 0.5, 1.0, "horizontal", guides)
        _, _, ranked, report = Reranker().rank(batch, "structure", 1, "", guides=guides)
        self.assertTrue(torch.equal(ranked[0], batch[1]))  # the square matches the mask
        self.assertIn("mask IoU", report)

    def test_self_loss(self):
        x0 = torch.zeros(2, 4, 32, 32)
        x0[1] = 0.5
        loss = rr.self_loss(lambda xt, t: (xt - torch.zeros_like(xt)) / t, x0)  # a model that always predicts zeros
        self.assertAlmostEqual(float(loss[0]), 0.0, places=6)
        self.assertAlmostEqual(float(loss[1]), 0.25, places=5)


class RecolourTests(unittest.TestCase):
    def sprite(self):
        x = torch.zeros(1, 8, 8, 4)
        x[0, :4, :, :] = torch.tensor([0.25, 0.6, 0.3, 1.0])  # green cluster (two shades)
        x[0, 2:4, :, :3] = torch.tensor([0.15, 0.4, 0.2])
        x[0, 4:6, :, :] = torch.tensor([0.55, 0.35, 0.2, 1.0])  # brown
        x[0, 6, :, :] = torch.tensor([0.5, 0.5, 0.5, 1.0])  # grey
        x[0, 7, :, :3] = torch.tensor([0.25, 0.6, 0.3])  # green but transparent
        return x

    def test_only_the_cluster_changes(self):
        x = self.sprite()
        out, sel = rc.recolour(x, "colour", 0x40994D, tolerance=30, hue_shift=180)
        self.assertTrue(torch.equal(sel[0, :4], torch.ones(4, 8)))
        self.assertEqual(int(sel.sum()), 32)
        self.assertTrue(torch.equal(out[0, 4:], x[0, 4:]))  # brown, grey, transparent: bit for bit
        self.assertTrue(torch.equal(out[..., 3], x[..., 3]))
        self.assertFalse(torch.equal(out[0, :4, :, :3], x[0, :4, :, :3]))
        # lightness is kept (to 8-bit rounding), so the two shades keep their order
        from pixelart.palette import oklab

        lab_in, lab_out = oklab(x[0, :4, 0, :3]), oklab(out[0, :4, 0, :3])
        torch.testing.assert_close(lab_out[:, 0], lab_in[:, 0], atol=0.01, rtol=0)
        self.assertGreater(float(lab_out[0, 0]), float(lab_out[2, 0]))
        # a full turn is the identity
        same, _ = rc.recolour(x, "colour", 0x40994D, tolerance=30, hue_shift=0)
        torch.testing.assert_close(same, x, atol=1 / 255, rtol=0)

    def test_sources(self):
        x = self.sprite()
        _, sel = rc.recolour(x, "most common", k=1, tolerance=20)
        self.assertTrue(torch.equal(sel[0, :2], torch.ones(2, 8)))  # the lighter green has 16 px, more than any
        _, sel_brown = rc.recolour(x, "most common", k=3, tolerance=20)
        self.assertTrue(torch.equal(sel_brown[0, 4:6], torch.ones(2, 8)))
        self.assertEqual(int(sel_brown[0, :4].sum()), 0)
        _, sel = rc.recolour(x, "dominant hue", tolerance=20)
        self.assertEqual(int(sel[0, :4].sum()), 32)
        self.assertRaisesRegex(ValueError, "grey", rc.recolour, x, "colour", 0x808080)
        self.assertRaisesRegex(ValueError, "only", rc.recolour, x, "most common", 0, 9)
        out, mask = Recolour().apply(x[..., :3], "colour", 0x40994D, 1, 30, 90, 1.0, mask=1 - x[..., 3])
        self.assertEqual(int(mask.sum()), 32)  # RGB + transparency mask: the transparent green row is left alone
        self.assertTrue(torch.equal(out[0, 7], x[0, 7, :, :3]))


class AtlasTests(unittest.TestCase):
    def test_round_trip(self):
        imgs = torch.rand(7, 32, 32, 4)
        for cols, pad, ext in ((0, 1, 0), (3, 2, 1), (7, 0, 0), (2, 4, 4)):
            sheet, frames = atlas.pack(imgs, cols, pad, ext)
            meta = json.loads(frames)
            c = cols or 3
            self.assertEqual(sheet.shape, (1, -(-7 // c) * (32 + 2 * pad), c * (32 + 2 * pad), 4))
            back = atlas.split(sheet, 32, 32, pad, cols, 7)
            self.assertTrue(torch.equal(back, imgs))
            for f, im in zip(meta["frames"], imgs):
                self.assertTrue(torch.equal(sheet[0, f["y"] : f["y"] + 32, f["x"] : f["x"] + 32], im))
        sheet, _ = atlas.pack(imgs, 3, 2, 1)
        self.assertTrue(torch.equal(sheet[0, 1, 2:34], imgs[0, 0]))  # extruded top edge
        self.assertTrue(torch.equal(sheet[0, 0], torch.zeros(108, 4)))  # beyond the extrusion: transparent

    def test_nodes(self):
        imgs = torch.rand(5, 16, 24, 4)
        sheet, mask, frames = Atlas().pack(imgs, 2, 1, 0)
        self.assertTrue(torch.equal(mask, 1 - sheet[..., 3]))
        back, _ = AtlasSplit().split(sheet, 24, 16, 1, 2, 5)
        self.assertTrue(torch.equal(back, imgs))
        self.assertEqual(AtlasSplit().split(sheet, 24, 16, 1, 0, 0)[0].shape[0], 6)  # every full cell
        rgb_back, _ = AtlasSplit().split(sheet[..., :3], 24, 16, 1, 2, 5, mask=mask)
        self.assertTrue(torch.equal(rgb_back[..., 3], imgs[..., 3]))
        self.assertRaisesRegex(ValueError, "count", AtlasSplit().split, sheet, 24, 16, 1, 2, 9)


class Oracle:
    """Velocity (x - target[cond]) / t: points straight at a per-prompt target."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 10
    sampler = "heun"

    def __init__(self, targets):
        self.targets = targets
        self.sc = []

    def call(self, x, t, cond, guidance, sc):
        self.sc.append(sc)
        return (x - self.targets[float(cond[0].flatten()[0])]) / t


def condition(value):
    return (torch.full((1, 1, 1), float(value)), torch.ones(1, 1, dtype=torch.bool), torch.full((1, 1), float(value)))


class FlowEditTests(unittest.TestCase):
    def test_same_prompt_keeps_the_sprite_and_edit_moves_by_the_difference(self):
        x = torch.randn(1, 4, 32, 32, generator=torch.Generator().manual_seed(4))
        src, tgt = torch.zeros(1, 4, 32, 32), torch.zeros(1, 4, 32, 32)
        tgt[:, 0, 4:8] = 0.5
        model = Oracle({1.0: src, 2.0: tgt, 0.0: src})
        same = E.sample(model, x, condition(1), condition(0), 10, 1.0, 0, "flowedit", source=condition(1))
        torch.testing.assert_close(same, x)
        out = E.sample(model, x, condition(2), condition(0), 10, 1.0, 0, "flowedit", source=condition(1), n_max=0.8)
        torch.testing.assert_close(out, x + tgt - src, atol=1e-5, rtol=0)  # exact for a straight-line model
        self.assertTrue(all(s is None for s in model.sc))  # fresh noisy pairs: no self-conditioning input
        calls = []
        model.call = lambda x, t, c, g, sc: calls.append(round(t, 4)) or torch.zeros_like(x)
        E.sample(model, x, condition(2), condition(0), 10, 1.0, 0, "flowedit", source=condition(1), n_avg=2)
        self.assertEqual(calls[0], 0.8)
        self.assertEqual(len(calls), 8 * 2 * 2)  # t = 0.8 .. 0.1, two draws, target and source
        self.assertRaisesRegex(ValueError, "source", E.sample, model, x, condition(2), condition(0), 10, 1.0, 0,
                               "flowedit")

    def test_node_defaults(self):
        from pixelart.nodes import Edit

        spec = Edit.INPUT_TYPES()
        self.assertIn("flowedit", spec["required"]["mode"][0])
        self.assertEqual(spec["optional"]["n_max"][1]["default"], 0.8)
        self.assertEqual(list(spec["optional"])[-2:], ["n_max", "n_avg"])  # new widgets after the 0.1 ones


class ExampleTests(unittest.TestCase):
    def test_shape_first_example(self):
        root = Path(__file__).resolve().parents[1] / "example_workflows"
        graph = json.loads((root / "api" / "shape-first.api.json").read_text())
        kinds = {n["class_type"]: n["inputs"] for n in graph.values()}
        self.assertEqual(kinds["PixelArtModelPicker"]["student"], "student-10-step")
        self.assertEqual(kinds["PixelArtSampler"]["batch_size"], 32)
        self.assertEqual((kinds["PixelArtSymmetryGuide"]["strength"], kinds["PixelArtSymmetryGuide"]["t_start"]),
                         (1.0, 0.5))
        self.assertEqual(kinds["PixelArtStructureGuide"]["shape"], "shield")
        self.assertEqual(kinds["PixelArtReranker"]["top_k"], 4)


if __name__ == "__main__":
    unittest.main()
