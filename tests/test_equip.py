"""Equipment nodes: masked inpaint keeps every unmasked pixel, RePaint jumps, DiffEdit masks, colour masks,
extraction and paper-doll layering, with stand-in models."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import equip as eq  # noqa: E402
from pixelart.equip_nodes import Inpaint, ItemExtract, ItemMask, PaperDoll  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, Spec  # noqa: E402


def condition(value, n=1):
    return (torch.full((n, 1, 1), float(value)), torch.ones(n, 1, dtype=torch.bool), torch.full((n, 1), float(value)))


def knight():
    """A grey body (8:28 x 10:22) holding a red 'sword' (rows 4:20, column 24)."""
    x = torch.full((1, 4, 32, 32), -1.0)
    x[0, :3, 8:28, 10:22] = -0.2
    x[0, 3, 8:28, 10:22] = 1
    x[0, :, 4:20, 24] = torch.tensor([0.8, -0.8, -0.8, 1.0])[:, None]
    return x


class Oracle:
    """A model whose velocity (x - target) / t points at a target picked by the prompt's value: every solver lands
    on it. Prompt value 1 -> `a`, anything else -> `b`."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 6
    sampler = "heun"

    def __init__(self, a, b=None):
        self.a, self.b = a, a if b is None else b
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append(round(t, 4))
        pick = (cond[2][:, :1] == 1).float()[:, :, None, None]
        target = pick * self.a + (1 - pick) * self.b
        return (x - target) / max(t, 1e-3)


class InpaintTests(unittest.TestCase):
    def test_unmasked_pixels_are_exact(self):
        x = knight()
        target = torch.zeros(1, 4, 32, 32)
        target[:, 3] = 1
        keep = torch.ones(1, 1, 32, 32)
        keep[..., 4:20, 22:27] = 0
        out = eq.inpaint(Oracle(target), x, keep, condition(1), condition(0), 6, 4.0, 0, resample=2)
        torch.testing.assert_close(out * keep, eq.clean(x) * keep, atol=0, rtol=0)
        # inside the mask the model's target lands
        torch.testing.assert_close(out[:, :, 4:20, 22:27], eq.clean(target)[:, :, 4:20, 22:27], atol=1e-3, rtol=0)

    def test_keep_all_returns_the_input_and_keep_none_is_txt2img(self):
        x = knight()
        out = eq.inpaint(Oracle(torch.zeros(1, 4, 32, 32)), x, torch.ones(1, 1, 32, 32), condition(1), condition(0),
                         4, 4.0, 0)
        torch.testing.assert_close(out, eq.clean(x))
        target = knight().flip(-1)
        out = eq.inpaint(Oracle(target), x, torch.zeros(1, 1, 32, 32), condition(1), condition(0), 6, 4.0, 0,
                         resample=0)
        torch.testing.assert_close(out, eq.clean(target), atol=1e-3, rtol=0)

    def test_resample_cost_and_strength_grid(self):
        model = Oracle(torch.zeros(1, 4, 32, 32))
        keep = torch.ones(1, 1, 32, 32)
        keep[..., :4, :4] = 0
        eq.inpaint(model, knight(), keep, condition(1), condition(1), 4, 1.0, 0, resample=2)
        # 4 Heun steps (last Euler): 7 evaluations, plus 2 redone steps on each of the first 3 (2 evaluations each)
        self.assertEqual(len(model.calls), 7 + 3 * 2 * 2)
        model.calls.clear()
        eq.inpaint(model, knight(), keep, condition(1), condition(1), 4, 1.0, 0, resample=0, strength=0.5)
        self.assertEqual(model.calls[0], 0.5)

    def test_renoise_up_is_the_flow_path(self):
        """x_{t0} from x_{t1} on the path has mean (1 - t0) x0 and standard deviation t0."""
        torch.manual_seed(0)
        x0, t1, t0 = 0.5, 0.3, 0.6
        xt1 = (1 - t1) * x0 + t1 * torch.randn(200_000)
        up = eq.renoise_up(xt1, t1, t0, torch.randn(200_000))
        self.assertAlmostEqual(up.mean().item(), (1 - t0) * x0, places=2)
        self.assertAlmostEqual(up.std().item(), t0, places=2)


class MaskTests(unittest.TestCase):
    def test_diffedit_finds_the_changed_item(self):
        a = knight()
        b = a.clone()
        b[0, :, 4:20, 24] = torch.tensor([-0.8, -0.8, 0.8, 1.0])[:, None]  # the query's sword is blue
        rel = eq.diffedit(Oracle(a, b), a, condition(1), condition(0), condition(1), 1.0, 0, draws=2)
        mask = eq.map_to_mask(rel, 0.5, 1, (a[:, 3:] > 0).float(), 4)
        self.assertEqual(mask[0, 0, 4:20, 24].min().item(), 1.0)
        self.assertEqual(mask[0, 0, 26:, :8].max().item(), 0.0)
        self.assertEqual(mask[0, 0, 12:24, 12:20].max().item(), 0.0)  # the body is left out

    def test_despeckle_and_grow(self):
        m = torch.zeros(1, 1, 32, 32)
        m[..., 5:15, 5:15] = 1
        m[..., 8:10, 8:10] = 0  # a hole
        m[..., 25, 25] = 1  # a speck
        out = eq.despeckle(m)
        self.assertEqual(out[..., 8:10, 8:10].min().item(), 1.0)
        self.assertEqual(out[..., 25, 25].item(), 0.0)
        self.assertEqual(eq.grow(out, 1).sum().item(), 12 * 12)
        self.assertEqual(eq.grow(eq.grow(out, 1), -1).sum().item(), 100)

    def test_colour_mask(self):
        x = knight()
        self.assertEqual(eq.colour_mask(x, "red").sum().item(), 16)
        self.assertEqual(eq.colour_mask(x, "blue").sum().item(), 0)
        self.assertEqual(eq.colour_mask(x, "grey").sum().item(), 20 * 12)


class LayerTests(unittest.TestCase):
    def test_extract_setup_centres_and_keeps(self):
        x = knight()
        m = torch.zeros(1, 1, 32, 32)
        m[..., 4:20, 24] = 1
        layer, keep, (dy, dx) = eq.extract_setup(x, m, pad=2)
        self.assertEqual(eq.bbox(layer[0, 3] > 0), (8, 24, 15, 16))
        self.assertEqual((dy, dx), (4, -9))
        self.assertEqual(keep[0, 0, 8:24, 15].min().item(), 1.0)  # the cut pixels are kept
        self.assertEqual(keep[0, 0, 7, 14].item(), 0.0)  # the box around them is redrawn
        self.assertEqual(keep[0, 0, 0, 0].item(), 1.0)  # far away stays transparent

    def test_composite_orders(self):
        base = knight()
        item = torch.full((1, 4, 32, 32), -1.0)
        item[0, :, 0:12, 12] = torch.tensor([0.0, 0.8, 0.0, 1.0])[:, None]
        front = eq.composite(base, item)
        behind = eq.composite(base, item, behind=True)
        self.assertAlmostEqual(front[0, 1, 10, 12].item(), 0.8, places=5)  # over the body
        self.assertAlmostEqual(behind[0, 1, 10, 12].item(), -0.2, places=5)  # under the body
        self.assertAlmostEqual(behind[0, 1, 2, 12].item(), 0.8, places=5)  # above it, where the base is transparent


def to_image(x):
    return ((x.permute(0, 2, 3, 1) + 1) / 2).clamp(0, 1)


class NodeTests(unittest.TestCase):
    def patched(self, model):
        return (patch("pixelart.nodes._backend", return_value=model), patch("comfy.utils.ProgressBar"),
                patch("comfy.model_management.throw_exception_if_processing_interrupted"))

    def call(self, model, fn, *a, **k):
        p1, p2, p3 = self.patched(model)
        with p1, p2, p3:
            return fn(*a, **k)

    def test_inpaint_node_keeps_unmasked_pixels(self):
        img = to_image(knight())
        target = torch.zeros(1, 4, 32, 32)
        target[:, 3] = 1
        edit = torch.zeros(1, 32, 32)
        edit[:, 4:20, 22:27] = 1
        out, transparency = self.call(
            Oracle(target), Inpaint().inpaint, Spec("Solstice", Path("unused.safetensors")),
            ("Solstice", condition(1), condition(0)), img, edit, 2, 1.0, False, 0, 0, 4.0, 0)
        keep = (1 - edit)[..., None]
        torch.testing.assert_close(out * keep, img * keep, atol=1 / 255, rtol=0)
        self.assertEqual(transparency.shape, (1, 32, 32))
        self.assertRaisesRegex(ValueError, "32x32", self.call, Oracle(target), Inpaint().inpaint,
                               Spec("Solstice", Path("u.safetensors")), ("Solstice", condition(1), condition(0)),
                               torch.zeros(1, 48, 32, 4), edit, 0, 1.0, False, 0, 0, 4.0, 0)

    def test_keep_silhouette(self):
        img = to_image(knight())
        target = torch.full((1, 4, 32, 32), 0.5)  # would make every pixel opaque
        edit = torch.ones(1, 32, 32)
        out, _ = self.call(Oracle(target), Inpaint().inpaint, Spec("Solstice", Path("u.safetensors")),
                           ("Solstice", condition(1), condition(0)), img, edit, 0, 1.0, True, 0, 0, 4.0, 0)
        torch.testing.assert_close(out[..., 3], img[..., 3])

    def test_item_mask_node(self):
        a = knight()
        b = a.clone()
        b[0, :, 4:20, 24] = torch.tensor([-0.8, -0.8, 0.8, 1.0])[:, None]
        mask, preview, rel = self.call(
            Oracle(a, b), ItemMask().mask, Spec("Solstice", Path("u.safetensors")), to_image(a),
            ("Solstice", condition(1), condition(1)), ("Solstice", condition(0), condition(1)),
            0.5, 1, 4, 0, "any", 2, 0, 1.0)
        self.assertEqual(mask.shape, (1, 32, 32))
        self.assertEqual(mask[0, 4:20, 24].min().item(), 1.0)
        self.assertEqual(preview.shape, (1, 32, 32, 4))
        mask, _, _ = self.call(
            Oracle(a, b), ItemMask().mask, Spec("Solstice", Path("u.safetensors")), to_image(a),
            ("Solstice", condition(1), condition(1)), ("Solstice", condition(0), condition(1)),
            0.5, 1, 4, 0, "red", 2, 0, 1.0)
        self.assertEqual(mask.sum().item(), 16)  # only the red sword's pixels
        self.assertRaisesRegex(ValueError, "families", self.call, Oracle(a), ItemMask().mask,
                               Spec("Solstice", Path("u.safetensors")), to_image(a),
                               ("Solstice", condition(1), condition(1)), ("Nyx", condition(0), condition(1)),
                               0.5, 1, 4, 0, "any", 2, 0, 1.0)

    def test_extract_node(self):
        x = knight()
        m = torch.zeros(1, 32, 32)
        m[:, 4:20, 24] = 1
        target = torch.full((1, 4, 32, 32), -1.0)  # the model draws nothing new
        item, layer, transparency = self.call(
            Oracle(target), ItemExtract().extract, Spec("Solstice", Path("u.safetensors")),
            ("Solstice", condition(1), condition(0)), to_image(x), m, 2, True, True, 1, 0, 0, 4.0, 0)
        self.assertEqual(eq.bbox(item[0, ..., 3] > 0), (8, 24, 15, 16))  # centred, nothing added
        torch.testing.assert_close(layer[0, 4:20, 24], to_image(x)[0, 4:20, 24], atol=1 / 255, rtol=0)
        self.assertEqual(layer[..., 3].sum().item(), 16)
        self.assertEqual(transparency.shape, (1, 32, 32))

    def test_paper_doll(self):
        base = to_image(knight())
        item = torch.zeros(1, 32, 32, 4)
        item[0, 0:12, 12] = torch.tensor([0.0, 1.0, 0.0, 1.0])
        front, _ = PaperDoll().layer(base, item, "front", 0, 0)
        behind, _ = PaperDoll().layer(base, item, "behind", 0, 0)
        self.assertEqual(front[0, 10, 12, 1].item(), 1.0)
        self.assertAlmostEqual(behind[0, 10, 12, 1].item(), base[0, 10, 12, 1].item(), places=2)
        moved, _ = PaperDoll().layer(base, item, "front", 3, 0)
        self.assertEqual(moved[0, 2, 15, 1].item(), 1.0)

    def test_registered(self):
        for name in ("PixelArtItemMask", "PixelArtInpaint", "PixelArtItemExtract", "PixelArtPaperDoll"):
            self.assertIn(name, NODE_CLASS_MAPPINGS)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        root = Path(__file__).resolve().parents[1] / "example_workflows"
        graph = json.loads((root / "api" / "equipment-swap.api.json").read_text())
        kinds = [n["class_type"] for n in graph.values()]
        for name in ("PixelArtItemMask", "PixelArtInpaint", "PixelArtItemExtract", "PixelArtPaperDoll"):
            self.assertIn(name, kinds)
        for node in graph.values():
            spec = NODE_CLASS_MAPPINGS[node["class_type"]].INPUT_TYPES() if node["class_type"] in NODE_CLASS_MAPPINGS \
                else None
            if spec is None:
                continue
            known = {**spec["required"], **spec.get("optional", {})}
            for key in node["inputs"]:
                self.assertIn(key, known, f"{node['class_type']}.{key}")


if __name__ == "__main__":
    unittest.main()
