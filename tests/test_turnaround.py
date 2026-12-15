"""Turnarounds: view prompts and lists, reference attention, the sampler's call hook, the node and its example, on the
CPU with a small random Solstice generator."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import turnaround as ta  # noqa: E402
from pixelart.itemset import attention_modules  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402
from pixelart.sampling import sample  # noqa: E402
from pixelart.solstice import SolsticeGenerator  # noqa: E402
from pixelart.turnaround_nodes import Turnaround  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"


def tiny():
    torch.manual_seed(0)
    m = SolsticeGenerator(text_dim=8, pool_dim=8, text_tokens=4, cond_dim=16, outer_blocks=1, core_blocks=1,
                          outer_dim=16, core_dim=16, outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16,
                          stem=8, pred="x0", self_cond=True)
    for p in m.parameters():  # leave the zero-initialised identity start, so attention changes show
        torch.nn.init.normal_(p, std=0.2)
    return m.eval()


class Backend:
    """Native's interface around a small generator (CPU, fp32, no CUDA graphs)."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 4
    sampler = "heun"
    cuda_graph = False

    def __init__(self):
        self.model = tiny()
        self.calls = []

    def call(self, x, t, condition, guidance, sc=None):
        tokens, mask, pool = condition
        self.calls.append((x.shape[0], t))
        return self.model(x, x.new_full((x.shape[0],), t), pool, tokens, mask, None, sc=sc)


def condition(seed, n=1):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(n, 4, 8, generator=g), torch.ones(n, 4, dtype=torch.bool), torch.randn(n, 8, generator=g))


def encoder():
    """encode(text) -> (cond, uncond); each prompt text gets its own fixed random condition."""
    seen = {}

    def encode(text):
        if text not in seen:
            seen[text] = (condition(len(seen) + 1), condition(0))
        return seen[text]

    encode.seen = seen
    return encode


class PromptTests(unittest.TestCase):
    def test_view_prompt(self):
        self.assertEqual(ta.view_prompt("red fox, standing, <view>", "back"), "red fox, standing, back view, facing away")
        self.assertEqual(ta.view_prompt("red fox, standing", "left"), "red fox, standing, side view, facing left")
        self.assertEqual(ta.view_prompt("black cat with yellow eyes, sitting, front view, facing the viewer", "right"),
                         "black cat with yellow eyes, sitting, side view, facing right")
        self.assertEqual(ta.view_prompt("slime, side view", "three-quarter"),
                         "slime, three-quarter view, facing front-right")
        self.assertEqual(ta.view_prompt("<view>", "front"), "front view, facing the viewer")

    def test_views_and_rerolls(self):
        self.assertEqual(ta.parse_views("back, Front , 3/4, side left"), ["front", "left", "back", "three-quarter"])
        self.assertEqual(ta.parse_views(", ".join(ta.ORDER)), list(ta.ORDER))
        self.assertRaisesRegex(ValueError, "Unknown view", ta.parse_views, "front, up")
        self.assertRaisesRegex(ValueError, "at least one", ta.parse_views, " , ")
        self.assertEqual(ta.parse_rerolls("back: 1, side right:2"), {"back": 1, "right": 2})
        self.assertEqual(ta.parse_rerolls(""), {})
        self.assertRaisesRegex(ValueError, "view: n", ta.parse_rerolls, "back 1")
        self.assertRaisesRegex(ValueError, "whole number", ta.parse_rerolls, "back: x")
        self.assertRaisesRegex(ValueError, "change seed", ta.parse_rerolls, "front: 1")


class ReferenceAttentionTests(unittest.TestCase):
    def inputs(self, n):
        g = torch.Generator().manual_seed(3)
        x = torch.randn(n, 4, 32, 32, generator=g)
        sc = torch.randn(n, 4, 32, 32, generator=g).clamp(-1, 1)
        tokens, mask, pool = condition(5, n)
        return x, torch.full((n,), 0.5), pool, tokens, mask, sc

    def test_copy_of_target_changes_nothing_and_patch_is_removed(self):
        """A reference row identical to the target doubles every key at equal weight: the softmax is unchanged."""
        m = tiny()
        x, t, pool, tokens, mask, sc = self.inputs(1)
        two = lambda v: torch.cat([v, v])  # noqa: E731
        with torch.no_grad():
            plain = m(x, t, pool, tokens, mask, sc=sc)
            with ta.reference_attention(m, 1) as mods:
                self.assertEqual(len(mods), 2)  # enc and dec: one block each
                both = m(two(x), two(t), two(pool), two(tokens), two(mask), sc=two(sc))
            after = m(x, t, pool, tokens, mask, sc=sc)
        torch.testing.assert_close(both[:1], plain, atol=1e-5, rtol=0)
        torch.testing.assert_close(both[1:], plain, atol=1e-5, rtol=0)  # the reference row attends only to itself
        self.assertTrue(torch.equal(after, plain))
        self.assertTrue(all("forward" not in mod.__dict__ for mod in attention_modules(m, "enc,core,dec")))

    def test_targets_see_one_shared_reference(self):
        m = tiny()
        x, t, pool, tokens, mask, sc = self.inputs(4)
        with torch.no_grad():
            plain = m(x, t, pool, tokens, mask, sc=sc)
            with ta.reference_attention(m, 3):
                out = m(x, t, pool, tokens, mask, sc=sc)
            alone = m(x[3:], t[3:], pool[3:], tokens[3:], mask[3:], sc=sc[3:])
            self.assertGreater(float((out[:3] - plain[:3]).abs().max()), 1e-3)  # targets see the reference
            torch.testing.assert_close(out[3:], alone, atol=1e-5, rtol=0)  # the reference row is unchanged
            with ta.reference_attention(m, 2):
                self.assertEqual(m(x[:3], t[:3], pool[:3], tokens[:3], mask[:3], sc=sc[:3]).shape[0], 3)  # 1 shared
                self.assertEqual(m(x, t, pool, tokens, mask, sc=sc).shape[0], 4)  # one reference per target
        self.assertTrue(all("forward" not in mod.__dict__ for mod in attention_modules(m, "enc,dec")))

    def test_mismatched_reference_rows(self):
        m = tiny()
        x, t, pool, tokens, mask, sc = self.inputs(4)
        with torch.no_grad(), ta.reference_attention(m, 1), self.assertRaisesRegex(ValueError, "1 or one per target"):
            m(x, t, pool, tokens, mask, sc=sc)  # 1 target, 3 references


class CallHookTests(unittest.TestCase):
    def test_outside_the_window_is_the_plain_call(self):
        backend = Backend()
        ref = torch.zeros(1, 4, 32, 32)
        call = ta.reference_call(backend, ref, condition(9), torch.ones(1, 4, 32, 32), (0.0, 0.6))
        x = torch.randn(2, 4, 32, 32, generator=torch.Generator().manual_seed(0))
        cond = condition(1, 2)
        with torch.no_grad():
            self.assertTrue(torch.equal(call(x, 0.8, cond, 4.0, None), backend.call(x, 0.8, cond, 4.0, None)))
            inside = call(x, 0.5, cond, 4.0, None)
        self.assertEqual(inside.shape, x.shape)
        self.assertEqual(backend.calls[-1], (3, 0.5))  # two targets + the reference row
        self.assertFalse(torch.equal(inside, backend.call(x, 0.5, cond, 4.0, None)))
        backend.cuda_graph = True
        self.assertRaisesRegex(ValueError, "cuda_graph", ta.reference_call, backend, ref, condition(9), ref)

    def test_default_sampling_is_bit_identical(self):
        """Plain sampling is untouched: the same before and after a turnaround, and with an empty window."""
        backend = Backend()
        cond, uncond = condition(1, 2), condition(0, 2)

        def plain():
            return sample(backend, cond, uncond, 4, 4.0, 7, "pixel_art_heun", shape=(2, 4, 32, 32))

        before = plain()
        empty = ta.reference_call(backend, torch.zeros(1, 4, 32, 32), condition(9), torch.zeros(1, 4, 32, 32),
                                  (0.0, 0.0))
        with_hook = sample(backend, cond, uncond, 4, 4.0, 7, "pixel_art_heun", shape=(2, 4, 32, 32), call=empty)
        ta.draw(backend, encoder(), "red fox, <view>", list(ta.ORDER), 7, 4, 4.0, "pixel_art_heun")
        after = plain()
        self.assertTrue(torch.equal(before, with_hook))
        self.assertTrue(torch.equal(before, after))


class DrawTests(unittest.TestCase):
    def test_views_mirror_and_seeds(self):
        backend = Backend()
        encode = encoder()
        out = ta.draw(backend, encode, "red fox, <view>", list(ta.ORDER), 7, 4, 4.0, "pixel_art_heun")
        self.assertEqual(set(out), set(ta.ORDER))
        self.assertTrue(torch.equal(out["left"], out["right"].flip(3)))
        self.assertIn("red fox, back view, facing away", encode.seen)
        self.assertNotIn("red fox, side view, facing left", encode.seen)  # mirrored, never drawn
        # the front is the plain sample of the front prompt from the seed
        fc, fu = encode("red fox, front view, facing the viewer")
        front = sample(backend, fc, fu, 4, 4.0, 7, "pixel_art_heun")
        self.assertTrue(torch.equal(out["front"], front))
        # window_end 0: same seed, view words changed, no reference rows
        backend.calls.clear()
        same = ta.draw(backend, encode, "red fox, <view>", ["front", "back"], 7, 4, 4.0, "pixel_art_heun",
                       window_end=0.0)
        self.assertEqual({n for n, _ in backend.calls}, {1})
        bc, bu = encode("red fox, back view, facing away")
        self.assertTrue(torch.equal(same["back"], sample(backend, bc, bu, 4, 4.0, 7, "pixel_art_heun")))
        # the reference changes the views, only on t <= window_end
        backend.calls.clear()
        ref = ta.draw(backend, encode, "red fox, <view>", ["back"], 7, 4, 4.0, "pixel_art_heun")
        self.assertFalse(torch.equal(ref["back"], same["back"]))
        self.assertEqual(sorted({t for n, t in backend.calls if n == 2}), [0.25, 0.5])
        # a reroll redraws only that view
        rr = ta.draw(backend, encode, "red fox, <view>", ["back", "right"], 7, 4, 4.0, "pixel_art_heun",
                     rerolls={"back": 1})
        base = ta.draw(backend, encode, "red fox, <view>", ["right"], 7, 4, 4.0, "pixel_art_heun")
        self.assertFalse(torch.equal(rr["back"], ref["back"]))
        # Same seed and prompt, but drawn in a batch of 2 (+ reference) against 1 (+ reference): four Heun steps of
        # batch-size-dependent float32 accumulation, 9.4e-6 to 1.3e-5 apart by CPU kernel (AVX2/AVX-512) on
        # values of ~1.5, so 1e-5 sat on the edge. A redraw from another seed differs by O(1).
        torch.testing.assert_close(rr["right"], base["right"], atol=1e-4, rtol=0)
        self.assertRaisesRegex(ValueError, "reroll right", ta.draw, backend, encode, "x", ["left"], 7, 4, 4.0,
                               "pixel_art_heun", rerolls={"left": 1})

    def test_left_only_and_mirror_off(self):
        backend = Backend()
        encode = encoder()
        left = ta.draw(backend, encode, "red fox, <view>", ["left"], 7, 4, 4.0, "pixel_art_heun")
        self.assertTrue(torch.equal(left["left"], left["right"].flip(3)))
        own = ta.draw(backend, encode, "red fox, <view>", ["left", "right"], 7, 4, 4.0, "pixel_art_heun", mirror=False)
        self.assertIn("red fox, side view, facing left", encode.seen)
        self.assertFalse(torch.equal(own["left"], own["right"].flip(3)))

    def test_given_front(self):
        backend = Backend()
        front = torch.zeros(1, 4, 32, 32)
        front[:, 3] = -1
        front[:, :, 8:24, 8:24] = 0.5
        out = ta.draw(backend, encoder(), "red block, <view>", ["front", "back"], 7, 4, 4.0, "pixel_art_heun",
                      front=front)
        self.assertTrue(torch.equal(out["front"], front))
        given = len(backend.calls)
        backend.calls.clear()
        ta.draw(backend, encoder(), "red block, <view>", ["front", "back"], 7, 4, 4.0, "pixel_art_heun")
        self.assertEqual(len(backend.calls), 2 * given)  # no front was drawn
        self.assertEqual(out["back"].shape, (1, 4, 32, 32))


class NodeTests(unittest.TestCase):
    def run_node(self, backend, **kwargs):
        class Encode:
            def encode(self, model, clip, prompt):
                return (("Solstice", condition(len(prompt)), condition(0)),)

        inputs = dict(prompt="red fox, standing, <view>", views=", ".join(ta.ORDER), seed=3, steps=0,
                      guidance=4.0, window_end=0.6, mirror=True)
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=backend), \
                patch("pixelart.turnaround_nodes.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            return Turnaround().generate(Spec("Solstice", Path("unused.safetensors")), None, **inputs)

    def test_outputs(self):
        views, transparency, sheet, labels = self.run_node(Backend())
        self.assertEqual(labels, "front, left, right, back, three-quarter")
        self.assertEqual(tuple(views.shape), (5, 32, 32, 4))
        self.assertEqual(tuple(transparency.shape), (5, 32, 32))
        self.assertEqual(tuple(sheet.shape), (1, 32, 160, 4))
        torch.testing.assert_close(transparency, 1 - views[..., 3])
        self.assertTrue(torch.equal(views[1], views[2].flip(1)))  # left = mirrored right
        self.assertTrue(torch.equal(sheet[0, :, 96:128], views[3]))
        views, _, sheet, labels = self.run_node(Backend(), views="back, front")
        self.assertEqual((labels, tuple(sheet.shape)), ("front, back", (1, 32, 64, 4)))

    def test_given_front(self):
        img = torch.zeros(1, 32, 32, 4)
        img[0, 8:24, 10:22] = torch.tensor([200, 40, 40, 255]) / 255
        views, _, _, labels = self.run_node(Backend(), views="front, back", front=img)
        self.assertEqual(labels, "front, back")
        torch.testing.assert_close(views[0], img[0])
        views, _, _, _ = self.run_node(Backend(), views="front", front=img[..., :3], mask=1 - img[..., 3])
        torch.testing.assert_close(views[0], img[0])
        self.assertRaisesRegex(ValueError, "32x32", self.run_node, Backend(), front=torch.zeros(1, 48, 32, 4))

    def test_inputs(self):
        node = Turnaround()
        for spec in (Spec("Nyx", Path("x.safetensors")), Spec("Solstice", Path("bf16.onnx"))):
            self.assertRaisesRegex(ValueError, "no ONNX", node.generate, spec, None, "x", "front", 0, 0, 4.0, 0.6,
                                   True)
        self.assertRaisesRegex(ValueError, "Unknown view", self.run_node, Backend(), views="front, up")
        types = Turnaround.INPUT_TYPES()
        self.assertEqual(types["required"]["window_end"][1]["default"], 0.6)
        self.assertIs(types["required"]["mirror"][1]["default"], True)
        self.assertIn("<view>", types["required"]["prompt"][1]["default"])
        self.assertIn("PyTorch only", Turnaround.DESCRIPTION)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtTurnaround"], "Pixel Art Turnaround")
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtTurnaround"], Turnaround)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "turnaround.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtTurnaround"]
        self.assertIn("<view>", node["inputs"]["prompt"])
        self.assertEqual((node["inputs"]["window_end"], node["inputs"]["mirror"]), (0.6, True))
        self.assertEqual(ta.parse_views(node["inputs"]["views"]), list(ta.ORDER))


if __name__ == "__main__":
    unittest.main()
