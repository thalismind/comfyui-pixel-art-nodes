"""Expression sheets: prompts, word tables and rerolls, the face mask, the three methods, the node and its example, on
the CPU with a small random Solstice generator."""

import json
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import expressions as ex  # noqa: E402
from pixelart import idle  # noqa: E402
from pixelart.expression_nodes import ExpressionSheet  # noqa: E402
from pixelart.nodes import NODE_CLASS_MAPPINGS, NODE_DISPLAY_NAME_MAPPINGS, Spec  # noqa: E402
from pixelart.sampling import sample  # noqa: E402
from pixelart.solstice import SolsticeGenerator  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
PROMPT = "portrait, adult woman, long red hair, green dress, <expression>, front view, facing the viewer"


def tiny():
    torch.manual_seed(0)
    m = SolsticeGenerator(text_dim=8, pool_dim=8, text_tokens=4, cond_dim=16, outer_blocks=1, core_blocks=1,
                          outer_dim=16, core_dim=16, outer_heads=2, core_heads=2, outer_hidden=16, core_hidden=16,
                          stem=8, pred="x0", self_cond=True)
    for p in m.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return m.eval()


class Backend:
    """Native's interface around a small generator (CPU, fp32, no CUDA graphs)."""

    device = torch.device("cpu")
    guided = False
    self_cond = True
    steps = 3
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
    seen = {}

    def encode(text):
        if text not in seen:
            seen[text] = (condition(len(seen) + 1), condition(0))
        return seen[text]

    encode.seen = seen
    return encode


def sprite():
    """A 4-colour bust: hair, skin, eyes, dress."""
    a = np.zeros((32, 32, 4), np.uint8)
    a[4:30, 8:24] = (40, 160, 60, 255)      # dress / body
    a[4:18, 10:22] = (230, 190, 160, 255)   # face
    a[4:7, 9:23] = (190, 60, 30, 255)       # hair
    a[10, 12:14] = a[10, 18:20] = (20, 20, 20, 255)  # eyes
    return a


def colours(frames):
    f = np.asarray(frames).reshape(-1, 4)
    return {tuple(p[:3]) for p in f if p[3] > 127}


class PromptTests(unittest.TestCase):
    def test_expression_prompt(self):
        self.assertEqual(ex.expression_prompt(PROMPT, "sleepy, eyes closed"),
                         "portrait, adult woman, long red hair, green dress, sleepy, eyes closed, front view, "
                         "facing the viewer")
        self.assertEqual(ex.expression_prompt("bearded man, front view, facing the viewer", "angry"),
                         "bearded man, angry, front view, facing the viewer")
        self.assertEqual(ex.expression_prompt("bearded man, standing", "angry"), "bearded man, standing, angry")
        self.assertEqual(ex.expression_prompt("<expression>", "sad"), "sad")
        self.assertEqual(ex.expression_prompt("", "sad"), "sad")

    def test_tables_lists_and_rerolls(self):
        self.assertEqual(ex.parse_table(ex.table_text()), ex.WORDS)
        self.assertEqual(ex.parse_table("# mine\n\nHappy : grinning, happy\nwinking: winking, one eye closed"),
                         {"happy": "grinning, happy", "winking": "winking, one eye closed"})
        self.assertRaisesRegex(ValueError, "expression: words", ex.parse_table, "happy smiling")
        self.assertRaisesRegex(ValueError, "expression: words", ex.parse_table, "happy:")
        self.assertEqual(ex.parse_expressions("Happy, sad , happy,, winking"), ["happy", "sad", "winking"])
        self.assertEqual(ex.parse_expressions(", ".join(ex.EXPRESSIONS)), list(ex.EXPRESSIONS))
        self.assertRaisesRegex(ValueError, "at least one", ex.parse_expressions, " , ")
        names = list(ex.EXPRESSIONS)
        self.assertEqual(ex.parse_rerolls("sad: 1, Sleepy:2", names), {"sad": 1, "sleepy": 2})
        self.assertEqual(ex.parse_rerolls("", names), {})
        self.assertRaisesRegex(ValueError, "expression: n", ex.parse_rerolls, "sad 1", names)
        self.assertRaisesRegex(ValueError, "whole number", ex.parse_rerolls, "sad: x", names)
        self.assertRaisesRegex(ValueError, "not in expressions", ex.parse_rerolls, "winking: 1", names)
        self.assertEqual(ex.words_for("winking", {}), "winking")
        self.assertEqual(ex.words_for("happy", {}), "smiling, happy")
        self.assertEqual(ex.words_for("happy", {"happy": "grinning"}), "grinning")

    def test_head_fraction_and_box(self):
        self.assertEqual(ex.head_fraction(PROMPT), 0.75)
        self.assertEqual(ex.head_fraction("knight, <expression>, standing"), 0.4)
        self.assertEqual(ex.head_fraction("portraits of a knight"), 0.4)  # the word, not a part of one
        self.assertEqual(ex.head_fraction(PROMPT, 0.5), 0.5)
        box = ex.head_box(sprite(), 0.5)
        self.assertEqual(np.nonzero(box.any(1))[0].tolist(), list(range(4, 17)))  # 26 rows tall -> top 13
        self.assertFalse(box[:, :7].any() or box[:, 25:].any())  # inside the silhouette grown by 1 px


class FaceMaskTests(unittest.TestCase):
    def test_mask_is_inside_the_head_box(self):
        backend, encode = Backend(), encoder()
        base = sprite()
        texts = [ex.expression_prompt(PROMPT, ex.WORDS[e]) for e in ex.EXPRESSIONS]
        cond, uncond = ex._cat([encode(t) for t in texts])
        ncond = encode(texts[0])[0]
        x = idle.to_model(base)
        face, fmap = ex.face_mask(backend, base, x, ncond, cond, uncond, range(1, 8), 4.0, 3, frac=0.5, draws=1)
        self.assertEqual((face.shape, face.dtype, fmap.shape), ((32, 32), np.dtype(bool), (32, 32)))
        self.assertAlmostEqual(float(fmap.max()), 1.0, places=5)
        self.assertFalse((face & ~ex.head_box(base, 0.5)).any())
        self.assertEqual(len(backend.calls), 3 * 2 * 2)  # 3 t x 1 draw x (query, neutral); no CFG above t 0.75
        none, _ = ex.face_mask(backend, base, x, ncond, cond, uncond, [], 4.0, 3)
        self.assertFalse(none.any())
        # a lower threshold gives a larger (or equal) mask
        low, _ = ex.face_mask(Backend(), base, x, ncond, cond, uncond, range(1, 8), 4.0, 3, 0.1, 1.0, draws=1)
        high, _ = ex.face_mask(Backend(), base, x, ncond, cond, uncond, range(1, 8), 4.0, 3, 0.9, 1.0, draws=1)
        self.assertGreaterEqual(int(low.sum()), int(high.sum()))

    def test_paste_and_snap(self):
        base = sprite()
        face = np.zeros((32, 32), bool)
        face[8:14, 11:21] = True
        frame = np.full((32, 32, 4), 255, np.uint8)
        frame[..., :3] = (25, 25, 30)
        out = ex.paste([frame], base, face, snap=False)[0]
        self.assertTrue(np.array_equal(out[~face], base[~face]))
        self.assertTrue((out[face][:, :3] == (25, 25, 30)).all())
        snapped = ex.paste([frame], base, face)[0]
        self.assertTrue((snapped[face][:, :3] == (20, 20, 20)).all())  # nearest of the base's own colours
        self.assertTrue(np.array_equal(snapped[~face], base[~face]))


class DrawTests(unittest.TestCase):
    def draw(self, backend=None, encode=None, **kwargs):
        backend = backend or Backend()
        encode = encode or encoder()
        args = dict(base=sprite(), draws=1)
        args.update(kwargs)
        return ex.draw(backend, encode, PROMPT, list(ex.EXPRESSIONS), 7, 3, 4.0, "pixel_art_heun", **args)

    def test_reference_keeps_everything_outside_the_face(self):
        backend, encode = Backend(), encoder()
        out = self.draw(backend, encode)
        base, face, frames = out["base"], out["face"], out["frames"]
        self.assertEqual(frames.shape, (8, 32, 32, 4))
        self.assertTrue(np.array_equal(base, sprite()))
        for f in frames:
            self.assertTrue(np.array_equal(f[~face], base[~face]))
        self.assertLessEqual(colours(frames), colours(base))  # palette snap: only the base's own colours
        self.assertEqual([e for e, _ in out["prompts"]], list(ex.EXPRESSIONS))
        self.assertEqual(out["prompts"][7][1], ex.expression_prompt(PROMPT, "sleepy, eyes closed"))
        self.assertIn(out["prompts"][0][1], encode.seen)
        self.assertIn(9, {n for n, _ in backend.calls})  # 8 expressions + the reference row, at every t
        self.assertNotIn(1.0, {t for n, t in backend.calls if n == 8})

    def test_given_face_and_rerolls(self):
        none = np.zeros((32, 32), bool)
        out = self.draw(face=none)
        self.assertIsNone(out["map"])
        self.assertTrue(all(np.array_equal(f, sprite()) for f in out["frames"]))  # an empty mask changes nothing
        whole = np.ones((32, 32), bool)  # the raw drawings
        a = self.draw(face=whole, snap=False)["frames"]
        b = self.draw(face=whole, snap=False, rerolls={"sad": 1})["frames"]
        self.assertFalse(np.array_equal(a[2], b[2]))
        same = [i for i in range(8) if i != 2]
        self.assertLessEqual(int(np.abs(a[same].astype(int) - b[same].astype(int)).max()), 1)

    def test_drawn_base_is_the_sampler_sprite(self):
        backend, encode = Backend(), encoder()
        out = self.draw(backend, encode, base=None, face=np.zeros((32, 32), bool))
        nc, nu = encode(ex.expression_prompt(PROMPT, "neutral"))
        plain = idle.to_rgba(sample(backend, nc, nu, 3, 4.0, 7, "pixel_art_heun"))[0]
        self.assertTrue(np.array_equal(out["base"], plain))

    def test_fireflow_inpaint_not_flowedit(self):
        backend = Backend()
        args = (backend, encoder(), PROMPT, ["happy"], 7, 2, 1., "pixel_art_fireflow")
        ex.draw(*args, method="inpaint", base=sprite(), face=np.ones((32, 32), bool))
        self.assertEqual([t for _, t in backend.calls], [1, .75] * 4 + [.25])
        with self.assertRaisesRegex(ValueError, "FlowEdit"):
            ex.draw(*args, method="flowedit")

    def test_inpaint_and_flowedit(self):
        face = np.zeros((32, 32), bool)
        face[8:14, 11:21] = True
        for method in ("inpaint", "flowedit"):
            backend = Backend()
            out = self.draw(backend, method=method, face=face, rerolls={"sad": 1})
            for f in out["frames"]:
                self.assertTrue(np.array_equal(f[~face], sprite()[~face]), method)
            self.assertLessEqual(colours(out["frames"]), colours(sprite()), method)
            self.assertEqual(sorted({n for n, _ in backend.calls}), [1, 7], method)  # sad alone, the rest together
        self.assertRaisesRegex(ValueError, "method must be", self.draw, method="sdedit")


class NodeTests(unittest.TestCase):
    def run_node(self, backend, **kwargs):
        class Encode:
            def encode(self, model, clip, prompt):
                return (("Solstice", condition(len(prompt)), condition(0)),)

        inputs = dict(prompt=PROMPT, expressions="neutral, happy, sleepy", expression_words=ex.table_text(), seed=3,
                      steps=0, guidance=4.0, method="reference")
        inputs.update(kwargs)
        with patch("pixelart.nodes._backend", return_value=backend), \
                patch("pixelart.expression_nodes.ClipEncode", Encode), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted"):
            return ExpressionSheet().generate(Spec("Solstice", Path("unused.safetensors")), None, **inputs)

    def test_outputs(self):
        img = torch.from_numpy(sprite()).float()[None] / 255
        frames, transparency, sheet, face, prompts = self.run_node(Backend(), image=img)
        self.assertEqual(tuple(frames.shape), (3, 32, 32, 4))
        self.assertEqual(tuple(transparency.shape), (3, 32, 32))
        self.assertEqual(tuple(sheet.shape), (1, 32, 96, 4))
        self.assertEqual(tuple(face.shape), (1, 32, 32))
        torch.testing.assert_close(transparency, 1 - frames[..., 3])
        self.assertTrue(torch.equal(sheet[0, :, 64:96], frames[2]))
        lines = prompts.splitlines()
        self.assertEqual([line.split(":")[0] for line in lines], ["neutral", "happy", "sleepy"])
        self.assertIn("sleepy, eyes closed, front view", lines[2])
        keep = face[0] < 0.5
        for f in frames:
            torch.testing.assert_close(f[keep], img[0][keep])

    def test_inputs(self):
        img = torch.from_numpy(sprite()).float()[None] / 255
        face = torch.zeros(1, 32, 32)
        frames, _, _, face_out, _ = self.run_node(Backend(), image=img[..., :3], mask=1 - img[..., 3], face_mask=face)
        self.assertTrue(torch.equal(face_out, face))
        for f in frames:
            torch.testing.assert_close(f, img[0])
        _, _, _, _, prompts = self.run_node(Backend(), image=img, face_mask=face, expressions="winking",
                                            expression_words="winking: winking, one eye closed")
        self.assertEqual(prompts, "winking: " + ex.expression_prompt(PROMPT, "winking, one eye closed"))
        node = ExpressionSheet()
        for spec in (Spec("Nyx", Path("x.safetensors")), Spec("Solstice", Path("bf16.onnx"))):
            self.assertRaisesRegex(ValueError, "no ONNX", node.generate, spec, None, PROMPT, "happy", "", 0, 0, 4.0,
                                   "reference")
        self.assertRaisesRegex(ValueError, "32x32", self.run_node, Backend(), image=torch.zeros(1, 48, 32, 4))
        self.assertRaisesRegex(ValueError, "face_mask must be 32x32", self.run_node, Backend(), image=img,
                               face_mask=torch.zeros(1, 16, 16))
        self.assertRaisesRegex(ValueError, "not in expressions", self.run_node, Backend(), reroll="angry: 1")
        types = ExpressionSheet.INPUT_TYPES()
        req, opt = types["required"], types["optional"]
        self.assertEqual(req["guidance"][1]["default"], 4.0)
        self.assertEqual(req["method"][1]["default"], "reference")
        self.assertEqual(ex.parse_expressions(req["expressions"][1]["default"]), list(ex.EXPRESSIONS))
        self.assertEqual(ex.parse_table(req["expression_words"][1]["default"]), ex.WORDS)
        self.assertIn(ex.PLACEHOLDER, req["prompt"][1]["default"])
        self.assertEqual((opt["threshold"][1]["default"], opt["head_fraction"][1]["default"]), (0.35, 0.0))
        self.assertIs(opt["palette_snap"][1]["default"], True)
        self.assertIn("PyTorch only", ExpressionSheet.DESCRIPTION)
        self.assertEqual(NODE_DISPLAY_NAME_MAPPINGS["PixelArtExpressionSheet"], "Pixel Art Expression Sheet")
        self.assertIs(NODE_CLASS_MAPPINGS["PixelArtExpressionSheet"], ExpressionSheet)


class ExampleTests(unittest.TestCase):
    def test_example(self):
        graph = json.loads((EXAMPLES / "api" / "expression-sheet.api.json").read_text())
        (node,) = [n for n in graph.values() if n["class_type"] == "PixelArtExpressionSheet"]
        inputs = node["inputs"]
        self.assertIn(ex.PLACEHOLDER, inputs["prompt"])
        self.assertTrue(inputs["prompt"].startswith("portrait, "))
        self.assertEqual((inputs["method"], inputs["guidance"]), ("reference", 4.0))
        self.assertEqual(ex.parse_expressions(inputs["expressions"]), list(ex.EXPRESSIONS))
        self.assertEqual(ex.parse_table(inputs["expression_words"]), ex.WORDS)
        (lora,) = [n for n in graph.values() if n["class_type"] == "PixelArtLoRA"]
        self.assertEqual((lora["inputs"]["adapter"], lora["inputs"]["strength"]), ("portrait.safetensors", 1.0))
        self.assertEqual(node["inputs"]["model"], [next(k for k, n in graph.items() if n is lora), 0])
        canvas = json.loads((EXAMPLES / "expression-sheet.json").read_text())
        (cnode,) = [n for n in canvas["nodes"] if n["type"] == "PixelArtExpressionSheet"]
        self.assertEqual(cnode["widgets_values"][0], inputs["prompt"])


if __name__ == "__main__":
    unittest.main()
