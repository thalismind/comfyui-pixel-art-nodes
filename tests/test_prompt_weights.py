"""Prompt weights for Solstice (pixelart/weights.py): ComfyUI's parser, the token mapping after the template and
truncation, unweighted prompts unchanged, and both encode paths (Pixel Art Text Encode with a CLIP, the legacy
encoder) scaling only the weighted tokens. Offline, with a word-level stand-in tokenizer and encoder."""

import re
import unittest
from types import SimpleNamespace

import torch
from comfy.cli_args import args

args.cpu = True
from transformers import BatchEncoding  # noqa: E402

from pixelart import weights  # noqa: E402
from pixelart.clip import ClipEncode  # noqa: E402
from pixelart.t5 import TextEncoder  # noqa: E402


class WordTokenizer:
    """Gemma-like: one token per word, each with its leading space; no BOS, right padding."""

    def __call__(self, texts, padding=None, max_length=64, truncation=True, return_offsets_mapping=False,
                 return_tensors=None):
        texts = [texts] if isinstance(texts, str) else texts
        ids, masks, offsets = [], [], []
        for text in texts:
            spans = [m.span() for m in re.finditer(r"\s*\S+", text)][:max_length]
            pad = max_length - len(spans)
            ids.append([sum(map(ord, text[a:b].strip())) % 997 + 1 for a, b in spans] + [0] * pad)
            masks.append([1] * len(spans) + [0] * pad)
            offsets.append(spans + [(0, 0)] * pad)
        out = {"input_ids": ids, "attention_mask": masks}
        if return_offsets_mapping:
            out["offset_mapping"] = offsets
        return BatchEncoding(out, tensor_type=return_tensors)


class FakeEncoder:
    def __init__(self):
        self.table = torch.randn(1000, 2304, generator=torch.Generator().manual_seed(0))

    def __call__(self, input_ids, attention_mask):
        return SimpleNamespace(last_hidden_state=self.table[input_ids])


def legacy_encoder():
    enc = object.__new__(TextEncoder)
    enc.device, enc.tokenizer, enc.encoder = torch.device("cpu"), WordTokenizer(), FakeEncoder()
    return enc


class ParseTests(unittest.TestCase):
    def test_syntax(self):
        cases = {
            "red crab": [("red crab", 1.0)],
            "red (crab)": [("red ", 1.0), ("crab", 1.1)],
            "((crab))": [("crab", 1.21)],
            "red crab with (blue:1.4) claws": [("red crab with ", 1.0), ("blue", 1.4), (" claws", 1.0)],
            "((blue:0.5))": [("blue", 0.5)],
            "(time: noon)": [("time: noon", 1.1)],
            "[crab]": [("[crab]", 1.0)],
            "\\(crab\\)": [("(crab)", 1.0)],
            "red (crab": [("red ", 1.0), ("(crab", 1.0)],
            "red) crab": [("red) crab", 1.0)],
        }
        for prompt, want in cases.items():
            got = [(t, round(w, 6)) for t, w in weights.parse(prompt)]
            self.assertEqual(got, want, prompt)

    def test_token_weights(self):
        tok = WordTokenizer()
        plain, w = weights.prompt_token_weights(tok, ["red crab", "a [blue] knight"])
        self.assertEqual((plain, w), (["red crab", "a [blue] knight"], None))
        (plain,), w = weights.prompt_token_weights(tok, ["red crab with (blue:1.4) ((claws))"])
        self.assertEqual(plain, "red crab with blue claws")
        # pixel / art, / 32px, / red / crab / with / blue / claws
        want = torch.ones(64)
        want[6], want[7] = 1.4, 1.21
        torch.testing.assert_close(w[0], want)
        (_,), w = weights.prompt_token_weights(tok, ["(" + " ".join(["crab"] * 80) + ":0.6)"])
        torch.testing.assert_close(w[0, :3], torch.ones(3))  # the template is never weighted
        torch.testing.assert_close(w[0, 3:], torch.full((61,), 0.6))  # truncated at 64 tokens


class EncodeTests(unittest.TestCase):
    def test_legacy_unweighted_unchanged(self):
        enc = legacy_encoder()
        cond, uncond = enc.encode("red crab")
        batch = WordTokenizer()(["pixel art, 32px, red crab", ""], return_tensors="pt")
        mask = batch.attention_mask.bool()
        hidden = torch.where(mask[..., None], enc.encoder(**batch).last_hidden_state.float(), 0.0)
        self.assertTrue(torch.equal(cond[0], hidden[:1]) and torch.equal(cond[1], mask[:1]))
        self.assertTrue(torch.equal(uncond[0], hidden[1:]))

    def test_legacy_weighted(self):
        enc = legacy_encoder()
        cond, uncond = enc.encode("red crab with (blue:1.4) claws")
        plain, _ = enc.encode("red crab with blue claws")
        ref = plain[2][0]
        torch.testing.assert_close(cond[0][0, 6], (plain[0][0, 6] - ref) * 1.4 + ref)
        keep = torch.arange(64) != 6
        self.assertTrue(torch.equal(cond[0][0, keep], plain[0][0, keep]))
        w = torch.ones(64, 1)
        w[6] = 1.4
        w = w * cond[1][0, :, None]
        torch.testing.assert_close(cond[2][0], (cond[0][0] * w).sum(0) / w.sum())

    def test_clip_encode(self):
        """Pixel Art Text Encode applies the same weights to the CLIP's output, as the legacy encoder."""
        enc = legacy_encoder()
        seen = []

        def encode_from_tokens(batch, return_dict=True):
            mask = batch.attention_mask.bool()
            hidden = torch.where(mask[..., None], enc.encoder(**batch).last_hidden_state.float(), 0.0)
            pool = hidden.sum(1) / mask.sum(1, keepdim=True).clamp(min=1)
            return {"cond": hidden, "attention_mask": mask, "pooled_output": pool}

        def tokenize(texts):
            seen.append(texts)
            return WordTokenizer()(texts, return_tensors="pt")

        clip = SimpleNamespace(
            cond_stage_model=SimpleNamespace(family="Solstice"),
            tokenizer=SimpleNamespace(tok=WordTokenizer()),
            tokenize=tokenize,
            encode_from_tokens=encode_from_tokens,
        )
        model = SimpleNamespace(family="Solstice")
        (_, cond, uncond), = ClipEncode().encode(model, clip, "red crab with (blue:1.4) claws")
        (_, plain, _), = ClipEncode().encode(model, clip, "red crab with blue claws")
        self.assertEqual(seen, [["pixel art, 32px, red crab with blue claws", ""]] * 2)
        self.assertTrue(torch.equal(cond[0][0, :6], plain[0][0, :6]))
        self.assertFalse(torch.equal(cond[0][0, 6], plain[0][0, 6]))
        legacy, _ = enc.encode("red crab with (blue:1.4) claws")
        torch.testing.assert_close(cond[0], legacy[0])
        torch.testing.assert_close(cond[2], legacy[2])


if __name__ == "__main__":
    unittest.main()
