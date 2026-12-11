"""Looped 16x16 decoder (d62-1211 and later): dec_loops runs the decoder blocks several times with a pass embedding.
The default (dec_loops=1) must leave every published layout unchanged: same parameters, same random init, same output."""
import unittest

import torch

from pixelart.solstice import SolsticeGenerator


def tiny(dec_loops=None, seed=0):
    torch.manual_seed(seed)
    kw = {"text_dim": 16, "pool_dim": 16, "text_tokens": 4, "cond_dim": 32, "outer_blocks": 1, "core_blocks": 1,
          "outer_dim": 32, "core_dim": 32, "outer_heads": 2, "core_heads": 2, "outer_hidden": 32, "core_hidden": 32,
          "stem": 16, "pred": "x0", "self_cond": True, "pix_blocks": 1, "pix_hidden": 32, "core_loops": 3}
    if dec_loops is not None:
        kw["dec_loops"] = dec_loops
    return SolsticeGenerator(**kw).eval()


def noisy(model):
    with torch.no_grad():  # zero-initialised gates would make the blocks identities
        g = torch.Generator().manual_seed(9)
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * 0.2)
    return model


def run(model):
    g = torch.Generator().manual_seed(1)
    x = torch.randn(1, 4, 32, 32, generator=g)
    tokens = torch.randn(1, 4, 16, generator=g)
    return model(x, torch.tensor([0.5]), torch.randn(1, 16, generator=g), tokens, torch.ones(1, 4, dtype=torch.bool))


class DecoderLoopTests(unittest.TestCase):
    def test_default_layout_unchanged(self):
        old, new = tiny(), tiny(1)
        self.assertIsNone(new.dec_loop_emb)
        self.assertEqual(old.state_dict().keys(), new.state_dict().keys())
        self.assertNotIn("dec_loop_emb.weight", new.state_dict())
        for k, v in old.state_dict().items():
            torch.testing.assert_close(new.state_dict()[k], v, rtol=0, atol=0)

    def test_looped_decoder_keeps_the_random_init(self):
        """The pass embedding starts at zero and draws no random numbers, so every other weight matches dec_loops=1."""
        one, two = tiny(1), tiny(2)
        self.assertEqual(set(two.state_dict()) - set(one.state_dict()), {"dec_loop_emb.weight"})
        self.assertEqual(float(two.dec_loop_emb.weight.abs().sum()), 0.0)
        for k, v in one.state_dict().items():
            torch.testing.assert_close(two.state_dict()[k], v, rtol=0, atol=0)

    @torch.no_grad()
    def test_decoder_runs_dec_loops_times(self):
        model = noisy(tiny(2))
        calls = []
        model.outer_decoder[0].register_forward_hook(lambda *a: calls.append(1))
        run(model)
        self.assertEqual(len(calls), 2)

    @torch.no_grad()
    def test_pass_embedding_matters_and_loads_strictly(self):
        model = noisy(tiny(2))
        base = run(model)
        other = tiny(2)
        other.load_state_dict(model.state_dict(), strict=True)
        torch.testing.assert_close(run(other), base, rtol=0, atol=0)
        other.dec_loop_emb.weight[1] += 1.0
        self.assertFalse(torch.allclose(run(other), base))
        single = tiny(1)
        with self.assertRaises(RuntimeError):     # a one-pass model refuses looped-decoder weights
            single.load_state_dict(model.state_dict(), strict=True)


if __name__ == "__main__":
    unittest.main()
