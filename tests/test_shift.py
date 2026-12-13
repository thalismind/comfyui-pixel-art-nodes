"""Flow shift on the sampling schedule (user 2026-12-13): the SD3/AuraFlow time_snr_shift curve; Flux's
flux_time_shift(mu, 1, t) is the same curve with shift = exp(mu)."""
import math
import unittest

import torch
from comfy.cli_args import args

args.cpu = True  # before comfy.samplers loads model management

from pixelart.sampling import UNIFORM, schedule, shift_sigmas


class ShiftTest(unittest.TestCase):
    def test_shift_one_is_identity(self):
        self.assertTrue(torch.equal(schedule(UNIFORM, 20), schedule(UNIFORM, 20, shift=1.0)))

    def test_matches_sd3_formula(self):
        t = torch.linspace(1, 0, 11)
        for a in (0.5, 2.0, 3.0):
            ref = torch.tensor([a * x / (1 + (a - 1) * x) for x in t.tolist()])
            self.assertTrue(torch.allclose(shift_sigmas(t, a), ref))

    def test_matches_flux_curve(self):
        mu = 0.7
        t = torch.linspace(0.95, 0.05, 10)
        flux = torch.tensor([math.exp(mu) / (math.exp(mu) + (1 / x - 1)) for x in t.tolist()])
        self.assertTrue(torch.allclose(shift_sigmas(t, math.exp(mu)), flux, atol=1e-6))

    def test_endpoints_and_order(self):
        s = schedule(UNIFORM, 8, shift=3.0)
        self.assertEqual(len(s), 9)
        self.assertAlmostEqual(float(s[0]), 1.0, places=6)
        self.assertAlmostEqual(float(s[-1]), 0.0, places=6)
        self.assertTrue(bool((s[:-1] > s[1:]).all()))
        self.assertGreater(float(s[4]), 0.5)   # shift > 1 keeps more steps at high noise

    def test_comfy_scheduler_matches_model_sampling_sd3(self):
        """On a Comfy scheduler the shift is set on the flow model sampling, as ModelSamplingSD3 does; for simple that
        equals shifting the unshifted grid."""
        a = schedule("simple", 10, shift=3.0)
        b = shift_sigmas(schedule("simple", 10), 3.0)
        self.assertTrue(torch.allclose(a, b, atol=2e-3))
        k = schedule("karras", 6, shift=3.0)
        self.assertAlmostEqual(float(k[-1]), 0.0, places=6)
        self.assertTrue(bool((k[:-1] > k[1:]).all()))

    def test_rejects_non_positive(self):
        with self.assertRaises(ValueError):
            shift_sigmas(torch.linspace(1, 0, 3), 0.0)


if __name__ == "__main__":
    unittest.main()
