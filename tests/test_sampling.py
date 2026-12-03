import unittest
import torch
from pixelart.sampling import sample


class FlowTests(unittest.TestCase):
    def test_cfg_window_and_self_condition(self):
        class Probe:
            device = torch.device("cpu")
            guided = False
            self_cond = True

            def call(self, x, t, cond, guidance, sc):
                calls.append((t, cond, sc))
                return torch.full_like(x, cond)

        calls = []
        probe = Probe()
        out = sample(probe, 2.0, 1.0, 4, 3.0, 5, "euler")
        init = torch.randn(out.shape, generator=torch.Generator().manual_seed(5))
        torch.testing.assert_close(out, init - 3.5)
        self.assertIsNone(calls[0][2])
        torch.testing.assert_close(calls[1][2], (init - 2).clamp(-1, 1))
        self.assertEqual([c[0] for c in calls if c[1] == 1.0], [0.75, 0.5, 0.25])
        calls.clear()
        probe.guided = True
        sample(probe, 2.0, 1.0, 4, 3.0, 5, "euler")
        self.assertEqual([c[1] for c in calls], [2.0] * 4)
