import unittest
import torch
from comfy.cli_args import args

args.cpu = True  # before comfy.samplers loads model management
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
        out = sample(probe, 2.0, 1.0, 4, 3.0, 5, "pixel_art_euler")
        init = torch.randn(out.shape, generator=torch.Generator().manual_seed(5))
        torch.testing.assert_close(out, init - 3.5)
        self.assertIsNone(calls[0][2])
        torch.testing.assert_close(calls[1][2], (init - 2).clamp(-1, 1))
        self.assertEqual([c[0] for c in calls if c[1] == 1.0], [0.75, 0.5, 0.25])
        calls.clear()
        probe.guided = True
        sample(probe, 2.0, 1.0, 4, 3.0, 5, "pixel_art_euler")
        self.assertEqual([c[1] for c in calls], [2.0] * 4)


class ComfySamplerTests(unittest.TestCase):
    def test_every_comfy_sampler_reaches_exact_target(self):
        """With an oracle velocity, (x - x0) / t, every solver must land on x0."""
        from pixelart.sampling import sampler_names

        target = torch.linspace(-0.5, 0.5, 4 * 32 * 32).reshape(1, 4, 32, 32)

        class Oracle:
            device = torch.device("cpu")
            guided = False
            self_cond = True

            def call(self, x, t, cond, guidance, sc):
                calls.append((t, cond))
                return (x - target) / max(t, 1e-4)

        names = sampler_names(profiles=False)
        self.assertTrue({"pixel_art_euler", "pixel_art_heun", "euler", "heun", "dpmpp_2m", "uni_pc", "euler_cfg_pp"} <= set(names))
        for name in names:
            with self.subTest(sampler=name):
                calls, steps = [], []
                out = sample(Oracle(), 2.0, 1.0, 8, 3.0, 7, name, lambda i, x: steps.append(i))
                self.assertEqual(out.shape, target.shape)
                self.assertTrue(torch.isfinite(out).all())
                # Comfy's DPM-Solver wrappers stop at the last nonzero sigma and assume a VE
                # path, for flow models in Comfy too; they only need to run and stay finite.
                if name not in ("dpm_fast", "dpm_adaptive"):
                    torch.testing.assert_close(out, target, atol=2e-2, rtol=0)
                self.assertTrue(calls and all(0 <= t <= 1 for t, _ in calls))
                # guidance window still applies: the unconditional pass only at t <= 0.75
                self.assertTrue(all(t <= 0.75 + 1e-5 for t, c in calls if c == 1.0))
                self.assertTrue(steps and steps[-1] <= 9)

    def test_ancestral_sampler_is_seeded(self):
        class Flat:
            device = torch.device("cpu")
            guided = True
            self_cond = False

            def call(self, x, t, cond, guidance, sc):
                return x * 0.1

        a, b, c = (sample(Flat(), 1.0, 1.0, 6, 1.0, s, "euler_ancestral") for s in (3, 3, 4))
        torch.testing.assert_close(a, b)
        self.assertFalse(torch.allclose(a, c))

    def test_comfy_euler_matches_pixel_art_euler(self):
        """Same grid and parameterization: Comfy's Euler is the upstream integrator up to rounding."""

        class Probe:
            device = torch.device("cpu")
            guided = False
            self_cond = True

            def call(self, x, t, cond, guidance, sc):
                base = torch.sin(x * 3 + t) * cond
                return base if sc is None else base + 0.1 * sc

        ours = sample(Probe(), 2.0, 1.0, 10, 3.0, 11, "pixel_art_euler")
        comfy = sample(Probe(), 2.0, 1.0, 10, 3.0, 11, "euler")
        torch.testing.assert_close(ours, comfy, atol=1e-4, rtol=0)


class SchedulerTests(unittest.TestCase):
    def test_schedules(self):
        from pixelart.sampling import schedule, scheduler_names

        names = scheduler_names(profiles=False)
        self.assertEqual(names[0], "pixel_art_uniform")
        self.assertTrue({"simple", "karras", "beta", "normal", "kl_optimal"} <= set(names))
        self.assertTrue(torch.equal(schedule("pixel_art_uniform", 30), torch.linspace(1, 0, 31)))
        # Comfy's simple is the same grid only when steps divide its 1000-entry table.
        self.assertTrue(torch.equal(schedule("simple", 8), torch.linspace(1, 0, 9)))
        self.assertFalse(torch.equal(schedule("simple", 30), torch.linspace(1, 0, 31)))
        for name in names:
            with self.subTest(scheduler=name):
                s = schedule(name, 8)
                self.assertEqual(len(s), 9)
                self.assertEqual(float(s[-1]), 0.0)
                self.assertLessEqual(float(s[0]), 1.0 + 1e-6)
                self.assertTrue((s[:-1] > s[1:]).all())
        # uni_pc discards the penultimate sigma of a steps + 1 schedule, as in Comfy.
        self.assertEqual(len(schedule("karras", 8, "uni_pc")), 9)

    def test_every_scheduler_with_native_and_comfy_solvers(self):
        target = torch.linspace(-0.5, 0.5, 4 * 32 * 32).reshape(1, 4, 32, 32)

        class Oracle:
            device = torch.device("cpu")
            guided = False
            self_cond = False

            def call(self, x, t, cond, guidance, sc):
                ts.append(t)
                return (x - target) / max(t, 1e-4)

        from pixelart.sampling import schedule, scheduler_names

        for scheduler in scheduler_names(profiles=False):
            for solver in ["pixel_art_euler", "pixel_art_heun", "dpmpp_2m", "uni_pc"]:
                with self.subTest(scheduler=scheduler, solver=solver):
                    ts = []
                    out = sample(Oracle(), 2.0, 1.0, 6, 3.0, 1, solver, scheduler=scheduler)
                    torch.testing.assert_close(out, target, atol=2e-2, rtol=0)
                    if solver == "pixel_art_euler":
                        expected = schedule(scheduler, 6)[:-1].tolist()
                        self.assertEqual(sorted(set(ts), reverse=True), expected)
