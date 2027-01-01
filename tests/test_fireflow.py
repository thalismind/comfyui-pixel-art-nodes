"""FireFlow on CPU: pin the Solstice generate.py recurrence, not just output shape or finiteness."""

import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import edit, equip, sampling
from pixelart.equip_nodes import Inpaint, ItemExtract
from pixelart.nodes import Edit, Outpaint, Sampler, Spec


class Probe:
    device = torch.device("cpu")
    guided = True
    self_cond = True
    sampler = "heun"
    steps = 2

    def __init__(self):
        self.calls = []

    def call(self, x, t, cond, guidance, sc):
        self.calls.append((t, x.clone(), cond, sc))
        return x + t


class FireFlowTests(unittest.TestCase):
    def test_solver_widget_and_dispatch(self):
        self.assertEqual(sampling.native("fireflow"), "pixel_art_fireflow")
        for node in (Sampler, Edit, Outpaint, Inpaint, ItemExtract):
            names = node.INPUT_TYPES()["optional"]["solver"][0]
            self.assertEqual(names[:4], ["checkpoint", "pixel_art_euler", "pixel_art_heun", "pixel_art_fireflow"])
        probe = Probe()
        spec = Spec("Solstice", Path("unused.safetensors"))
        cond = ("Solstice", (torch.ones(1),), (torch.zeros(1),))
        with patch("pixelart.nodes._backend", return_value=probe), patch("comfy.utils.ProgressBar"), \
                patch("comfy.model_management.throw_exception_if_processing_interrupted") as stop:
            Sampler().generate(spec, cond, 7, 0, 4., 0, solver="pixel_art_fireflow")
            self.assertEqual(stop.call_count, 3)
            self.assertEqual([c[0] for c in probe.calls], [1, .75, .25])
            probe.calls.clear()
            Sampler().generate(spec, cond, 7, 0, 4., 0)
            self.assertEqual([c[0] for c in probe.calls], [1, .5, .5])  # checkpoint still Heun

    def test_nonuniform_grid_and_progress(self):
        probe = Probe()
        progress = Mock()
        # v = x + t, x(1) = 0. First midpoint velocity .75 predicts the second midpoint;
        # that midpoint's velocity is -.09375, not a fresh endpoint or a last Euler step.
        x = sampling.sample(probe, 1, 0, 2, 1., 7, "pixel_art_fireflow", callback=progress,
                            init=torch.zeros_like, sigmas=torch.tensor([1, .75, 0]))
        self.assertEqual([c[0] for c in probe.calls], [1, .875, .375])
        self.assertEqual([c[1].flatten()[0].item() for c in probe.calls], [0, -.125, -.46875])
        self.assertEqual([c.args[0] for c in progress.call_args_list], [1, 2])
        self.assertTrue(torch.all(x == -.1171875))

    def test_cfg_hook_and_self_conditioning(self):
        probe = Probe()
        probe.guided = False
        hook = Mock(side_effect=lambda x0, t: torch.full_like(x0, .5))
        sampling.sample(probe, 1, 0, 2, 4., 7, "pixel_art_fireflow", init=torch.zeros_like, x0_hook=hook)
        self.assertEqual([(t, c) for t, _, c, _ in probe.calls], [(1, 1), (.75, 1), (.75, 0), (.25, 1), (.25, 0)])
        self.assertEqual([c.args[1] for c in hook.call_args_list], [1, .75, .25])
        self.assertIsNone(probe.calls[0][3])
        for t, x, _, sc in probe.calls[1:]:
            self.assertTrue(torch.all(sc == .5))
            self.assertTrue(torch.all(x == (1 - t) * .5))

    def test_inversion_resets_history(self):
        # Solstice tests/test_fireflow.py: exact two steps up and down for v = x + t, no controllers.
        probe = Probe()
        x = edit.sample(probe, torch.zeros(1, 4, 32, 32), 1, 0, 2, 1., 7, source=2,
                        gamma=0., eta=0., sampler="fireflow")
        self.assertEqual([c[0] for c in probe.calls], [0, .25, .75, 1, .75, .25])
        self.assertEqual([c[1].flatten()[0].item() for c in probe.calls], [0, 0, .1875, .59375, .1953125, -.115234375])
        self.assertEqual([c[2] for c in probe.calls], [2] * 3 + [1] * 3)
        self.assertEqual([i for i, c in enumerate(probe.calls) if c[3] is None], [0, 3])
        self.assertTrue(torch.all(x == .0537109375))

    def test_distilled_guidance_split(self):
        for solver, calls, source_scale in (("fireflow", 3, 1.), ("heun", 3, 4.), ("euler", 2, 4.)):
            with self.subTest(solver=solver):
                probe = Probe()
                probe.call = Mock(wraps=probe.call)
                edit.sample(probe, torch.zeros(1, 4, 32, 32), 1, 0, 2, 4., 7, source=2, sampler=solver)
                self.assertEqual([c.args[3] for c in probe.call.call_args_list], [source_scale] * calls + [4.] * calls)

    def test_sdedit_and_fixed_flowedit(self):
        probe = Probe()
        x = torch.zeros(1, 4, 32, 32)
        edit.sample(probe, x, 1, 0, 4, 1., 7, "sdedit", strength=.5, sampler="fireflow")
        self.assertEqual([c[0] for c in probe.calls], [.5, .375, .125])
        with self.assertRaisesRegex(ValueError, "FlowEdit"):
            edit.sample(probe, x, 1, 0, 4, 1., 7, "flowedit", source=2, sampler="fireflow")
        with self.assertRaisesRegex(ValueError, "solver"):
            sampling.native_solver(probe, "pixel_art_unknown")

    def test_repaint_restarts_at_jump_and_masks_midpoints(self):
        probe = Probe()
        known = torch.ones(1, 4, 32, 32)
        keep = torch.zeros_like(known)
        keep[..., :16] = 1
        cond = (torch.ones(1),)
        x = equip.inpaint(probe, known, keep, cond, cond, 2, 1., 7, "fireflow", resample=1)
        self.assertEqual([c[0] for c in probe.calls], [1, .75, 1, .75, .25])
        noise = probe.calls[0][1]
        for t, y, _, _ in probe.calls:
            torch.testing.assert_close(y * keep, ((1 - t) * known + t * noise) * keep)
        self.assertTrue(torch.equal(x * keep, known * keep))
