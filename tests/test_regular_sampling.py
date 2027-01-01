"""CPU regression checks for Solstice generate.py's fixed-grid BNS and fitted Euler paths."""

import json
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import Mock, patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import regular_sampling as regular, sampling
from pixelart.nodes import ClipEncode, ClipLoader, Encode, NODE_CLASS_MAPPINGS, Sampler, Spec
from pixelart.regular_sampling import BNS, FITTED, UNIFORM

EULER = "pixel_art_euler"
PROFILES = json.loads(Path(regular.__file__).with_suffix(".json").read_text())


class Probe:
    device = torch.device("cpu")
    guided = False
    self_cond = True
    sampler = "heun"
    steps = 30

    def __init__(self):
        self.calls = []

    def call(self, x, t, condition, guidance, sc):
        self.calls.append((x, t, condition, sc))
        return x * .25 + t * condition[0][0].item() + (0 if sc is None else sc * .5)


class RegularSamplingTests(unittest.TestCase):
    def setUp(self):
        self.probe = Probe()
        self.model = Spec("Solstice", Path("teacher.safetensors"))
        self.conditioning = regular.Prism60Condition(("Solstice", (torch.ones(1),), (torch.zeros(1),)))

    def sample(self, solver=BNS, steps=11, guidance=4., **kwargs):
        return sampling.sample(self.probe, *self.conditioning[1:], steps, guidance, 17, solver, **kwargs)

    def test_generate_absolute_rows_and_guided_self_conditioning(self):
        self.assertEqual(set(PROFILES), {"9", "11"})
        for steps, count in ((11, 19), (9, 15)):
            for solver, scheduler in ((BNS, UNIFORM), (EULER, FITTED), (BNS, FITTED)):
                with self.subTest(steps=steps, solver=solver, scheduler=scheduler):
                    profile = PROFILES[str(steps)][scheduler.removeprefix("pixel_art_")]
                    if solver == BNS:
                        self.assertEqual(set(profile), {"timesteps", "rows"})
                    times = profile["timesteps"]
                    if scheduler == UNIFORM:
                        self.assertEqual(times, torch.linspace(1, 0, steps + 1).tolist())
                    else:
                        self.assertNotEqual(times, torch.linspace(1, 0, steps + 1).tolist())
                    self.assertEqual(sampling.schedule(scheduler, steps, solver).tolist(), times)
                    self.probe.calls.clear()
                    progress, interrupt = Mock(), Mock()
                    result = self.sample(solver, steps, scheduler=scheduler, callback=progress, interrupt=interrupt)
                    self.assertEqual(len(self.probe.calls), count)
                    self.assertEqual(interrupt.call_count, steps)
                    self.assertEqual(progress.call_count, steps)
                    calls = iter(self.probe.calls)
                    x = torch.randn((1, 4, 32, 32), generator=torch.Generator().manual_seed(17))
                    history, sc = [x], None
                    for i, (t, end) in enumerate(zip(times, times[1:])):
                        velocities = []
                        for condition in self.conditioning[1:3 if t <= .75 + 1e-5 else 2]:
                            actual, time, cond, prior = next(calls)
                            self.assertEqual((time, cond), (t, condition))
                            torch.testing.assert_close(actual, x, atol=0, rtol=0)
                            torch.testing.assert_close(prior, sc, atol=0, rtol=0)
                            velocities.append(x * .25 + t * condition[0][0].item() + (0 if sc is None else sc * .5))
                        v = velocities[0] if len(velocities) == 1 else velocities[1] + 4 * (velocities[0] - velocities[1])
                        sc = (x - t * v).clamp(-1, 1)
                        history.append(v)
                        if solver == BNS and end:
                            x = sum(c * y for c, y in zip(profile["rows"][i], history))
                        else:
                            x = x + (end - t) * v
                        index, preview = progress.call_args_list[i].args
                        self.assertEqual(index, i + 1)
                        torch.testing.assert_close(preview, x, atol=0, rtol=0)
                    torch.testing.assert_close(result, x, atol=0, rtol=0)

    def test_invalid_or_missing_profile_is_not_an_euler_fallback(self):
        for bad in ({}, {"rows": []}, {"rows": [[1., float("nan")]] * 10}, {"timesteps": [1.] * 12},
                    {"timesteps": [1., .99, .96, .94, .91, .83, .65, .5, .4, .25, .1, 0.]}):
            record = dict(PROFILES["11"]["fitted"], **bad)
            if not bad:
                del record["rows"]
            with patch.object(Path, "read_text", return_value=json.dumps({"11": {"fitted": record}})):
                with self.assertRaises(ValueError):
                    self.sample(scheduler=FITTED)
        self.assertFalse(self.probe.calls)

    def test_plain_regular_only(self):
        for kwargs in (dict(steps=8), dict(steps=0), dict(shift=.9), dict(guidance=1.), dict(scheduler="simple"),
                       dict(sigmas=torch.linspace(1, 0, 12)), dict(state={}), dict(x0_hook=Mock()), dict(call=Mock()),
                       dict(autoguide=Mock()), dict(init=Mock()), dict(shape=(1, 4, 48, 48))):
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                self.sample(**kwargs)
        for solver in ("checkpoint", "pixel_art_heun", "pixel_art_fireflow", "euler", "dpmpp_2m"):
            with self.subTest(solver=solver), self.assertRaises(ValueError):
                self.sample(solver, scheduler=FITTED)
        for attr, value in (("guided", True), ("self_cond", False), ("family", "Nyx"), ("cuda_graph", True),
                            ("session", object())):
            with patch.object(self.probe, attr, value, create=True), self.assertRaises(ValueError):
                self.sample(EULER, scheduler=FITTED)
        self.assertFalse(self.probe.calls)

    def test_only_main_sampler_offers_profiles(self):
        self.assertEqual(sampling.native("bns"), BNS)
        for name, cls in NODE_CLASS_MAPPINGS.items():
            optional = cls.INPUT_TYPES().get("optional", {})
            with self.subTest(node=name):
                self.assertEqual(BNS in optional.get("solver", ([],))[0], cls is Sampler)
                self.assertEqual(FITTED in optional.get("scheduler", ([],))[0], cls is Sampler)
                if "scheduler" in optional and cls is not Sampler:
                    for settings in (dict(solver=BNS), dict(scheduler=FITTED)):
                        params = dict.fromkeys(cls.INPUT_TYPES()["required"])
                        with self.assertRaisesRegex(ValueError, "only supported in Pixel Art Sampler"):
                            getattr(cls(), cls.FUNCTION)(**params, **settings)
        opt = Sampler.INPUT_TYPES()["optional"]
        self.assertEqual((opt["solver"][0][0], opt["scheduler"][1]["default"]), ("checkpoint", UNIFORM))

    def test_graph_profiles_default_uniform_and_batch(self):
        with patch("pixelart.nodes._backend", return_value=self.probe), patch("comfy.utils.ProgressBar"), \
                patch.object(regular, "file_sha256", return_value=regular.TEACHER_SHA256):
            for steps, count in ((11, 19), (9, 15)):
                for options in (dict(solver=BNS), dict(solver=EULER, scheduler=FITTED), dict(solver=BNS, scheduler=FITTED)):
                    with self.subTest(steps=steps, **options):
                        self.probe.calls.clear()
                        images, masks = Sampler().generate(self.model, self.conditioning, 7, steps, 4., 0,
                                                           batch_size=2, **options)
                        self.assertEqual((images.shape, masks.shape), ((2, 32, 32, 4), (2, 32, 32)))
                        self.assertEqual(len(self.probe.calls), count)
                        for row, seed in enumerate((7, 8)):
                            expected = torch.randn((4, 32, 32), generator=torch.Generator().manual_seed(seed))
                            torch.testing.assert_close(self.probe.calls[0][0][row], expected)

    def test_both_encode_paths_require_pinned_prism_weights(self):
        with patch("pixelart.prism.resolve", return_value=Path("local")), \
                patch("pixelart.prism.is_prism", return_value=True), patch("comfy.sd.CLIP") as make_clip, \
                patch("pixelart.t5.PrismEncoder") as legacy, patch.object(regular, "file_sha256") as digest:
            clip = make_clip.return_value
            clip.cond_stage_model.family = "Solstice"
            clip.encode_from_tokens.return_value = dict(cond=torch.ones(2, 64, 2304), attention_mask=torch.ones(2, 64),
                                                        pooled_output=torch.ones(2, 2304))
            legacy.return_value.encode.return_value = self.conditioning[1:]
            for name, dtype, sha, allowed in (("Solstice Prism 60M", "default", regular.PRISM_SHA256, True),
                                              ("Solstice Prism 60M", "default", "old", False),
                                              ("Solstice Prism 60M", "fp8", regular.PRISM_SHA256, False),
                                              ("Solstice Prism 140M", "default", regular.PRISM_SHA256, False)):
                digest.return_value = sha
                tower, = ClipLoader().load(name, dtype, allow_download=False)
                current, = ClipEncode().encode(self.model, tower, "gold key")
                old, = Encode().encode(self.model, "gold key", name, False, dtype)
                for result in (current, old):
                    self.assertEqual(len(result), 3)
                    self.assertEqual(isinstance(result, regular.Prism60Condition), allowed)

    def test_graph_checks_before_loading(self):
        with patch("pixelart.nodes._backend") as load, patch.object(regular, "file_sha256", return_value="other"):
            for extra in (dict(solver="checkpoint"), dict(shift=2.), dict(palette=object()), dict(guides=()),
                          dict(cuda_graph=True), dict(core_loops=1), dict(steps=0), dict(guidance=3.),
                          dict(conditioning=tuple(self.conditioning))):
                params = dict(model=self.model, conditioning=self.conditioning, seed=7, steps=11, guidance=4.,
                              preview_every=0, solver=EULER, scheduler=FITTED)
                with self.subTest(extra=extra), self.assertRaises(ValueError):
                    Sampler().generate(**{**params, **extra})
            for changes in ({}, dict(adapters=(("x", 1.),)), dict(head=("x", 16)), dict(flare=True),
                            dict(family="Nyx"), dict(path=Path("teacher.onnx"))):
                with self.assertRaises(ValueError):
                    Sampler().generate(replace(self.model, **changes), self.conditioning, 7, 11, 4., 0, solver=BNS)
            load.assert_not_called()
