"""Pixel Art ControlNet and ControlNet Map (controlnet.py, control_maps.py). Put a ComfyUI checkout on PYTHONPATH.

The offline tests use a tiny random model and net. FixtureTests compares the maps and the model's output with the Solstice
repository's own research/controlnet code (tests/data/controlnet_tiny.npz, from scripts/controlnet_fixture.py).
scripts/check_controlnet.py compares whole sprites with its draw_controlnet.py, with the real model and nets.
"""

import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from comfy.cli_args import args
from safetensors.torch import save_file

args.cpu = True
from pixelart import control_maps as cm, controlnet as cn, flare as fl, regular_sampling  # noqa: E402
from pixelart.backend import Native  # noqa: E402
from pixelart.controlnet_nodes import ControlNetApply, ControlNetMap  # noqa: E402
from pixelart.equip_nodes import Inpaint  # noqa: E402
from pixelart.guides import Autoguide  # noqa: E402
from pixelart.nodes import (  # noqa: E402
    Adapter, Edit, GridSampler, Outpaint, Sampler, Spec, TilesetSampler, _checked_backend, autoguide_call,
)
from pixelart.palette import PRESETS, Palette, parse_hex  # noqa: E402
from pixelart.solstice import SolsticeGenerator  # noqa: E402
from test_heads import TINY, randomize  # noqa: E402

DATA = Path(__file__).with_name("data") / "controlnet_tiny.npz"
BASE = {"format_version": cn.FORMAT, "kind": "edge", "base": "d62-1224 teacher"}
PICO = Palette(parse_hex(PRESETS["PICO-8"]))


def text(rows=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    return (torch.randn(rows, 8, 16, generator=g), torch.ones(rows, 8, dtype=torch.bool),
            torch.randn(rows, 16, generator=g))


CONDITION = ("Solstice", text(), text(seed=1))


def sprite(rows=1):
    """RGBA sprites [rows, 32, 32, 4]: a dark outline around a fill with a stripe, transparent outside."""
    x = torch.zeros(rows, 32, 32, 4)
    x[:, 6:26, 8:22] = torch.tensor([0.1, 0.1, 0.1, 1.0])
    for i in range(rows):
        x[i, 7:25, 9:21, :3] = torch.tensor([0.9, 0.2, 0.2])
        x[i, 12 + i, 9:21, :3] = 0
    return x


class FixtureTests(unittest.TestCase):
    def setUp(self):
        with np.load(DATA) as z:
            self.z = {k: torch.from_numpy(z[k]) for k in z.files}

    def test_maps_match_upstream(self):
        source = self.z["source"].float() / 255
        for kind in ("edge", "scribble"):
            (got,) = ControlNetMap().build(source, kind)
            torch.testing.assert_close(got, self.z[kind].permute(0, 2, 3, 1), rtol=0, atol=0)
        torch.testing.assert_close(cm.draw_pose(self.z["joints"]), self.z["pose"], rtol=0, atol=0)
        torch.testing.assert_close(cm.region_colours(self.z["regions"]), self.z["segmentation"], rtol=0, atol=0)

    def test_output_matches_upstream(self):
        """The features are added in forward(); upstream adds them with hooks. Same numbers, with and without a net."""
        part = lambda name: {k[len(name):]: v.float() for k, v in self.z.items() if k.startswith(name)}  # noqa: E731
        model = SolsticeGenerator(**TINY, guidance=True).eval()
        model.load_state_dict(part("model/"))
        inputs = {k[3:]: v for k, v in self.z.items() if k.startswith("in/")}
        w = torch.full((2,), 4.0)
        with tempfile.TemporaryDirectory() as tmp, torch.inference_mode():
            save_file(part("branch/"), f"{tmp}/net.safetensors")
            net = cn.ControlNet(Path(tmp) / "net.safetensors", float(self.z["strength"]), self.z["edge"])
            control = cn.Controls(model, (net,), "cpu").features(**inputs)
            torch.testing.assert_close(model(**inputs, w=w), self.z["plain"], rtol=0, atol=1e-5)
            torch.testing.assert_close(model(**inputs, w=w, control=control), self.z["drawn"], rtol=0, atol=1e-5)
        self.assertGreater(float((self.z["drawn"] - self.z["plain"]).abs().max()), 0.01)


class NodeTests(unittest.TestCase):
    """The nodes, with a tiny model and nets on disk."""

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name)
        self.specs = {}
        for name, guided in (("turbo", True), ("regular", False)):
            model = randomize(SolsticeGenerator(**TINY, guidance=guided), 3)
            path = self.dir / f"{name}.safetensors"
            save_file(model.state_dict(), path, metadata={
                "config": "configs/d62-1224.json", "guidance_distilled": str(guided).lower(), "sampling_steps": "3"})
            self.specs[name] = Spec("Solstice", path)
        self.branch = randomize(cn.Branch(model), 5).state_dict()
        for kind in cm.KINDS:
            self.net(f"{kind}.safetensors", kind=kind)
        for target, value in (
            ("pixelart.backend.SolsticeGenerator", lambda **kw: SolsticeGenerator(**TINY, guidance=kw["guidance"])),
            ("folder_paths.get_full_path_or_raise", lambda folder, name: str(self.dir / name)),
        ):
            patcher = patch(target, side_effect=value)
            patcher.start()
            self.addCleanup(patcher.stop)
        (self.map,) = ControlNetMap().build(sprite(), "edge")

    def net(self, name, state=None, **meta):
        save_file(state or self.branch, self.dir / name, metadata={k: v for k, v in {**BASE, **meta}.items() if v})
        return name

    def apply(self, model="turbo", net="edge.safetensors", map=None, strength=0.6, **more):
        model = self.specs[model] if isinstance(model, str) else model
        return ControlNetApply().apply(model, net, self.map if map is None else map, strength, **more)[0]

    def draw(self, model, **kw):
        with patch("comfy.utils.ProgressBar"):
            return Sampler().generate(model, CONDITION, **{**dict(seed=5, steps=0, guidance=4.0, preview_every=0), **kw})[0]

    def test_turbo_and_regular(self):
        for name, spec in self.specs.items():
            with self.subTest(name):
                plain = self.draw(spec)
                off = self.apply(name, strength=0.0)
                self.assertIs(off, spec)  # strength 0 is the same model, so the same sprite and the same cache
                self.assertEqual(spec.controls, ())
                weak, strong = (self.draw(self.apply(name, strength=s)) for s in (0.6, 2.0))
                self.assertFalse(torch.equal(plain, weak))
                self.assertFalse(torch.equal(weak, strong))
                torch.testing.assert_close(self.draw(spec), plain, rtol=0, atol=0)  # the plain model is untouched

    def test_batches(self):
        """Sprite i of a batch is the sprite its seed draws alone; a batch of maps gives each sprite its own."""
        (maps,) = ControlNetMap().build(sprite(3), "edge")
        self.assertEqual(tuple(maps.shape), (3, 32, 32, 3))
        batch = self.draw(self.apply(map=maps), batch_size=3)
        shared = self.draw(self.apply(), batch_size=3)
        for i in range(3):
            torch.testing.assert_close(batch[i:i + 1], self.draw(self.apply(map=maps[i:i + 1]), seed=5 + i), atol=0.01, rtol=0)
            torch.testing.assert_close(shared[i:i + 1], self.draw(self.apply(), seed=5 + i), atol=0.01, rtol=0)
        with self.assertRaisesRegex(ValueError, "3 maps for a batch of 2"):
            self.draw(self.apply(map=maps), batch_size=2)

    def test_chain_and_lora(self):
        """Two nets add up, and a LoRA changes the model but not the net, on either side of it."""
        name = "outer_encoder.0.self_attn.proj"
        g = torch.Generator().manual_seed(2)
        save_file({f"{name}.A": torch.randn(2, 32, generator=g), f"{name}.B": torch.randn(32, 2, generator=g)},
                  self.dir / "lora.safetensors", metadata={"alpha": "2"})
        lora = lambda m: Adapter().apply(m, "lora.safetensors", 1.0)[0]  # noqa: E731
        one = self.draw(self.apply())
        before, after = self.draw(self.apply(lora(self.specs["turbo"]))), self.draw(lora(self.apply()))
        torch.testing.assert_close(before, after, rtol=0, atol=0)
        self.assertFalse(torch.equal(before, one))
        branches = [_checked_backend(m, 0, False, controlnet=True).controls.nets[0][0].state_dict()
                    for m in (self.apply(), self.apply(lora(self.specs["turbo"])))]
        for key, value in branches[0].items():
            torch.testing.assert_close(value, branches[1][key], rtol=0, atol=0)
        twice = self.draw(self.apply(self.apply(strength=0.3), strength=0.3))
        torch.testing.assert_close(twice, one, atol=0.01, rtol=0)

    def test_two_kinds_and_the_part_of_the_drawing(self):
        """An edge and a rough net add up in either order, and start and end give each its own steps, with cuda_graph's key."""
        (placeholder,) = ControlNetMap().build(sprite(), "rough")
        net = self.net("rough.safetensors", self.wide(4, 32), kind="rough")
        rough = lambda m, **more: self.apply(m, net=net, map=placeholder, strength=1.2, **more)  # noqa: E731
        both = self.draw(rough(self.apply()))
        torch.testing.assert_close(both, self.draw(self.apply(rough(self.specs["turbo"]))), atol=0.01, rtol=0)
        for one in (self.apply(), rough(self.specs["turbo"])):
            self.assertFalse(torch.equal(both, self.draw(one)))
        torch.testing.assert_close(self.draw(self.apply(start=0.0, end=1.0)), self.draw(self.apply()), rtol=0, atol=0)
        half = self.draw(rough(self.apply(), end=0.5))
        self.assertFalse(torch.equal(half, both) or torch.equal(half, self.draw(self.apply())))
        controls = _checked_backend(rough(self.apply(), start=0.25, end=0.5), 0, False, controlnet=True).controls
        self.assertEqual([controls.at(t) for t in (1.0, 0.75, 0.55, 0.5, 0.05)],
                         [(True, False), (True, True), (True, True), (True, False), (True, False)])
        with self.assertRaisesRegex(ValueError, "must be after start"):
            self.apply(start=0.5, end=0.5)

    def test_inpaint_with_another_net(self):
        source, mask = sprite(), torch.zeros(1, 32, 32)
        mask[:, 4:14, 6:24] = 1
        alone = self.draw(self.inpaint(source, mask))
        for spec in (self.apply(self.inpaint(source, mask)), self.inpaint(source, mask, model=self.apply())):
            drawn = self.draw(spec)
            torch.testing.assert_close(drawn[0][mask[0] == 0], source[0][mask[0] == 0], rtol=0, atol=0.51 / 255)
            self.assertFalse(torch.equal(drawn, alone))
        with self.assertRaisesRegex(ValueError, "Only one inpaint"):
            self.inpaint(source, mask, model=self.inpaint(source, mask))

    def test_edit_inpaint_and_autoguidance(self):
        edit = dict(mode="sdedit", strength=0.7, eta=0.9, eta_steps=1, gamma=0.5, seed=1, steps=0, guidance=4.0, preview_every=0)
        with patch("comfy.utils.ProgressBar"):
            plain, drawn = (Edit().edit(m, CONDITION, sprite(), **edit)[0] for m in (self.specs["turbo"], self.apply()))
        self.assertFalse(torch.equal(plain, drawn))
        redraw = dict(edit_mask=torch.ones(1, 32, 32), resample=0, strength=1.0, keep_silhouette=False, seed=1, steps=0,
                      guidance=4.0, preview_every=0)
        with patch("comfy.utils.ProgressBar"):
            plain, drawn = (Inpaint().inpaint(m, CONDITION, sprite(), **redraw)[0] for m in (self.specs["turbo"], self.apply()))
        self.assertFalse(torch.equal(plain, drawn))
        spec = self.apply("regular")
        backend = _checked_backend(spec, 0, False, controlnet=True)
        autoguide_call((Autoguide(None, 1.0, 0.4, 1.0),), spec, backend)
        self.assertIsNotNone(spec.loaded[("autoguidance", "loops1", "cpu")].controls)

    def test_nodes_that_do_not_take_a_net(self):
        spec = self.apply()
        with self.assertRaisesRegex(ValueError, "does not draw with a ControlNet; Pixel Art Sampler"):
            _checked_backend(spec, 0, False)
        common = dict(seed=0, steps=0, guidance=4.0, preview_every=0)
        for call in (
            lambda: GridSampler().generate(spec, None, "a", "b", 1, 1, "blend", 0.3, **common),
            lambda: TilesetSampler().generate(spec, None, "a", "b", "sheet", **common),
            lambda: Outpaint().generate(spec, None, sprite(), "a", "", "", "", "", 16, 0, 0, 0, **common),
        ):
            with self.assertRaisesRegex(ValueError, "before Pixel Art ControlNet"):
                call()
        self.assertIn("ControlNet", fl.model_reason(spec))
        with self.assertRaisesRegex(ValueError, "ControlNet"):
            fl.build(replace(spec, flare=fl.FlareOptions(fl.ERROR)), "cpu", 0, False, Native)
        with self.assertLogs("pixelart.flare", "WARNING"):
            built = fl.build(replace(spec, flare=fl.FlareOptions(fl.FALLBACK)), "cpu", 0, False, Native)
        self.assertIsNotNone(built.controls)  # the standard sampler keeps the net
        with self.assertRaisesRegex(ValueError, "without LoRA, ControlNet"):
            regular_sampling.check_graph(spec, CONDITION, 0, False, None, None)
        from pixelart.head_nodes import head_backend

        with self.assertRaisesRegex(ValueError, "Heads do not draw with a ControlNet"):
            head_backend(spec)

    def inpaint(self, source, mask, strength=0.6, model="turbo"):
        (area,) = ControlNetMap().build(source, "inpaint", edit_mask=mask)
        net = self.net("inpaint.safetensors", self.wide(5, 32), kind="inpaint")
        return self.apply(model, net, area, strength)

    def wide(self, channels, hidden):
        """A branch for a map with this many channels."""
        return randomize(cn.Branch(SolsticeGenerator(**TINY, guidance=True), channels, hidden), 5).state_dict()

    def test_inpaint_keeps_the_rest(self):
        """Every pixel outside the area is the source's own, on both models, in batches and with a palette."""
        source, mask = sprite(), torch.zeros(1, 32, 32)
        mask[:, 4:14, 6:24] = 1
        for name in self.specs:
            for more in ({}, {"batch_size": 2}, {"palette": PICO}):
                with self.subTest(name, **{k: True for k in more}):
                    plain, drawn = self.draw(self.specs[name], **more), self.draw(self.inpaint(source, mask, model=name), **more)
                    for one in drawn:
                        torch.testing.assert_close(one[mask[0] == 0], source[0][mask[0] == 0], rtol=0, atol=0.51 / 255)  # 8-bit rounding
                    self.assertFalse(torch.equal(drawn[:, 4:14, 6:24], plain[:, 4:14, 6:24]))
        weak, strong = (self.draw(self.inpaint(source, mask, s)) for s in (0.6, 2.0))
        self.assertFalse(torch.equal(weak, strong))

    def test_inpaint_works_in_the_sampler_only(self):
        mask = torch.ones(1, 32, 32)
        spec = self.inpaint(sprite(), mask)
        with self.assertRaisesRegex(ValueError, "Pixel Art Sampler only"):
            Inpaint().inpaint(spec, CONDITION, sprite(), edit_mask=mask, resample=0, strength=1.0, keep_silhouette=False, seed=1,
                              steps=0, guidance=4.0, preview_every=0)

    def test_palette_net(self):
        (colours,) = ControlNetMap().build(kind="palette", palette=PICO)
        net = self.net("palette.safetensors", self.wide(125, 128), kind="palette")
        drawn = self.draw(self.apply(net=net, map=colours, strength=1.2))
        self.assertFalse(torch.equal(drawn, self.draw(self.specs["turbo"])))

    def test_rough_net(self):
        """The net reads the placeholder itself, 4 channels.."""
        (placeholder,) = ControlNetMap().build(sprite(2), "rough")
        net = self.net("rough.safetensors", self.wide(4, 32), kind="rough")
        drawn = self.draw(self.apply(net=net, map=placeholder, strength=1.2), batch_size=2)
        self.assertFalse(torch.equal(drawn, self.draw(self.specs["turbo"], batch_size=2)))

    def test_wrong_files(self):
        short = {k: v for k, v in self.branch.items() if k != "link_8.weight"}
        wide = {**self.branch, "link_8.weight": torch.zeros(64, 64, 1, 1)}
        for name, message in (
            (self.net("other.safetensors", format_version=None), "is not a Solstice ControlNet"),
            (self.net("new.safetensors", kind="normals"), "doesn't name a kind of map"),
            (self.net("old.safetensors", base="d62-1211 teacher"), "trained for Solstice d62-1211, but the model is d62-1224"),
        ):
            with self.subTest(name), self.assertRaisesRegex(ValueError, message):
                self.apply(net=name, strength=0.0)  # also at strength 0
        (self.dir / "text.safetensors").write_text("not a model")
        with self.assertRaisesRegex(ValueError, "not a readable safetensors file"):
            self.apply(net="text.safetensors")
        for state in (short, wide):
            with self.assertRaisesRegex(ValueError, "doesn't fit this model"):
                self.draw(self.apply(net=self.net("bad.safetensors", state)))
        for spec in (Spec("Nyx", Path("nyx.safetensors")), Spec("Solstice", Path("turbo.onnx"))):
            with self.assertRaisesRegex(ValueError, "Solstice safetensors"):
                self.apply(spec)


class MapTests(unittest.TestCase):
    def setUp(self):
        with np.load(DATA) as z:
            self.maps = {k: torch.from_numpy(z[k]).permute(0, 2, 3, 1) for k in ("edge", "scribble", "segmentation", "pose")}
        depth = self.maps["edge"].clone()
        depth[..., 0] = depth[..., 1] * torch.linspace(0.1, 1, 32)
        self.maps["depth"] = depth

    def test_only_its_own_kind(self):
        """Each net takes its own kind of map, also after a trip through an 8-bit PNG, and refuses the others."""
        for kind in self.maps:
            for given, image in self.maps.items():
                with self.subTest(net=kind, map=given):
                    if kind == given:
                        torch.testing.assert_close(cm.check_map(kind, image).permute(0, 2, 3, 1), image, rtol=0, atol=0)
                        cm.check_map(kind, (image * 255).to(torch.uint8).float() / 255)  # SaveImage cuts, not rounds
                    else:
                        with self.assertRaisesRegex(ValueError, f"isn't an? {kind} map"):
                            cm.check_map(kind, image)
            with self.assertRaisesRegex(ValueError, f"isn't an? {kind} map"):
                cm.check_map(kind, torch.zeros(1, 32, 32, 3))

    def test_inpaint_and_palette_maps(self):
        """Both come back exactly, also through an 8-bit RGBA PNG, and neither is taken for another kind."""
        source, mask = sprite(), torch.zeros(1, 32, 32)
        source[0, 20, 10, :3] = torch.tensor([1.0, 0.0, 1.0])  # a magenta pixel of the sprite itself
        mask[:, 4:14, 6:24] = 1
        (erased,) = ControlNetMap().build(source, "inpaint", edit_mask=mask)
        keep = 1 - mask
        want = torch.cat([source[..., :3] * source[..., 3:] * keep[..., None], (source[..., 3] * keep)[..., None], mask[..., None]], -1)
        (colours,) = ControlNetMap().build(source, "palette")
        for cut in (lambda x: x, lambda x: (x * 255).to(torch.uint8).float() / 255):
            torch.testing.assert_close(cm.check_map("inpaint", cut(erased)).permute(0, 2, 3, 1), want, rtol=0, atol=1.01 / 255)
            grid = cm.check_map("palette", cut(colours))
            self.assertEqual(tuple(grid.shape), (1, 125, 32, 32))
            torch.testing.assert_close(grid, cm.check_map("palette", colours), rtol=0, atol=0.02)
        for kind, wrong in (("inpaint", source), ("inpaint", colours), ("inpaint", self.maps["edge"]), ("palette", erased),
                            ("palette", self.maps["edge"]), ("palette", torch.zeros(1, 32, 32, 4))):
            with self.subTest(kind), self.assertRaisesRegex(ValueError, f"isn't an? {kind} map"):
                cm.check_map(kind, wrong)

    def test_rough_map(self):
        """The placeholder comes through exactly, black where clear, also when it was saved enlarged or through a PNG."""
        source = sprite()
        source[..., :3][source[..., 3] == 0] = 0.4  # a colour hidden under full transparency
        want = (source * source[..., 3:]).permute(0, 3, 1, 2)
        (got,) = ControlNetMap().build(source, "rough")
        (big,) = ControlNetMap().build(source.repeat_interleave(8, 1).repeat_interleave(8, 2), "rough")
        for image in (got, big, source):
            torch.testing.assert_close(cm.check_map("rough", image), want, rtol=0, atol=1e-6)
        cut = (got * 255).to(torch.uint8).float() / 255
        torch.testing.assert_close(cm.check_map("rough", cut), want, rtol=0, atol=1.01 / 255)
        soft = got.clone()
        soft[0, 10, 10, 3] = 0.5
        for wrong in (soft, got * 0, self.maps["edge"]):
            with self.assertRaisesRegex(ValueError, "isn't a rough map"):
                cm.check_map("rough", wrong)

    def test_inpaint_and_palette_inputs(self):
        mask, few = torch.ones(1, 32, 32), Palette(parse_hex("#000000, #ffffff"))
        for message, kw in (
            ("needs edit_mask", dict(source=sprite(), kind="inpaint")),
            ("marks nothing", dict(source=sprite(), kind="inpaint", edit_mask=mask * 0)),
            ("edit_mask is for the inpaint map", dict(source=sprite(), kind="edge", edit_mask=mask)),
            ("The palette input is for", dict(source=sprite(), kind="edge", palette=few)),
            ("4 to 16 colours, not 2", dict(kind="palette", palette=few)),
            ("or connect a palette", dict(kind="palette")),
            ("Connect the sprite", dict(kind="edge")),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                ControlNetMap().build(**kw)

    def test_wrong_shapes(self):
        for shape in ((1, 64, 64, 3), (1, 32, 32, 4), (32, 32, 3)):
            with self.assertRaisesRegex(ValueError, "32x32 RGB picture"):
                cm.check_map("edge", torch.ones(shape))

    def test_sources(self):
        """An enlarged sprite gives the same map; Load Image's mask works; an opaque picture is an error."""
        node, rgba = ControlNetMap(), sprite(2)
        (want,) = node.build(rgba, "scribble")
        (big,) = node.build(rgba.repeat_interleave(8, 1).repeat_interleave(8, 2), "scribble")
        (masked,) = node.build(rgba[..., :3], "scribble", source_mask=1 - rgba[..., 3])
        for got in (big, masked):
            torch.testing.assert_close(got, want, rtol=0, atol=0)
        with self.assertRaisesRegex(ValueError, "no transparent pixels"):
            node.build(torch.ones(1, 32, 32, 4), "edge")

    def test_line_drawing(self):
        """Black lines on white or on transparent, also enlarged, give the map of the same lines around a white fill."""
        node, line = ControlNetMap(), torch.zeros(32, 32, dtype=torch.bool)
        for i in range(10):  # a diamond whose pixels only touch at the corners, with a line across
            line[[6 + i, 25 - i, 6 + i, 25 - i], [15 - i, 15 - i, 16 + i, 16 + i]] = True
        line[15, 7:25] = True
        inside = (line.cumsum(1) > 0) & (line.flip(1).cumsum(1).flip(1) > 0)
        white = (~line).float()[None, ..., None].expand(-1, -1, -1, 3)
        filled = torch.cat([white, inside.float()[None, ..., None]], -1)
        clear = torch.cat([white * 0, line.float()[None, ..., None]], -1)
        big = white.repeat_interleave(16, 1).repeat_interleave(16, 2)
        for kind in ("edge", "scribble"):
            (want,) = node.build(filled, kind)
            self.assertTrue((want[0, ..., 0][line] == 1).all())
            for name, source, mask in (("filled", filled, None), ("white", white, torch.zeros(1, 64, 64)), ("clear", clear, None),
                                       ("big", big, None), ("masked", clear[..., :3], 1 - clear[..., 3])):
                with self.subTest(kind, drawing=name):
                    got = node.build(source, kind, mask, line_drawing=True)[0]
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
        (hollow,) = node.build(clear, "edge")  # off: read as a sprite, as before
        self.assertEqual(float(hollow[..., 1].sum()), float(line.sum()))
        smooth = torch.nn.functional.interpolate(white.permute(0, 3, 1, 2), size=(200, 200), mode="bilinear").permute(0, 2, 3, 1)
        for message, source, kind, on in (
            ("without gaps", torch.ones(1, 32, 32, 3), "edge", True), ("without gaps", torch.zeros(1, 32, 32, 3), "edge", True),
            ("32x32 pixels", smooth, "edge", True), ("not rough", clear, "rough", True), ("turn on line_drawing", white, "edge", False),
        ):
            with self.subTest(message), self.assertRaisesRegex(ValueError, message):
                node.build(source, kind, line_drawing=on)

    def test_estimators(self):
        """Depth, segmentation and pose call their model once per sprite; a missing package or model says what to do."""
        seen = []

        class Fake:
            def __init__(self, source, device):
                seen.append(source)

            def __call__(self, rgba):
                seen.append((rgba.dtype, rgba.shape))
                return torch.zeros(1, 3, 32, 32)

        with patch.dict(cm.ESTIMATORS, depth=Fake):
            (out,) = ControlNetMap().build(sprite(2), "depth", allow_download=False)
            ControlNetMap().build(sprite(), "depth", map_model="my/model")
        self.assertEqual(tuple(out.shape), (2, 32, 32, 3))
        repo, revision = cm.MODELS["depth"]
        self.assertEqual(seen[0], (repo, {"local_files_only": True, "revision": revision}))
        self.assertEqual(seen[1:3], [(np.uint8, (32, 32, 4))] * 2)
        self.assertEqual(seen[3], ("my/model", {"local_files_only": False}))
        for kind in cm.MODELS:
            with patch.dict(sys.modules, transformers=None), self.assertRaisesRegex(RuntimeError, "need the transformers"):
                cm.load_estimator(kind, "cpu")
            with tempfile.TemporaryDirectory() as empty, self.assertRaisesRegex(RuntimeError, "allow_download"):
                cm.load_estimator(kind, "cpu", empty, allow_download=False)


if __name__ == "__main__":
    unittest.main()
