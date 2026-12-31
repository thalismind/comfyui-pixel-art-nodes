"""Saved canvas workflows store widget values by position, so every example's widgets_values must line up with the
node's current inputs. The Sampler's shift was once added mid-list and the older examples loaded with shift=False and
cuda_graph=0 (and shape-first's batch_size of 32 landed on core_loops)."""

import json
import unittest
from pathlib import Path

from comfy.cli_args import args

args.cpu = True
from pixelart.nodes import NODE_CLASS_MAPPINGS  # noqa: E402

EXAMPLES = Path(__file__).resolve().parents[1] / "example_workflows"
WIDGET_TYPES = ("INT", "FLOAT", "BOOLEAN", "STRING")
CONTROL = ("fixed", "increment", "decrement", "randomize")


def widgets(cls):
    """(name, kind) for each widget in the order the frontend saves them; a COMBO's kind is its choice list."""
    types = cls.INPUT_TYPES()
    out = []
    for section in ("required", "optional"):
        for name, spec in types.get(section, {}).items():
            kind, opts = spec[0], (spec[1] if len(spec) > 1 else {})
            if isinstance(kind, (list, tuple)) or kind == "COMBO":
                out.append((name, kind if isinstance(kind, (list, tuple)) else "COMBO"))
            elif kind in WIDGET_TYPES:
                out.append((name, kind))
                # the frontend adds a control widget after any INT named seed, flagged or not
                if opts.get("control_after_generate") or (kind == "INT" and name in ("seed", "noise_seed")):
                    out.append((name + " control", "CONTROL"))
    return out


def fits(kind, value):
    if kind == "INT":
        return isinstance(value, int) and not isinstance(value, bool)
    if kind == "FLOAT":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    if kind == "BOOLEAN":
        return isinstance(value, bool)
    if kind == "CONTROL":
        return value in CONTROL
    if isinstance(kind, (list, tuple)) and any(not isinstance(c, str) for c in kind):
        return value in kind  # fixed non-text choices (layout_block's 2/4/8)
    return isinstance(value, str)  # STRING and text COMBOs (installed files and encoders vary by machine)


class WorkflowWidgetTests(unittest.TestCase):
    def test_canvas_widgets_match_inputs(self):
        for path in sorted(EXAMPLES.glob("*.json")):
            for node in json.loads(path.read_text())["nodes"]:
                cls = NODE_CLASS_MAPPINGS.get(node["type"])
                values = node.get("widgets_values")
                if cls is None or not isinstance(values, list):
                    continue
                with self.subTest(workflow=path.name, node=node["id"], type=node["type"]):
                    expected = widgets(cls)
                    self.assertLessEqual(len(values), len(expected))
                    for (name, kind), value in zip(expected, values):
                        self.assertTrue(fits(kind, value), f"{name} ({kind}) holds {value!r}")


    def test_shift_migration_slots(self):
        """web/migrate.js inserts shift at a fixed widget index; it must be where shift is now."""
        import re

        source = (EXAMPLES.parent / "web" / "migrate.js").read_text()
        slots = dict(re.findall(r"^\s+(PixelArt\w+): (\d+),$", source, re.M))
        self.assertEqual(set(slots), {"PixelArtSampler", "PixelArtGridSampler", "PixelArtTilesetSampler"})
        for name, slot in slots.items():
            names = [w for w, _ in widgets(NODE_CLASS_MAPPINGS[name])]
            self.assertEqual(names.index("shift"), int(slot), name)
            self.assertEqual(names[int(slot) - 1], "scheduler", name)

    def test_png_embeds_the_canvas(self):
        """Dragging an example PNG onto the canvas loads its embedded workflow, so it must be the shipped JSON."""
        from PIL import Image

        for path in sorted(EXAMPLES.glob("*.png")):
            canvas = path.with_suffix(".json")
            if not canvas.exists():
                continue
            with self.subTest(png=path.name), Image.open(path) as image:
                self.assertEqual(json.loads(image.info["workflow"]), json.loads(canvas.read_text()))

    def test_recolour_and_retexture_examples(self):
        """Both run the settings the docs give, on a drawn sprite and on the shipped picture, four seeds each."""
        from PIL import Image

        for name, guide, want in (
            ("recolour", "PixelArtShadingGuide", {"strength": 0.7, "t_end": 0.2, "match_brightness": True}),
            ("retexture", "PixelArtStructureGuide", {"shape": "mask", "strength": 1.0, "t_end": 0.2, "exact": True}),
        ):
            with self.subTest(workflow=name):
                api = json.loads((EXAMPLES / "api" / f"{name}.api.json").read_text())
                guides = [n["inputs"] for n in api.values() if n["class_type"] == guide]
                self.assertEqual([api[g["source"][0]]["class_type"] for g in guides], ["PixelArtSampler", "LoadImage"])
                self.assertIn("source_mask", guides[1])  # Load Image keeps the transparency in its MASK
                for g in guides:
                    self.assertEqual({k: g[k] for k in want}, want)
                guided = [n["inputs"] for n in api.values() if "guides" in n["inputs"]]
                self.assertEqual([n["batch_size"] for n in guided], [4, 4])
                shipped = next(n for n in api.values() if n["class_type"] == "LoadImage")["inputs"]["image"]
                with Image.open(EXAMPLES / shipped) as image:
                    self.assertEqual(image.mode, "RGBA")
                    self.assertEqual(image.getchannel("A").getextrema(), (0, 255))


if __name__ == "__main__":
    unittest.main()
