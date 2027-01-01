"""A1111 `parameters` PNG metadata (pixelart/a1111.py, Pixel Art Save Image): AutoV2 hashes and their cache, the
infotext layout generate.py writes, settings traced from the workflow graph, and the saved PNG keeping ComfyUI's own
chunks beside `parameters`. CPU only, no model files."""

import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from PIL import Image  # noqa: E402

from pixelart import a1111  # noqa: E402
from pixelart.backend import CATALOG  # noqa: E402


class Files(unittest.TestCase):
    def setUp(self):
        a1111._HASH_MEMO.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.ckpt = self.root / "models" / "pixel_art" / "pytorch" / "d62-1224" / "student-20-step.safetensors"
        self.ckpt.parent.mkdir(parents=True)
        self.ckpt.write_bytes(b"checkpoint bytes")
        self.lora = self.root / "models" / "loras" / "gold.safetensors"
        self.lora.parent.mkdir(parents=True)
        self.lora.write_bytes(b"lora bytes")

    def tearDown(self):
        a1111._HASH_MEMO.clear()
        self.tmp.cleanup()


class HashTests(Files):
    def test_autov2_known_file(self):
        f = self.root / "abc.bin"
        f.write_bytes(b"abc")
        # SHA-256("abc") from FIPS 180-2; AutoV2 is its first 10 hex characters
        self.assertEqual(a1111.file_sha256(f, cache=None),
                         "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad")
        self.assertEqual(a1111.autov2(f, cache=None), "ba7816bf8f")

    def test_autov2_hashes_the_whole_file(self):
        header = json.dumps({"__metadata__": {"a": "b"}}).encode()
        body = len(header).to_bytes(8, "little") + header + b"\0" * 64
        f = self.root / "x.safetensors"
        f.write_bytes(body)
        self.assertEqual(a1111.autov2(f, cache=None), hashlib.sha256(body).hexdigest()[:10])

    def test_cache_reused_and_invalidated(self):
        cache = self.root / "cache" / "hashes.json"
        first = a1111.file_sha256(self.ckpt, cache)
        entry = json.loads(cache.read_text())[str(self.ckpt.resolve())]
        self.assertEqual(entry["sha256"], first)
        self.assertEqual(entry["size"], self.ckpt.stat().st_size)
        a1111._HASH_MEMO.clear()
        with patch("builtins.open", side_effect=AssertionError("re-read")):
            self.assertEqual(a1111.file_sha256(self.ckpt, cache), first)  # from the cache file
        a1111._HASH_MEMO.clear()
        self.ckpt.write_bytes(b"new, longer checkpoint bytes")  # new size and mtime: hashed again
        self.assertEqual(a1111.file_sha256(self.ckpt, cache), hashlib.sha256(b"new, longer checkpoint bytes").hexdigest())

    def test_names_have_no_paths(self):
        self.assertEqual(a1111.model_name("pytorch/d62-1224/teacher.safetensors"), "d62-1224-teacher")
        self.assertEqual(a1111.model_name("/home/someone/x/pytorch/d62-1224/bf16/student-20-step.safetensors"),
                         "d62-1224-bf16-student-20-step")
        self.assertEqual(a1111.model_name("onnx/d62-1224/student-20-step/bf16w.onnx"),
                         "d62-1224-student-20-step-bf16w")
        self.assertEqual(a1111.model_name("/home/someone/runs/my lora/lora.safetensors"), "lora")
        self.assertEqual(a1111.text_encoder_name("Solstice Prism 60M"), "prism-60m")
        self.assertEqual(a1111.text_encoder_name("Solstice (HF cache)"), "t5gemma")
        self.assertEqual(a1111.text_encoder_name(""), "t5gemma")
        self.assertEqual(a1111.text_encoder_name("/home/someone/encoders/prism-local/"), "prism-local")


class InfotextTests(Files):
    def test_layout_and_round_trip(self):
        text = a1111.a1111_parameters("golden crown, front view", steps=20, sampler="euler", guidance=4.0, seed=7,
                                      checkpoint=self.ckpt, loras=[(self.lora, 0.8)], text_encoder="Solstice Prism 60M",
                                      hash_cache=None)
        mh, lh = a1111.autov2(self.ckpt, None), a1111.autov2(self.lora, None)
        self.assertEqual(text, (
            "golden crown, front view <lora:gold:0.8>\n"
            f"Steps: 20, Sampler: Euler, CFG scale: 4.0, Seed: 7, Size: 32x32, Model hash: {mh}, "
            f'Model: d62-1224-student-20-step, Lora hashes: "gold: {lh}", Text encoder: prism-60m, '
            "Version: solstice-62m d62-1224"))
        p = a1111.parse_a1111_parameters(text)
        self.assertEqual(p["prompt"], "golden crown, front view <lora:gold:0.8>")
        self.assertEqual((p["Steps"], p["Sampler"], p["Seed"], p["Size"]), ("20", "Euler", "7", "32x32"))
        self.assertEqual((p["Model hash"], p["Model"]), (mh, "d62-1224-student-20-step"))
        self.assertEqual(p["Lora hashes"], {"gold": lh})
        self.assertNotIn(self.tmp.name, text)

    def test_regular_negative_strength_and_missing_file(self):
        text = a1111.a1111_parameters("red potion", steps=30, sampler="heun", guidance=4, seed=1,
                                      checkpoint=self.root / "pytorch/d62-1224/teacher.safetensors",
                                      loras=[(self.lora, -0.5)], negative="blurry", hash_cache=None)
        p = a1111.parse_a1111_parameters(text)
        self.assertEqual((p["Steps"], p["Sampler"], p["CFG scale"]), ("30", "Heun", "4.0"))
        self.assertEqual(p["prompt"], "red potion")  # a negative strength gets no <lora:> tag
        self.assertEqual(p["negative_prompt"], "blurry")
        self.assertIn("Lora hashes", p)
        self.assertNotIn("Model hash", p)  # not downloaded yet: the name without a hash
        self.assertEqual(p["Model"], "d62-1224-teacher")


def graph(release="d62-1224", student="student-20-step", steps=0, batch=1, lora=True, save="PixelArtSaveImage"):
    g = {
        "1": {"class_type": "PixelArtModelPicker",
              "inputs": {"family": "Solstice", "release": release, "weight": "safetensors", "student": student}},
        "5": {"class_type": "PixelArtTextEncoderLoader", "inputs": {"encoder": "Solstice Prism 60M"}},
        "2": {"class_type": "PixelArtClipEncode",
              "inputs": {"model": ["1", 0], "clip": ["5", 0], "prompt": "golden  crown\nwith rubies"}},
        "3": {"class_type": "PixelArtSampler",
              "inputs": {"model": ["6", 0] if lora else ["1", 0], "conditioning": ["2", 0], "seed": ["7", 0],
                         "steps": steps, "guidance": 4.0, "preview_every": 1, "batch_size": batch}},
        "7": {"class_type": "PrimitiveInt", "inputs": {"value": 42}},
        "8": {"class_type": "PixelArtDefringe", "inputs": {"image": ["3", 0]}},
        "4": {"class_type": save, "inputs": {"images": ["8", 0], "filename_prefix": "t"}},
    }
    if lora:
        g["6"] = {"class_type": "PixelArtAdapter", "inputs": {"model": ["1", 0], "adapter": "gold.safetensors",
                                                              "strength": 0.8}}
    return g


class GraphTests(Files):
    def run_graph(self, g, count=1, size=(32, 32)):
        return a1111.graph_parameters(
            g, "4", count, size,
            lambda kind, inputs: self.ckpt.parent.parent.parent / "pytorch" / inputs["release"] / f"{inputs['student']}.safetensors",
            lambda name: self.lora.parent / name, CATALOG, hash_cache=None)

    def test_traced_from_the_sampler(self):
        (text,) = self.run_graph(graph())
        p = a1111.parse_a1111_parameters(text)
        self.assertEqual(p["prompt"], "golden crown with rubies <lora:gold:0.8>")
        self.assertEqual((p["Steps"], p["Sampler"], p["Seed"]), ("20", "Euler", "42"))  # checkpoint default steps
        self.assertEqual(p["Model hash"], a1111.autov2(self.ckpt, None))
        self.assertEqual(p["Lora hashes"], {"gold": a1111.autov2(self.lora, None)})
        self.assertEqual((p["Text encoder"], p["Version"]), ("prism-60m", "solstice-62m d62-1224"))

    def test_fireflow_metadata(self):
        for name in ("pixel_art_fireflow", "fireflow"):
            g = graph(steps=8)
            g["3"]["inputs"]["solver"] = name
            p = a1111.parse_a1111_parameters(self.run_graph(g)[0])
            self.assertEqual((p["Steps"], p["Sampler"]), ("8", "FireFlow"))

    def test_regular_profiles_report_both_controls(self):
        for steps in (9, 11):
            for sampler, scheduler in (("BNS", "uniform"), ("BNS", "fitted"), ("Euler", "fitted")):
                g = graph(student="teacher", steps=steps, lora=False)
                inputs = g["3"]["inputs"]
                inputs["solver"] = "pixel_art_" + sampler.lower()
                if scheduler != "uniform":
                    inputs["scheduler"] = "pixel_art_" + scheduler
                p = a1111.parse_a1111_parameters(self.run_graph(g)[0])
                self.assertEqual((p["Steps"], p["Sampler"], p["Scheduler"]), (str(steps), sampler, scheduler))

    def test_regular_defaults_and_batch_seeds(self):
        texts = self.run_graph(graph(student="teacher", batch=3, lora=False), count=3)
        parsed = [a1111.parse_a1111_parameters(t) for t in texts]
        self.assertEqual([p["Seed"] for p in parsed], ["42", "43", "44"])
        self.assertEqual((parsed[0]["Steps"], parsed[0]["Sampler"]), ("30", "Heun"))
        self.assertNotIn("Lora hashes", parsed[0])
        self.assertEqual(self.run_graph(graph(steps=8))[0].split("\n")[1][:9], "Steps: 8,")

    def test_no_sampler_no_text(self):
        g = {"1": {"class_type": "LoadImage", "inputs": {"image": "x.png"}},
             "4": {"class_type": "PixelArtSaveImage", "inputs": {"images": ["1", 0]}}}
        self.assertEqual(self.run_graph(g, count=2), [None, None])


class SaveNodeTests(Files):
    def test_png_keeps_comfy_chunks_and_adds_parameters(self):
        import folder_paths
        from pixelart.save_nodes import PreviewImage, SaveImage

        out = self.root / "output"
        out.mkdir()
        g = graph()
        image = torch.zeros(1, 32, 32, 4)
        image[0, 8:24, 8:24] = torch.tensor([1.0, 0.5, 0.0, 1.0])
        with patch.object(folder_paths, "get_output_directory", return_value=str(out)), \
                patch("folder_paths.get_filename_list", return_value=["pytorch/d62-1224/student-20-step.safetensors"]), \
                patch("folder_paths.get_full_path", side_effect=lambda kind, name: str(
                    (self.lora.parent if kind == "loras" else self.ckpt.parents[2]) / name)), \
                patch.object(a1111, "default_cache", return_value=self.root / "cache.json"):
            node = SaveImage()
            ui = node.save_images(image, "t", True, prompt=g, extra_pnginfo={"workflow": {"nodes": []}}, unique_id="4")
            off = node.save_images(image, "off", False, prompt=g, extra_pnginfo={"workflow": {"nodes": []}},
                                   unique_id="4")
        saved = Image.open(out / ui["ui"]["images"][0]["filename"])
        self.assertEqual(json.loads(saved.info["prompt"]), g)
        self.assertEqual(json.loads(saved.info["workflow"]), {"nodes": []})
        p = a1111.parse_a1111_parameters(saved.info["parameters"])
        self.assertEqual((p["Model"], p["Model hash"]), ("d62-1224-student-20-step", a1111.autov2(self.ckpt, None)))
        self.assertNotIn(self.tmp.name, saved.info["parameters"])
        self.assertEqual(saved.convert("RGBA").getpixel((10, 10)), (255, 127, 0, 255))  # truncated, as core Save Image does
        plain = Image.open(out / off["ui"]["images"][0]["filename"])
        self.assertNotIn("parameters", plain.info)
        self.assertIn("workflow", plain.info)
        self.assertIn("a1111_metadata", PreviewImage.INPUT_TYPES()["required"])


if __name__ == "__main__":
    unittest.main()
