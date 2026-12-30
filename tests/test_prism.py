"""Solstice Prism text encoders. The first class runs offline with a tiny random Prism; the second needs real
weights: set PIXEL_ART_PRISM_60M / PIXEL_ART_PRISM_140M to a full clone of each Hub repo (weights, tokenizer and
its modelling code, which is the reference), otherwise those tests are reported as skipped."""

import json
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from comfy.cli_args import args

args.cpu = True
from pixelart import prism  # noqa: E402  (after args.cpu, as in the other tests)
from pixelart.clip import ClipEncode, ClipLoader, Tower, compute_dtype, installed  # noqa: E402


def tiny_config():
    from transformers import T5GemmaConfig

    m = dict(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=2,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        vocab_size=300,
    )
    return {
        "model_type": prism.MODEL_TYPE,
        "t5gemma": T5GemmaConfig(encoder=m, decoder=m).to_dict(),
        "vocab_size": 300,
        "table_rows": 50,
        "out_dim": 2304,
        "head_hidden": 8,
        "max_tokens": 64,
        "prompt_template": "pixel art, 32px, {caption}",
    }


def save_tiny(path):
    from safetensors.torch import save_file

    torch.manual_seed(0)
    config = tiny_config()
    model = prism.Prism(config)
    model.remap.copy_(torch.arange(300) % 50)
    path.mkdir(parents=True, exist_ok=True)
    (path / "config.json").write_text(json.dumps(config))
    save_file({k: v.contiguous() for k, v in model.state_dict().items()}, str(path / "model.safetensors"))


def save_tiny_fp8(path, full=False):
    """A tiny Prism as a pre-quantised folder (model_fp8.safetensors, with or without the full weights) and the
    reference: the same model with every Linear / Embedding weight replaced by its dequantised fp8 value."""
    from safetensors.torch import save_file
    from pixelart import fp8

    save_tiny(path)
    model = prism.Prism.from_pretrained(path)
    if not full:
        (path / "model.safetensors").unlink()
    save_file(fp8.state(model), str(path / fp8.FILE))
    for m in model.modules():
        if isinstance(m, (torch.nn.Linear, torch.nn.Embedding)):
            w8, scale = fp8._rows(m.weight.data)
            m.weight.data = w8.float() * scale.float()
    return model


class PrismOfflineTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def test_pinned_sources(self):
        self.assertEqual(
            {name: repo for name, (repo, _) in prism.SOURCES.items()},
            {
                "Solstice Prism 60M": "ThalisAI/solstice-prism-60m-t5gemma2b",
                "Solstice Prism 140M": "ThalisAI/solstice-prism-140m-t5gemma2b",
                "Solstice T5Gemma-2b fp8": "ThalisAI/solstice-t5gemma-2b-encoder-fp8",
                "Solstice Prism 60M fp8": "ThalisAI/solstice-prism-60m-t5gemma2b-fp8",
                "Solstice Prism 140M fp8": "ThalisAI/solstice-prism-140m-t5gemma2b-fp8",
            },
        )
        for _, revision in prism.SOURCES.values():
            self.assertRegex(revision, r"^[0-9a-f]{40}$")
        self.assertEqual(prism.FILES[-1], "model.safetensors")
        for name in prism.SOURCES:
            wanted = prism.files(name)
            self.assertFalse([f for f in wanted if f.endswith((".py", ".onnx"))])
            self.assertTrue({"config.json", "NOTICE", "GEMMA_TERMS.md", "tokenizer.model"} <= set(wanted))
            self.assertEqual(wanted[-1], "model_fp8.safetensors" if name.endswith(" fp8") else "model.safetensors")
        self.assertIn("special_tokens_map.json", prism.files("Solstice T5Gemma-2b fp8"))

    def test_tower_contract(self):
        from transformers import BatchEncoding

        save_tiny(self.root / "tiny")
        tower = Tower("Solstice", str(self.root / "tiny"), "default", torch.float32, torch.device("cpu"))
        self.assertTrue(tower.prism)
        ids = torch.zeros(2, 64, dtype=torch.long)
        mask = torch.zeros(2, 64, dtype=torch.long)
        ids[0, :5] = torch.tensor([7, 299, 3, 120, 9])
        mask[0, :5] = 1  # row 1 is the empty unconditional prompt
        tokens, pool, extra = tower.encode_token_weights(
            BatchEncoding({"input_ids": ids, "attention_mask": mask})
        )
        self.assertEqual(tuple(tokens.shape), (2, 64, 2304))
        self.assertEqual(tuple(pool.shape), (2, 2304))
        self.assertEqual(tokens.dtype, torch.float32)
        self.assertTrue(torch.equal(extra["attention_mask"], mask.bool()))
        self.assertTrue(tokens[0, :5].abs().amax(-1).gt(0).all())
        self.assertEqual(tokens[0, 5:].abs().max().item(), 0)
        torch.testing.assert_close(pool[0], tokens[0, :5].mean(0))
        self.assertEqual(tokens[1].abs().max().item(), 0)
        self.assertEqual(pool[1].abs().max().item(), 0)

    def test_fp8_folder(self):
        from transformers import BatchEncoding
        from pixelart import fp8

        ref = save_tiny_fp8(self.root / "tiny8")
        self.assertIsNone(fp8.chosen(self.root, "fp8"))
        self.assertEqual(fp8.chosen(self.root / "tiny8", "default"), self.root / "tiny8" / fp8.FILE)  # its only weights
        tower = Tower("Solstice", str(self.root / "tiny8"), "default", torch.float32, torch.device("cpu"))
        kinds = {type(m).__name__ for m in tower.encoder.modules()}
        self.assertTrue({"Fp8Linear", "Fp8Embedding"} <= kinds)
        self.assertFalse(kinds & {"Linear", "Embedding"})
        self.assertFalse([p for p in tower.encoder.parameters() if p.is_meta])
        ids = torch.zeros(2, 64, dtype=torch.long)
        mask = torch.zeros(2, 64, dtype=torch.long)
        ids[0, :5] = torch.tensor([7, 299, 3, 120, 9])
        mask[0, :5] = 1
        tokens, pool, _ = tower.encode_token_weights(BatchEncoding({"input_ids": ids, "attention_mask": mask}))
        want, want_pool = ref(ids, mask)
        torch.testing.assert_close(tokens, want, rtol=0, atol=1e-5)
        torch.testing.assert_close(pool, want_pool, rtol=0, atol=1e-5)

    def test_fp8_folder_with_full_weights(self):
        from pixelart import fp8

        save_tiny_fp8(self.root / "both", full=True)
        self.assertIsNone(fp8.chosen(self.root / "both", "default"))  # full weights win unless fp8 is asked for
        self.assertIsNotNone(fp8.chosen(self.root / "both", "fp8"))
        tower = Tower("Solstice", str(self.root / "both"), "default", torch.float32, torch.device("cpu"))
        self.assertNotIn("Fp8Linear", {type(m).__name__ for m in tower.encoder.modules()})

    def test_fp8_t5gemma_folder(self):
        from safetensors.torch import save_file
        from transformers import T5GemmaConfig, T5GemmaEncoderModel
        from pixelart import fp8

        torch.manual_seed(0)
        config = T5GemmaConfig(**tiny_config()["t5gemma"])
        config.is_encoder_decoder = False
        model = T5GemmaEncoderModel(config).eval()
        folder = self.root / "t5"
        folder.mkdir()
        config.save_pretrained(folder)
        save_file(fp8.state(model), str(folder / fp8.FILE))
        loaded = fp8.load_folder(folder, torch.float32)
        self.assertIsInstance(loaded.get_input_embeddings(), fp8.Fp8Embedding)
        fp8.to_fp8(model)  # the convert-at-load path must give the same encoder
        model.get_input_embeddings().dtype = torch.float32
        ids = torch.tensor([[7, 299, 3, 120, 9, 0, 0, 0]])
        mask = torch.tensor([[1, 1, 1, 1, 1, 0, 0, 0]])
        with torch.no_grad():
            got = loaded(input_ids=ids, attention_mask=mask).last_hidden_state
            want = model(input_ids=ids, attention_mask=mask).last_hidden_state
        torch.testing.assert_close(got, want, rtol=0, atol=1e-6)

    def test_menu(self):
        save_tiny(self.root / "solstice-prism-60m-t5gemma2b")
        save_tiny(self.root / "mine" / "prism")
        with patch("folder_paths.get_folder_paths", return_value=[str(self.root)]):
            menu = installed()
        self.assertEqual(list(menu)[0], "Solstice Prism 60M")   # the default: ungated
        self.assertIn("Solstice (HF cache)", menu)
        self.assertEqual(menu["Solstice Prism 60M"], ("Solstice", "Solstice Prism 60M"))
        self.assertEqual(menu["Solstice Prism 140M"], ("Solstice", "Solstice Prism 140M"))
        for name in ("Solstice T5Gemma-2b fp8", "Solstice Prism 60M fp8", "Solstice Prism 140M fp8"):
            self.assertEqual(menu[name], ("Solstice", name))
        self.assertEqual(menu["mine/prism"], ("Solstice", str(self.root / "mine" / "prism")))
        self.assertNotIn("solstice-prism-60m-t5gemma2b", menu)  # listed once, under its name
        self.assertIn("Nyx (HF cache)", menu)
        optional = ClipLoader.INPUT_TYPES()["optional"]
        self.assertEqual(optional["allow_download"][0], "BOOLEAN")
        self.assertIs(optional["allow_download"][1]["default"], True)
        self.assertEqual(optional["weight_dtype"][0], ["default", "fp32", "bf16", "fp16", "fp8"])

    def test_resolve(self):
        name = "Solstice Prism 140M"
        with self.assertRaisesRegex(FileNotFoundError, "allow_download"):
            prism.resolve(name, [str(self.root)])
        calls = []

        def fake(repo, revision, relpath, dest, progress, check):
            calls.append((repo, revision, relpath))
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"x")
            progress(1, 1)

        seen = []
        with patch("pixelart.download.download", side_effect=fake):
            path = prism.resolve(name, [str(self.root)], True, lambda d, t: seen.append((d, t)))
            self.assertEqual(path, self.root / "solstice-prism-140m-t5gemma2b")
            self.assertEqual([c[2] for c in calls], list(prism.FILES))
            self.assertEqual({c[:2] for c in calls}, {prism.SOURCES[name]})
            self.assertEqual(seen, [(1, 1)])  # progress follows the weights only
            calls.clear()
            self.assertEqual(prism.resolve(name, [str(self.root)]), path)
            self.assertEqual(calls, [])

    def test_resolve_fp8(self):
        calls = []

        def fake(repo, revision, relpath, dest, progress, check):
            calls.append((repo, revision, relpath))
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"x")

        for name in ("Solstice T5Gemma-2b fp8", "Solstice Prism 60M fp8"):
            calls.clear()
            with patch("pixelart.download.download", side_effect=fake):
                path = prism.resolve(name, [str(self.root)], True)
            self.assertEqual(path, self.root / prism.SOURCES[name][0].split("/")[1])
            self.assertEqual([c[2] for c in calls], list(prism.files(name)))
            self.assertEqual({c[:2] for c in calls}, {prism.SOURCES[name]})

    def test_resolve_updates_an_earlier_release(self):
        """Our own earlier weights are replaced by the pinned release; anything else in the folder is left alone."""
        import hashlib

        name = "Solstice Prism 60M"
        path = self.root / "solstice-prism-60m-t5gemma2b"
        path.mkdir()
        roots, weights = [str(self.root)], path / "model.safetensors"

        def install():
            for f in prism.FILES:
                (path / f).write_bytes(b"old")

        def fake(repo, revision, relpath, dest, progress, check):
            self.assertEqual((repo, revision), prism.SOURCES[name])
            Path(dest).parent.mkdir(parents=True, exist_ok=True)
            Path(dest).write_bytes(b"newer")

        old = {hashlib.sha256(b"old").hexdigest()}
        install()
        with patch("folder_paths.get_user_directory", return_value=str(self.root / "user")), patch(
            "pixelart.download.download", side_effect=fake
        ) as get:
            self.assertEqual(prism.resolve(name, roots, True), path)  # someone's own weights: not ours to replace
            get.assert_not_called()
            with patch.object(prism, "SUPERSEDED", old):
                with self.assertLogs("pixelart.prism", "WARNING") as logs:
                    self.assertEqual(prism.resolve(name, roots), path)  # downloads off: warn, keep working
                self.assertIn("allow_download", logs.output[0])
                self.assertEqual(weights.read_bytes(), b"old")
                get.side_effect = OSError("offline")
                with self.assertLogs("pixelart.prism", "WARNING"):
                    self.assertEqual(prism.resolve(name, roots, True), path)  # a failed download changes nothing
                self.assertEqual({(path / f).read_bytes() for f in prism.FILES}, {b"old"})
                get.side_effect = fake
                with self.assertLogs("pixelart.prism", "WARNING"):
                    self.assertEqual(prism.resolve(name, roots, True), path)
                self.assertEqual({(path / f).read_bytes() for f in prism.FILES}, {b"newer"})
                self.assertFalse((path / ".update").exists())
                get.reset_mock()
                prism.resolve(name, roots, True)
                get.assert_not_called()

    def test_fp8_entry_through_loader(self):
        """A named fp8 entry, already downloaded, loads through the Text Encoder Loader node as fp8 modules."""
        from transformers import BatchEncoding

        name = "Solstice Prism 60M fp8"
        target = self.root / "solstice-prism-60m-t5gemma2b-fp8"
        ref = save_tiny_fp8(target)
        for f in prism.files(name)[:-1]:
            if not (target / f).exists():
                (target / f).write_text("x")
        with patch("folder_paths.get_folder_paths", return_value=[str(self.root)]), patch(
            "pixelart.clip.Tokenizer", lambda *a, **k: SimpleNamespace(state_dict=lambda: {})
        ):
            (clip,) = ClipLoader().load(name)
        tower = clip.cond_stage_model
        self.assertTrue(tower.prism)
        self.assertIn("Fp8Linear", {type(m).__name__ for m in tower.encoder.modules()})
        ids = torch.zeros(2, 64, dtype=torch.long)
        mask = torch.zeros(2, 64, dtype=torch.long)
        ids[0, :4] = torch.tensor([7, 299, 3, 120])
        mask[0, :4] = 1
        tokens, pool, _ = tower.encode_token_weights(BatchEncoding({"input_ids": ids, "attention_mask": mask}))
        want, want_pool = ref(ids, mask)
        torch.testing.assert_close(tokens.float(), want, rtol=0, atol=1e-5)
        torch.testing.assert_close(pool.float(), want_pool, rtol=0, atol=1e-5)

    def test_dtypes(self):
        cpu, cuda = torch.device("cpu"), torch.device("cuda")
        self.assertEqual(compute_dtype("Solstice", True, "default", cpu), torch.float32)
        self.assertEqual(compute_dtype("Solstice", True, "fp16", cpu), torch.float16)
        self.assertEqual(compute_dtype("Solstice", True, "default", cuda), torch.float32)
        with patch("torch.cuda.is_bf16_supported", return_value=True):
            self.assertEqual(compute_dtype("Solstice", True, "fp8", cuda), torch.bfloat16)
            self.assertEqual(compute_dtype("Solstice", False, "default", cuda), torch.bfloat16)
        self.assertEqual(compute_dtype("Nyx", False, "bf16", cuda), torch.bfloat16)


PROMPTS = ["green slime with a blue wizard hat", "a knight in silver armour holding a sword, facing left"]


class PrismWeightTests(unittest.TestCase):
    """Loader -> CLIP -> Pixel Art Text Encode against the repo's own AutoModel.encode, on the CPU in fp32."""

    def check(self, name, env):
        folder = os.environ.get(env)
        if not folder:
            self.skipTest(f"set {env} to a full clone of {prism.SOURCES[name][0]}")
        from transformers import AutoModel, AutoTokenizer

        with tempfile.TemporaryDirectory() as root:
            link = prism.folder(name, [root])[0]
            link.symlink_to(Path(folder).resolve(), target_is_directory=True)
            with patch("folder_paths.get_folder_paths", return_value=[root]):
                (clip,) = ClipLoader().load(name)
                self.assertTrue(clip.cond_stage_model.prism)
                model = SimpleNamespace(family="Solstice")
                conds = [ClipEncode().encode(model, clip, p)[0] for p in PROMPTS]
                from pixelart.nodes import Encode

                legacy = Encode().encode(model, PROMPTS[0], name)[0]
                weighted = "green slime with a (blue:1.4) wizard hat"
                pair = ClipEncode().encode(model, clip, weighted)[0], Encode().encode(model, weighted, name)[0]
        tok = AutoTokenizer.from_pretrained(folder, trust_remote_code=False)
        ref = AutoModel.from_pretrained(folder, trust_remote_code=True).eval()
        out = ref.encode(PROMPTS + [""], tok)
        for i, (family, (tokens, mask, pool), uncond) in enumerate(conds):
            self.assertEqual(family, "Solstice")
            self.assertEqual(tuple(tokens.shape), (1, 64, 2304))
            self.assertEqual((tuple(mask.shape), mask.dtype), ((1, 64), torch.bool))
            self.assertEqual(tuple(pool.shape), (1, 2304))
            torch.testing.assert_close(tokens[0], out.tokens[i], rtol=0, atol=1e-5)
            torch.testing.assert_close(pool[0], out.pool[i], rtol=0, atol=1e-5)
            self.assertEqual(tokens[0][~mask[0]].abs().max().item(), 0)
            torch.testing.assert_close(pool, tokens[:, mask[0]].mean(1))
            # the unconditional prompt: all-zero states, mask and pool, as with T5Gemma-2b
            self.assertEqual([tuple(x.shape) for x in uncond], [(1, 64, 2304), (1, 64), (1, 2304)])
            self.assertFalse(uncond[1].any())
            self.assertEqual(uncond[0].abs().max().item() + uncond[2].abs().max().item(), 0)
            torch.testing.assert_close(uncond[0][0], out.tokens[2])
        for a, b in zip((*legacy[1], *legacy[2]), (*conds[0][1], *conds[0][2])):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        # a weighted prompt: both nodes move the same token, and only that token differs from the plain prompt
        for a, b in zip((*pair[0][1], *pair[0][2]), (*pair[1][1], *pair[1][2])):
            torch.testing.assert_close(a, b, rtol=0, atol=1e-5)
        changed = (pair[0][1][0] - conds[0][1][0]).abs().sum(-1)[0].nonzero().flatten().tolist()
        self.assertEqual(len(changed), 1)
        ref = conds[0][1][2][0]
        want = (conds[0][1][0][0, changed[0]] - ref) * 1.4 + ref
        torch.testing.assert_close(pair[0][1][0][0, changed[0]], want, rtol=0, atol=1e-5)

    def test_prism_60m(self):
        self.check("Solstice Prism 60M", "PIXEL_ART_PRISM_60M")

    def test_prism_140m(self):
        self.check("Solstice Prism 140M", "PIXEL_ART_PRISM_140M")
