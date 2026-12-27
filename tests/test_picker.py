import itertools
from pathlib import Path
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import patch
from comfy.cli_args import args

args.cpu = True
from pixelart.nodes import ModelPicker
from pixelart.picker import choices
from pixelart.clip import ClipEncode


class PickerTests(TestCase):
    @patch(
        "folder_paths.get_filename_list",
        return_value=[
            "a/pytorch/s80-1201/student-5-step.safetensors",
            "onnx/r80-1202/teacher/bf16w.onnx",
            "nyx-image-36m.safetensors",
            "other.safetensors",
        ],
    )
    def test_installed_combinations(self, _):
        rows = choices()
        self.assertEqual(len(rows), 3)
        self.assertIn(("Solstice", "s80-1201", "safetensors", "student-5-step"), rows)
        self.assertIn(("Nyx", "36m", "safetensors", "base"), rows)
        self.assertIsNot(
            ModelPicker.VALIDATE_INPUTS("Nyx", "36m", "bf16w", "base"), True
        )
        self.assertIs(
            ModelPicker.VALIDATE_INPUTS("Solstice", "r80-1202", "bf16w", "teacher"),
            True,
        )

    def test_wrong_clip_family(self):
        with self.assertRaisesRegex(ValueError, "family"):
            ClipEncode().encode(
                SimpleNamespace(family="Solstice"),
                SimpleNamespace(cond_stage_model=SimpleNamespace(family="Nyx")),
                "cat",
            )


class DownloadTests(TestCase):
    def setUp(self):
        import tempfile

        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.paths = patch("folder_paths.get_folder_paths", return_value=[self.tmp.name])
        self.paths.start()
        self.addCleanup(self.paths.stop)

    def _fake_hub(self, payload, etag=None, size=None, chunks=4):
        """Patch the Hub calls: metadata for ``payload`` and an hf_hub_download that writes it in ``chunks`` updates."""
        import hashlib

        meta = SimpleNamespace(
            size=len(payload) if size is None else size,
            etag=etag or hashlib.sha256(payload).hexdigest(),
        )
        self.downloads = []

        def fake_download(repo, filename, *, revision, local_dir, tqdm_class):
            self.downloads.append((repo, filename, revision, Path(local_dir)))
            bar = tqdm_class(total=len(payload), unit="B", disable=True)
            step = max(1, len(payload) // chunks)
            for i in range(0, len(payload), step):
                bar.update(len(payload[i:i + step]))
            bar.close()
            dest = Path(local_dir) / filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(payload)
            return str(dest)

        return (
            patch("pixelart.download.get_hf_file_metadata", return_value=meta),
            patch("pixelart.download.hf_hub_url", return_value="https://hub.invalid/x"),
            patch("pixelart.download.hf_hub_download", new=fake_download),
        )

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_defaults_to_d62_turbo_20(self, _):
        import json
        from pathlib import Path
        from pixelart.picker import DEFAULT_KEY, FIELDS, release_files

        self.assertEqual(DEFAULT_KEY, ("Solstice", "d62-1224", "safetensors", "student-20-step"))
        self.assertIn(DEFAULT_KEY, release_files())
        required = ModelPicker.INPUT_TYPES()["required"]
        self.assertEqual(tuple(required[f][1]["default"] for f in FIELDS), DEFAULT_KEY)
        examples = Path(__file__).resolve().parents[1] / "example_workflows"
        for path in [*examples.glob("*.json"), *examples.glob("api/*.json")]:
            graph = json.loads(path.read_text())
            if "nodes" in graph:
                picks = [n["widgets_values"] for n in graph["nodes"] if n["type"] == "PixelArtModelPicker"]
            else:
                picks = [[n["inputs"][f] for f in FIELDS] for n in graph.values() if n["class_type"] == "PixelArtModelPicker"]
            for pick in picks:
                family, release, _weight, student = pick
                if family != "Solstice":
                    continue
                # The default examples (solstice, prism, onnx) use the current release, d62-1224, with its Turbo
                # 20-step model, and shape-first uses its Turbo 8-step. The others stay on d62-1211: the LoRA and tileset examples use the
                # Regular model, which their LoRAs were trained on, and the seasons,
                # outpaint, jungle, knight, palette, idle animation, doodle, equipment, turnaround, enemy tiers, game-jam kit, walk cycle, expression sheet, NPC crowd, 64 px head, 16 px head and sprite-composite examples use it as their
                # research runs did (the kit's turnaround, idle loops and tileset LoRA are all tuned on the Regular model).
                # shape-first draws 32 sprites with Turbo 8-step for the reranker (Turbo 10-step in its d62-1211 research run).
                if path.name.startswith(("solstice.", "prism.", "onnx.", "shape-first.")):
                    self.assertEqual(release, "d62-1224", path.name)
                else:
                    self.assertEqual(release, "d62-1211", path.name)
                self.assertIn(tuple(pick), release_files(), path.name)
                if path.name.startswith(("tileset.", "tileset-compose.", "lora.", "lora-", "seasons-", "outpaint-", "jungle-", "knight-", "palette.", "edit", "idle-", "doodle-", "equipment-", "turnaround.", "enemy-tiers.", "game-jam-", "walk-cycle.", "expression-sheet.", "npc-crowd.", "head64.", "head16.", "sprite-composite.")):
                    self.assertEqual(student, "teacher", path.name)
                elif path.name.startswith("shape-first."):  # Turbo 8-step x 32 + rerank
                    self.assertEqual(student, "student-8-step", path.name)
                else:
                    self.assertEqual(student, DEFAULT_KEY[3], path.name)

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_missing_files_are_selectable(self, _):
        from pixelart.picker import rows

        listed = rows()
        self.assertIn(["Solstice", "r80-1202", "safetensors", "teacher", False], listed)
        self.assertIn(["Nyx", "36m", "safetensors", "base", False], listed)
        self.assertEqual(listed[0][1], "d62-1224")
        self.assertEqual(listed[0][2:], ["safetensors", "teacher", False])
        # the beta stays listed for older workflows: 6 variants as safetensors, safetensors bf16 and 4 ONNX precisions
        self.assertEqual(sum(r[1] == "d62-1211" for r in listed), 36)
        self.assertIn(["Solstice", "d62-1211", "safetensors", "student-2-step", False], listed)
        # d62-1224 lists Regular, Guidance 40-step, Turbo 20-step and the recommended chain (20/8/4/2), 7 formats each
        # (safetensors, safetensors bf16, safetensors fp8 and the 4 ONNX precisions)
        self.assertEqual(sum(r[1] == "d62-1224" for r in listed), 42)
        d1224 = [r[3] for r in listed if r[1] == "d62-1224" and r[2] == "safetensors"]
        self.assertEqual(
            d1224,
            ["teacher", "guidance-40-step", "student-20-step", "student-8-step", "student-4-step", "student-2-step"],
        )
        self.assertNotIn(["Solstice", "d62-1224", "safetensors", "student-10-step", False], listed)
        l62 = [r[3] for r in listed if r[1] == "l62-1204" and r[2] == "safetensors"]
        self.assertEqual(
            l62,
            ["teacher", "guidance-40-step", "student-20-step", "student-10-step", "student-5-step"],
        )
        self.assertIs(ModelPicker.VALIDATE_INPUTS("Solstice", "r80-1202", "fp32", "teacher"), True)
        self.assertIsNot(ModelPicker.VALIDATE_INPUTS("Nyx", "36m", "fp32", "base"), True)

    def test_fetch_verifies_and_places_release_path(self):
        from pixelart.download import fetch
        from pixelart.picker import SOURCES

        seen = []
        hub = self._fake_hub(b"weights" * 100)
        with hub[0], hub[1], hub[2]:
            path = fetch(("Solstice", "r80-1202", "fp32", "teacher"), lambda d, t: seen.append((d, t)))
        self.assertEqual(path, Path(self.tmp.name) / "onnx/r80-1202/teacher/fp32.onnx")
        self.assertEqual(path.read_bytes(), b"weights" * 100)
        # the pinned revision, into the models folder itself (the same layout as files downloaded before)
        self.assertEqual(
            self.downloads,
            [(*SOURCES["Solstice"][:1], "onnx/r80-1202/teacher/fp32.onnx", SOURCES["Solstice"][1], Path(self.tmp.name))],
        )
        self.assertEqual(seen[0], (0, 700))
        self.assertEqual(seen[-1], (700, 700))

    def test_progress_callback_and_interrupt(self):
        from pixelart.download import fetch

        seen = []
        hub = self._fake_hub(b"x" * 4000, chunks=4)
        with hub[0], hub[1], hub[2], patch("pixelart.download.time.monotonic", side_effect=itertools.count(10)):
            fetch(("Nyx", "36m", "safetensors", "base"), lambda d, t: seen.append((d, t)))
        self.assertEqual(seen, [(0, 4000), (1000, 4000), (2000, 4000), (3000, 4000), (4000, 4000), (4000, 4000)])

        def interrupt():
            raise InterruptedError("stop")

        hub = self._fake_hub(b"x" * 4000)
        with hub[0], hub[1], hub[2], self.assertRaises(InterruptedError):
            fetch(("Solstice", "r80-1202", "fp32", "teacher"), check=interrupt)
        self.assertEqual(self.downloads, [])  # stopped before the Hub download started

        calls = []

        def later():
            calls.append(1)
            if len(calls) > 2:
                raise InterruptedError("stop")

        hub = self._fake_hub(b"x" * 4000)
        with hub[0], hub[1], hub[2], self.assertRaises(InterruptedError):
            fetch(("Solstice", "r80-1202", "fp32", "teacher"), check=later)
        self.assertFalse((Path(self.tmp.name) / "onnx/r80-1202/teacher/fp32.onnx").exists())

    def test_interrupt_from_xet_thread(self):
        """Xet reports progress from its own threads and drops errors raised there: the transfer is aborted and the
        interrupt is raised from fetch; if the file still finished, it is kept (checked) and the interrupt raised."""
        import functools
        import threading
        from pixelart.download import fetch

        payload = b"x" * 4000
        hub = self._fake_hub(payload)

        def xet_download(repo, filename, *, revision, local_dir, tqdm_class, finish=False):
            bar = tqdm_class(total=len(payload), unit="B", disable=True)

            def feed():
                for _ in range(4):
                    try:
                        bar.update(1000)
                    except Exception:
                        pass  # hf_xet logs callback errors and carries on

            worker = threading.Thread(target=feed)
            worker.start()
            worker.join()
            if not finish:
                raise RuntimeError("xet session aborted")
            dest = Path(local_dir) / filename
            dest.write_bytes(payload)
            return str(dest)

        def stop():
            raise InterruptedError("stop")

        calls = []

        def check():
            calls.append(threading.current_thread() is threading.main_thread())
            if len(calls) > 2:
                stop()

        for finish in (False, True):
            calls.clear()
            fake = functools.partial(xet_download, finish=finish)
            with hub[0], hub[1], patch("pixelart.download.hf_hub_download", new=fake), patch(
                "pixelart.download._abort_xet"
            ) as abort, self.assertRaises(InterruptedError):
                fetch(("Nyx", "36m", "safetensors", "base"), check=check)
            abort.assert_called_once()
            self.assertEqual((Path(self.tmp.name) / "nyx-image-36m.safetensors").exists(), finish)

    def test_fetch_rejects_bad_checksum(self):
        from pixelart.download import fetch

        hub = self._fake_hub(b"weights", "0" * 64)
        with hub[0], hub[1], hub[2], self.assertRaisesRegex(IOError, "SHA-256"):
            fetch(("Nyx", "36m", "safetensors", "base"))
        self.assertEqual(list(Path(self.tmp.name).iterdir()), [])

    def test_hub_without_tqdm_class(self):
        """huggingface_hub before 1.1 has no tqdm_class: the file still downloads, with start and end progress."""
        from pixelart.download import fetch

        payload, calls, seen = b"weights", [], []
        hub = self._fake_hub(payload)

        def old_download(repo, filename, *, revision, local_dir):
            calls.append(filename)
            (Path(local_dir) / filename).write_bytes(payload)
            return str(Path(local_dir) / filename)

        with hub[0], hub[1], patch("pixelart.download.hf_hub_download", new=old_download):
            path = fetch(("Nyx", "36m", "safetensors", "base"), lambda d, t: seen.append((d, t)))
        self.assertEqual((calls, path.read_bytes(), seen), (["nyx-image-36m.safetensors"], payload, [(0, 7), (7, 7)]))

    def test_fetch_rejects_wrong_size(self):
        from pixelart.download import fetch

        hub = self._fake_hub(b"weights", size=9)
        with hub[0], hub[1], hub[2], self.assertRaisesRegex(IOError, "Incomplete"):
            fetch(("Nyx", "36m", "safetensors", "base"))
        self.assertFalse((Path(self.tmp.name) / "nyx-image-36m.safetensors").exists())

    def test_existing_file_skips_the_hub(self):
        """A file from the old downloader (no Hub metadata beside it) is used as it is, with no network call."""
        from pixelart.download import fetch

        old = Path(self.tmp.name) / "pytorch/d62-1211/student-20-step.safetensors"
        old.parent.mkdir(parents=True)
        old.write_bytes(b"old")
        with patch("pixelart.download.get_hf_file_metadata") as meta, patch("pixelart.download.hf_hub_download") as dl:
            path = fetch(("Solstice", "d62-1211", "safetensors", "student-20-step"))
        self.assertEqual(path, old)
        self.assertEqual(path.read_bytes(), b"old")
        meta.assert_not_called()
        dl.assert_not_called()

    def test_offline_missing_file(self):
        from huggingface_hub.errors import OfflineModeIsEnabled
        from pixelart.download import fetch

        with patch("pixelart.download.get_hf_file_metadata", side_effect=OfflineModeIsEnabled("offline")), patch(
            "pixelart.download.hf_hub_download"
        ) as dl, self.assertRaisesRegex(FileNotFoundError, "HF_HUB_OFFLINE"):
            fetch(("Nyx", "36m", "safetensors", "base"))
        dl.assert_not_called()

    def test_offline_mode_through_the_hub(self):
        """With HF_HUB_OFFLINE set, the real Hub library refuses before any request; a present file still loads."""
        from huggingface_hub import constants
        from pixelart.download import fetch

        with patch.object(constants, "HF_HUB_OFFLINE", True), self.assertRaisesRegex(FileNotFoundError, "offline"):
            fetch(("Nyx", "36m", "safetensors", "base"))
        present = Path(self.tmp.name) / "nyx-image-36m.safetensors"
        present.write_bytes(b"x")
        with patch.object(constants, "HF_HUB_OFFLINE", True):
            self.assertEqual(fetch(("Nyx", "36m", "safetensors", "base")), present)

    def test_local_dir_must_match_release_path(self):
        from pixelart.download import local_dir

        self.assertEqual(local_dir("a/b/c.onnx", Path("/m/pixel_art/a/b/c.onnx")), Path("/m/pixel_art"))
        self.assertEqual(local_dir("config.json", Path("/m/te/repo/config.json")), Path("/m/te/repo"))
        with self.assertRaises(ValueError):
            local_dir("a/b/c.onnx", Path("/m/pixel_art/b/c.onnx"))

    @patch("folder_paths.get_filename_list", return_value=[])
    def test_load_downloads_missing_file(self, _):
        from pathlib import Path

        target = Path(self.tmp.name) / "nyx-image-36m.safetensors"
        with patch("pixelart.nodes.fetch", return_value=target) as fetch:
            (spec,) = ModelPicker().load("Nyx", "36m", "safetensors", "base")
        self.assertEqual(fetch.call_args.args[0], ("Nyx", "36m", "safetensors", "base"))
        self.assertEqual((spec.family, spec.path), ("Nyx", target))
