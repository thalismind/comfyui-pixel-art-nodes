"""Lospec palettes: slug parsing, response checks and the caching rules, with a stand-in fetch (no network)."""

import json
import tempfile
import unittest
import urllib.error
from pathlib import Path
from unittest.mock import patch

from comfy.cli_args import args

args.cpu = True
from pixelart import lospec as L  # noqa: E402
from pixelart.nodes import LospecPalette  # noqa: E402

PICO = {"name": "PICO-8", "author": "Lexaloffle", "colors": ["000000", "1D2B53", "FF004D"]}


class Fetcher:
    """Records calls; answers with a queue of results (a tuple, or an exception to raise)."""

    def __init__(self, *results):
        self.results = list(results)
        self.calls = []

    def __call__(self, slug, etag, last_modified):
        self.calls.append((slug, etag, last_modified))
        r = self.results.pop(0)
        if isinstance(r, Exception):
            raise r
        return r


class Clock:
    def __init__(self, t=1_000_000.0):
        self.t = t

    def __call__(self):
        return self.t


class LospecTests(unittest.TestCase):
    def setUp(self):
        L._memory.clear()
        L._failures.clear()
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.clock = Clock()
        self.sleeps = []

    def tearDown(self):
        self.tmp.cleanup()
        L._memory.clear()
        L._failures.clear()

    def get(self, slug, fetcher):
        return L.get(slug, fetcher, now=self.clock, sleep=self.sleeps.append, directory=self.dir)

    def test_slugs(self):
        self.assertEqual(L.parse_slug("pico-8"), "pico-8")
        self.assertEqual(L.parse_slug(" https://lospec.com/palette-list/pico-8 "), "pico-8")
        self.assertEqual(L.parse_slug("https://lospec.com/palette-list/pico-8.json"), "pico-8")
        for bad in ("PICO-8", "../etc", "http://lospec.com/palette-list/pico-8", "https://example.com/pico-8",
                    "pico_8", "", "a" * 65, "pico--8"):
            self.assertRaises(ValueError, L.parse_slug, bad)
        self.assertIsInstance(LospecPalette.VALIDATE_INPUTS("Bad Slug"), str)
        self.assertIs(LospecPalette.VALIDATE_INPUTS("pico-8"), True)
        self.assertEqual(LospecPalette.IS_CHANGED(" pico-8 "), "pico-8")

    def test_validate(self):
        self.assertEqual(L.validate(PICO)["colors"][1], "1d2b53")
        for bad in ({}, {"colors": []}, {"colors": ["fff"]}, {"colors": [1]}, []):
            self.assertRaises(ValueError, L.validate, bad)

    def test_one_fetch_then_memory_then_disk(self):
        f = Fetcher((200, PICO, {"ETag": '"abc"', "Last-Modified": None}))
        self.assertEqual(self.get("pico-8", f)["name"], "PICO-8")
        self.assertEqual(self.get("pico-8", f)["author"], "Lexaloffle")  # memory: no second call
        self.assertEqual(len(f.calls), 1)
        L._memory.clear()  # a new session reads the disk cache
        self.assertEqual(self.get("pico-8", Fetcher())["colors"][0], "000000")
        cached = json.loads((self.dir / "pico-8.json").read_text())
        self.assertEqual(cached["etag"], '"abc"')

    def test_refresh_after_30_days_is_conditional(self):
        self.get("pico-8", Fetcher((200, PICO, {"ETag": '"abc"', "Last-Modified": "Mon"})))
        L._memory.clear()
        self.clock.t += 29 * 24 * 3600
        self.assertEqual(self.get("pico-8", Fetcher())["name"], "PICO-8")  # still fresh: no request
        L._memory.clear()
        self.clock.t += 2 * 24 * 3600
        f = Fetcher((304, None, {}))
        self.assertEqual(self.get("pico-8", f)["name"], "PICO-8")
        self.assertEqual(f.calls, [("pico-8", '"abc"', "Mon")])
        L._memory.clear()
        self.assertEqual(self.get("pico-8", Fetcher())["name"], "PICO-8")  # the 304 renewed the fetch time

    def test_failed_refresh_keeps_cache(self):
        self.get("pico-8", Fetcher((200, PICO, {})))
        L._memory.clear()
        self.clock.t += 31 * 24 * 3600
        f = Fetcher(urllib.error.URLError("offline"), urllib.error.URLError("offline"))
        self.assertEqual(self.get("pico-8", f)["name"], "PICO-8")
        self.assertEqual(len(f.calls), 2)  # one retry
        self.assertEqual(self.sleeps, [L.RETRY_PAUSE])

    def test_failure_is_remembered(self):
        f = Fetcher(urllib.error.URLError("offline"), urllib.error.URLError("offline"))
        self.assertRaisesRegex(RuntimeError, "not cached", self.get, "pico-8", f)
        self.assertEqual(len(f.calls), 2)
        f2 = Fetcher((200, PICO, {}))
        self.assertRaisesRegex(RuntimeError, "not trying again", self.get, "pico-8", f2)
        self.assertEqual(f2.calls, [])
        self.clock.t += L.FAILURE_MEMORY + 1
        self.assertEqual(self.get("pico-8", f2)["name"], "PICO-8")

    def test_retry_succeeds(self):
        f = Fetcher(urllib.error.URLError("blip"), (200, PICO, {}))
        self.assertEqual(self.get("pico-8", f)["name"], "PICO-8")
        self.assertEqual(len(f.calls), 2)

    def test_fetch_request(self):
        """The real fetch: https on lospec.com, the pack's User-Agent, conditional headers, size cap."""
        seen = {}

        class Response:
            headers = {"ETag": '"x"', "Last-Modified": None}

            def __init__(self, body):
                self.body = body

            def read(self, n):
                return self.body[:n]

            def __enter__(self):
                return self

            def __exit__(self, *a):
                return False

        def urlopen(request, timeout):
            seen.update(url=request.full_url, timeout=timeout, headers=dict(request.header_items()))
            return Response(json.dumps(PICO).encode())

        with patch("urllib.request.urlopen", urlopen):
            status, data, headers = L.fetch("pico-8", etag='"x"')
        self.assertEqual((status, data["name"], headers["ETag"]), (200, "PICO-8", '"x"'))
        self.assertEqual(seen["url"], "https://lospec.com/palette-list/pico-8.json")
        self.assertEqual(seen["timeout"], 10)
        self.assertEqual(seen["headers"]["User-agent"], L.USER_AGENT)
        self.assertEqual(seen["headers"]["If-none-match"], '"x"')
        with patch("urllib.request.urlopen", lambda r, timeout: Response(b"x" * (L.MAX_BYTES + 5))):
            self.assertRaisesRegex(ValueError, "too large", L.fetch, "pico-8")

    def test_node(self):
        with patch("pixelart.lospec.get", return_value=L.validate(PICO)):
            hex_, swatch, credit = LospecPalette().load("pico-8")
        self.assertEqual(hex_, "#000000, #1d2b53, #ff004d")
        self.assertEqual(swatch.shape[-1], 3)
        self.assertEqual(credit, "PICO-8 by Lexaloffle (lospec.com)")


if __name__ == "__main__":
    unittest.main()
