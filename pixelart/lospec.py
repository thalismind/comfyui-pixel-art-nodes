"""Palettes from the Lospec palette list (https://lospec.com/palette-list), fetched politely.

Palettes on Lospec are made by their authors; the node returns the name and author for credit. Nothing is fetched at
import, at startup or when a graph loads: only when the node runs with a palette that is not cached. Each palette is
one request (https://lospec.com/palette-list/<slug>.json, https only, 10 s timeout, at most 64 KiB, a generic
User-Agent naming this pack). The JSON is kept on disk (ComfyUI's user directory) with its fetch time and any ETag /
Last-Modified, and in memory for the session. A cached palette is refreshed at most every 30 days, with a conditional
GET, and only when the node runs; if the refresh fails the cached copy is used. A failed fetch is tried once more after
a short pause, then remembered for five minutes, so a re-queued workflow does not call the site again.
"""

import json
import re
import time
import urllib.error
import urllib.request
from pathlib import Path

BASE = "https://lospec.com/palette-list/"
SLUG = re.compile(r"^[a-z0-9]+(?:-[a-z0-9]+)*$")
USER_AGENT = "comfyui-pixel-art-nodes (Lospec palette node)"
TIMEOUT = 10
MAX_BYTES = 64 * 1024
REFRESH = 30 * 24 * 3600
FAILURE_MEMORY = 300
RETRY_PAUSE = 2.0

_memory = {}  # slug -> palette dict, for this session
_failures = {}  # slug -> time of the last failed fetch


def parse_slug(text):
    """"pico-8", "https://lospec.com/palette-list/pico-8" (or .json / .hex) -> "pico-8"; anything else is an error."""
    s = text.strip()
    if s.startswith(BASE):
        s = s[len(BASE) :]
    elif "/" in s or ":" in s:
        raise ValueError("give a Lospec palette slug (pico-8) or its https://lospec.com/palette-list/ address")
    s = s.strip("/")
    for ext in (".json", ".hex"):
        s = s.removesuffix(ext)
    if len(s) > 64 or not SLUG.match(s):
        raise ValueError(f"not a Lospec palette slug: {text!r} (lowercase letters, digits and hyphens)")
    return s


def cache_dir():
    try:
        import folder_paths

        root = Path(folder_paths.get_user_directory())
    except (ImportError, AttributeError):
        root = Path(__file__).resolve().parents[1] / ".cache"
    return root / "pixel_art" / "lospec"


def validate(data):
    """The palette JSON -> {"name", "author", "colors"}; colours as 6-digit hex strings."""
    colors = data.get("colors") if isinstance(data, dict) else None
    if not isinstance(colors, list) or not colors or len(colors) > 256:
        raise ValueError("the Lospec response has no colour list")
    for c in colors:
        if not isinstance(c, str) or not re.fullmatch(r"[0-9a-fA-F]{6}", c):
            raise ValueError(f"the Lospec response has a bad colour: {c!r}")
    return {"name": str(data.get("name", "")), "author": str(data.get("author", "")), "colors": [c.lower() for c in colors]}


def fetch(slug, etag=None, last_modified=None):
    """One GET. Returns (status, data or None, headers); 304 = not modified."""
    request = urllib.request.Request(BASE + slug + ".json", headers={"User-Agent": USER_AGENT,
                                                                    "Accept": "application/json"})
    if etag:
        request.add_header("If-None-Match", etag)
    if last_modified:
        request.add_header("If-Modified-Since", last_modified)
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
            body = response.read(MAX_BYTES + 1)
            headers = {k: response.headers.get(k) for k in ("ETag", "Last-Modified")}
    except urllib.error.HTTPError as e:
        if e.code == 304:
            return 304, None, {}
        raise
    if len(body) > MAX_BYTES:
        raise ValueError("the Lospec response is too large")
    return 200, json.loads(body), headers


def _read(path):
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        return None


def get(slug, fetcher=None, now=time.time, sleep=time.sleep, directory=None):
    """The palette for a slug: from memory, the disk cache, or one fetch (see the module notes)."""
    fetcher = fetcher or fetch
    slug = parse_slug(slug)
    if slug in _memory:
        return _memory[slug]
    path = (directory or cache_dir()) / f"{slug}.json"
    cached = _read(path)
    if cached and now() - cached.get("fetched_at", 0) < REFRESH:
        _memory[slug] = cached["palette"]
        return _memory[slug]
    if slug in _failures and now() - _failures[slug] < FAILURE_MEMORY:
        if cached:
            return cached["palette"]
        raise RuntimeError(f"Lospec palette {slug!r} could not be fetched a moment ago; not trying again yet")
    error = None
    for attempt in range(2):
        try:
            status, data, headers = fetcher(slug, cached and cached.get("etag"), cached and cached.get("last_modified"))
            if status == 304 and cached:
                palette, headers = cached["palette"], {"ETag": cached.get("etag"),
                                                       "Last-Modified": cached.get("last_modified")}
            else:
                palette = validate(data)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"palette": palette, "fetched_at": now(), "etag": headers.get("ETag"),
                                        "last_modified": headers.get("Last-Modified")}))
            _failures.pop(slug, None)
            _memory[slug] = palette
            return palette
        except (OSError, ValueError, urllib.error.URLError) as e:
            error = e
            if attempt == 0:
                sleep(RETRY_PAUSE)
    _failures[slug] = now()
    if cached:  # a failed refresh keeps the cached copy
        _memory[slug] = cached["palette"]
        return cached["palette"]
    raise RuntimeError(f"could not fetch Lospec palette {slug!r} and it is not cached: {error}")
