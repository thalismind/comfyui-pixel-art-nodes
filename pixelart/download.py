"""Download pinned release files (into models/pixel_art) and Solstice Prism files (into models/text_encoders).

Files stream to a ``.part`` sibling, are checked against the Hub's size and
SHA-256, then renamed into place, so a partial file is never picked up as a
checkpoint.
"""

import hashlib
import os
import threading
import time
import urllib.request
from pathlib import Path

import folder_paths

from .picker import SOURCES, release_files

FOLDER = "pixel_art"
CHUNK = 1 << 20
_lock = threading.Lock()


def fetch(key, progress=lambda done, total: None, check=lambda: None):
    """Download the file for ``key`` and return its path under models/pixel_art.

    ``progress(done, total)`` is called about four times a second; ``check()``
    may raise to abort (for example on a ComfyUI interrupt).
    """
    key = tuple(key)
    relpath = release_files().get(key)
    if relpath is None:
        raise ValueError(f"Unknown release file: {key}")
    repo, revision = SOURCES[key[0]]
    dest = Path(folder_paths.get_folder_paths(FOLDER)[0]) / relpath
    return download(repo, revision, relpath, dest, progress, check)


def download(repo, revision, relpath, dest, progress=lambda done, total: None, check=lambda: None):
    """Download ``relpath`` of ``repo`` at the pinned ``revision`` to ``dest``, checked and renamed into place."""
    from huggingface_hub import get_hf_file_metadata, hf_hub_url

    dest = Path(dest)
    part = dest.with_name(dest.name + ".part")
    with _lock:
        if dest.exists():
            return dest
        meta = get_hf_file_metadata(hf_hub_url(repo, relpath, revision=revision))
        total = meta.size or 0
        dest.parent.mkdir(parents=True, exist_ok=True)
        digest, done, last = hashlib.sha256(), 0, 0.0
        request = urllib.request.Request(
            meta.location, headers={"User-Agent": "comfyui-pixel-art-nodes"}
        )
        try:
            with urllib.request.urlopen(request, timeout=60) as response, open(part, "wb") as out:
                total = total or int(response.headers.get("Content-Length") or 0)
                progress(0, total)
                while chunk := response.read(CHUNK):
                    out.write(chunk)
                    digest.update(chunk)
                    done += len(chunk)
                    check()
                    if time.monotonic() - last > 0.25:
                        last = time.monotonic()
                        progress(done, total)
            if total and done != total:
                raise IOError(f"Incomplete download of {relpath}: {done} of {total} bytes")
            etag = (meta.etag or "").strip('"').lower()
            if len(etag) == 64 and digest.hexdigest() != etag:
                raise IOError(f"SHA-256 mismatch for {relpath}")
            os.replace(part, dest)
        finally:
            part.unlink(missing_ok=True)
        progress(done, total or done)
        return dest
