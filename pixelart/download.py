"""Download pinned release files (into models/pixel_art) and Solstice Prism files (into models/text_encoders).

Downloads go through ``huggingface_hub.hf_hub_download`` with ``local_dir``, so files land at the same
paths as before (``models/pixel_art/<release path>``, ``models/text_encoders/<repo name>/<file>``) and the
Hub library handles tokens, endpoints, offline mode, retries, resumable partial files and Xet storage.
It keeps its bookkeeping in a ``.cache/huggingface`` folder beside the files, and a partial file is never
moved into place. A file that already exists is used as it is, with no network call. A new file is
checked against the Hub's size and SHA-256 before it is returned. Byte progress and interrupts during
the transfer need ``huggingface_hub`` 1.1 or later (``tqdm_class``); older versions still download, with
progress at the start and end only.
"""

import hashlib
import inspect
import threading
import time
from pathlib import Path, PurePosixPath

import folder_paths
from huggingface_hub import get_hf_file_metadata, hf_hub_download, hf_hub_url
from huggingface_hub.errors import OfflineModeIsEnabled
from huggingface_hub.utils import tqdm as hub_tqdm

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


def local_dir(relpath, dest):
    """The folder that holds ``relpath`` at ``dest`` (``dest`` must end with ``relpath``)."""
    parts = PurePosixPath(relpath).parts
    if tuple(Path(dest).parts[-len(parts):]) != parts:
        raise ValueError(f"{dest} does not end with {relpath}")
    return Path(dest).parents[len(parts) - 1]


def _abort_xet():
    """Stop the Hub's Xet transfer: it reports progress from its own threads and drops errors raised there."""
    try:
        from huggingface_hub.utils._xet import abort_xet_session
    except ImportError:  # no Xet support (or an older layout): the download finishes, then the interrupt is raised
        return
    abort_xet_session()


def progress_class(progress, check, total):
    """A Hub tqdm class that calls ``check()`` on every update and ``progress(done, total)`` about four times a second.

    The returned dict holds the exception ``check()`` raised (``"stop"``), which ``download`` raises again.
    """
    state = {"done": 0, "last": 0.0, "stop": None}
    caller = threading.get_ident()

    def checked():
        if state["stop"] is not None:
            raise state["stop"]
        try:
            check()
        except BaseException as e:
            state["stop"] = e
            if threading.get_ident() != caller:
                _abort_xet()
            raise

    class Progress(hub_tqdm):
        def __init__(self, *args, **kwargs):
            state["done"] += kwargs.get("initial") or 0  # a resumed partial file
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            checked()
            state["done"] += n or 0
            if time.monotonic() - state["last"] > 0.25:
                state["last"] = time.monotonic()
                progress(min(state["done"], total) if total else state["done"], total)
            return super().update(n)

        # Xet downloads send network bytes here instead of to a second bar; the file bar counts bytes written.
        def update_transfer(self, n=1):
            checked()

        def set_transfer_postfix_str(self, s="", refresh=True):
            pass

    return Progress, state


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(CHUNK):
            digest.update(chunk)
    return digest.hexdigest()


def download(repo, revision, relpath, dest, progress=lambda done, total: None, check=lambda: None):
    """Download ``relpath`` of ``repo`` at the pinned ``revision`` to ``dest``, checked against the Hub's size and SHA-256."""
    dest = Path(dest)
    root = local_dir(relpath, dest)
    with _lock:
        if dest.is_file():
            return dest
        try:
            meta = get_hf_file_metadata(hf_hub_url(repo, relpath, revision=revision))
        except OfflineModeIsEnabled as e:
            raise FileNotFoundError(
                f"{relpath} of {repo} is not in {root}, and Hugging Face offline mode (HF_HUB_OFFLINE) is on"
            ) from e
        total = meta.size or 0
        check()
        progress(0, total)
        options, state = {}, {"stop": None}
        if "tqdm_class" in inspect.signature(hf_hub_download).parameters:  # huggingface_hub 1.1 and later
            options["tqdm_class"], state = progress_class(progress, check, total)
        try:
            hf_hub_download(repo, relpath, revision=revision, local_dir=root, **options)
        except Exception:
            if state["stop"] is not None:  # interrupted: the Hub keeps the partial file to resume next time
                raise state["stop"] from None
            raise
        try:
            size = dest.stat().st_size
            if total and size != total:
                raise IOError(f"Incomplete download of {relpath}: {size} of {total} bytes")
            etag = (meta.etag or "").strip('"').lower()
            if len(etag) == 64 and sha256(dest) != etag:
                raise IOError(f"SHA-256 mismatch for {relpath}")
        except IOError:
            dest.unlink(missing_ok=True)
            raise
        if state["stop"] is not None:  # interrupted too late to stop the transfer; the file is complete and checked
            raise state["stop"]
        progress(size, total or size)
        return dest
