"""Index installed release files by graph-friendly choices, not filenames."""

from pathlib import Path
import folder_paths
from .backend import CATALOG

FIELDS = ("family", "release", "weight", "student")


def choices():
    rows = {}
    for filename in folder_paths.get_filename_list("pixel_art"):
        path = Path(filename)
        if path.name == "nyx-image-36m.safetensors":
            key = ("Nyx", "36m", "safetensors", "base")
        else:
            parts = path.as_posix().split("/")
            match = next(
                (
                    p
                    for p in ("/".join(parts[-4:]), "/".join(parts[-3:]))
                    if p in CATALOG
                ),
                None,
            )
            if not match:
                continue
            kind, release, *rest = match.split("/")
            key = (
                "Solstice",
                release,
                "safetensors" if kind == "pytorch" else Path(rest[-1]).stem,
                Path(rest[0]).stem,
            )
        if key in rows:
            raise ValueError(
                f"Duplicate installed checkpoint for {key}: {filename} and {rows[key]}"
            )
        rows[key] = filename
    return rows
