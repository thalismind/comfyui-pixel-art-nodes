"""Index release files by graph-friendly choices, not filenames."""

from pathlib import Path
import folder_paths
from .backend import CATALOG

FIELDS = ("family", "release", "weight", "student")
NYX_FILE = "nyx-image-36m.safetensors"
NYX_KEY = ("Nyx", "36m", "safetensors", "base")
# What a new Pixel Art Model node starts on: the current release's Turbo 20-step student.
DEFAULT_KEY = ("Solstice", "l62-1204", "safetensors", "student-20-step")
# Pinned upstream revisions (see NOTICE); downloads never float to a newer commit.
SOURCES = {
    "Solstice": ("ThalisAI/solstice-80m-pixel-art", "b806df48d39b0505f7d9016d3491c81c5afb3359"),
    "Nyx": ("Bhoidy/nyx-image-36m", "3ac6af2a911f9d23525751a6bcc8689742690a0e"),
}


def catalog_key(relpath):
    """Map an upstream release path to its (family, release, weight, student)."""
    if relpath == NYX_FILE:
        return NYX_KEY
    kind, release, *rest = relpath.split("/")
    return (
        "Solstice",
        release,
        "safetensors" if kind == "pytorch" else Path(rest[-1]).stem,
        Path(rest[0]).stem,
    )


def release_files():
    """Every published file this plugin can run, installed or not."""
    files = {catalog_key(p): p for p in CATALOG}
    files[NYX_KEY] = NYX_FILE
    return files


def choices():
    """Installed files: {key: filename relative to models/pixel_art}."""
    rows = {}
    for filename in folder_paths.get_filename_list("pixel_art"):
        path = Path(filename)
        if path.name == NYX_FILE:
            key = NYX_KEY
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
            key = catalog_key(match)
        if key in rows:
            raise ValueError(
                f"Duplicate installed checkpoint for {key}: {filename} and {rows[key]}"
            )
        rows[key] = filename
    return rows


def variant_order(name):
    """Regular (teacher), then Guidance, then Turbo students from most to fewest steps."""
    kind, _, rest = name.partition("-")
    steps = int(rest.split("-")[0]) if rest[:1].isdigit() else 0
    return ({"teacher": 0, "base": 0, "guidance": 1, "student": 2}.get(kind, 3), -steps)


def rows():
    """All release choices in menu order, each with an installed flag."""
    installed = choices()
    keys = sorted(
        release_files(),
        key=lambda k: (
            k[0] != "Solstice",
            k[1] != "l62-1204",
            k[2] != "safetensors",
            variant_order(k[3]),
            k,
        ),
    )
    return [[*k, k in installed] for k in keys]
