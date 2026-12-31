"""Fail when a file the Comfy registry would receive uses an API its security scanner flags.

The file list is built the way ``comfy node publish`` (comfy-cli 1.30) builds its zip: ``git ls-files``
minus the gitwildmatch patterns in ``.comfyignore``. Every packaged Python file is checked for network,
process, environment and unsafe-deserialisation calls. Known, accepted lines live in
``.github/scripts/scan_allowlist.txt`` as ``path: exact source line`` (stripped).

    python .github/scripts/scan_package.py          # from the repository root
    python .github/scripts/scan_package.py --list   # also print the packaged files
"""

import ast
import re
import subprocess
import sys
from pathlib import Path

from pathspec import PathSpec

# Plain-text patterns (comments and strings count: the registry scanner reads source text).
PATTERNS = {
    "urllib": r"\burllib\b",
    "urlopen": r"\burlopen\b",
    "requests": r"\brequests\.",
    "socket": r"\bsocket\b",
    "http.client": r"\bhttp\.client\b",
    "subprocess": r"\bsubprocess\b",
    "os.system": r"\bos\.system\b",
    "os.environ": r"\bos\.environ\b",
    "getenv": r"\bgetenv\b",
    "pickle": r"\bpickle\b",
    "torch.load": r"\btorch\.load\b",
    # Reported as "sensitive file access" (0.6.1), whatever the file is. path.read_text() is not.
    "Path().read_text": r"\bPath\([^)]*\)\.read_(?:text|bytes)\b",
}
# Builtin eval()/exec() are found by parsing, so model.eval() and docstrings that mention eval() pass.
BUILTIN_CALLS = ("eval", "exec")
ALLOWLIST = Path(__file__).with_name("scan_allowlist.txt")


def packaged_files(root="."):
    tracked = subprocess.check_output(
        ["git", "-c", "safe.directory=*", "-C", str(root), "ls-files"], text=True
    ).splitlines()
    ignore = Path(root, ".comfyignore")
    lines = []
    if ignore.exists():
        lines = [
            line.strip()
            for line in ignore.read_text(encoding="utf-8").splitlines()
            if line.strip() and not line.lstrip().startswith("#")
        ]
    spec = PathSpec.from_lines("gitwildmatch", lines)
    return [f for f in tracked if f.strip() and not spec.match_file(f)]


def load_allowlist(path=ALLOWLIST):
    allowed = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip() and not line.lstrip().startswith("#"):
            name, _, source = line.partition(":")
            allowed.add((name.strip(), source.strip()))
    return allowed


def scan_source(name, text):
    """Yield (line number, rule, stripped line) for every flagged use in one Python file."""
    lines = text.splitlines()
    for number, line in enumerate(lines, 1):
        for rule, pattern in PATTERNS.items():
            if re.search(pattern, line):
                yield number, rule, line.strip()
    for node in ast.walk(ast.parse(text, name)):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BUILTIN_CALLS:
            yield node.lineno, node.func.id + "()", lines[node.lineno - 1].strip()


def scan(root=".", allowed=None):
    """Return (flagged, allowed hits, unused allowlist entries, packaged files)."""
    allowed = load_allowlist() if allowed is None else allowed
    files = packaged_files(root)
    flagged, accepted, used = [], [], set()
    for name in files:
        if not name.endswith(".py"):
            continue
        text = Path(root, name).read_text(encoding="utf-8")
        for number, rule, line in sorted(set(scan_source(name, text))):
            hit = f"{name}:{number}: [{rule}] {line}"
            if (name, line) in allowed:
                accepted.append(hit)
                used.add((name, line))
            else:
                flagged.append(hit)
    return flagged, accepted, sorted(allowed - used), files


def main(argv):
    flagged, accepted, unused, files = scan()
    if "--list" in argv:
        print("\n".join(files))
    print(f"{len(files)} packaged files, {sum(f.endswith('.py') for f in files)} Python")
    for hit in accepted:
        print("allowed:", hit)
    for name, line in unused:
        print(f"stale allowlist entry (remove it): {name}: {line}")
    for hit in flagged:
        print("FLAGGED:", hit)
    if flagged or unused:
        sys.exit(f"{len(flagged)} flagged lines, {len(unused)} stale allowlist entries")
    print("no flagged calls outside the allowlist")


if __name__ == "__main__":
    main(sys.argv[1:])
