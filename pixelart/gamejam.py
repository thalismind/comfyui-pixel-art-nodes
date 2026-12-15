"""Game-jam kit: a short theme file -> the prompts of one coherent asset set, and an asset pack (atlas + manifest).

Theme files are a small YAML subset, the same text in the Pixel Art Game Jam Theme node and in
scripts/game_jam_kit.py:

    theme: haunted forest
    seed: 7
    hero: young ranger in a green hooded cloak, holding a bow
    enemies:
      - ghost: pale floating ghost with glowing blue eyes
      - skeleton warrior with a rusty sword
    items:
      - red health potion
      - gold key
    tiles: dark green grass / brown dirt path
    torch: wooden torch with a bright orange flame
    ui: #5a3a22
    npcs: 24
    npc_theme: market town

`key: value` lines, `key:` followed by `- item` lines, and comments: a `#` followed by a space, at the start of a
line or after a space (`#5a3a22` is a colour, `# note` a comment). A list item `name: prompt` names its asset;
otherwise the name is the prompt up to its first comma, "with", "holding", "in", "on" or "of the", as snake_case.

`npcs: N` (default 0, none) adds a crowd of N townsfolk from Pixel Art NPC Crowd: `npc_theme:` names its preset
(market town, harbour town, castle, desert caravan), or `npc_professions:` lists its own professions as
`- profession: outfit piece | prop; prop` lines (crowd.py's theme format).

The asset pack is a list of entries (one per hero, enemy, item, animation, tileset or 9-patch frame) that Pixel Art
Asset Pack Add appends to; Pixel Art Asset Pack Export packs every frame into one atlas (shelf packing, mixed sizes,
transparent padding) and writes a manifest JSON with each asset's frames, frame rate, view labels, tile corners and
9-patch insets.
"""

import json
import re

from . import tileset
from . import turnaround as ta

DEFAULTS = {
    "theme": "game jam",
    "seed": 1,
    "palette": "none",
    "hero": "adventurer in a blue tunic with a short sword",
    "enemies": ["green slime with big eyes", "red bat with spread wings", "grey skeleton warrior with a sword"],
    "items": ["red health potion", "blue mana potion", "gold coin", "silver key", "wooden shield", "iron sword",
              "red apple", "treasure chest"],
    "tiles": "green grass / brown dirt",
    "torch": "wooden torch with a bright orange flame",
    "ui": "#3b2a1e",
    "npcs": "0",
    "npc_theme": "market town",
    "npc_professions": [],
}
LISTS = ("enemies", "items")
RAW_LISTS = ("npc_professions",)  # kept as written: Pixel Art NPC Crowd's own theme lines
MAX_NPCS = 256
KINDS = ("sprites", "views", "animation", "tileset", "ninepatch")
FRONT = "front view, facing the viewer"
_COMMENT = re.compile(r"(^|\s)#(\s.*)?$")
_NAME_CUT = re.compile(r",| with | holding | in | on | of the ", re.I)


def _strip(line):
    return _COMMENT.sub("", line).rstrip()


def parse_theme(text):
    """Theme text -> dict with every DEFAULTS key (lists for enemies and items: [(name, prompt), ...])."""
    out, key = {}, None
    for n, raw in enumerate(text.splitlines(), 1):
        line = _strip(raw)
        if not line.strip():
            continue
        body = line.strip()
        if body.startswith("- "):
            if key not in LISTS + RAW_LISTS:
                raise ValueError(f"theme line {n}: a '- item' line belongs under enemies:, items: or "
                                 "npc_professions:")
            out.setdefault(key, []).append(body[2:].strip())
            continue
        if ":" not in body:
            raise ValueError(f"theme line {n}: expected 'key: value', got {body!r}")
        key, value = (s.strip() for s in body.split(":", 1))
        key = key.lower()
        if key not in DEFAULTS:
            raise ValueError(f"theme line {n}: unknown key {key!r}; keys: {', '.join(DEFAULTS)}")
        if key in LISTS:
            out[key] = [v.strip() for v in value.split(";") if v.strip()] if value else []
        elif key in RAW_LISTS:
            out[key] = [value] if value else []
        else:
            out[key] = value
    theme = {k: out.get(k, v) for k, v in DEFAULTS.items()}
    for k in LISTS:
        if not theme[k]:
            raise ValueError(f"theme: {k} needs at least one entry")
        theme[k] = [named(item) for item in theme[k]]
    theme["seed"] = int(theme["seed"])
    try:
        theme["npcs"] = int(theme["npcs"])
    except ValueError:
        raise ValueError(f"theme: npcs must be a whole number, got {theme['npcs']!r}") from None
    if not 0 <= theme["npcs"] <= MAX_NPCS:
        raise ValueError(f"theme: npcs must be 0 to {MAX_NPCS}, got {theme['npcs']}")
    theme["npc_professions"] = list(theme["npc_professions"])
    theme["ui"] = colour(theme["ui"])
    return theme


def slug(text, limit=24):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:limit].rstrip("_") or "asset"


def named(item):
    """'name: prompt' or 'prompt' -> (name, prompt)."""
    if ":" in item:
        name, prompt = (s.strip() for s in item.split(":", 1))
        return slug(name), prompt
    return slug(_NAME_CUT.split(f" {item} ".replace(" ,", ","), 1)[0]), item


def colour(value):
    """'#rrggbb', 'rrggbb' or an int -> int 0xRRGGBB."""
    if isinstance(value, int):
        return value
    s = str(value).strip().lstrip("#")
    if not re.fullmatch(r"[0-9a-fA-F]{6}", s):
        raise ValueError(f"theme: ui must be a #rrggbb colour, got {value!r}")
    return int(s, 16)


def materials(text):
    """'upper / lower' -> (first material, second material)."""
    parts = [p.strip() for p in text.split("/")]
    if len(parts) != 2 or not all(parts):
        raise ValueError(f"theme: tiles must be 'upper material / lower material', got {text!r}")
    return parts[0], parts[1]


def with_view(prompt, view_words=FRONT):
    """The prompt with a view phrase: kept if it already has one, else view_words appended."""
    if any(v in prompt for v in ("view", "facing")):
        return prompt
    return f"{prompt}, {view_words}"


def prompts(theme):
    """Everything the workflow's samplers take, from a parsed theme."""
    hero = theme["hero"] if "<view>" in theme["hero"] else f"{theme['hero']}, <view>"
    first, second = materials(theme["tiles"])
    return {
        "hero_prompt": hero,
        "hero_idle_prompt": ta.view_prompt(hero, "front"),
        "enemy_prompts": "\n".join(with_view(p) for _, p in theme["enemies"]),
        "enemy_names": "\n".join(n for n, _ in theme["enemies"]),
        "item_prompts": "\n".join(p for _, p in theme["items"]),
        "item_names": "\n".join(n for n, _ in theme["items"]),
        "torch_prompt": theme["torch"],
        "first_material": first,
        "second_material": second,
        "seed": theme["seed"],
        "ui_colour": theme["ui"],
        "title": theme["theme"],
        "npc_theme": "\n".join(theme["npc_professions"]) or theme["npc_theme"],
        "npc_count": theme["npcs"],
    }


def names_list(text):
    """Names from a STRING: one per line, or comma separated on one line (Turnaround's labels)."""
    lines = [s.strip() for s in text.splitlines() if s.strip()]
    if len(lines) == 1 and "," in lines[0]:
        lines = [s.strip() for s in lines[0].split(",") if s.strip()]
    return lines


def entries(images, names, group, kind, frames=0, fps=6.0, insets=(0, 0, 0, 0), suffix=""):
    """images [B, H, W, 4] floats -> asset entries {name, group, kind, frames: [image], labels, fps?, insets?}."""
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {', '.join(KINDS)}")
    imgs = [images[i] for i in range(images.shape[0])]
    given = names_list(names)
    group = slug(group) if group.strip() else kind

    def name(i):
        return (slug(given[i]) if i < len(given) else f"{group}_{i}") + suffix

    if kind in ("sprites", "ninepatch"):
        out = [dict(name=name(i), group=group, kind=kind, frames=[im], labels=[]) for i, im in enumerate(imgs)]
        if kind == "ninepatch":
            for e in out:
                e["insets"] = list(insets)
        return out
    if kind == "views":
        return [dict(name=group + suffix, group=group, kind=kind, frames=imgs,
                     labels=given if len(given) == len(imgs) else [f"view_{i}" for i in range(len(imgs))])]
    if kind == "tileset":
        if len(imgs) != 16:
            raise ValueError(f"a tileset entry takes the 16 tiles of Pixel Art Tileset Sampler, got {len(imgs)}")
        return [dict(name=(slug(given[0]) if given else group) + suffix, group=group, kind=kind, frames=imgs,
                     labels=[str(i) for i in range(16)], corners=[list(tileset.corners(i)) for i in range(16)])]
    per = frames or len(imgs)
    if len(imgs) % per:
        raise ValueError(f"{len(imgs)} frames do not split into animations of {per}")
    return [dict(name=name(k), group=group, kind=kind, frames=imgs[k * per:(k + 1) * per], labels=[], fps=fps)
            for k in range(len(imgs) // per)]


def shelf_pack(sizes, padding=1, width=0):
    """Place rectangles (w, h) on shelves: tallest first, left to right. Returns ([(x, y)] in input order, (W, H)).
    x, y are the top-left of each rectangle's content; every cell has `padding` transparent pixels on each side.
    width 0 picks the smallest power of two that fits the widest cell and about a square sheet."""
    if not sizes:
        return [], (0, 0)
    cells = [(w + 2 * padding, h + 2 * padding) for w, h in sizes]
    if not width:
        area = sum(w * h for w, h in cells)
        width = 32
        while width < max(w for w, _ in cells) or width * width < area * 1.15:
            width *= 2
    order = sorted(range(len(cells)), key=lambda i: (-cells[i][1], i))
    pos, x, y, shelf = [None] * len(cells), 0, 0, 0
    for i in order:
        w, h = cells[i]
        if w > width:
            raise ValueError(f"a {w}px wide cell does not fit a {width}px atlas")
        if x + w > width:
            x, y, shelf = 0, y + shelf, 0
        pos[i] = (x + padding, y + padding)
        x, shelf = x + w, max(shelf, h)
    return pos, (width, y + shelf)


def pack(pack_entries, padding=1, extrude=0, title=""):
    """Asset entries -> (atlas uint8 numpy [H, W, 4], manifest dict). Frames are RGBA floats [h, w, 4]."""
    import numpy as np

    frames = [f for e in pack_entries for f in e["frames"]]
    pos, (width, height) = shelf_pack([(f.shape[1], f.shape[0]) for f in frames], padding)
    atlas = np.zeros((height, width, 4), np.uint8)
    e_px = min(extrude, padding)
    k, assets = 0, []
    for e in pack_entries:
        out = []
        for j, f in enumerate(e["frames"]):
            a = (f.float().clamp(0, 1).cpu().numpy() * 255).round().astype(np.uint8)
            if a.shape[-1] == 3:
                a = np.concatenate([a, np.full(a.shape[:2] + (1,), 255, np.uint8)], -1)
            h, w = a.shape[:2]
            x, y = pos[k]
            if e_px:
                atlas[y - e_px:y + h + e_px, x - e_px:x + w + e_px] = np.pad(a, ((e_px, e_px), (e_px, e_px), (0, 0)),
                                                                            mode="edge")
            atlas[y:y + h, x:x + w] = a
            cell = dict(x=int(x), y=int(y), w=int(w), h=int(h))
            if j < len(e["labels"]):
                cell["label"] = e["labels"][j]
            out.append(cell)
            k += 1
        asset = dict(name=e["name"], group=e["group"], kind=e["kind"], frames=out)
        for extra in ("fps", "insets", "corners"):
            if extra in e:
                asset[extra] = e[extra]
        assets.append(asset)
    seen = {}
    for a in assets:  # unique names, so a game can look assets up by name
        base = a["name"]
        if base in seen:
            seen[base] += 1
            a["name"] = f"{base}_{seen[base]}"
        else:
            seen[base] = 1
    manifest = dict(format="pixel-art-asset-pack", version=1, name=title, image="atlas.png", size=[width, height],
                    padding=padding, extrude=e_px, assets=assets)
    return atlas, manifest


def manifest_json(manifest):
    return json.dumps(manifest, indent=1)
