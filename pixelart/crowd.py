"""NPC crowds: a theme -> a town's worth of varied, clean, distinct adult townsfolk sprites.

From the NPC crowd research of 2026-12-15 (d62-1211 Regular model, 100-NPC crowds compared by eye):

1. Attribute grammar (`specs`). A theme is a list of professions, each with an outfit piece and a few props. Every
   other attribute is drawn from its own independently shuffled cycle, so each value is used about equally often
   and none is tied to a profession: gender, age (adult, middle-aged, elderly), build, skin tone (described by
   colour), hair colour and style, beard (men), garment and its colour, an accessory and a prop. Every NPC gets a
   garment, so every NPC is clothed. Without the attributes the model's default townsperson is a brown-clad,
   light-to-tan figure: half of a 100-NPC crowd sat in near-duplicate pairs and a few came out underdressed; with
   them 1 pair of 100. Detailed prompts make the seed nearly irrelevant to the design, so variety has to come from
   the attributes. "olive skin" draws green, orc-like skin on d62-1211 (9 of 14), so the skins say "light brown".
2. Over-generate (about 2x), then drop the unclean (`flags`): fragments, stray pixels, off-centre, cut off at the
   canvas edge (>= 3 opaque pixels on the left or right column, or >= 8 on the top row; feet on the bottom row and a
   hat brim touching the top are fine), and legless busts (`legless`; "short stocky" or "plump" with a big prop
   sometimes gives one).
3. Drop near-duplicates (`duplicates`): SigLIP image-embedding distance < 0.06, or silhouette IoU > 0.88 with colour
   histogram overlap > 0.75. The silhouette + colour test alone needs no model.
4. Pick `count` by farthest-point on the distance (`pick`), never taking a near-duplicate of one already taken.

A palette lock is optional. Endesga 32 keeps every skin tone; a palette reduced from the crowd's own colours turned
pale and light skin yellow, so `with_skin_ramp` adds the skin ramp entries a palette lacks.
"""

import json
import math
import random
import re

import numpy as np
import torch

# (profession, outfit piece or "", [props]): `profession: outfit | prop; prop; prop` in the theme text
PRESETS = {
    "market town": [
        ("baker", "white apron", ["a loaf of bread", "a tray of buns", "a rolling pin"]),
        ("town guard", "chainmail and a tabard", ["a spear", "a halberd", "a sword and a round shield"]),
        ("farmer", "work boots", ["a pitchfork", "a hoe", "a basket of carrots"]),
        ("merchant", "fine vest", ["a coin purse", "a bolt of cloth", "a small wooden crate"]),
        ("blacksmith", "leather apron", ["a hammer", "tongs", "a horseshoe"]),
        ("fisher", "rubber boots", ["a fishing rod", "a large fish", "a fishing net"]),
        ("innkeeper", "cream apron", ["a mug of ale", "a tray with two mugs", "a broom"]),
        ("herbalist", "", ["a bundle of herbs", "a small potion bottle", "a basket of mushrooms"]),
        ("scholar", "long robe", ["a book", "a scroll", "a quill"]),
        ("bard", "feathered cap", ["a lute", "a flute", "a small drum"]),
        ("traveller", "travelling cloak and a backpack", ["a walking stick", "a map", "a lantern"]),
        ("woodcutter", "", ["an axe", "a bundle of logs", "a saw"]),
        ("miner", "hard leather cap", ["a pickaxe", "a lantern", "a sack of ore"]),
        ("tailor", "", ["a measuring tape", "a bolt of cloth", "large scissors"]),
        ("shepherd", "wool cloak", ["a shepherd's crook", "a lamb", "a walking stick"]),
        ("priest", "long robe", ["a holy book", "a candle", "a censer"]),
        ("carpenter", "tool belt", ["a saw", "a wooden plank", "a hammer"]),
        ("potter", "clay-stained apron", ["a clay pot", "a vase", "a stack of bowls"]),
        ("flower seller", "", ["a basket of flowers", "a bouquet", "a flower pot"]),
        ("town crier", "", ["a hand bell", "a scroll", "a rolled poster"]),
        ("cook", "white apron", ["a ladle", "a cooking pot", "a frying pan"]),
        ("noble", "fine coat with gold trim", ["a folding fan", "a cane", "a wine goblet"]),
        ("hunter", "leather vest", ["a bow", "a crossbow", "a spear"]),
        ("messenger", "satchel", ["a letter", "a sealed scroll", "a parcel"]),
    ],
    "harbour town": [
        ("sailor", "striped shirt", ["a coil of rope", "an anchor", "a spyglass"]),
        ("fisher", "rubber boots", ["a fishing rod", "a large fish", "a fishing net"]),
        ("dock worker", "", ["a barrel", "a wooden crate", "a sack"]),
        ("harbour guard", "chainmail and a tabard", ["a spear", "a halberd", "a sword and a round shield"]),
        ("fishmonger", "apron", ["a basket of fish", "a large fish", "a knife"]),
        ("ship captain", "long coat", ["a spyglass", "a map", "a compass"]),
        ("net mender", "", ["a fishing net", "a needle and thread", "a coil of rope"]),
        ("tavern keeper", "cream apron", ["a mug of ale", "a bottle", "a tray with two mugs"]),
        ("merchant", "fine vest", ["a coin purse", "a small chest", "a ledger"]),
        ("lighthouse keeper", "rain coat", ["a lantern", "an oil can", "a spyglass"]),
        ("rope maker", "", ["a coil of rope", "a spool", "a knife"]),
        ("cook", "white apron", ["a ladle", "a cooking pot", "a frying pan"]),
    ],
    "castle": [
        ("castle guard", "plate armour", ["a spear", "a halberd", "a sword and a shield"]),
        ("knight", "plate armour and a cape", ["a longsword", "a lance", "a kite shield"]),
        ("steward", "fine coat", ["a ledger", "a ring of keys", "a scroll"]),
        ("court mage", "long robe", ["a staff", "a spell book", "a glowing orb"]),
        ("castle cook", "white apron", ["a ladle", "a roast chicken on a platter", "a cooking pot"]),
        ("stable hand", "work boots", ["a bucket", "a pitchfork", "a horse brush"]),
        ("herald", "tabard", ["a trumpet", "a banner", "a scroll"]),
        ("jester", "motley outfit", ["a tambourine", "a jester's stick", "a lute"]),  # juggling balls float apart
        ("noble", "fine coat with gold trim", ["a folding fan", "a cane", "a wine goblet"]),
        ("archer", "leather armour", ["a longbow", "a crossbow", "a quiver of arrows"]),
        ("scribe", "long robe", ["a quill", "a book", "a scroll"]),
        ("servant", "apron", ["a tray with two goblets", "a candlestick", "a stack of linens"]),
    ],
    "desert caravan": [
        ("caravan leader", "travelling cloak", ["a map", "a walking stick", "a spyglass"]),
        ("trader", "loose robes", ["a coin purse", "a bolt of silk", "a small chest"]),
        ("spice merchant", "loose robes", ["a sack of spices", "a set of scales", "a clay jar"]),
        ("caravan guard", "light armour", ["a spear", "a curved sword", "a round shield"]),
        ("water carrier", "", ["a water skin", "a clay jug", "two buckets on a yoke"]),
        ("camel driver", "headwrap", ["a riding crop", "a coil of rope", "a lantern"]),
        ("rug seller", "", ["a rolled rug", "a folded carpet", "a basket"]),
        ("scout", "sand-coloured cloak", ["a bow", "a spyglass", "a lantern"]),
        ("tent maker", "", ["a bundle of poles", "a roll of canvas", "a mallet"]),
        ("cook", "apron", ["a cooking pot", "a ladle", "a basket of flatbread"]),
        ("musician", "", ["an oud", "a hand drum", "a flute"]),
        ("healer", "long robe", ["a bundle of herbs", "a potion bottle", "a mortar and pestle"]),
    ],
}
ALIASES = {"fantasy town": "market town", "town": "market town", "village": "market town", "harbour": "harbour town",
           "harbor town": "harbour town", "harbor": "harbour town", "port": "harbour town", "desert": "desert caravan",
           "caravan": "desert caravan"}

# The attribute lists (editable on the node, comma separated). "adult" twice: half the crowd unmarked adults.
DEFAULTS = {
    "genders": "woman, man",
    "ages": "adult, adult, middle-aged, elderly",
    "builds": "slim, stout, tall, plump, muscular, short stocky, heavyset, broad-shouldered",
    "skins": "pale skin, light skin, tan skin, light brown skin, brown skin, dark brown skin, dark skin",
    "hair_colours": "black, dark brown, brown, auburn, red, blonde, grey, white",
    "hair_styles": "short, long, curly, braided, bun, ponytail, wavy, cropped",
    "garments": "tunic, dress, coat, shirt and trousers, robe, vest and shirt",
    "garment_colours": "green, blue, red, brown, ochre, maroon, teal, grey, purple, cream, olive, navy",
    "accessories": "none, none, none, straw hat, wide-brimmed hat, headscarf, hood, cap, glasses, scarf, belt pouch, "
                   "necklace",
}
BEARDS = ("", "", "beard", "moustache")  # men only
VIEW = "standing, front view, facing the viewer"
NONE_WORDS = {"", "none", "no", "nothing", "-"}

# Adults only, clothed, described by appearance: these words are refused in the theme and the attribute lists.
MINOR_WORDS = ("child", "children", "kid", "kids", "teen", "teens", "teenage", "teenager", "young", "youth", "girl",
               "girls", "boy", "boys", "baby", "babies", "toddler", "minor", "minors", "schoolgirl",
               "schoolboy", "underage", "loli", "shota", "infant")
UNDRESS_WORDS = ("nude", "naked", "topless", "bottomless", "shirtless", "underwear", "lingerie", "bikini", "undressed",
                 "nsfw", "bare chest", "bare-chested", "panties", "bra")
ETHNICITY_WORDS = ("asian", "african", "european", "caucasian", "latino", "latina", "hispanic", "arab", "arabic",
                   "indian", "native american", "middle eastern", "black person", "white person", "black woman",
                   "black man", "white woman", "white man", "ethnic", "race")
GREEN_SKIN = ("olive skin", "olive")  # draws green skin on d62-1211; replaced by light brown

# A pale peach to deep brown ramp: added to a palette lock that lacks it, so pale and light skin do not turn yellow.
SKIN_RAMP = ((252, 224, 200), (240, 196, 160), (224, 168, 124), (198, 138, 92), (168, 108, 68), (138, 84, 52),
             (106, 62, 38), (74, 42, 28))
SKIN_GAP = 0.06  # distance (OKLab, colour axes x2) under which a palette entry covers a ramp colour

# Near-duplicate thresholds (research, set by eye on the closest-pair sheets)
EMB_DUP = 0.06       # SigLIP image-embedding cosine distance
SIL_DUP = 0.12       # 1 - silhouette IoU (IoU > 0.88) ...
PAL_DUP = 0.25       # ... and 1 - colour histogram intersection (overlap > 0.75)
SIGLIP_DEFAULT = "google/siglip-base-patch16-224"
DEDUPE = ("auto", "siglip", "silhouette+colour", "off")


# ---------------------------------------------------------------- themes and attribute lists


def check_words(text, where):
    """Refuse minors, undress and ethnicity words (whole words) in theme or attribute text."""
    low = " " + re.sub(r"[^a-z\- ]+", " ", text.lower()) + " "
    for words, why in ((MINOR_WORDS, "draws adults only"), (UNDRESS_WORDS, "keeps every NPC clothed"),
                       (ETHNICITY_WORDS, "describes people by skin and hair, not ethnicity")):
        for w in words:
            if f" {w} " in low:
                raise ValueError(f"Pixel Art NPC Crowd {why}: remove {w!r} from {where}")


def parse_list(text, name, allow_none=False):
    """'a, b, c' (or one per line) -> [values]; 'none' entries become '' when allow_none."""
    raw = [s.strip() for s in re.split(r"[,\n]", text or "") if s.strip() or allow_none]
    out = []
    for s in raw:
        if s.lower() in NONE_WORDS:
            if allow_none:
                out.append("")
            continue
        out.append(s)
    if not any(out):
        if allow_none:
            return [""]
        raise ValueError(f"Pixel Art NPC Crowd: {name} needs at least one value")
    check_words(", ".join(out), name)
    return out


def attributes(**lists):
    """The attribute lists from node inputs (comma separated strings; missing ones take DEFAULTS). Returns (dict of
    lists, notes)."""
    notes = []
    out = {}
    for key, default in DEFAULTS.items():
        text = lists.get(key)
        out[key] = parse_list(default if text is None or not str(text).strip() else text, key,
                              allow_none=key == "accessories")
    skins = []
    for s in out["skins"]:
        low = s.lower()
        if low in GREEN_SKIN:
            notes.append(f"skins: {s!r} draws green skin on d62-1211; using 'light brown skin'")
            s = "light brown skin"
        elif "skin" not in low:
            s = f"{s} skin"
        skins.append(s)
    out["skins"] = skins
    for g in out["genders"]:
        if g.lower() not in ("woman", "man"):
            notes.append(f"genders: {g!r} is drawn as given; 'woman' and 'man' keep every NPC an adult")
    return out, notes


def parse_theme(text):
    """Theme text -> [(profession, outfit, [props])]. Each line is a preset name (market town, harbour town, castle,
    desert caravan; also fantasy town) or `profession: outfit | prop; prop; prop` (outfit and props optional);
    `#` starts a comment. Presets and custom lines can be mixed."""
    out = []
    for n, raw in enumerate((text or "").splitlines(), 1):
        line = re.sub(r"(^|\s)#.*$", "", raw).strip().strip("-").strip()
        if not line:
            continue
        key = line.lower().rstrip(":").strip()
        key = ALIASES.get(key, key)
        if key.startswith("preset") and ":" in key:
            key = ALIASES.get(key.split(":", 1)[1].strip(), key.split(":", 1)[1].strip())
        if key in PRESETS:
            out += PRESETS[key]
            continue
        check_words(line, f"theme line {n}")
        if ":" in line:
            prof, rest = (s.strip() for s in line.split(":", 1))
        else:
            prof, rest = line, ""
        outfit, props = (rest.split("|", 1) + [""])[:2] if "|" in rest else (rest, "")
        props = [p.strip() for p in re.split(r"[;\n]", props) if p.strip()]
        if not prof:
            raise ValueError(f"Pixel Art NPC Crowd theme line {n}: expected 'profession: outfit | prop; prop', "
                             f"got {raw!r}")
        out.append((prof, outfit.strip(), props))
    if not out:
        raise ValueError("Pixel Art NPC Crowd needs a theme: a preset name (" + ", ".join(PRESETS)
                         + ") or 'profession: outfit | prop; prop' lines")
    return out


def slug(text, limit=24):
    s = re.sub(r"[^a-z0-9]+", "_", text.lower()).strip("_")
    return s[:limit].rstrip("_") or "npc"


# ---------------------------------------------------------------- the grammar


def cycle(values, n, rng):
    """n draws: the values repeated and shuffled in blocks, so each is used about n / len times."""
    out = []
    while len(out) < n:
        block = list(values)
        rng.shuffle(block)
        out += block
    return out[:n]


def _strip_article(s):
    return s[2:] if s.startswith("a ") else (s[3:] if s.startswith("an ") else s)


def hair_phrase(colour, style, age, rng):
    if age == "elderly" and colour not in ("grey", "white") and rng.random() < 0.7:
        colour = rng.choice(["grey", "white"])
    if style in ("bun", "ponytail", "braid", "topknot"):
        return f"{colour} hair in a {style}"
    if style == "cropped" and rng.random() < 0.3:
        return "bald head"
    return f"{style} {colour} hair"


def specs(professions, n, seed, attrs=None, view=VIEW):
    """n NPC dicts (index, profession, every attribute and the prompt) for a parsed theme. The professions and each
    attribute list are cycled and shuffled independently with Random(seed)."""
    if attrs is None:
        attrs, _ = attributes()
    rng = random.Random(seed)
    profs = cycle(professions, n, rng)
    keys = dict(gender="genders", age="ages", build="builds", skin="skins", hair_colour="hair_colours",
                hair_style="hair_styles", garment="garments", colour="garment_colours", accessory="accessories")
    cols = {k: cycle(attrs[v], n, rng) for k, v in keys.items()}
    cols["beard"] = cycle(BEARDS, n, rng)
    out = []
    for i in range(n):
        prof, piece, props = profs[i]
        a = {k: v[i] for k, v in cols.items()}
        man = a["gender"].lower() == "man"
        if man and a["garment"] == "dress":
            a["garment"] = "tunic"
        if not man:
            a["beard"] = ""
        prop = rng.choice(props) if props else ""
        age = "" if a["age"] in ("adult", "") else a["age"] + " "
        person = f"{a['build']} {age}{a['gender']}".strip()
        hair = hair_phrase(a["hair_colour"], a["hair_style"], a["age"], rng)
        a["hair"] = hair
        parts = [prof, person, a["skin"], hair + (f" and a {a['beard']}" if a["beard"] else "")]
        wear = f"{a['colour']} {a['garment']}"
        if piece:
            wear += f", {piece}"
        parts.append(wear)
        if a["accessory"]:
            parts.append(_strip_article(a["accessory"]))
        if prop:
            parts.append(f"holding {prop}")
        if view.strip():
            parts.append(view.strip())
        out.append(dict(index=i, profession=prof, outfit=piece, prop=prop, prompt=", ".join(parts), **a))
    return out


# ---------------------------------------------------------------- cleanliness


def cut_off(a, k=3, top_k=8):
    """A figure cut by the canvas: >= k opaque pixels on the left or right column, or >= top_k on the top row (a flat
    cut through a head or hat). The bottom row is allowed: standing NPCs stand on it."""
    op = a[..., 3] > 127
    return bool(op[:, 0].sum() >= k or op[:, -1].sum() >= k or op[0].sum() >= top_k)


def _runs(row):
    r = row.astype(np.int8)
    return int((np.diff(r) == 1).sum() + r[0])


def legless(a, max_height=27, rows=4, min_width=12):
    """A bust with no legs: a short figure (<= max_height rows) whose bottom `rows` rows are each one solid run (no
    gap between feet) and whose bottom row is a flat cut at least `min_width` pixels wide (a torso, not two feet).
    Set by eye on the research crowds and a 96-NPC node run (296 NPCs): it flags all three legless busts and one
    stubby full figure (a short stocky man whose trousers fill the bottom rows)."""
    op = a[..., 3] > 127
    ys = np.nonzero(op.any(1))[0]
    if not len(ys):
        return False
    y0, y1 = int(ys[0]), int(ys[-1])
    if y1 - y0 + 1 > max_height or op[y1].sum() < min_width:
        return False
    return all(_runs(op[y]) == 1 for y in range(max(y0, y1 - rows + 1), y1 + 1))


def flags(a, full_figure=True):
    """Hard flags for one uint8 RGBA sprite (reasons; empty = clean): empty, fragments, stray pixels, cut off,
    off-centre and (full_figure) no legs."""
    from .rerank import structure_metrics

    m = structure_metrics(a)
    if m["empty"]:
        return ["empty"]
    r = []
    if m["fragment_px"] > 3:
        r.append("fragments")
    if m["stray"] > 3:
        r.append("stray pixels")
    if cut_off(a):
        r.append("cut off")
    if m["off_centre"] > 4:
        r.append("off-centre")
    if full_figure and legless(a):
        r.append("no legs")
    return r


def badness(a):
    from .rerank import badness as bad, structure_metrics

    return bad(structure_metrics(a))


# ---------------------------------------------------------------- distances and near-duplicates


def histogram(a, bits=3):
    m = a[..., 3] > 127
    q = (a[m, :3] >> (8 - bits)).astype(np.int64)
    h = np.bincount(q[:, 0] * (1 << 2 * bits) + q[:, 1] * (1 << bits) + q[:, 2], minlength=1 << 3 * bits)
    return h / max(h.sum(), 1)


def model_free_distances(rgba):
    """(sil, pal) [N, N]: 1 - silhouette IoU and 1 - colour histogram intersection (3 bits per channel), inf on the
    diagonal."""
    n = len(rgba)
    masks = (rgba[..., 3] > 127).reshape(n, -1).astype(np.float32)
    inter = masks @ masks.T
    area = masks.sum(1)
    sil = 1 - inter / np.maximum(area[:, None] + area[None] - inter, 1)
    h = np.stack([histogram(a) for a in rgba]) if n else np.zeros((0, 512))
    pal = 1 - np.minimum(h[:, None], h[None]).sum(-1)
    for d in (sil, pal):
        np.fill_diagonal(d, np.inf)
    return sil, pal


def duplicates(sil, pal, emb=None, emb_threshold=EMB_DUP):
    """Bool [N, N] near-duplicate pairs: emb < emb_threshold (when given), or sil < 0.12 and pal < 0.25."""
    dup = (sil < SIL_DUP) & (pal < PAL_DUP)
    if emb is not None:
        dup |= emb < emb_threshold
    return dup


def pick(ok, dup, dist, bad, k):
    """Greedy farthest-point: start from the cleanest candidate, then add the one farthest (min distance to the
    picked) from those picked, skipping near-duplicates of any picked one. Returns indices in pick order."""
    cand = [i for i in range(len(ok)) if ok[i]]
    if not cand or k <= 0:
        return []
    order = [min(cand, key=lambda i: (bad[i], i))]
    taken = np.zeros(len(ok), bool)
    taken[order[0]] = True
    near = dup[order[0]].copy()
    mind = dist[order[0]].copy()
    while len(order) < k:
        left = [i for i in cand if not taken[i] and not near[i]]
        if not left:
            break
        best = max(left, key=lambda i: (mind[i], -i))
        order.append(best)
        taken[best] = True
        near |= dup[best]
        mind = np.minimum(mind, dist[best])
    return order


# ---------------------------------------------------------------- SigLIP (optional)

_SIGLIP = {}


def free_siglip():
    _SIGLIP.clear()


def _load_siglip(name, device, allow_download):
    from transformers import AutoModel, AutoProcessor

    key = (name, str(device))
    if key not in _SIGLIP:
        proc = AutoProcessor.from_pretrained(name, local_files_only=not allow_download)
        model = AutoModel.from_pretrained(name, local_files_only=not allow_download)
        _SIGLIP.clear()
        _SIGLIP[key] = (proc, model.to(device).eval())
    return _SIGLIP[key]


def _feats(o):
    return o if torch.is_tensor(o) else o.pooler_output


@torch.inference_mode()
def siglip_embed(rgba, name=SIGLIP_DEFAULT, device="cpu", allow_download=False):
    """(L2-normalised SigLIP image embeddings [N, D] (sprite on light grey, nearest upscale), None), or (None,
    reason) when SigLIP cannot be loaded (transformers missing, or the model not cached and downloads off)."""
    try:
        from PIL import Image

        proc, model = _load_siglip(name, device, allow_download)
    except (ImportError, OSError, ValueError, RuntimeError) as e:
        return None, f"SigLIP not available ({type(e).__name__}: {str(e).splitlines()[0][:120]})"
    size = proc.image_processor.size.get("height", 224) if hasattr(proc, "image_processor") else 224
    ims = []
    for a in rgba:
        t = Image.new("RGBA", (a.shape[1], a.shape[0]), (200, 200, 208, 255))
        t.alpha_composite(Image.fromarray(np.ascontiguousarray(a), "RGBA"))
        ims.append(t.convert("RGB").resize((size, size), Image.NEAREST))
    out = []
    for k in range(0, len(ims), 64):
        px = proc(images=ims[k:k + 64], return_tensors="pt")["pixel_values"].to(device)
        e = _feats(model.get_image_features(pixel_values=px)).float()
        out.append(torch.nn.functional.normalize(e, dim=-1).cpu())
    return (torch.cat(out).numpy() if out else np.zeros((0, 1), np.float32)), None


# ---------------------------------------------------------------- palette


def _lab(colors):
    from .palette import oklab

    return oklab(torch.tensor(colors, dtype=torch.float32).reshape(-1, 3) / 255)


def missing_skin(colors, gap=SKIN_GAP):
    """The SKIN_RAMP colours farther than `gap` from every palette entry, in OKLab with the two colour axes counted
    twice (the palette lock's own colour match, so a yellow entry does not count as a skin tone)."""
    w = torch.tensor([1.0, 2.0, 2.0])
    lab, ramp = _lab(colors) * w, _lab(SKIN_RAMP) * w
    d = torch.cdist(ramp, lab).min(1).values
    return [c for c, v in zip(SKIN_RAMP, d.tolist()) if v > gap]


def with_skin_ramp(palette):
    """(palette with the missing skin ramp colours added, note). Tone palettes (Game Boy, two colours) and scheme
    mode are returned unchanged."""
    from dataclasses import replace

    from .palette import tone_palette

    if palette is None or palette.mode == "scheme":
        return palette, ""
    if palette.match == "tone" or (palette.match == "auto" and tone_palette(palette.colors)):
        return palette, "palette is matched by tone: no skin ramp added"
    add = missing_skin(palette.colors)
    if not add:
        return palette, "palette already covers the skin ramp"
    colors = tuple(tuple(int(v) for v in c) for c in palette.colors) + tuple(add)
    return replace(palette, colors=colors), f"added {len(add)} skin ramp colours to the palette"


def skin_warning(palette):
    """A note when a palette has neither the ramp's light peach nor its light tan (pale and light skin may turn
    yellow), else ''."""
    if palette is None or palette.mode == "scheme":
        return ""
    missing = missing_skin(palette.colors)
    if all(c in missing for c in SKIN_RAMP[1:3]):  # no light peach and no light tan
        return ("palette has no pale or light skin tones: light skin may turn yellow or orange "
                "(turn skin_ramp on, or use a palette with a skin ramp such as Endesga 32)")
    return ""


# ---------------------------------------------------------------- names and manifest


def names(chosen_specs):
    """profession_01, profession_02 ... in order, per profession."""
    seen, out = {}, []
    for s in chosen_specs:
        base = slug(s["profession"])
        seen[base] = seen.get(base, 0) + 1
        out.append(f"{base}_{seen[base]:02d}")
    return out


ATTR_KEYS = ("profession", "outfit", "prop", "gender", "age", "build", "skin", "hair", "beard", "garment", "colour",
             "accessory")


def manifest(theme, seed, count, pool, picked, picked_names, rejected, method, notes, base_seed):
    """The crowd's manifest dict: every NPC's name, attributes, seed and prompt; the rejected with reasons."""
    npcs = [dict(name=n, index=s["index"], seed=base_seed + s["index"], prompt=s["prompt"],
                 attributes={k: s.get(k, "") for k in ATTR_KEYS}) for n, s in zip(picked_names, picked)]
    rej = [dict(index=s["index"], seed=base_seed + s["index"], prompt=s["prompt"], reasons=r) for s, r in rejected]
    return dict(format="pixel-art-npc-crowd", version=1, theme=theme, seed=seed, count=count, pool=pool,
                dedupe=method, npcs=npcs, rejected=rej, notes=notes)


def manifest_json(m):
    return json.dumps(m, indent=1)


def pool_size(count, oversample):
    return max(count, int(math.ceil(count * oversample)))
