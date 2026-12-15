"""Enemy tiers: one monster sprite in several colour tiers (green, blue, red, purple, gold; normal / elite / boss),
with an optional effect drawn around it (aura, flames, frost, poison drip, shadow).

The recolour is deterministic and works on colours, never on shapes: the alpha channel and every protected pixel
are returned bit for bit, and each other pixel's new colour depends only on its old colour, so the tier keeps the
sprite's colour count and every shading step keeps its rank.

- body: the sprite's dominant hue (the fullest of 36 OKLab hue bins over coloured pixels, weighted by chroma) and
  every coloured pixel within `tolerance` degrees of it. Accents of another hue (a goblin's dagger, red eyes, white
  spots on a mushroom cap) are kept. scope "all" turns every coloured pixel by the same angle instead.
- the turn: each body pixel's OKLab hue is rotated by (tier hue - dominant hue), so the sprite's own hue shifts
  between shadow and highlight are kept; chroma is scaled by the tier's chroma factor and lightness moved by its
  lightness shift, then the colour is brought into the sRGB gamut by lowering chroma only (lightness and hue kept).
  ramp > 0 also bends the ramp the pixel-art way: highlights a little toward yellow, shadows toward blue (gold:
  toward orange). Each tier also has a lightness band: a dark body is lifted until it reads as gold, a white one
  lowered until it reads as red. A dull body (median chroma under 0.08) gets its chroma raised (at most 3x).
- greys: a mostly grey sprite (skeleton, stone golem, ghost) has no hue to turn; with greys "tint" (or "auto" when
  under `grey_share` of the opaque pixels have colour) the light and mid greys get the tier hue at a chroma that
  grows with the tier's tint strength, so a bone-white skeleton becomes a pale blue / red / gold one.
- protected: outline pixels (opaque pixels next to transparency or at the canvas edge, darker than OKLab L
  `outline_l`) and eyes (small enclosed components, <= `eye_px` pixels, whose colour is not body colour, or that are
  much lighter than the body around them) are never changed.

Effects are drawn only on transparent pixels (the body is never touched) in the tier's own colours or the effect's
fixed colours, from a seeded hash, so the same seed gives the same flames for every tier. With a model, `refine`
redraws a 4 px ring around the body (masked SDEdit from t = refine, RePaint 2, the body kept exactly) with the
effect in the prompt: the procedural effect is the start, the model turns it into flames, glow, smoke or drips.

Research: enemy-tier research of 2026-12-15 (12 monsters x seeds 42/43, Solstice d62-1211 Regular, by eye).
"""

import math

import torch
import torch.nn.functional as F

# OKLab hue angles (degrees) measured from the colour names' usual sprite colours
TIERS = {  # hue: OKLab degrees; chroma: scale; light: OKLab L shift; tint: grey tint chroma; ramp: degrees of ramp
    # bend; shadow: the hue shadows bend toward (None = blue); band: the (lowest, highest) median OKLab lightness of
    # the turned pixels (a dark imp lifted to read as gold, a white ghost lowered to read as red); None = free
    #          hue    chroma  light  tint  ramp  shadow band
    "green":  (140.0, 1.00,  0.00,  0.10, 0.0,  None, (None, None)),
    "blue":   (255.0, 1.00,  0.00,  0.10, 0.0,  None, (None, None)),
    "red":    (28.0,  1.10,  0.00,  0.11, 0.0,  None, (None, 0.66)),
    "purple": (310.0, 1.00,  0.00,  0.10, 0.0,  None, (None, None)),
    "gold":   (88.0,  1.40,  0.00,  0.11, 30.0, 45.0, (0.70, None)),
    "orange": (55.0,  1.10,  0.00,  0.11, 0.0,  None, (0.55, None)),
    "teal":   (195.0, 1.00,  0.00,  0.09, 0.0,  None, (None, None)),
    "pink":   (350.0, 1.00,  0.03,  0.10, 0.0,  None, (0.65, None)),
    "silver": (250.0, 0.15,  0.00,  0.02, 0.0,  None, (0.72, None)),
    "shadow": (295.0, 0.55,  0.00,  0.06, 0.0,  None, (None, 0.38)),
}
SETS = {
    "classic": ("green", "blue", "red", "gold"),
    "five": ("green", "blue", "red", "purple", "gold"),
    "normal / elite / boss": ("green", "purple", "gold"),
    "elements": ("red", "blue", "green", "gold"),
}
EFFECTS = ("none", "aura", "flames", "frost", "poison", "shadow")
MIN_CHROMA = 0.04
WARM, COOL = 100.0, 270.0  # ramp targets: highlights lean toward yellow, shadows toward blue

_M1 = torch.tensor([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566],
                    [0.0883024619, 0.2817188376, 0.6299787005]], dtype=torch.float64)
_M2 = torch.tensor([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099],
                    [0.0259040371, 0.7827717662, -0.8086757660]], dtype=torch.float64)
_M1I, _M2I = torch.linalg.inv(_M1), torch.linalg.inv(_M2)


def oklab(rgb):
    """sRGB [..., 3] in [0, 1] -> OKLab [..., 3] (float64)."""
    c = rgb.double().clamp(0, 1)
    lin = torch.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return (lin @ _M1.T).clamp(min=0) ** (1 / 3) @ _M2.T


def _linear(lab):
    return ((lab @ _M2I.T) ** 3) @ _M1I.T


def from_oklab(lab):
    """OKLab [..., 3] -> sRGB [..., 3] in [0, 1]. Out-of-gamut colours lose chroma (lightness and hue kept)."""
    lab = lab.double()
    lo, hi = torch.zeros_like(lab[..., 0]), torch.ones_like(lab[..., 0])
    lab = lab.clone()
    lab[..., 0] = lab[..., 0].clamp(0, 1)

    def fits(k):
        lin = _linear(torch.stack([lab[..., 0], lab[..., 1] * k, lab[..., 2] * k], -1))
        return ((lin >= -1e-6) & (lin <= 1 + 1e-6)).all(-1)

    inside = fits(hi)
    for _ in range(18):  # bisection on the chroma factor, only where the full chroma is out of gamut
        mid = (lo + hi) / 2
        ok = fits(mid)
        lo, hi = torch.where(ok, mid, lo), torch.where(ok, hi, mid)
    k = torch.where(inside, torch.ones_like(lo), lo)
    lin = _linear(torch.stack([lab[..., 0], lab[..., 1] * k, lab[..., 2] * k], -1)).clamp(0, 1)
    return torch.where(lin <= 0.0031308, lin * 12.92, 1.055 * lin.clamp(min=1e-12) ** (1 / 2.4) - 0.055).clamp(0, 1)


def parse_tiers(names, custom=""):
    """Tier specs from a comma list of preset names and/or custom entries "hue" or "hue:chroma:light" (degrees,
    OKLab). Returns [(label, (hue, chroma, light, tint, ramp))]."""
    out = []
    items = [n.strip() for n in names.split(",") if n.strip()] if isinstance(names, str) else list(names)
    items += [c.strip() for c in custom.split(",") if c.strip()]
    for item in items:
        key = item.lower()
        if key in SETS:
            out += [(t, TIERS[t]) for t in SETS[key]]
        elif key in TIERS:
            out.append((key, TIERS[key]))
        else:
            try:
                parts = [float(v) for v in key.split(":")]
            except ValueError:
                raise ValueError(f"unknown tier {item!r}: use {', '.join(TIERS)}, a set ({', '.join(SETS)}) or "
                                 "a hue in degrees (\"200\" or \"200:1.0:0.0\" = hue:chroma:lightness)") from None
            hue, chroma, light = (parts + [1.0, 0.0])[:3] if len(parts) < 3 else parts[:3]
            out.append((f"{hue:g}", (hue % 360, chroma, light, 0.10, 0.0, None, (None, None))))
    if not out:
        raise ValueError("no tiers given")
    return out


def _hue_deg(lab):
    return torch.rad2deg(torch.atan2(lab[..., 2], lab[..., 1]))


def _angle(a):
    return (a + 180) % 360 - 180


def dominant_hue(lab, sel):
    """The fullest 10-degree hue bin over the selected pixels, weighted by chroma; None when nothing is coloured."""
    chroma = lab[..., 1:].norm(dim=-1)
    coloured = sel & (chroma > MIN_CHROMA)
    if not coloured.any():
        return None
    hue = _hue_deg(lab)[coloured]
    w = chroma[coloured]
    bins = ((hue + 180) // 10).long().clamp(0, 35)
    hist = torch.zeros(36, dtype=w.dtype).index_add_(0, bins, w)
    hist = hist + 0.5 * (hist.roll(1) + hist.roll(-1))  # neighbouring bins count half (hues on a bin edge)
    b = int(hist.argmax())
    in_bin = (bins - b).remainder(36).le(1) | (b - bins).remainder(36).le(1)
    # chroma-weighted circular mean of the winning bin and its neighbours
    rad = torch.deg2rad(hue[in_bin])
    return math.degrees(math.atan2(float((w[in_bin] * torch.sin(rad)).sum()), float((w[in_bin] * torch.cos(rad)).sum())))


def _neighbours_transparent(opaque):
    pad = F.pad((~opaque).float()[None, None], (1, 1, 1, 1), value=1.0)
    k = torch.tensor([[0.0, 1.0, 0.0], [1.0, 0.0, 1.0], [0.0, 1.0, 0.0]])[None, None]
    return F.conv2d(pad, k)[0, 0] > 0


def components(mask):
    """8-connected components of a [H, W] bool tensor: lists of (y, x)."""
    m = mask.tolist()
    h, w = len(m), len(m[0])
    seen = [[False] * w for _ in range(h)]
    out = []
    for y in range(h):
        for x in range(w):
            if not m[y][x] or seen[y][x]:
                continue
            stack, comp = [(y, x)], []
            seen[y][x] = True
            while stack:
                cy, cx = stack.pop()
                comp.append((cy, cx))
                for dy in (-1, 0, 1):
                    for dx in (-1, 0, 1):
                        ny, nx = cy + dy, cx + dx
                        if 0 <= ny < h and 0 <= nx < w and m[ny][nx] and not seen[ny][nx]:
                            seen[ny][nx] = True
                            stack.append((ny, nx))
            out.append(comp)
    return out


def analyse(rgba, tolerance=45.0, outline_l=0.3, eye_px=6, scope="body", greys="auto", grey_share=0.25):
    """One sprite uint8 [H, W, 4] -> dict with lab, opaque, body (pixels to turn), tint (greys to tint), outline,
    eyes, hue0 (dominant hue or None)."""
    rgba = torch.as_tensor(rgba)
    opaque = rgba[..., 3] >= 128
    lab = oklab(rgba[..., :3].double() / 255)
    light, chroma = lab[..., 0], lab[..., 1:].norm(dim=-1)
    coloured = opaque & (chroma > MIN_CHROMA)
    edge = _neighbours_transparent(opaque) & opaque
    outline = edge & (light < outline_l) if outline_l > 0 else torch.zeros_like(opaque)
    hue0 = dominant_hue(lab, opaque & ~outline)
    if hue0 is None:
        body = torch.zeros_like(opaque)
    elif scope == "all":
        body = coloured.clone()
    else:
        body = coloured & (_angle(_hue_deg(lab) - hue0).abs() <= tolerance)
    share = float(coloured.sum()) / max(1, int(opaque.sum()))
    tint_on = greys == "tint" or (greys == "auto" and share < grey_share)
    tint = opaque & ~coloured & (light > 0.35) if tint_on else torch.zeros_like(opaque)
    # eyes: small enclosed components that are not body colour, or are much lighter than the body around them
    eyes = torch.zeros_like(opaque)
    if eye_px > 0:
        body_l = float(light[body].median()) if body.any() else float(light[opaque].median()) if opaque.any() else 0.5
        cand = opaque & ~outline & (~(body | tint) | (light > body_l + 0.25))
        for comp in components(cand):
            if len(comp) > eye_px:
                continue
            if any(edge[y, x] for y, x in comp):
                continue
            ys = [y for y, _ in comp]
            xs = [x for _, x in comp]
            if max(ys) - min(ys) > 2 or max(xs) - min(xs) > 3:
                continue
            for y, x in comp:
                eyes[y, x] = True
    body, tint = body & ~outline & ~eyes, tint & ~outline & ~eyes
    return dict(lab=lab, opaque=opaque, body=body, tint=tint, outline=outline, eyes=eyes, hue0=hue0)


def recolour(rgba, tier, info=None, ramp=None, min_chroma=0.08, **kw):
    """One sprite uint8 [H, W, 4] and a tier spec (hue, chroma, light, tint, ramp, shadow) -> uint8 [H, W, 4].
    min_chroma: a dull body (median OKLab chroma under this, a grey-blue wolf or a brown beetle) has its chroma raised
    to it (at most 3x), so the tier colour reads."""
    rgba = torch.as_tensor(rgba)
    info = info or analyse(rgba, **kw)
    hue_t, chroma_k, light_d, tint_c, ramp_t, shadow_h, band = tier
    ramp = ramp_t if ramp is None else ramp
    lab = info["lab"]
    body, tint = info["body"], info["tint"]
    light, chroma, hue = lab[..., 0], lab[..., 1:].norm(dim=-1), _hue_deg(lab)
    if body.any() and min_chroma > 0:
        med = float(chroma[body].median())
        chroma_k = chroma_k * min(3.0, max(1.0, min_chroma / max(med, 1e-6)))
    turn = _angle(torch.tensor(hue_t - (info["hue0"] if info["hue0"] is not None else hue_t)))
    new_h = torch.where(body, hue + turn, torch.full_like(hue, hue_t))
    new_c = torch.where(body, chroma * chroma_k, tint_c * (0.6 + (light - 0.35).clamp(0, 0.65) / 1.3))
    if ramp:
        sel = body | tint
        mid = float(light[sel].median()) if sel.any() else 0.5
        k = ((light - mid) / 0.3).clamp(-1, 1)
        to_warm, to_cool = _angle(WARM - new_h), _angle((COOL if shadow_h is None else shadow_h) - new_h)
        bend = torch.where(k > 0, to_warm.sign() * torch.minimum(to_warm.abs(), k * ramp),
                           to_cool.sign() * torch.minimum(to_cool.abs(), -k * ramp))
        new_h = new_h + bend
    sel = body | tint
    if sel.any():
        med = float(light[sel].median())
        lo, hi = band
        if lo is not None and med < lo:
            light_d = light_d + (lo - med)
        elif hi is not None and med > hi:
            light_d = light_d + (hi - med)
    new_l = (light + light_d).clamp(0, 1)
    new_l = torch.where(tint, new_l.clamp(max=0.9), new_l)  # white has no room for colour
    rad = torch.deg2rad(new_h)
    new = from_oklab(torch.stack([new_l, new_c * torch.cos(rad), new_c * torch.sin(rad)], -1))
    new = (new * 255).round().to(torch.uint8)
    sel = (body | tint)[..., None]
    out = rgba.clone()
    out[..., :3] = torch.where(sel, new, rgba[..., :3])
    return out


# --- effects --------------------------------------------------------------------------------------------------------


def _hash(y, x, seed):
    """A deterministic value in [0, 1) per pixel."""
    v = (y * 73856093) ^ (x * 19349663) ^ (seed * 83492791)
    v = (v ^ (v >> 13)) * 1274126177
    return ((v ^ (v >> 16)) & 0xFFFF) / 65536.0


def _ring(opaque, n):
    """Transparent pixels within n (8-neighbourhood) of the silhouette, as rings 1..n: [n, H, W] bool."""
    o = opaque.float()[None, None]
    rings, prev = [], opaque
    for i in range(1, n + 1):
        grown = F.max_pool2d(o, 2 * i + 1, 1, i)[0, 0] > 0
        rings.append(grown & ~prev)
        prev = grown
    return torch.stack(rings)


def _rgb(lab):
    return (from_oklab(torch.tensor(lab, dtype=torch.float64)) * 255).round().to(torch.uint8)


def _tier_lab(tier, light, chroma):
    h = math.radians(tier[0])
    return [light, chroma * math.cos(h), chroma * math.sin(h)]


def effect(rgba, kind, tier=None, seed=0, size=2):
    """Draw an effect on the transparent pixels around a sprite (uint8 [H, W, 4]); the sprite's own pixels are kept.
    tier: the aura's colour (a tier spec); flames, frost, poison and shadow use their own colours."""
    rgba = torch.as_tensor(rgba).clone()
    if kind == "none":
        return rgba
    opaque = rgba[..., 3] >= 128
    h, w = opaque.shape
    out = rgba.clone()

    def put(mask, rgb):
        out[..., :3] = torch.where(mask[..., None], rgb, out[..., :3])
        out[..., 3] = torch.where(mask, torch.full_like(out[..., 3], 255), out[..., 3])

    ys, xs = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
    checker = ((ys + xs) % 2 == 0)
    noise = torch.tensor([[_hash(y, x, seed) for x in range(w)] for y in range(h)])
    rings = _ring(opaque, max(2, size))
    if kind in ("aura", "shadow"):
        spec = tier or TIERS["gold"]
        if kind == "aura":
            inner, outer = _rgb(_tier_lab(spec, 0.86, 0.13)), _rgb(_tier_lab(spec, 0.70, 0.16))
        else:
            inner, outer = _rgb([0.24, 0.035, -0.06]), _rgb([0.16, 0.02, -0.04])
        put(rings[0], inner)
        for i in range(1, len(rings)):  # outer rings: thinning checker dither
            keep = checker & (noise > 0.25 * i) if i == 1 else checker & (noise > 0.6)
            put(rings[i] & keep, outer)
        return out
    # surfaces: transparent pixels whose neighbour below / above is opaque
    below = F.pad(opaque, (0, 0, 0, 1))[1:]  # pixel below is opaque
    above = F.pad(opaque, (0, 0, 1, 0))[:-1]
    free = ~opaque
    if kind == "flames":
        core, mid, tip = _rgb([0.93, -0.01, 0.15]), _rgb([0.75, 0.10, 0.14]), _rgb([0.58, 0.17, 0.09])
        top = free & below  # just above a top surface
        flame = torch.zeros(h, w, dtype=torch.long)  # 0 none, else 1 + the height above the surface (lowest wins)
        for y, x in top.nonzero().tolist():
            n = 1 + int(noise[y, x] * (size + 2))  # each tongue is 1..size+2 pixels tall
            for k in range(n):
                yy = y - k
                if yy < 0 or opaque[yy, x]:
                    break
                level = 1 if k == 0 else (2 if k < n - 1 else 3)
                flame[yy, x] = level if flame[yy, x] == 0 else min(int(flame[yy, x]), level)
        side = rings[0] & ~below & (flame == 0) & (noise > 0.55)  # licks along the sides
        put(flame == 3, tip)
        put(flame == 2, mid)
        put(flame == 1, core)
        put(side, mid)
        return out
    def hang(colours, chance, salt):
        """Drips / icicles from the lowest bottom surface of each column: colours[k] for the k-th pixel down."""
        for x in range(w):
            ys_ = [y for y in range(h) if free[y, x] and above[y, x]]
            if not ys_:
                continue
            y = max(ys_)
            if _hash(y, x, seed + salt) > chance:
                continue
            n = 1 + int(_hash(y, x, seed + salt + 1) * (size + 1))
            for k in range(n):
                if y + k >= h or opaque[y + k, x]:
                    break
                out[y + k, x, :3] = colours[min(k, len(colours) - 1)] if k < n - 1 else colours[-1]
                out[y + k, x, 3] = 255

    if kind == "frost":
        snow, ice, deep = _rgb([0.97, -0.01, -0.015]), _rgb([0.85, -0.04, -0.06]), _rgb([0.70, -0.05, -0.10])
        put(free & below, snow)  # frost caps on every top surface
        put(rings[0] & ~below & checker, ice)  # rime on the sides
        hang([ice, ice, deep], 0.45, 11)  # icicles
        spots = rings[-1] & ~F.pad(rings[0], (1, 1, 1, 1))[1:-1, 1:-1]
        cand = [(float(noise[y, x]), y, x) for y, x in spots.nonzero().tolist()]
        for _, y, x in sorted(cand, reverse=True)[:3]:  # three sparkles in free space near the sprite
            for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and not opaque[yy, xx] and out[yy, xx, 3] == 0:
                    out[yy, xx, :3] = snow if (dy, dx) == (0, 0) else ice
                    out[yy, xx, 3] = 255
        return out
    if kind == "poison":
        light, mid, dark = _rgb([0.85, -0.18, 0.16]), _rgb([0.70, -0.17, 0.13]), _rgb([0.52, -0.13, 0.09])
        lower = ys >= int(opaque.nonzero()[:, 0].float().mean()) if opaque.any() else torch.zeros_like(opaque)
        put(rings[0] & lower & ~below & (noise > 0.45), mid)  # ooze on the lower sides
        hang([light, mid, mid, dark], 0.5, 1)  # drips with a dark drop at the end
        return out
    raise ValueError(f"unknown effect {kind!r}: use {', '.join(EFFECTS)}")


def tiers(rgba, specs, effect_kind="none", seed=0, effect_size=2, **kw):
    """One sprite -> list of uint8 [H, W, 4], one per tier spec (label, spec)."""
    rgba = torch.as_tensor(rgba)
    info = analyse(rgba, **kw)
    return [effect(recolour(rgba, spec, info), effect_kind, spec, seed, effect_size) for _, spec in specs]


EFFECT_PROMPTS = {
    "aura": "surrounded by a glowing {c}aura",
    "flames": "on fire, surrounded by flames",
    "frost": "frozen, covered in frost and icicles",
    "poison": "dripping green poison slime",
    "shadow": "surrounded by dark purple shadow smoke",
}


def effect_prompt(prompt, kind, label=""):
    """The sprite's prompt with the effect phrase added (the tier's colour word for the aura)."""
    phrase = EFFECT_PROMPTS[kind].format(c=f"{label} " if label in TIERS else "")
    return f"{prompt.strip().rstrip(',')}, {phrase}" if prompt.strip() else phrase


def ring_keep(rgba, width=4):
    """1 = kept: the body and everything farther than `width` pixels from it. [H, W] float."""
    opaque = torch.as_tensor(rgba)[..., 3] >= 128
    grown = F.max_pool2d(opaque.float()[None, None], 2 * width + 1, 1, width)[0, 0] > 0
    return (~(grown & ~opaque)).float()
