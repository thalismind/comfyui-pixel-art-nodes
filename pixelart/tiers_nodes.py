"""Pixel Art Enemy Tiers: one monster sprite in several colour tiers, with an optional effect (tiers.py)."""

import numpy as np
import torch
from PIL import Image, ImageDraw

from . import tiers as T


def _core():
    """pixelart.nodes, imported late: it registers this module's node at the end of its own import."""
    from . import nodes

    return nodes


def _sprites(image, mask=None):
    """IMAGE [B, H, W, 3 or 4] (+ Load Image's MASK, 1 = transparent) -> list of uint8 RGBA [H, W, 4], transparent
    pixels black."""
    x = image.float().cpu().clamp(0, 1)
    if x.shape[-1] == 4:
        alpha = x[..., 3:]
    elif mask is not None:
        m = mask.float().cpu().reshape(-1, *x.shape[1:3], 1)
        alpha = 1 - m.expand(x.shape[0], -1, -1, -1) if m.shape[0] == 1 else 1 - m
    else:
        alpha = torch.ones_like(x[..., :1])
    opaque = alpha >= 0.5
    rgb = torch.where(opaque, (x[..., :3] * 255).round(), torch.zeros_like(x[..., :3]))
    return list(torch.cat([rgb, opaque * 255.0], -1).to(torch.uint8))


def sheet(rows, labels, scale=4, pad=0, background=(0, 0, 0, 0), show_labels=True):
    """rows: list of lists of uint8 RGBA [H, W, 4] -> RGBA sheet (uint8 numpy), tier labels above the columns."""
    h, w = rows[0][0].shape[:2]
    cols = max(len(r) for r in rows)
    top = 12 if show_labels else 0  # labels sit above the grid; the cells stay a whole-sprite grid
    cw, ch = w * scale, h * scale
    img = Image.new("RGBA", (pad + cols * (cw + pad), top + pad + len(rows) * (ch + pad)), background)
    d = ImageDraw.Draw(img)
    if show_labels:
        for j, lab in enumerate(labels[:cols]):
            d.text((pad + j * (cw + pad), 0), lab, fill=(128, 128, 128, 255))
    for i, r in enumerate(rows):
        for j, a in enumerate(r):
            s = Image.fromarray(np.asarray(a), "RGBA").resize((cw, ch), Image.NEAREST)
            img.alpha_composite(s, (pad + j * (cw + pad), top + pad + i * (ch + pad)))
    return np.asarray(img)


def _to_model(sprites):
    """uint8 RGBA [H, W, 4] list -> [N, 4, H, W] model space."""
    x = torch.stack([torch.as_tensor(s) for s in sprites]).float().permute(0, 3, 1, 2) / 255
    opaque = (x[:, 3:] >= 0.5).float()
    return torch.cat([(x[:, :3] * 2 - 1) * opaque, opaque * 2 - 1], 1)


def refine(model, clip, prompt, sprites, bodies, labels, kind, strength, seed, steps, guidance):
    """Masked SDEdit of the 4 px ring around each sprite's body with the effect prompt; the body is kept exactly.
    sprites: uint8 RGBA with the procedural effect drawn (the start); bodies: the same sprites without the effect (the
    ring is measured around them); labels: each sprite's tier name."""
    from comfy import model_management as mm

    from . import equip as eq
    from .clip import ClipEncode

    if model.family != "Solstice" or model.path.suffix == ".onnx":
        raise ValueError("Pixel Art Enemy Tiers' refine needs a native safetensors Solstice model (or refine 0)")
    core = _core()
    backend = core._checked_backend(model, 0, False)
    encoder = ClipEncode()
    texts = [T.effect_prompt(prompt, kind, lab) for lab in labels]
    encoded = {t: encoder.encode(model, clip, t)[0] for t in set(texts)}
    dev = backend.device
    cond = tuple(torch.cat([encoded[t][1][i] for t in texts]).to(dev) for i in range(3))
    uncond = tuple(torch.cat([encoded[t][2][i] for t in texts]).to(dev) for i in range(3))
    known = _to_model(sprites).to(dev)
    keep = torch.stack([T.ring_keep(b, 4) for b in bodies]).to(dev)[:, None].expand(-1, 4, -1, -1).clone()
    out = eq.inpaint(backend, known, keep, cond, uncond, steps or backend.steps, guidance, seed, backend.sampler,
                     2, strength, interrupt=mm.throw_exception_if_processing_interrupted)
    return list(core.rgba(out, "Solstice"))


class EnemyTiers:
    CATEGORY = "Pixel Art"
    FUNCTION = "tiers"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING", "MASK")
    RETURN_NAMES = ("tiers", "transparency", "sheet", "labels", "recoloured")
    DESCRIPTION = (
        "One monster sprite in several colour tiers (green, blue, red, purple, gold; normal / elite / boss), with an "
        "optional effect drawn around it. The sprite's main hue is turned to each tier's hue in OKLab, keeping "
        "lightness steps, so shading ramps survive; accents of other hues (weapons, eyes) and dark outline pixels "
        "stay as they are, and the shape (alpha) never changes. Mostly grey sprites (skeletons, golems, ghosts) are "
        "tinted. Effects (aura, flames, frost, poison, shadow) are drawn only on the empty pixels around the sprite. "
        "No model is needed; connect a model and clip and give the sprite's prompt to refine the effect (the model "
        "redraws only the ring around the body). Outputs the tiers as a batch (row-major: every tier of the first "
        "sprite, then the next sprite), a labelled sheet, and `recoloured` (1 on the turned pixels)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = _core().Sampler.INPUT_TYPES()
        req = types["required"]
        return {
            "required": {
                "image": ("IMAGE", {"tooltip": "The sprite(s): RGBA (a Sampler output), or RGB with the mask input"}),
                "tiers": ("STRING", {"default": "green, blue, red, purple, gold",
                                     "tooltip": "Comma list of tiers: " + ", ".join(T.TIERS) + "; sets: "
                                     + ", ".join(T.SETS) + "; or an OKLab hue in degrees (\"200\", or "
                                     "\"200:1.0:0.0\" = hue:chroma scale:lightness shift)"}),
                "effect": (list(T.EFFECTS), {"default": "none",
                                             "tooltip": "Drawn around every tier on the empty pixels; aura takes the "
                                             "tier's colour"}),
                "seed": ("INT", {"default": 0, "min": 0, "max": 0xFFFFFFFF,
                                 "tooltip": "The effect's pattern (the same for every tier) and the refine noise"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Load Image's mask: 1 where transparent. Ignored for RGBA images."}),
                "scope": (["body", "all"], {"default": "body",
                                            "tooltip": "body: only the main hue and hues near it turn (accents kept); "
                                            "all: every coloured pixel turns by the same angle"}),
                "tolerance": ("FLOAT", {"default": 45.0, "min": 5.0, "max": 180.0, "step": 5.0,
                                        "tooltip": "body: degrees of hue around the main hue that count as body"}),
                "greys": (["auto", "tint", "keep"], {"default": "auto",
                                                     "tooltip": "Tint light and mid greys with the tier hue (auto: "
                                                     "when under a quarter of the sprite has colour)"}),
                "protect_outline": ("BOOLEAN", {"default": True,
                                                "tooltip": "Keep dark pixels on the silhouette's edge as they are"}),
                "protect_eyes": ("BOOLEAN", {"default": True,
                                             "tooltip": "Keep small enclosed spots of another colour or much lighter "
                                             "than the body (eyes, gems)"}),
                "ramp": ("FLOAT", {"default": -1.0, "min": -1.0, "max": 60.0, "step": 5.0,
                                   "tooltip": "Bend the shading ramp: highlights toward yellow, shadows toward "
                                   "blue (gold: orange), up to this many degrees. -1 = the tier's own (gold 30, "
                                   "others 0)"}),
                "effect_size": ("INT", {"default": 2, "min": 1, "max": 4,
                                        "tooltip": "Aura and shadow width, flame and drip length"}),
                "include_base": ("BOOLEAN", {"default": False,
                                             "tooltip": "Put the unchanged sprite first (with the effect, if any)"}),
                "sheet_scale": ("INT", {"default": 4, "min": 1, "max": 16}),
                "sheet_labels": ("BOOLEAN", {"default": True}),
                "model": (req["model"][0], {"tooltip": "Optional: refine the effect with a Solstice model"}),
                "clip": ("CLIP", {"tooltip": "Optional, with model: the text encoder"}),
                "prompt": ("STRING", {"default": "", "multiline": True,
                                      "tooltip": "With model: the sprite's prompt; the effect phrase is added"}),
                "refine": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 0.9, "step": 0.05,
                                     "tooltip": "With model and an effect: the t the ring around the body is redrawn "
                                     "from (0.5 keeps the procedural layout, 0.7 freer flames and smoke; 0 = off)"}),
                "steps": (req["steps"][0], {**req["steps"][1]}),
                "guidance": req["guidance"],
            },
        }

    def tiers(self, image, tiers, effect, seed, mask=None, scope="body", tolerance=45.0, greys="auto",
              protect_outline=True, protect_eyes=True, ramp=-1.0, effect_size=2, include_base=False, sheet_scale=4,
              sheet_labels=True, model=None, clip=None, prompt="", refine=0.5, steps=0, guidance=4.0):
        specs = T.parse_tiers(tiers)
        labels = [name for name, _ in specs]
        kw = dict(scope=scope, tolerance=tolerance, greys=greys, outline_l=0.3 if protect_outline else 0.0,
                  eye_px=6 if protect_eyes else 0)
        refining = effect != "none" and refine > 0 and model is not None and clip is not None
        rows, turned = [], []
        for sprite in _sprites(image, mask):
            info = T.analyse(sprite, **kw)
            row = [T.effect(sprite, effect, T.TIERS["gold"], seed, effect_size)] if include_base else []
            row_labels = (["base"] if include_base else []) + labels
            sel = (info["body"] | info["tint"]).float()
            turned += [torch.zeros_like(sel)] * len(row) + [sel] * len(specs)
            bodies = [sprite] if include_base else []
            for _, spec in specs:
                out = T.recolour(sprite, spec, info, ramp=None if ramp < 0 else ramp)
                bodies.append(out)
                row.append(T.effect(out, effect, spec, seed, effect_size))
            if refining:
                row = refine_row(model, clip, prompt, row, bodies, row_labels, effect, refine, seed, steps, guidance)
            rows.append(row)
        if include_base:
            labels = ["base"] + labels
        batch = torch.stack([torch.as_tensor(a) for r in rows for a in r]).float() / 255
        sh = torch.from_numpy(sheet(rows, labels, sheet_scale, show_labels=sheet_labels).copy()).float()[None] / 255
        return batch, 1 - batch[..., 3], sh, ", ".join(labels), torch.stack(turned)


def refine_row(model, clip, prompt, row, bodies, labels, kind, strength, seed, steps, guidance):
    """refine(), with every body pixel put back exactly."""
    out = refine(model, clip, prompt, row, bodies, labels, kind, strength, seed, steps, guidance)
    fixed = []
    for o, b in zip(out, bodies):
        b = torch.as_tensor(b)
        body = (b[..., 3] >= 128)[..., None]
        fixed.append(torch.where(body, b, torch.as_tensor(o)))
    return fixed
