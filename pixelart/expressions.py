"""Expression sheets: one character in several facial expressions (neutral, happy, sad, angry, surprised, scared,
laughing, sleepy) with its body, hair, outfit and palette kept pixel for pixel; only the face changes.

The neutral sprite is drawn first (or given). Then:

1. Face mask (DiffEdit, as Pixel Art Item Mask): the neutral sprite is noised to t in {0.4, 0.5, 0.6} (8 draws each)
   and the model's x0 estimates under the neutral prompt and under each expression prompt are compared; the per-pixel
   maximum over the expressions' maps, thresholded at 0.35, despeckled, grown 1 px and cut to the silhouette and to
   the top of the sprite (75 % of its height for portrait busts, 40 % for full-body sprites), is the face: eyes,
   brows and mouth with a pixel of skin around them. Hair, helmet, beard edges, ears and clothing stay out.
2. Each expression is drawn (method `reference`, the default) from the same seed's noise with the expression's words
   in the prompt and reference attention to the neutral sprite at every t (turnaround.reference_call, window 1.0),
   so the face keeps the neutral face's features (eye colour, beard, a robot's visor) and the pose is held.
3. Each drawing is pasted on the neutral sprite inside the face mask and snapped to the neutral sprite's own colours.

`inpaint` redraws the face mask from scratch (RePaint, strength 1): the strongest faces, but each is a new face, so
features can drift (eye colour, moustache), the neutral cell included. `flowedit` edits the face by the difference
of the expression and neutral prompts (guidance at least 7, n_max 0.9), de-boiled: clean, but weak for sleepy and
scared.

Research (2026-12-15; Solstice d62-1211 Regular, 30 Heun steps, CFG 4, the portrait LoRA at 1.0, 8 subjects x 2
seeds, by eye): reference + paste with the face-part words below gave the best portrait sets, nearly every row
8 distinguishable faces on the neutral sprite's own head. On full-body 32 px sprites (a 4-6 px face) only neutral,
angry, surprised and eyes closed (sleepy, laughing) read, and only when the face is visible.

PyTorch only: reference attention changes the self-attention inputs, which the ONNX graphs cannot take.
"""

import re

import numpy as np
import torch

from . import edit as fedit
from . import equip
from . import idle
from . import turnaround as ta
from .sampling import NATIVE, sample

EXPRESSIONS = ("neutral", "happy", "sad", "angry", "surprised", "scared", "laughing", "sleepy")
METHODS = ("reference", "inpaint", "flowedit")
PLACEHOLDER = "<expression>"
# The words that go into the prompt: the expression plus the face parts that show it at 32 px. The portrait LoRA
# learned neutral, smiling, sad, angry, surprised, scared and laughing; sleepy is not in it, hence "eyes closed".
WORDS = {
    "neutral": "neutral",
    "happy": "smiling, happy",
    "sad": "sad, frowning, teary eyes",
    "angry": "angry, frowning, furrowed brows, gritted teeth",
    "surprised": "surprised, wide eyes, open mouth",
    "scared": "scared, wide eyes, worried, open mouth",
    "laughing": "laughing, eyes closed, wide open mouth",
    "sleepy": "sleepy, eyes closed",
}
FACE_THRESHOLD = 0.35
HEAD_PORTRAIT, HEAD_SPRITE = 0.75, 0.4
DRAWS = 8                 # DiffEdit noise draws per t
FLOWEDIT_GUIDANCE = 7.0   # flowedit's floor: weaker guidance barely changes a face
FLOWEDIT_SEED_OFFSET = 77
_VIEW = re.compile(r",\s*(?:front|side|back|three-quarter|three quarter)\s+view\b", re.IGNORECASE)
_PORTRAIT = re.compile(r"\bportrait\b", re.IGNORECASE)


def table_text(words=None):
    """The word table as the node's text: one 'expression: words' line each."""
    return "\n".join(f"{k}: {v}" for k, v in (words or WORDS).items())


def parse_table(text):
    """'happy: smiling, happy' lines (blank lines and # comments skipped) -> {expression: words}."""
    out = {}
    for line in (text or "").splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        name, sep, words = line.partition(":")
        name = " ".join(name.strip().lower().split())
        if not sep or not name or not words.strip():
            raise ValueError(f"expression words take 'expression: words' lines, got {line!r}")
        out[name] = words.strip()
    return out


def parse_expressions(text):
    """Comma list -> expression names in the given order, lowercased, duplicates dropped."""
    out = []
    for part in (text or "").split(","):
        name = " ".join(part.strip().lower().split())
        if name and name not in out:
            out.append(name)
    if not out:
        raise ValueError("expressions needs at least one expression")
    return out


def parse_rerolls(text, expressions):
    """'sad: 1, sleepy: 2' -> {'sad': 1, 'sleepy': 2}: those expressions are drawn from seed + n."""
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        name, sep, value = part.partition(":")
        name = " ".join(name.strip().lower().split())
        if not sep or not name:
            raise ValueError(f"reroll takes 'expression: n' pairs, got {part.strip()!r}")
        if name not in expressions:
            raise ValueError(f"reroll names {name!r}, which is not in expressions")
        try:
            out[name] = int(value)
        except ValueError:
            raise ValueError(f"reroll offset must be a whole number, got {value.strip()!r}") from None
    return out


def words_for(expression, table):
    """The expression's prompt words: the table's, else the name itself (custom expressions: 'winking')."""
    return table.get(expression, WORDS.get(expression, expression))


def expression_prompt(prompt, words):
    """<expression> replaced by the words; without it, the words go before the view tag (', front view, ...') or at
    the end."""
    prompt = prompt.strip()
    if PLACEHOLDER in prompt:
        return re.sub(r"\s*,\s*,", ",", prompt.replace(PLACEHOLDER, words)).strip(" ,")
    m = _VIEW.search(prompt)
    if m:
        return f"{prompt[:m.start()]}, {words}{prompt[m.start():]}"
    base = prompt.rstrip(", ")
    return f"{base}, {words}" if base else words


def head_fraction(prompt, value=0.0):
    """value > 0: itself; 0 (auto): 0.75 for a portrait bust ('portrait' in the prompt), 0.4 for a full-body sprite."""
    if value > 0:
        return float(value)
    return HEAD_PORTRAIT if _PORTRAIT.search(prompt or "") else HEAD_SPRITE


def head_box(base, frac):
    """The top frac of the silhouette's bounding box (at least 4 rows), inside the silhouette grown by 1 px."""
    y0, _x0, y1, _x1 = idle.bbox(base)
    m = np.zeros(base.shape[:2], bool)
    m[y0:y0 + max(4, int(round((y1 - y0 + 1) * frac)))] = True
    return m & idle.dilate(base[..., 3] > 127, 1)


def _rows(condition, idx):
    return tuple(c[idx] for c in condition)


def _cat(encoded):
    """[(cond, uncond)] batch-1 pairs -> one (cond, uncond) batch."""
    cond = tuple(torch.cat([e[0][i] for e in encoded]) for i in range(3))
    uncond = tuple(torch.cat([e[1][i] for e in encoded]) for i in range(3))
    return cond, uncond


@torch.inference_mode()
def face_mask(backend, base, base_x, neutral, cond, uncond, query_rows, guidance, seed, threshold=FACE_THRESHOLD,
              frac=HEAD_SPRITE, draws=DRAWS, interrupt=lambda: None):
    """DiffEdit between the neutral prompt and every row of cond; the maximum over query_rows' maps -> the face mask
    (bool [32, 32]) and that map ([32, 32] float, 1 = the strongest difference)."""
    n = cond[0].shape[0]
    if not query_rows:
        return np.zeros(base.shape[:2], bool), np.zeros(base.shape[:2], np.float32)
    x = base_x.expand(n, -1, -1, -1).contiguous()
    src = tuple(c.expand(n, *c.shape[1:]) for c in neutral)
    m = equip.diffedit(backend, x, src, cond, uncond, guidance, seed, draws, interrupt=interrupt)
    fmap = m[list(query_rows)].amax(0, keepdim=True)
    sil = (base_x[:, 3:] > 0).float().to(fmap.device)
    face = equip.map_to_mask(fmap, threshold, 1, sil, reach=0)[0, 0].bool().cpu().numpy()
    return face & head_box(base, frac), fmap[0, 0].float().cpu().numpy()


def paste(frames, base, face, snap=True):
    """Each frame inside the face mask over the base; optionally every pixel snapped to the base's own colours."""
    out = np.stack([np.where(face[..., None], f, base) for f in frames])
    return idle.snap_to_sprite(out, base) if snap else out


def _groups(names, rerolls):
    """{offset: [row indices]} in first-seen order."""
    out = {}
    for i, name in enumerate(names):
        out.setdefault(rerolls.get(name, 0), []).append(i)
    return out


@torch.inference_mode()
def draw(backend, encode, prompt, expressions, seed, steps, guidance, sampler, *, method="reference", base=None,
         face=None, threshold=FACE_THRESHOLD, head=0.0, snap=True, rerolls=None, table=None, draws=DRAWS,
         scheduler="pixel_art_uniform", interrupt=lambda: None, callback=None, blocks="enc,dec"):
    """Draw an expression sheet. encode(text) -> (cond, uncond) on the backend's device, each (tokens, mask, pool)
    batch 1. base: the neutral sprite, uint8 RGBA [32, 32, 4], or None to draw it from seed with the neutral prompt.
    face: bool [32, 32] (1 = redraw), or None for the DiffEdit face mask.
    Returns a dict: frames (uint8 [N, 32, 32, 4], in the order of expressions), base, face, map (the DiffEdit map,
    or None), prompts ([(expression, prompt)])."""
    if method not in METHODS:
        raise ValueError(f"method must be one of {', '.join(METHODS)}")
    if method == "flowedit" and sampler == "pixel_art_fireflow":
        raise ValueError("FlowEdit has its own fixed update; choose reference or inpaint for FireFlow")
    rerolls = rerolls or {}
    table = {**WORDS, **(table or {})}
    device = backend.device
    names = list(expressions)
    texts = [expression_prompt(prompt, words_for(e, table)) for e in names]
    neutral_text = expression_prompt(prompt, words_for("neutral", table))
    groups = _groups(names, rerolls)
    passes = 1 if method == "reference" else len(groups)
    total = (base is None) * steps + (face is None) + passes * steps
    done = 0

    def progress(offset):
        return (lambda i, x: callback(offset + i, total)) if callback else None

    ncond, nuncond = encode(neutral_text)
    if base is None:
        x = sample(backend, ncond, nuncond, steps, guidance, seed, sampler, progress(0), interrupt, scheduler)
        base = idle.to_rgba(x)[0]
        done = steps
    base = np.asarray(base, np.uint8)
    base_x = idle.to_model(base, device)
    cond, uncond = _cat([encode(t) for t in texts])
    fmap = None
    if face is None:
        query = [i for i, t in enumerate(texts) if t != neutral_text]
        face, fmap = face_mask(backend, base, base_x, ncond, cond, uncond, query, guidance, seed, threshold,
                               head_fraction(prompt, head), draws, interrupt)
        done += 1
        if callback:
            callback(done, total)
    face = np.asarray(face, bool)
    n = len(names)
    raw = [None] * n
    if method == "reference":
        ref_noise = ta.noise(seed + ta.REF_SEED_OFFSET, device)
        call = ta.reference_call(backend, base_x, ncond, ref_noise, (0.0, 1.0), blocks)
        seeds = [seed + rerolls.get(e, 0) for e in names]
        x = sample(backend, cond, uncond, steps, guidance, seed, sampler, progress(done), interrupt, scheduler,
                   shape=(n, 4, 32, 32), call=call, init=lambda _: torch.cat([ta.noise(s, device) for s in seeds]))
        raw = list(idle.to_rgba(x))
    else:
        isampler = NATIVE.get(sampler, "heun")
        for offset, idx in groups.items():
            k = len(idx)
            xin = base_x.expand(k, -1, -1, -1).contiguous()
            c, u = _rows(cond, idx), _rows(uncond, idx)
            if method == "inpaint":
                keep = torch.from_numpy(~face).float().to(device)[None, None]
                x = equip.inpaint(backend, xin, keep, c, u, steps, guidance, seed + offset, isampler, 3, 1.0,
                                  callback=progress(done), interrupt=interrupt)
                frames = list(idle.to_rgba(x))
            else:
                src = tuple(v.expand(k, *v.shape[1:]) for v in ncond)
                x = fedit.sample(backend, xin, c, u, steps, max(guidance, FLOWEDIT_GUIDANCE),
                                 seed + FLOWEDIT_SEED_OFFSET + offset, "flowedit", source=src, n_max=0.9, n_avg=2,
                                 callback=progress(done), interrupt=interrupt)
                frames = [idle.deboil(f, base) for f in idle.to_rgba(x)]
            for i, f in zip(idx, frames):
                raw[i] = f
            done += steps
    frames = paste(raw, base, face, snap)
    return {"frames": frames, "base": base, "face": face, "map": fmap, "prompts": list(zip(names, texts))}
