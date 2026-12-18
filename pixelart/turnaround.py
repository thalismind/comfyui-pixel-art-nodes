"""Turnarounds: one character or object in front, side, back and three-quarter views, without training.

The front view is drawn first (or given). Every other view is sampled from the SAME seed with only the prompt's view
words changed, and with reference attention to the front sprite late in sampling: the front is noised to the
current t on its own fixed noise path and run as one extra batch row, and in the 16x16 encoder and decoder
self-attention blocks every view row attends to its own tokens plus the front row's keys and values. The reference
is on only for t <= window_end (0.6), so each view's layout forms from the prompt first and the front then carries
its colours and details in. The left side is an exact horizontal mirror of the right side.

Research (Solstice d62-1211 Regular, Heun 30, guidance 4, 12 subjects x 2 seeds, by eye): same seed alone keeps the
views but drifts in colour and detail (palette overlap with the front 0.72); reference attention at every t copies
the front pose (silhouette IoU with the front 0.96); t <= 0.6 keeps the views (IoU 0.79, as same seed alone) and
the front's colours and details (palette overlap 0.81): the knight's back keeps the red cape and plumed helmet,
the cat its stripes. It does not hold size between views and cannot rescue a view the model will not draw for that
seed; re-roll that view's seed. img2img from the front and the front as the self-conditioning input both copy the
front pose.

PyTorch only: reference attention changes the self-attention inputs, which the ONNX graphs cannot take.
"""

import re
from contextlib import contextmanager

import torch
import torch.nn.functional as F

from . import flare
from .itemset import attention_modules
from .sampling import sample

# Atlas order: front, the two sides, back, three-quarter (left to right).
ORDER = ("front", "left", "right", "back", "three-quarter")
VIEW_WORDS = {
    "front": "front view, facing the viewer",
    "left": "side view, facing left",
    "right": "side view, facing right",
    "back": "back view, facing away",
    "three-quarter": "three-quarter view, facing front-right",
}
ALIASES = {
    "front": "front", "left": "left", "side left": "left", "right": "right", "side right": "right",
    "back": "back", "three-quarter": "three-quarter", "three quarter": "three-quarter", "3/4": "three-quarter",
    "tq": "three-quarter",
}
PLACEHOLDER = "<view>"
REF_SEED_OFFSET = 7919   # the front row's noise path: seed + 7919, as in the research sampler
_VIEW_PHRASE = re.compile(
    r",?\s*\b(?:front|side|back|three-quarter|three quarter)\s+view\b"
    r"(?:\s*,\s*facing\s+(?:the\s+viewer|away|left|right|front-right|front-left|forward))?",
    re.IGNORECASE,
)


def view_prompt(prompt, view):
    """The prompt for one view: <view> replaced by the view words; without it, any view phrase already in the
    prompt ("..., front view, facing the viewer") is dropped and the view words go at the end."""
    words = VIEW_WORDS[view]
    if PLACEHOLDER in prompt:
        return prompt.replace(PLACEHOLDER, words)
    base = _VIEW_PHRASE.sub("", prompt).strip().rstrip(",").strip()
    return f"{base}, {words}" if base else words


def parse_views(text):
    """Comma list of views (aliases: side left, side right, three quarter, 3/4, tq) -> views in atlas order."""
    picked = set()
    for part in text.split(","):
        name = " ".join(part.strip().lower().split())
        if not name:
            continue
        if name not in ALIASES:
            raise ValueError(f"Unknown view {part.strip()!r}; use {', '.join(ORDER)}")
        picked.add(ALIASES[name])
    if not picked:
        raise ValueError("views needs at least one view")
    return [v for v in ORDER if v in picked]


def parse_rerolls(text):
    """"back: 1, right: 2" -> {"back": 1, "right": 2}: those views are drawn from seed + n."""
    out = {}
    for part in (text or "").split(","):
        if not part.strip():
            continue
        name, sep, value = part.partition(":")
        name = " ".join(name.strip().lower().split())
        if not sep or name not in ALIASES:
            raise ValueError(f"reroll takes 'view: n' pairs, got {part.strip()!r}")
        try:
            out[ALIASES[name]] = int(value)
        except ValueError:
            raise ValueError(f"reroll offset must be a whole number, got {value.strip()!r}") from None
    if "front" in out:
        raise ValueError("The front is drawn from seed; change seed to redraw it (or connect a front image)")
    return out


# ---------------------------------------------------------------- reference attention

def _forward(mod, n_target):
    """Rows [0, n_target) attend to their own tokens plus the reference rows' (one row, shared by every target, or
    one per target); the reference rows attend only to themselves."""

    def forward(x, rope):
        b, n, d = x.shape
        q, k, v = mod.qkv(x).view(b, n, 3, mod.heads, mod.hd).permute(2, 0, 3, 1, 4).unbind(0)
        q, k = rope(mod.q_norm(q), mod.k_norm(k))
        nt = n_target
        kr, vr = k[nt:], v[nt:]
        if kr.shape[0] == 1 and nt > 1:
            kr, vr = kr.expand(nt, -1, -1, -1), vr.expand(nt, -1, -1, -1)
        elif kr.shape[0] != nt:
            raise ValueError("reference rows must be 1 or one per target")
        out_t = F.scaled_dot_product_attention(q[:nt], torch.cat([k[:nt], kr], 2), torch.cat([v[:nt], vr], 2))
        out_r = F.scaled_dot_product_attention(q[nt:], k[nt:], v[nt:])
        return mod.proj(torch.cat([out_t, out_r]).transpose(1, 2).reshape(b, n, d))

    return forward


@contextmanager
def reference_attention(model, n_target, blocks="enc,dec"):
    """Patch the blocks' self-attention for one forward whose batch is n_target rows then the reference rows."""
    mods = attention_modules(model, blocks)
    try:
        for mod in mods:
            mod.forward = _forward(mod, n_target)
        yield mods
    finally:
        for mod in mods:
            mod.__dict__.pop("forward", None)


def reference_call(backend, ref_x, ref_cond, ref_noise, window=(0.0, 0.6), blocks="enc,dec"):
    """A `call` for sampling.sample with reference attention to ref_x [1, 4, 32, 32] (model space) for
    window[0] <= t <= window[1]. Inside the window the reference row is ref_x noised to t on ref_noise, with its own
    condition ref_cond (the front prompt, in the conditional and the unconditional pass alike) and the clean ref_x
    as its self-conditioning input; outside it this is backend.call, unpatched."""
    backend = flare.eager(backend, "reference attention")
    if getattr(backend, "cuda_graph", False):
        raise ValueError("Reference attention runs eagerly; use a backend without cuda_graph")
    lo, hi = window

    def call(x, t, condition, guidance, sc=None):
        if not lo - 1e-5 <= t <= hi + 1e-5:
            return backend.call(x, t, condition, guidance, sc)
        n = x.shape[0]
        xr = (1 - t) * ref_x + t * ref_noise
        sc_all = torch.cat([torch.zeros_like(x) if sc is None else sc, ref_x.clamp(-1, 1)])
        c_all = tuple(torch.cat([c, r.to(c.device)]) for c, r in zip(condition, ref_cond))
        with reference_attention(backend.model, n, blocks):
            return backend.call(torch.cat([x, xr]), t, c_all, guidance, sc_all)[:n]

    return call


# ---------------------------------------------------------------- the turnaround

def noise(seed, device):
    """Batch-1 noise for a seed: the pack Sampler's starting noise."""
    return torch.randn((1, 4, 32, 32), generator=torch.Generator(device=device).manual_seed(seed), device=device)


def draw(backend, encode, prompt, views, seed, steps, guidance, sampler, *, window_end=0.6, mirror=True,
         front=None, rerolls=None, ref_seed=None, scheduler="pixel_art_uniform", interrupt=lambda: None,
         callback=None, blocks="enc,dec"):
    """Draw a turnaround. encode(text) -> (cond, uncond) on the backend's device, each (tokens, mask, pool) batch 1.
    front: the front sprite in model space [1, 4, 32, 32], or None to draw it from seed with the front prompt.
    Returns {view: x [1, 4, 32, 32]} for the requested views (plus the drawn right side when only the mirrored left
    was asked for); with mirror, left is the exact horizontal flip of right."""
    rerolls = rerolls or {}
    if mirror and "left" in rerolls:
        raise ValueError("With mirror on, the left side is the flipped right side; reroll right instead")
    device = backend.device
    total = (front is None) * steps + steps
    out = {}

    def progress(offset):
        return (lambda i, x: callback(offset + i, total)) if callback else None

    fcond, funcond = encode(view_prompt(prompt, "front"))
    if front is None:
        front = sample(backend, fcond, funcond, steps, guidance, seed, sampler, progress(0), interrupt, scheduler)
        done = steps
    else:
        front = front.to(device)
        done = 0
    out["front"] = front
    todo = [v for v in views if v != "front"]
    if mirror and "left" in todo:
        todo = [v for v in todo if v != "left"]
        if "right" not in todo:
            todo.insert(0, "right")
        todo = [v for v in ORDER if v in todo]
    if todo:
        encoded = [encode(view_prompt(prompt, v)) for v in todo]
        cond = tuple(torch.cat([e[0][i] for e in encoded]) for i in range(3))
        uncond = tuple(torch.cat([e[1][i] for e in encoded]) for i in range(3))
        seeds = [seed + rerolls.get(v, 0) for v in todo]
        call = None
        if window_end > 0:
            rs = seed + REF_SEED_OFFSET if ref_seed is None else ref_seed
            call = reference_call(backend, front, fcond, noise(rs, device), (0.0, window_end), blocks)
        x = sample(backend, cond, uncond, steps, guidance, seed, sampler, progress(done), interrupt, scheduler,
                   shape=(len(todo), 4, 32, 32), call=call,
                   init=lambda _: torch.cat([noise(s, device) for s in seeds]))
        for i, v in enumerate(todo):
            out[v] = x[i:i + 1]
    if mirror and "left" in views:
        out["left"] = out["right"].flip(3)
    return out

