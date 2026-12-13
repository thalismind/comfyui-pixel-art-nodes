"""Best-of-N reranking of 32 px RGBA sprites.

Scores, each turned into a z-score over the batch and summed (lower total = better):
    structure  model-free metrics folded into one badness: fragments, stray pixels, enclosed holes, off-centre,
               canvas-edge contact, outline coverage and breaks (+ mirror IoU for symmetric subjects)
    self-loss  the model's own denoising loss on the finished sprite for its prompt (x0 MSE at t 0.3 / 0.5 / 0.7,
               two fixed noise draws, no self-conditioning input): lower = more typical. Best on anatomy (hands).
    siglip     SigLIP image-text similarity to "pixel art of <prompt>" (sprite on white, nearest upscale). Best on
               views and object identity. Optional: skipped when the model is not available locally.
    mask IoU   silhouette IoU to a structure guide's mask, when one is connected
In the Solstice research of 2026-12-12 (s10 x 64 per prompt, 128 sprites labelled by eye) structure + SigLIP agreed
best with the eye overall (AUC 0.67), self-loss best on hands (0.97); every score missed the domino dividing line.
Most of the gain is removing the worst ~10%, so keep the score report and make the final pick by eye.
"""

import numpy as np
import torch

N8 = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]
N4 = [(-1, 0), (1, 0), (0, -1), (0, 1)]
LUMA = np.array([0.299, 0.587, 0.114], np.float32)
METRICS = ("auto", "structure", "structure+siglip", "self-loss", "siglip")
SIGLIP_DEFAULT = "google/siglip-so400m-patch14-384"
ANATOMY = ("hand", "finger", "paw", "claw")


def label(mask, eight=True):
    """Connected components of a small bool mask by flood fill. Returns (labels, count)."""
    h, w = mask.shape
    lab = np.zeros((h, w), np.int32)
    nbrs = N8 if eight else N4
    k = 0
    for y0, x0 in zip(*np.nonzero(mask)):
        if lab[y0, x0]:
            continue
        k += 1
        lab[y0, x0] = k
        stack = [(y0, x0)]
        while stack:
            y, x = stack.pop()
            for dy, dx in nbrs:
                yy, xx = y + dy, x + dx
                if 0 <= yy < h and 0 <= xx < w and mask[yy, xx] and not lab[yy, xx]:
                    lab[yy, xx] = k
                    stack.append((yy, xx))
    return lab, k


def _shift(a, dy, dx):
    out = np.zeros_like(a)
    ys, yd = (slice(dy, None), slice(None, -dy or None)) if dy >= 0 else (slice(None, dy), slice(-dy, None))
    xs, xd = (slice(dx, None), slice(None, -dx or None)) if dx >= 0 else (slice(None, dx), slice(-dx, None))
    out[ys, xs] = a[yd, xd]
    return out


def n_colours(x):
    """Distinct 4-bit colours of the opaque pixels."""
    q = (x[..., :3][x[..., 3] > 127] >> 4).astype(np.int32)
    return len(np.unique(q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2])) if len(q) else 0


def outline(x):
    """(coverage, breaks): the share of silhouette edge pixels that are dark against the fill they border, and the
    share of light edge pixels between dark ones (gaps in the outline)."""
    m = x[..., 3] > 127
    if not m.any():
        return 0.0, 0.0
    luma = x[..., :3].astype(np.float32) @ LUMA
    edge = m & ~np.logical_and.reduce([_shift(m, dy, dx) for dy, dx in N4])
    inner = m & ~edge
    ref = np.zeros_like(luma)
    for dy, dx in N4:  # the brightest interior 4-neighbour: the fill an edge pixel borders
        ref = np.maximum(ref, np.where(_shift(inner, dy, dx), _shift(luma, dy, dx), 0))
    dark = edge & (((luma < 0.7 * ref) & (ref > 0)) | (luma < 50))
    n = max(int(edge.sum()), 1)
    count = sum(_shift(dark, dy, dx).astype(np.int32) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx)
    breaks = (edge & ~dark & (count >= 2)).sum() / n
    return float(dark.sum() / n), float(breaks)


def structure_metrics(x):
    """x uint8 [H, W, 4] -> dict of raw metrics (larger = worse unless noted): empty, components, fragment_px,
    stray, holes, off_centre, edge_touch, colours, outline_cov (higher = better), outline_brk, sym_iou (higher =
    more mirror-symmetric about the bbox centre)."""
    h, w = x.shape[:2]
    op = x[..., 3] > 127
    n = int(op.sum())
    out = dict(empty=int(n < 8), components=0, fragment_px=0, stray=0, holes=0, off_centre=0.0, edge_touch=0,
               colours=0, outline_cov=0.0, outline_brk=0.0, sym_iou=0.0, opaque=n)
    if n == 0:
        return out
    lab, k = label(op, True)
    out["components"] = int(k)
    out["fragment_px"] = int(n - np.bincount(lab.ravel())[1:].max())
    p = np.pad(op.astype(np.int32), 1)
    nb = sum(p[1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w] for dy, dx in N8)
    out["stray"] = int((op & (nb <= 1)).sum())
    tl, tk = label(~op, False)
    border = set(np.unique(np.concatenate([tl[0], tl[-1], tl[:, 0], tl[:, -1]]))) - {0}
    out["holes"] = int(sum((tl == i).sum() for i in range(1, tk + 1) if i not in border))
    ys, xs = np.nonzero(op)
    cy, cx = (ys.min() + ys.max()) / 2, (xs.min() + xs.max()) / 2
    out["off_centre"] = float(np.hypot(cy - (h - 1) / 2, cx - (w - 1) / 2))
    out["edge_touch"] = int(ys.min() == 0 or xs.min() == 0 or ys.max() == h - 1 or xs.max() == w - 1)
    out["colours"] = n_colours(x)
    out["outline_cov"], out["outline_brk"] = outline(x)
    j = np.arange(w)
    src = int(xs.min() + xs.max()) - j
    src = np.where((src >= 0) & (src < w), src, j)
    m = op[:, src]
    out["sym_iou"] = float((op & m).sum() / max((op | m).sum(), 1))
    return out


DEFAULT_WEIGHTS = dict(empty=10.0, components=1.0, fragment_px=0.15, stray=0.3, holes=0.05, off_centre=0.1,
                       edge_touch=1.0, outline_cov=-2.0, outline_brk=3.0)


def badness(m, symmetric=False):
    """One structure score from a structure_metrics dict (lower = better); symmetric adds -3 sym_iou."""
    s = 0.0
    for k, v in DEFAULT_WEIGHTS.items():
        s += v * (m[k] - 1 if k == "components" and m[k] > 0 else m[k])
    if symmetric:
        s -= 3.0 * m["sym_iou"]
    return float(s)


def zscores(values):
    v = np.asarray(values, np.float64)
    sd = v.std()
    return (v - v.mean()) / (sd if sd > 1e-12 else 1.0)


def silhouette_iou(x, mask):
    """Alpha IoU of a uint8 RGBA sprite and a bool mask of the same size."""
    a = x[..., 3] > 127
    return float((a & mask).sum() / max((a | mask).sum(), 1))


def to_uint8(image):
    """IMAGE [B, H, W, 4] floats -> uint8 numpy."""
    return (image.float().clamp(0, 1) * 255).round().to(torch.uint8).cpu().numpy()


@torch.inference_mode()
def self_loss(call, x0, ts=(0.3, 0.5, 0.7), seeds=(0, 1)):
    """call(x_t, t) -> v for the batch's prompt; x0 model space [B, 4, 32, 32]. Mean x0 MSE per sprite."""
    out = torch.zeros(x0.shape[0], device=x0.device)
    for s in seeds:
        g = torch.Generator(device=x0.device).manual_seed(10_000 + s)
        eps = torch.randn(x0.shape, generator=g, device=x0.device).to(x0)
        for t in ts:
            xt = (1 - t) * x0 + t * eps
            out += ((xt - t * call(xt, t) - x0) ** 2).flatten(1).mean(1)
    return (out / (len(ts) * len(seeds))).cpu().numpy()


_SIGLIP = {}


def free_siglip():
    _SIGLIP.clear()


def siglip_scores(imgs, prompt, model_name=SIGLIP_DEFAULT, device="cpu", allow_download=False):
    """Cosine similarity of each sprite to "pixel art of <prompt>", or None (with the reason) when SigLIP cannot be
    loaded: transformers missing, or the model not in the local cache and downloads off."""
    try:
        from PIL import Image
        from transformers import AutoModel, AutoProcessor

        key = (model_name, str(device))
        if key not in _SIGLIP:
            dtype = torch.float16 if torch.device(device).type == "cuda" else torch.float32
            proc = AutoProcessor.from_pretrained(model_name, local_files_only=not allow_download)
            try:
                model = AutoModel.from_pretrained(model_name, local_files_only=not allow_download, dtype=dtype)
            except TypeError:  # older transformers kwarg name
                model = AutoModel.from_pretrained(model_name, local_files_only=not allow_download, torch_dtype=dtype)
            _SIGLIP.clear()
            _SIGLIP[key] = (proc, model.to(device).eval(), dtype)
        proc, model, dtype = _SIGLIP[key]
    except (ImportError, OSError, ValueError, RuntimeError) as e:
        return None, f"SigLIP skipped ({type(e).__name__}: {str(e).splitlines()[0][:160]})"
    size = proc.image_processor.size.get("height", 384) if hasattr(proc, "image_processor") else 384
    pil = []
    for x in imgs:
        tile = Image.new("RGBA", x.shape[1::-1], (255, 255, 255, 255))
        tile.alpha_composite(Image.fromarray(x, "RGBA"))
        pil.append(tile.convert("RGB").resize((size, size), Image.NEAREST))

    def feats(o):
        return o if torch.is_tensor(o) else o.pooler_output

    with torch.inference_mode():
        text = proc(text=["pixel art of " + prompt], padding="max_length", return_tensors="pt").to(device)
        te = feats(model.get_text_features(**text)).float()
        te = te / te.norm(dim=-1, keepdim=True)
        out = []
        for i in range(0, len(pil), 32):
            px = proc(images=pil[i : i + 32], return_tensors="pt")["pixel_values"].to(device, dtype)
            ie = feats(model.get_image_features(pixel_values=px)).float()
            out.append((ie / ie.norm(dim=-1, keepdim=True)) @ te.T)
    return torch.cat(out)[:, 0].cpu().numpy(), None


def plan(metric, prompt, have_model):
    """Which terms a metric choice uses: a subset of {"structure", "siglip", "self-loss"}."""
    if metric == "auto":
        terms = {"structure", "siglip"}
        if have_model and any(w in prompt.lower() for w in ANATOMY):
            terms.add("self-loss")
        return terms
    return {"structure+siglip": {"structure", "siglip"}}.get(metric, {metric})


def rank(table, mask_iou=None):
    """table: {term: [N] values, larger = worse}; mask_iou [N] (larger = better) or None. Returns (order best
    first, total score per sprite)."""
    n = len(next(iter(table.values()))) if table else len(mask_iou)
    total = np.zeros(n)
    for values in table.values():
        total += zscores(values)
    if mask_iou is not None:
        total -= zscores(mask_iou)
    return np.argsort(total, kind="stable"), total
