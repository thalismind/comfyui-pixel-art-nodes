"""Heads: small modules that sit on a frozen Solstice model and draw at a larger size (Pixel Art Head Loader).

A head file is a safetensors file with the head's own weights (no trunk) whose metadata names its kind in
``model_kind`` (the release tooling writes ``head64`` for the 64 px head, ``head16`` for the 16 px head). ``KINDS`` maps each kind to its class, so a
new head (another size, another design) is one more entry here, not a new loader node. A newer file of a known kind
(the same architecture, retrained) loads as it is: the width and block count come from its tensors.

The 64 px head and its cascade are ported from the head's repository (ThalisAI/solstice-62m-head64-experimental:
head64.py and cascade64.py). The sampler, the anchor and the colour clean-ups keep the reference's arithmetic, so the
cascade draws the same pixels as ``cascade64.py`` for the same seed and conditioning.

The 16 px head (ThalisAI/solstice-62m-head16: head16.py) is the downward counterpart: it draws native
16x16 sprites from the prompt (``sample16``), sampled freely from noise with no 32 px anchor.
"""

import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file

from .solstice import ConvResBlock, PhaseConv, sinusoidal

# The built-in head: downloaded through huggingface_hub at a pinned revision. File and revision are node inputs, so a
# newer head published under the same name loads by changing the revision.
HUB_REPO = "ThalisAI/solstice-62m-head64-experimental"
HUB_FILE = "head64.safetensors"
# experimental-3, for the d62-1224 (1.0) Regular model.
HUB_REVISION = "a6c7ad382c9a1f0fdd7cd4d30b6d962e79ea0d2a"
# experimental-2, for the d62-1211 model: the default until experimental-3, so workflows saved before then hold it.
HUB_REVISION_1211 = "8517c81b55fb439ca80a037bbb50ac3d8dca2534"

# The built-in 16 px head, pinned the same way.
HUB16_REPO = "ThalisAI/solstice-62m-head16"
HUB16_FILE = "head16.safetensors"
# Version 1.0, for the d62-1224 model. The d62-1211 beta head is revision 798d65dda7c91942fca9f3c4ce670f232af85faf.
HUB16_REVISION = "c14cfc088acf090a55c8e6d2a2c740857e0dbede"
# The second 16 px head in the same repository, trained on sprites drawn at 16 px (Pixel Art Atlas).
HUB16_ATLAS_FILE = "head16-atlas.safetensors"
HUB16_ATLAS_REVISION = "579219a21aa7ca659baf28dc25363121b8487dc5"
# Earlier pins of the first 16 px head, from before the Atlas head was there.
HUB16_EARLIER = ("47e1780873d93d60920c0a75b21c838a41e008ca", "798d65dda7c91942fca9f3c4ce670f232af85faf")


class Head64(nn.Module):
    """The 64 px head for Solstice 62M: new layers around the frozen 32 px model (head64.py).

    The frozen model sees the noisy 64 px image box-reduced 2x: the 2x2 mean of x_t = (1 - t) x0 + t eps, scaled by
    2 / (2 - t), is a valid 32 px x_t' at t' = t / (2 - t). A 64 px conv stem (image + self-conditioning input) adds its
    stride-2 reduction to the model's stem; the model's last 32 px features go up, fuse with the 64 px stem features and
    pass conv blocks to the output. The head predicts x0 as nearest-2x of the model's own 32 px x0 plus its correction,
    and returns a velocity like the base model: (x_t - x0) / max(t, 0.05).
    """

    factor = 2
    size = 64
    label = "64 px"

    def __init__(self, trunk, width=128, blocks=4):
        super().__init__()
        self.trunk = trunk.requires_grad_(False)
        cd, st = trunk.time_mlp[-1].out_features, trunk.stem_conv.out_channels
        self.t_mlp = nn.Sequential(nn.Linear(256, cd), nn.SiLU(), nn.Linear(cd, cd))
        self.stem = nn.Conv2d(8, width, 3, padding=1)
        self.enc = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.down = nn.Conv2d(width, st, 2, stride=2)
        self.up = PhaseConv(st, width, False)
        self.fuse = nn.Conv2d(2 * width, width, 1)
        self.dec = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.norm = nn.GroupNorm(8, width)
        self.out = nn.Conv2d(width, 4, 3, padding=1)

    @classmethod
    def check_trunk(cls, trunk):
        if not getattr(trunk, "self_cond", False) or getattr(trunk, "pred", None) != "x0" or trunk.ada_rank:
            raise ValueError(f"The {cls.label} head needs a self-conditioning x0 Solstice model (Regular)")

    @classmethod
    def build(cls, trunk, state):
        """A head for `trunk` with the width and block count of `state` (the head's own weights)."""
        cls.check_trunk(trunk)
        if "stem.weight" not in state:
            raise ValueError(f"Not a {cls.label} head: no stem.weight")
        width = state["stem.weight"].shape[0]
        blocks = len({k.split(".")[1] for k in state if k.startswith("enc.")})
        head = cls(trunk, width, blocks)
        try:
            res = head.load_state_dict(state, strict=False)
        except RuntimeError as e:   # tensor shapes that do not fit this kind (e.g. a head file labelled as another)
            raise ValueError(f"The head's tensors do not fit a {cls.label} head for this model: {str(e)[:200]}") from e
        missing = [k for k in res.missing_keys if not k.startswith("trunk.")]
        if res.unexpected_keys or missing:
            raise ValueError(
                f"The head does not match a width {width}, {blocks}-block {cls.label} head for this model "
                f"(missing {missing[:3]}, unexpected {res.unexpected_keys[:3]})"
            )
        return head

    def forward(self, x, t, pool, tokens, mask, sc=None):
        T, b = self.trunk, x.shape[0]
        sc = torch.zeros_like(x) if sc is None else sc.to(x.dtype)
        tf = t.float()
        t2 = tf / (2 - tf)
        k = (2 / (2 - tf)).to(x.dtype)[:, None, None, None]
        x32, sc32 = F.avg_pool2d(x, 2) * k, F.avg_pool2d(sc, 2)
        mask = mask.clone()
        mask[:, 0] = True
        cond = T.time_mlp(sinusoidal(t2).to(x.dtype))
        if T.pool_dim:
            cond = cond + T.pool_mlp(T.pool_norm(pool))
        cond_h = cond + self.t_mlp(sinusoidal(t).to(x.dtype))
        tok = T.text_norm(tokens)
        ctx_o, ctx_i = T.text_proj_outer(tok), T.text_proj_inner(tok)
        a = self.stem(torch.cat([x, sc], 1))
        for blk in self.enc:
            a = blk(a, cond_h)
        h = T.stem_conv(torch.cat([x32, sc32], 1)) + self.down(a)
        for blk in T.stem_blocks:
            h = blk(h, cond)
        skip_32 = h
        z = T.down_32(h).flatten(2).transpose(1, 2)
        for blk in T.outer_encoder:
            z = blk(z, cond, T.rope_16, ctx_o, mask, None)
        skip_16 = z.transpose(1, 2).reshape(b, T.outer_dim, 16, 16)
        z = T.down_16(skip_16).flatten(2).transpose(1, 2)
        for loop in range(T.core_loops):
            cl = cond if T.loop_emb is None else cond + T.loop_emb.weight[loop]
            for blk in T.bottleneck:
                z = blk(z, cl, T.rope_8, ctx_i, mask, None)
        h = T.up_16(z.transpose(1, 2).reshape(b, T.core_dim, 8, 8))
        z = T.fuse_16(torch.cat([h, skip_16], 1)).flatten(2).transpose(1, 2)
        for loop in range(T.dec_loops):
            cdl = cond if T.dec_loop_emb is None else cond + T.dec_loop_emb.weight[loop]
            for blk in T.outer_decoder:
                z = blk(z, cdl, T.rope_16, ctx_o, mask, None)
        h = T.up_32(z.transpose(1, 2).reshape(b, T.outer_dim, 16, 16))
        h = T.fuse_32(torch.cat([h, skip_32], 1))
        if len(T.pix_blocks):
            z = h.flatten(2).transpose(1, 2)
            ctx_p = T.text_proj_pix(tok)
            for blk in T.pix_blocks:
                z = blk(z, cond, T.rope_32, ctx_p, mask)
            h = z.transpose(1, 2).reshape(b, -1, 32, 32)
        for blk in T.out_blocks:
            h = blk(h, cond)
        x0_32 = T.out_conv(F.silu(T.out_norm(h)))
        u = self.fuse(torch.cat([self.up(h), a], 1))
        for blk in self.dec:
            u = blk(u, cond_h)
        x0 = F.interpolate(x0_32, scale_factor=2, mode="nearest") + self.out(F.silu(self.norm(u)))
        return (x - x0) / t.float().clamp(min=0.05).to(x0.dtype)[:, None, None, None]


def block_noise(shape16, device=None, generator=None, dtype=torch.float32):
    """z [B, C, 2h, 2w] for a 16 px shape [B, C, h, w]: iid N(0, 1) minus its 2x2 block mean (head16.block_noise)."""
    b, c, h, w = shape16
    n = torch.randn((b, c, 2 * h, 2 * w), device=device, generator=generator, dtype=dtype)
    return n - F.interpolate(F.avg_pool2d(n, 2), scale_factor=2, mode="nearest")


def lift(x16, t, z):
    """Noisy 16 px x_t -> (noisy 32 px state, t'): the rectified-flow state of nearest-2x(x0) at t' = 2t / (1 + t)."""
    tf = t.float()[:, None, None, None]
    x = F.interpolate(x16.float(), scale_factor=2, mode="nearest") / 2 + tf * z.float()
    return (x * 2 / (1 + tf)), 2 * t.float() / (1 + t.float())


class Head16(Head64):
    """The 16 px head for Solstice 62M: new 16 px layers around the frozen 32 px model (head16.py).

    The noisy 16 px image is lifted to a valid noisy 32 px image (``lift``, with block noise z fixed per sprite), so the
    frozen model runs unchanged at t'. A 16 px conv stem (image + self-conditioning input) adds its up-convolution to
    the model's 32 px stem; the model's last 32 px features come down (2x2 stride-2 conv), fuse with the 16 px stem
    features and pass conv blocks to the output. The head predicts x0 as the 2x2 mean of the model's own 32 px x0 plus
    its correction, and returns a velocity like the base model: (x_t - x0) / max(t, 0.05).
    """

    factor = 0.5
    size = 16
    label = "16 px"

    def __init__(self, trunk, width=128, blocks=4):
        nn.Module.__init__(self)
        self.trunk = trunk.requires_grad_(False)
        cd, st = trunk.time_mlp[-1].out_features, trunk.stem_conv.out_channels
        self.t_mlp = nn.Sequential(nn.Linear(256, cd), nn.SiLU(), nn.Linear(cd, cd))
        self.stem = nn.Conv2d(8, width, 3, padding=1)
        self.enc = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.up = PhaseConv(width, st, False)        # 16 -> 32 px, added to the model's stem
        self.down = nn.Conv2d(st, width, 2, stride=2)  # the model's last 32 px features -> 16 px
        self.fuse = nn.Conv2d(2 * width, width, 1)
        self.dec = nn.ModuleList([ConvResBlock(width, cd) for _ in range(blocks)])
        self.norm = nn.GroupNorm(8, width)
        self.out = nn.Conv2d(width, 4, 3, padding=1)

    def forward(self, x, t, pool, tokens, mask, sc=None, z=None):
        T, b = self.trunk, x.shape[0]
        sc = torch.zeros_like(x) if sc is None else sc.to(x.dtype)
        z = block_noise(x.shape, x.device) if z is None else z
        x32, t2 = lift(x, t, z)
        x32 = x32.to(x.dtype)
        sc32 = F.interpolate(sc, scale_factor=2, mode="nearest")
        mask = mask.clone()
        mask[:, 0] = True
        cond = T.time_mlp(sinusoidal(t2).to(x.dtype))
        if T.pool_dim:
            cond = cond + T.pool_mlp(T.pool_norm(pool))
        cond_h = cond + self.t_mlp(sinusoidal(t).to(x.dtype))
        tok = T.text_norm(tokens)
        ctx_o, ctx_i = T.text_proj_outer(tok), T.text_proj_inner(tok)
        a = self.stem(torch.cat([x, sc], 1))
        for blk in self.enc:
            a = blk(a, cond_h)
        h = T.stem_conv(torch.cat([x32, sc32], 1)) + self.up(a)
        for blk in T.stem_blocks:
            h = blk(h, cond)
        skip_32 = h
        q = T.down_32(h).flatten(2).transpose(1, 2)
        for blk in T.outer_encoder:
            q = blk(q, cond, T.rope_16, ctx_o, mask, None)
        skip_16 = q.transpose(1, 2).reshape(b, T.outer_dim, 16, 16)
        q = T.down_16(skip_16).flatten(2).transpose(1, 2)
        for loop in range(T.core_loops):
            cl = cond if T.loop_emb is None else cond + T.loop_emb.weight[loop]
            for blk in T.bottleneck:
                q = blk(q, cl, T.rope_8, ctx_i, mask, None)
        h = T.up_16(q.transpose(1, 2).reshape(b, T.core_dim, 8, 8))
        q = T.fuse_16(torch.cat([h, skip_16], 1)).flatten(2).transpose(1, 2)
        for loop in range(T.dec_loops):
            cdl = cond if T.dec_loop_emb is None else cond + T.dec_loop_emb.weight[loop]
            for blk in T.outer_decoder:
                q = blk(q, cdl, T.rope_16, ctx_o, mask, None)
        h = T.up_32(q.transpose(1, 2).reshape(b, T.outer_dim, 16, 16))
        h = T.fuse_32(torch.cat([h, skip_32], 1))
        if len(T.pix_blocks):
            q = h.flatten(2).transpose(1, 2)
            ctx_p = T.text_proj_pix(tok)
            for blk in T.pix_blocks:
                q = blk(q, cond, T.rope_32, ctx_p, mask)
            h = q.transpose(1, 2).reshape(b, -1, 32, 32)
        for blk in T.out_blocks:
            h = blk(h, cond)
        x0_32 = T.out_conv(F.silu(T.out_norm(h)))
        u = self.fuse(torch.cat([self.down(h), a], 1))
        for blk in self.dec:
            u = blk(u, cond_h)
        x0 = F.avg_pool2d(x0_32, 2) + self.out(F.silu(self.norm(u)))
        return (x - x0) / t.float().clamp(min=0.05).to(x0.dtype)[:, None, None, None]


# model_kind -> head class. Add new kinds here.
KINDS = {"head64": Head64, "head16": Head16}


def read_metadata(path):
    with safe_open(str(path), framework="pt", device="cpu") as f:
        return f.metadata() or {}


def head_kind(path):
    """(kind, metadata) of a head file; a clear error for anything that is not a known head."""
    meta = read_metadata(path)
    kind = str(meta.get("model_kind", ""))
    if not kind.startswith("head"):
        detail = f"model_kind {kind!r}" if kind else "no model_kind in its metadata"
        raise ValueError(f"{Path(path).name} is not a Solstice head ({detail}). Pick a head file, not a checkpoint "
                         "or LoRA.")
    if kind not in KINDS:
        raise ValueError(f"{Path(path).name} is a {kind!r} head, which this version of the node pack does not know "
                         f"(known: {', '.join(sorted(KINDS))}). Update the node pack.")
    return kind, meta


def head_release(meta):
    """The Solstice release a head was trained on (from modelspec.architecture, e.g. solstice-d62-1224/head64)."""
    arch = str(meta.get("modelspec.architecture", ""))
    m = re.match(r"solstice-([^/]+)/", arch)
    return m.group(1) if m else None


def head_size(meta, kind):
    return int(meta.get("output_size", KINDS[kind].size))


def load_head(trunk, path, trunk_meta=None):
    """The head module for `trunk` from `path` (its kind from the metadata), on the trunk's device, in eval mode."""
    kind, meta = head_kind(path)
    release, base = head_release(meta), (trunk_meta or {}).get("checkpoint")
    if release and base and release != base:
        raise ValueError(f"{Path(path).name} was trained on Solstice {release}; this model is {base}. Load the "
                         f"{release} Regular model.")
    device = next(trunk.parameters()).device
    head = KINDS[kind].build(trunk, load_file(str(path)))
    return head.to(device).eval().requires_grad_(False), kind, meta


# ---------------------------------------------------------------- cascade (cascade64.py)

def heun(fn, x, cond, unc, cfg, steps=30, anchor=None, anchor_until=0.25, factor=2, autocast=False,
         callback=None, interrupt=lambda: None):
    """Solstice's teacher sampler (Heun, guidance for t <= 0.75, self-conditioning) for fn(x, t, pool, tokens, mask,
    sc), as cascade64.heun. anchor [B,4,h,w]: while t >= anchor_until, the factor x factor mean of the clean-sprite
    estimate is replaced by the anchor. callback(i, x) after each step; interrupt() before each evaluation."""
    st = {"sc": torch.zeros_like(x)}

    def vel(x, t):
        interrupt()
        tt = torch.full((len(x),), t, device=x.device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=autocast):
            if t > 0.75 + 1e-5:
                v = fn(x, tt, cond[2], cond[0], cond[1], sc=st["sc"]).float()
            else:
                c, u = fn(torch.cat([x, x]), torch.cat([tt, tt]), torch.cat([cond[2], unc[2]]),
                          torch.cat([cond[0], unc[0]]), torch.cat([cond[1], unc[1]]),
                          sc=torch.cat([st["sc"]] * 2)).float().chunk(2)
                v = u + cfg * (c - u)
        if anchor is not None and t >= anchor_until:
            x0 = x - t * v
            x0 = x0 + F.interpolate(anchor - F.avg_pool2d(x0, factor), scale_factor=factor, mode="nearest")
            v = (x - x0) / max(t, 1e-4)
        st["sc"] = (x - t * v).clamp(-1, 1)
        return v

    ts = torch.linspace(1, 0, steps + 1).tolist()
    for i, (t0, t1) in enumerate(zip(ts, ts[1:])):
        v = vel(x, t0)
        if i < steps - 1:
            v = 0.5 * (v + vel(x + (t1 - t0) * v, t1))
        x = x + (t1 - t0) * v
        if callback:
            callback(i + 1, x)
    return x


def to_x0(rgba, device):
    """RGBA uint8 [B,H,W,4] -> model space: RGB in [-1, 1] (0 under transparency), alpha -1 / +1."""
    a = torch.from_numpy(rgba).to(device).float()
    opaque = (a[..., 3:4] > 127).float()
    return torch.cat([(a[..., :3] / 127.5 - 1) * opaque, opaque * 2 - 1], -1).permute(0, 3, 1, 2).contiguous()


def to_u8(x):
    """model space [B,4,H,W] -> RGBA uint8 [B,H,W,4] with binary alpha."""
    x = x.float().clamp(-1, 1).cpu()
    rgb = ((x[:, :3] + 1) * 127.5).round().clamp(0, 255)
    op = x[:, 3] > 0
    return torch.cat([rgb * op[:, None], op[:, None].float() * 255], 1).permute(0, 2, 3, 1).to(torch.uint8).numpy()


LUM = np.array([0.299, 0.587, 0.114])


def merge_near(image, radius=8.0):
    """Merge near-duplicate colours (greedy by use: the most used colour represents every colour within `radius`)."""
    out = np.array(image, copy=True)
    opaque = out[..., 3] > 0
    colours, inverse, counts = np.unique(out[opaque][:, :3], axis=0, return_inverse=True, return_counts=True)
    if len(colours) < 2:
        return out
    c = colours.astype(np.float64)
    reps, assign = [], np.arange(len(c))
    for k in np.argsort(-counts, kind="stable"):
        if reps:
            d = np.sqrt(((c[reps] - c[k]) ** 2).sum(1))
            j = int(d.argmin())
            if d[j] <= radius:
                assign[k] = reps[j]
                continue
        reps.append(k)
    out[opaque, :3] = colours[assign[inverse.ravel()]]
    return out


def sprite_palette(rgba32, keep_ratio=12 / 29, merge_dist=40.0, dark=70.0):
    """The cleaned palette of a 32 px sprite: near-duplicates merged (radius 8, widened until <= 255 colours), then
    rare fill colours folded into the nearest common one unless no common colour is within merge_dist per channel;
    outline colours (luminance < dark) are kept as they are."""
    r = 8.0
    while True:  # bounded: r grows by 4 each pass and the loop ends once r > 40
        m = merge_near(rgba32, r)
        if len(np.unique(m[..., :3][m[..., 3] > 127], axis=0)) <= 255 or r > 40:
            break
        r += 4
    colours, counts = np.unique(m[..., :3][m[..., 3] > 127], axis=0, return_counts=True)
    if not len(colours):
        return colours
    c = colours.astype(np.float64)
    fill = c @ LUM >= dark
    k_keep = max(3, int(np.round(fill.sum() * keep_ratio)))
    order = np.argsort(-np.where(fill, counts, -1), kind="stable")
    rank = np.empty(len(c), int)
    rank[order] = np.arange(len(c))
    cheb = np.abs(c[:, None] - c[None]).max(-1)
    higher = (rank[None, :] < rank[:, None]) & fill[None, :]
    far = np.where(higher, cheb, 1e9).min(1) > merge_dist
    keep = fill & ((rank < k_keep) | far)
    if not keep.any():
        return colours
    target = np.where(fill, np.where(keep[None, :], cheb, 1e9).argmin(1), np.arange(len(c)))
    return np.unique(colours[target], axis=0)


def despeckle(rgba, need=3):
    """A lone opaque pixel (its colour unlike all 4 neighbours) takes the colour that >= `need` of its 4 neighbours
    share; edges and transparency count as non-matching neighbours."""
    x = rgba.astype(np.int64)
    key = (x[..., 0] << 16) | (x[..., 1] << 8) | x[..., 2]
    key[x[..., 3] < 128] = -1
    p = np.pad(key, 1, constant_values=-1)
    nb = np.stack([p[:-2, 1:-1], p[2:, 1:-1], p[1:-1, :-2], p[1:-1, 2:]])
    lone = (key >= 0) & (nb != key[None]).all(0)
    votes = np.stack([(nb == nb[i:i + 1]).sum(0) for i in range(4)])
    best = np.take_along_axis(nb, votes.argmax(0)[None], 0)[0]
    fix = lone & (votes.max(0) >= need) & (best >= 0)
    out = rgba.copy()
    out[fix, 0], out[fix, 1], out[fix, 2] = (best[fix] >> 16) & 255, (best[fix] >> 8) & 255, best[fix] & 255
    return out


def clean_merge(rgba):
    """The default clean-up: merge colours within radius 8, then despeckle."""
    return despeckle(merge_near(rgba, 8.0))


def snap(rgba, palette):
    out = rgba.copy()
    op = rgba[..., 3] > 127
    if len(palette) and op.any():
        px = rgba[..., :3][op].astype(int)
        out[..., :3][op] = palette[((px[:, None, :] - palette[None].astype(int)) ** 2).sum(-1).argmin(1)]
    return out


SNAP_MODES = ("merge", "palette", "none")


def clean_up(raw, s32, mode="merge"):
    """cascade64.py --snap: merge (radius 8 merge + despeckle, the default), palette (the experimental-1 snap to the
    32 px sprite's cleaned palette) or none (the raw output)."""
    if mode not in SNAP_MODES:
        raise ValueError(f"snap must be one of {', '.join(SNAP_MODES)}, got {mode!r}")
    return raw if mode == "none" else snap(raw, sprite_palette(s32)) if mode == "palette" else clean_merge(raw)


def cascade(trunk_fn, head_fn, cond, unc, seed, device, guidance32=4.0, guidance=3.0, steps=30, anchor_until=0.25,
            factor=2, init32=None, snap_mode="merge", autocast=False, callback=None, interrupt=lambda: None):
    """One sprite, as cascade64.main: (final uint8 RGBA [S,S,4], raw [S,S,4], 32 px sprite [32,32,4]).

    The 32 px stage starts from the factor x factor mean of this seed's large noise times `factor` (skipped when
    init32, a uint8 RGBA [32,32,4], is given); the head stage starts from the large noise, anchored to the 32 px sprite
    while t >= anchor_until; then the colour clean-up `snap_mode` (clean_up).
    callback(stage, i, x) after each step of each stage (stage 0: 32 px, 1: head)."""
    size = 32 * factor
    noise = torch.randn((1, 4, size, size), generator=torch.Generator(device=device).manual_seed(seed), device=device)
    if init32 is None:
        x32 = heun(trunk_fn, F.avg_pool2d(noise, factor) * factor, cond, unc, guidance32, steps, autocast=autocast,
                   callback=callback and (lambda i, x: callback(0, i, x)), interrupt=interrupt)
        s32 = to_u8(x32)[0]
    else:
        s32 = init32
    x = heun(head_fn, noise.clone(), cond, unc, guidance, steps, anchor=to_x0(s32[None], device),
             anchor_until=anchor_until, factor=factor, autocast=autocast,
             callback=callback and (lambda i, x: callback(1, i, x)), interrupt=interrupt)
    raw = to_u8(x)[0]
    return clean_up(raw, s32, snap_mode), raw, s32


# ---------------------------------------------------------------- 16 px (head16.py, eval16.py)

def noise16(seed, device):
    """This seed's starting noise, as the head's evaluation draws it: (eps16 [1,4,16,16], z [1,4,32,32], eps32), where
    eps32 = nearest-2x(eps16) / 2 + z is the base model's own 32 px starting noise for the same state."""
    g = torch.Generator(device=device).manual_seed(seed)
    e16 = torch.randn((1, 4, 16, 16), generator=g, device=device)
    z = block_noise((1, 4, 16, 16), device, g)
    return e16, z, F.interpolate(e16, scale_factor=2, mode="nearest") / 2 + z


def sample16(trunk_fn, head, cond, unc, seed, device, guidance=4.0, steps=30, merge=True, guidance_32=None,
             autocast=False, callback=None, interrupt=lambda: None):
    """One 16 px sprite: (final uint8 RGBA [16,16,4], raw [16,16,4], 32 px sprite [32,32,4] or None).

    The head samples freely from this seed's 16 px noise (Heun, guidance for t <= 0.75, self-conditioning) with z fixed,
    then the colour merge (radius 8, no despeckle: single pixels matter at 16 px) unless merge is off. guidance_32: also
    draw the base model's 32 px sprite from the same 32 px starting state, for comparison (a related sprite, not the
    same design). callback(stage, i, x) after each step (stage 0: 32 px, 1: head)."""
    e16, z, e32 = noise16(seed, device)
    s32 = None
    if guidance_32 is not None:
        s32 = to_u8(heun(trunk_fn, e32, cond, unc, guidance_32, steps, autocast=autocast,
                         callback=callback and (lambda i, x: callback(0, i, x)), interrupt=interrupt))[0]

    def head_fn(x, t, pool, tokens, mask, sc=None):
        return head(x, t, pool, tokens, mask, sc=sc, z=z if len(x) == len(z) else torch.cat([z] * (len(x) // len(z))))

    x = heun(head_fn, e16, cond, unc, guidance, steps, autocast=autocast,
             callback=callback and (lambda i, x: callback(1, i, x)), interrupt=interrupt)
    raw = to_u8(x)[0]
    return (merge_near(raw, 8.0) if merge else raw), raw, s32
