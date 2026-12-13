"""Tiled sampling for any ComfyUI model (MultiDiffusion).

Every step, the latent is cut into overlapping tiles, the model denoises each tile on its own, and the
predictions are averaged where tiles overlap, so all tiles step together. Works with image latents
(B, C, H, W) and video-style latents (B, C, T, H, W), e.g. Qwen-Image / Krea 2.

For pixel-art image models this sets the grid size: a model that draws N px blocks on a canvas the size
of one tile keeps drawing N px blocks on a bigger canvas, so a bigger canvas gets more sprite pixels.
"""

import torch


def _starts(size, tile, stride):
    if size <= tile:
        return [0]
    s = list(range(0, size - tile, stride))
    s.append(size - tile)
    return sorted(set(s))


def _ramp(n, overlap, at_start, at_end, device, dtype):
    w = torch.ones(n, device=device, dtype=dtype)
    if overlap > 0:
        r = (torch.arange(overlap, device=device, dtype=dtype) + 1) / (overlap + 1)
        if not at_start:
            w[:overlap] = r
        if not at_end:
            w[-overlap:] = torch.minimum(w[-overlap:], r.flip(0))
    return w


def make_wrapper(tile, overlap, blend, previous=None):
    def wrapper(apply_model, args):
        x = args["input"]
        t = args["timestep"]
        c = args["c"]

        def call(xs):
            if previous is not None:
                return previous(apply_model, {**args, "input": xs})
            return apply_model(xs, t, **c)

        H, W = x.shape[-2], x.shape[-1]
        if H <= tile and W <= tile:
            return call(x)
        th, tw = min(tile, H), min(tile, W)
        stride = max(1, tile - overlap)
        out = torch.zeros_like(x)
        norm = torch.zeros((H, W), device=x.device, dtype=x.dtype)
        ys, xs_ = _starts(H, th, stride), _starts(W, tw, stride)
        for y in ys:
            for x0 in xs_:
                pred = call(x[..., y:y + th, x0:x0 + tw])
                if blend == "feather":
                    wy = _ramp(th, min(overlap, th // 2), y == 0, y + th == H, x.device, x.dtype)
                    wx = _ramp(tw, min(overlap, tw // 2), x0 == 0, x0 + tw == W, x.device, x.dtype)
                    w = wy[:, None] * wx[None, :]
                else:
                    w = torch.ones((th, tw), device=x.device, dtype=x.dtype)
                out[..., y:y + th, x0:x0 + tw] += pred * w
                norm[y:y + th, x0:x0 + tw] += w
        return out / norm.clamp_min(1e-8)

    return wrapper


class TiledDiffusion:
    """Wrap a MODEL so every sampler step runs in synchronised overlapping tiles."""

    CATEGORY = "pixel art/sampling"
    RETURN_TYPES = ("MODEL",)
    FUNCTION = "apply"
    DESCRIPTION = (
        "MultiDiffusion for any model, including 5-D latents (Krea 2 / Qwen-Image). All tiles step "
        "together and overlaps are averaged. Tile size and overlap are in image pixels (latent x8)."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "model": ("MODEL",),
                "tile_px": ("INT", {"default": 512, "min": 64, "max": 4096, "step": 16}),
                "overlap_px": ("INT", {"default": 256, "min": 0, "max": 2048, "step": 16}),
                "blend": (["average", "feather"], {"default": "average"}),
            },
            "optional": {
                "latent_scale": ("INT", {"default": 8, "min": 1, "max": 64}),
            },
        }

    def apply(self, model, tile_px, overlap_px, blend, latent_scale=8):
        tile = max(2, tile_px // latent_scale)
        overlap = min(overlap_px // latent_scale, tile - 1)
        m = model.clone()
        previous = m.model_options.get("model_function_wrapper")
        m.set_model_unet_function_wrapper(make_wrapper(tile, overlap, blend, previous))
        return (m,)
