"""Outpainting: a sprite placed on a larger canvas, the new area drawn around it with the 32 px model.

The canvas is denoised from noise with the fused 32x32 windows of grid.py (on a 16 pixel grid, sin^2 taper, every
window evaluated each step on the one shared canvas). After every step, and on the Heun predictor, the known pixels
are put back on their noise path, (1 - t) x_known + t eps with the canvas noise eps, and the self-conditioning input
keeps the known pixels as they are. A window that holds any new pixels takes the prompt of the side whose new area it
covers most (each window still draws a whole subject, so the new area needs a prompt of its own: "green tree", not the
caption of the whole scene); windows over the sprite alone take the global prompt.
"""

import torch

from . import grid

SIDES = ("left", "right", "top", "bottom")


def canvas(image, pads):
    """image [1, h, w, 4] in [0, 1] -> (known canvas [1, 4, H, W] in model space, known mask [1, 1, H, W],
    side map [H, W]: -1 on the sprite, else the index of the side the pixel was added on)."""
    left, right, top, bottom = pads
    _, h, w, _ = image.shape
    H, W = h + top + bottom, w + left + right
    for size in (H, W):
        if size < grid.CELL or (size - grid.CELL) % grid.STRIDE:
            raise ValueError("the padded canvas must be at least 32 pixels and 32 plus a multiple of 16 on each side")
    x = image[0].permute(2, 0, 1).float()
    opaque = (x[3:] >= 0.5).float()
    sprite = torch.cat([(x[:3] * 2 - 1) * opaque, opaque * 2 - 1])
    known = torch.zeros((1, 4, H, W))
    known[:, 3] = -1  # transparent
    known[0, :, top : top + h, left : left + w] = sprite
    mask = torch.zeros((1, 1, H, W))
    mask[..., top : top + h, left : left + w] = 1
    side = torch.full((H, W), -1, dtype=torch.long)
    side[:, :left] = 0
    side[:, left + w :] = 1
    side[:top, left : left + w] = 2
    side[top + h :, left : left + w] = 3
    return known, mask, side


def windows(side):
    """[(y, x, prompt index)] on the 16 px grid: 0 = global, 1 + k = side k (the side with most new pixels)."""
    H, W = side.shape
    out = []
    for y in grid.offsets(H):
        for x in grid.offsets(W):
            crop = side[y : y + grid.CELL, x : x + grid.CELL]
            counts = torch.bincount(crop[crop >= 0], minlength=len(SIDES))
            out.append((y, x, 0 if counts.sum() == 0 else 1 + int(counts.argmax())))
    return out


def window_call(backend, wins):
    """backend.call over the canvas with the tapered mean of the windows' velocities."""

    def call(x, t, condition, guidance, sc=None):
        crops = torch.cat([x[:, :, y : y + grid.CELL, q : q + grid.CELL] for y, q, _ in wins])
        scs = None if sc is None else torch.cat([sc[:, :, y : y + grid.CELL, q : q + grid.CELL] for y, q, _ in wins])
        v = backend.call(crops, t, condition, guidance, scs)
        wt = grid.taper(x.device).to(v.dtype)
        acc = torch.zeros_like(x, dtype=v.dtype)
        total = torch.zeros_like(x[:, :1], dtype=v.dtype)
        for k, (y, q, _) in enumerate(wins):
            acc[:, :, y : y + grid.CELL, q : q + grid.CELL] += v[k : k + 1] * wt
            total[:, :, y : y + grid.CELL, q : q + grid.CELL] += wt
        return acc / total

    return call


@torch.inference_mode()
def sample(backend, known, mask, wins, condition, uncondition, steps, guidance, seed, sampler="heun", callback=None,
           interrupt=lambda: None, x0_hook=None):
    """Integrate the canvas from t = 1 to 0 on the uniform grid (Euler, or Heun with a last Euler step) with the
    known pixels blended back after every step. CFG on t <= 0.75 for teachers; self-conditioning from the guided
    x0 estimate with the known pixels in place. x0_hook as in sampling.sample."""
    dev = backend.device
    known, mask = known.to(dev), mask.to(dev)
    eps = torch.randn(known.shape, generator=torch.Generator(device=dev).manual_seed(seed), device=dev)
    call = window_call(backend, wins)
    state = {"sc": None}

    def blend(x, t):
        return mask * ((1 - t) * known + t * eps) + (1 - mask) * x

    def velocity(x, t):
        interrupt()
        v = call(x, t, condition, guidance, state["sc"])
        if not (backend.guided or guidance == 1.0 or t > 0.75 + 1e-5):
            vu = call(x, t, uncondition, guidance, state["sc"])
            v = vu + guidance * (v - vu)
        if x0_hook is not None and t > 0:
            v = (x - x0_hook(x - t * v, t)) / t
        if backend.self_cond:
            state["sc"] = mask * known + (1 - mask) * (x - t * v).clamp(-1, 1)
        return v

    grid_t = torch.linspace(1, 0, steps + 1).tolist()
    x = blend(eps, 1.0)
    for i, (t0, t1) in enumerate(zip(grid_t, grid_t[1:])):
        v = velocity(x, t0)
        if sampler == "heun" and i < steps - 1:
            v = 0.5 * (v + velocity(blend(x + (t1 - t0) * v, t1), t1))
        x = blend(x + (t1 - t0) * v, t1)
        if callback:
            callback(i + 1, x)
    return mask * known + (1 - mask) * x
