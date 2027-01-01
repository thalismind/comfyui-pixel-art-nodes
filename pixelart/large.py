"""Pixel Art 48 px Sampler: sprites on a 48x48 or 64x64 canvas from the released 32 px model, without new weights.

The model runs once per evaluation on the whole canvas, with its position encoding stretched: the positions of the
32 px grid (0 to 15 for its 16x16 tokens) are spread over the larger grid, so the model still sees one canvas-sized
sprite. With positions that simply continue past 15 it draws the subject two or more times. The stretched encoding is an
argument of each model call (Native.call's `ropes`), so the loaded model, which other nodes share, never changes.

- direct: the canvas from noise.
- hires fix: a finished 32 px sprite (drawn here, or the image input) is enlarged, noised to switch_level and
  finished on the large canvas.
- partial first pass: the 32 px pass stops at switch_level. Its clean estimate is enlarged and noised to the same level
  with the noise the unfinished sprite still holds, spread so that neighbouring pixels stay independent (`spread_noise`),
  and the large canvas carries on from there.
"""

from math import lcm

import numpy as np
import torch
import torch.nn.functional as F

from . import flare
from . import guides as gd
from .heads import merge_near, to_u8
from .sampling import native, sample
from .to_sprite import source_sprite
from .upscale import CLEAR, scale2x, scale3x

DIRECT, HIRES, PARTIAL = METHODS = ("direct", "hires fix", "partial first pass")
MIN_SIZE, MAX_SIZE, SIZE_STEP = 36, 64, 4  # the model halves the canvas twice
SPREAD_SEED = 500_000  # spread_noise's extra noise comes from the sprite's seed plus this


def noise(seeds, size, device):
    return torch.cat([torch.randn((1, 4, size, size), generator=torch.Generator(device=device).manual_seed(s % 2**64),
                                  device=device) for s in seeds])


def enlarge(sprite, size):
    """RGBA uint8 [32, 32, 4] -> [size, size, 4] without new colours. Colours closer than 24 levels are merged first, so
    that Scale2x and Scale3x find equal neighbours. 64 px is exactly twice 32, so Scale2x gives the result. For the other
    sizes Scale3x draws the sprite at 96 px, and each output pixel takes the colour in its block nearest the block's
    mean. A pixel is opaque when at least half of its block is."""
    a = np.where(sprite[..., 3:] > 0, sprite, 0)
    a = merge_near(a, np.nextafter(24, 0)).astype(np.int32)
    codes = np.where(a[..., 3] > 0, (a[..., 0] << 16) | (a[..., 1] << 8) | a[..., 2], CLEAR)[None]
    big = (scale2x if size == 64 else scale3x)(np, codes, [codes])[0][0]
    grid = lcm(len(big), size)
    big, q = big.repeat(grid // len(big), 0).repeat(grid // len(big), 1), grid // size
    block = big.reshape(size, q, size, q).swapaxes(1, 2).reshape(size, size, q * q)
    solid = block != CLEAR
    rgb = np.stack([(block >> 16) & 255, (block >> 8) & 255, block & 255], -1).astype(float)
    mean = (rgb * solid[..., None]).sum(2) / np.maximum(solid.sum(-1), 1)[..., None]
    pick = np.where(solid, np.linalg.norm(rgb - mean[:, :, None], axis=-1), 1e9).argmin(-1)
    out = np.take_along_axis(rgb, pick[..., None, None], 2)[:, :, 0]
    opaque = 2 * solid.sum(-1) >= q * q
    return (np.concatenate([out, np.full((size, size, 1), 255.0)], -1) * opaque[..., None]).astype(np.uint8)


def enlarged(sprites, size, device):
    """uint8 [B, 32, 32, 4] -> the enlarged sprites in model space [B, 4, size, size]."""
    big = [torch.from_numpy(enlarge(s, size)).float() / 255 for s in sprites]
    return torch.cat([gd.model_space(b) for b in big]).to(device)


def spread_noise(e, size, seeds):
    """Unit white noise [B, 4, 32, 32] -> [B, 4, size, size], still white with variance 1, that keeps e's coarse shape.
    Each value is split over r x r cells of a common grid, given their sum, and the cells are summed back q x q."""
    grid = lcm(32, size)
    r, q = grid // 32, grid // size
    fresh = noise([s + SPREAD_SEED for s in seeds], grid, e.device)

    def cells(z):
        return z.repeat_interleave(r, -1).repeat_interleave(r, -2)

    return F.avg_pool2d(cells(e) / r + fresh - cells(F.avg_pool2d(fresh, r)), q) * q


def passes(method, steps, level, has_image=False):
    """(32 px steps, large canvas steps) of a method at a checkpoint's or the user's step count."""
    part = lambda share: max(1, round(steps * share))  # noqa: E731
    if method == DIRECT:
        return 0, steps
    if method == HIRES:
        return 0 if has_image else steps, part(level)
    return part(1 - level), part(level)


@torch.inference_mode()
def draw(backend, condition, uncondition, seeds, method=DIRECT, size=48, level=0.6, steps=20, guidance=4.0, sprites=None,
         callback=None, interrupt=lambda: None):
    """One size x size sprite per seed, in model space. condition / uncondition: rows like seeds. sprites: uint8
    [B, 32, 32, 4] to enlarge (hires fix) instead of drawing them. callback(step, x) counts over both passes."""
    ropes = backend.model.stretched_ropes(size)
    first, second = passes(method, steps, level, sprites is not None)

    def run(start, t0, t1, n, call=None, state=None, before=0):
        return sample(
            backend, condition, uncondition, n, guidance, 0, native(backend.sampler),
            callback and (lambda i, x: callback(before + i, x)), interrupt, shape=start.shape, call=call,
            init=lambda _: start, sigmas=torch.linspace(t0, t1, n + 1), state=state)

    def canvas(start, t0, n, state=None):
        def call(x, t, cond, scale, sc):
            return backend.call(x, t, cond, scale, sc, ropes=ropes)

        return run(start, t0, 0.0, n, call, state, first)

    if method == DIRECT:
        return canvas(noise(seeds, size, backend.device), 1.0, second)
    if method == HIRES:
        if sprites is None:
            sprites = to_u8(run(noise(seeds, 32, backend.device), 1.0, 0.0, first))
        start = (1 - level) * enlarged(sprites, size, backend.device) + level * noise(seeds, size, backend.device)
        return canvas(start, level, second)
    state = {}
    x = run(noise(seeds, 32, backend.device), 1.0, level, first, state=state)
    left = (x - (1 - level) * state["x0"]) / level  # the noise still in the unfinished sprite
    start = (1 - level) * enlarged(to_u8(state["x0"]), size, backend.device) + level * spread_noise(left, size, seeds)
    # At 64 px the canvas starts without an estimate, as in the tests that settled its defaults.
    hand_over = backend.self_cond and size != 64
    sc = F.interpolate(state["x0"], size=(size, size), mode="nearest-exact") if hand_over else None
    return canvas(start, level, second, {"sc": sc})


def check_model(model):
    """The models this works with: Solstice in native safetensors, without a head."""
    if model.head is not None:
        raise ValueError("Pixel Art 48 px Sampler draws with the 32 px model, not with a head. Connect it to the model "
                         "from before Pixel Art Head Loader.")
    if model.family != "Solstice":
        raise ValueError(f"Pixel Art 48 px Sampler needs a Solstice model, not {model.family}")
    if model.path.suffix == ".onnx":
        raise ValueError("Pixel Art 48 px Sampler needs native safetensors: ONNX files are fixed at 32x32. Choose a "
                         "safetensors weight in Pixel Art Model.")


class LargeSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    SEARCH_ALIASES = ["48x48", "64x64", "64 px", "large sprite", "hires fix", "highres fix", "bigger sprite"]
    DESCRIPTION = (
        "Draw 48x48 or 64x64 sprites (size) with the 32 px Solstice 62M model, without extra weights. direct: draws on "
        "the large canvas from noise. hires fix: draws the 32 px sprite (or takes yours from the image input), enlarges "
        "it, and redraws the detail at the large size with the same pose. partial first pass: stops the 32 px sprite "
        "partway and finishes it at the large size, which costs less than hires fix. At 64, use hires fix or partial first "
        "pass, best with the Regular model. LoRAs, batches and the fp32, bf16 and fp8 safetensors work."
    )

    @classmethod
    def INPUT_TYPES(cls):
        from .nodes import Sampler  # nodes.py imports this module at its end

        types = Sampler.INPUT_TYPES()
        req = types["required"]
        return {
            "required": {
                "model": req["model"],
                "conditioning": req["conditioning"],
                "method": (list(METHODS), {
                    "default": DIRECT,
                    "tooltip": "direct: a new sprite from noise, not the seed's 32 px sprite. hires fix: the seed's 32 px "
                    "sprite (or your image), enlarged and redrawn with the same pose. partial first pass: close to "
                    "hires fix, for fewer model calls."}),
                "size": ("INT", {
                    "default": 48, "min": MIN_SIZE, "max": MAX_SIZE, "step": SIZE_STEP,
                    "tooltip": "Canvas width and height: 48 or 64. At 64 choose hires fix or partial first pass; direct "
                    "often adds parts there. Other multiples of 4 run, but are hardly tested."}),
                "switch_level": ("FLOAT", {
                    "default": 0.6, "min": 0.05, "max": 0.95, "step": 0.05,
                    "tooltip": "hires fix and partial first pass only; direct ignores it. The noise level (1 = pure noise) "
                    "at which the large canvas takes over. Lower stays closer to the 32 px sprite, higher redraws "
                    "more."}),
                "seed": req["seed"],
                "steps": ("INT", {**req["steps"][1], "tooltip": "Steps of a whole draw; 0 uses the checkpoint "
                                  "default. The large canvas's part of hires fix and partial first pass takes "
                                  "switch_level of them."}),
                "guidance": req["guidance"],
                "preview_every": req["preview_every"],
            },
            "optional": {
                "image": ("IMAGE", {"tooltip": "hires fix only: a finished 32x32 sprite to enlarge instead of drawing "
                                    "one. RGBA (a Sampler output), or RGB with the mask input. Describe it in the "
                                    "prompt. A batch gives one sprite per image."}),
                "mask": ("MASK", {"tooltip": "Load Image's mask for the image: 1 where transparent. Ignored for RGBA "
                                  "images."}),
                "batch_size": types["optional"]["batch_size"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, conditioning, method, size, switch_level, seed, steps, guidance, preview_every, image=None,
                 mask=None, batch_size=1):
        from comfy import model_management as mm

        from .nodes import _checked_backend, _progress, rgba

        check_model(model)
        if model.family != conditioning[0]:
            raise ValueError("Encoder and generator families must match")
        if method not in METHODS:
            raise ValueError(f"method must be one of {', '.join(METHODS)}")
        if size % SIZE_STEP or not MIN_SIZE <= size <= MAX_SIZE:
            raise ValueError(f"size must be a multiple of {SIZE_STEP} from {MIN_SIZE} to {MAX_SIZE}, not {size}")
        if not 0 < switch_level < 1:
            raise ValueError("switch_level must be between 0 and 1")
        if image is not None and method != HIRES:
            raise ValueError(f"The image input is for hires fix, and method is {method}. Choose hires fix or disconnect "
                             "the image.")
        sprites = None
        if image is not None:
            masks = None if mask is None or image.shape[-1] == 4 else mask.reshape(-1, *mask.shape[-2:])
            if masks is not None and masks.shape[0] not in (1, image.shape[0]):
                raise ValueError(f"The image batch has {image.shape[0]} sprites and the mask batch {masks.shape[0]}")
            found = [source_sprite(image[i:i + 1], None if masks is None else masks[i % len(masks)][None],
                                   "Pixel Art 48 px Sampler", shrink=False) for i in range(image.shape[0])]
            sprites = (torch.stack(found) * 255).round().to(torch.uint8).numpy()
        prompts = conditioning[1][0].shape[0]  # more than one from Pixel Art Prompt Blend
        counts = [n for n in (prompts, batch_size, 1 if sprites is None else len(sprites)) if n > 1]
        if len(counts) > 1:
            raise ValueError("Use only one kind of batch: batch_size, a batch of images, or blended prompts")
        rows = counts[0] if counts else 1
        if sprites is not None and len(sprites) < rows:
            sprites = sprites.repeat(rows, 0)
        seeds = [seed if prompts > 1 else seed + i for i in range(rows)]
        backend = flare.eager(_checked_backend(model, 0, False), f"{size}x{size} canvases")
        cond, uncond = (tuple(v.to(backend.device).expand(rows, *v.shape[1:]) for v in c) for c in conditioning[1:])
        steps = steps or backend.steps
        total = sum(passes(method, steps, switch_level, sprites is not None))
        x = draw(backend, cond, uncond, seeds, method, size, switch_level, steps, guidance, sprites,
                 _progress(model.family, total, preview_every, 384), mm.throw_exception_if_processing_interrupted)
        result = rgba(x, model.family).float() / 255
        return result, 1 - result[..., 3]
