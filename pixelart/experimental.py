"""Experimental, model-independent sprite image nodes."""

import numpy as np
import torch
from .reduction import _image_grid, grid_vote, reduce4, repair


def _rgba(images, source_mask=None):
    pixels = images.detach().cpu().float().numpy()
    if pixels.ndim != 4 or pixels.shape[0] == 0 or pixels.shape[3] not in (3, 4):
        raise ValueError("IMAGE must be a nonempty BHWC RGB or RGBA tensor")
    if not np.isfinite(pixels).all() or np.any(pixels < 0) or np.any(pixels > 1):
        raise ValueError("IMAGE values must be finite and in0..1")
    if pixels.shape[3] == 3:
        pixels = np.concatenate(
            (pixels, np.ones((*pixels.shape[:3], 1), np.float32)), axis=3
        )
    else:
        pixels = pixels.copy()
    if source_mask is not None:
        mask = source_mask.detach().cpu().float().numpy()
        if mask.ndim == 2:
            mask = mask[None]
        if mask.ndim != 3 or mask.shape[0] not in (1, pixels.shape[0]):
            raise ValueError("MASK must have batch1 or match IMAGE batch")
        if not np.isfinite(mask).all() or np.any(mask < 0) or np.any(mask > 1):
            raise ValueError("MASK values must be finite and in0..1")
        if mask.shape[1:] != pixels.shape[1:3]:
            # LoadImage uses an empty64x64 MASK for RGB inputs, regardless of
            # image size. Accept that opaque sentinel, but never resize content.
            if mask.shape[1:] != (64, 64) or np.any(mask):
                raise ValueError("Nonempty MASK dimensions must match IMAGE")
        else:
            pixels[..., 3] = np.minimum(pixels[..., 3], 1 - mask)
    return pixels


def packed(batch):
    image = torch.from_numpy(np.stack(batch)).float() / 255
    return image, 1 - image[..., 3]


class GridDownsample:
    CATEGORY = "Pixel Art/Experimental"
    FUNCTION = "reduce"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    METHODS = ["color vote", "median", "center"]
    DESCRIPTION = "Reduce aligned integer cells; dimensions must be divisible by scale. Color vote picks an existing RGBA tuple."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": ("INT", {"default": 4, "min": 1, "max": 64}),
                "method": (cls.METHODS,),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def reduce(self, image, scale, method, source_mask=None):
        out = []
        for p in _rgba(image, source_mask):
            a, s = _image_grid(np.rint(p * 255).astype(np.uint8), scale)
            h, w = a.shape[:2]
            if method == "color vote":
                result = grid_vote(a, s)
            elif method == "center":
                result = a[s // 2 :: s, s // 2 :: s]
            elif method == "median":
                result = np.median(
                    a.reshape(h // s, s, w // s, s, 4), axis=(1, 3)
                ).astype(np.uint8)
            else:
                raise ValueError(f"Unknown grid method: {method}")
            out.append(result)
        return packed(out)


class OutlineBox:
    CATEGORY = GridDownsample.CATEGORY
    FUNCTION = "reduce"
    RETURN_TYPES = GridDownsample.RETURN_TYPES
    RETURN_NAMES = GridDownsample.RETURN_NAMES
    DESCRIPTION = "Opacity-aware box reducer: search the grid phase, preserve dark outline and paired features. Returns the reference padded grid (floor(size/scale)+2)."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "scale": ("INT", {"default": 4, "min": 2, "max": 8}),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def reduce(self, image, scale, source_mask=None):
        if not 2 <= scale <= 8:
            raise ValueError("Outline box scale must be 2..8")
        return packed(
            [
                reduce4(np.rint(p * 255).astype(np.uint8), f=scale)
                for p in _rgba(image, source_mask)
            ]
        )


class BorderRepair:
    CATEGORY = GridDownsample.CATEGORY
    FUNCTION = "fix"
    RETURN_TYPES = GridDownsample.RETURN_TYPES
    RETURN_NAMES = GridDownsample.RETURN_NAMES
    DESCRIPTION = "Repair gaps and doubled dark outlines at native resolution. 8-neighbor includes diagonal touches when finding silhouette edges. Does not redraw the whole outline."

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "neighbors": (["4-neighbor", "8-neighbor"],),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def fix(self, image, neighbors, source_mask=None):
        if neighbors not in ("4-neighbor", "8-neighbor"):
            raise ValueError("Select 4-neighbor or 8-neighbor")
        pixels = _rgba(image, source_mask)
        for p in pixels:
            original = np.rint(p * 255).astype(np.uint8)
            fixed, _, _ = repair(original, diag=neighbors == "8-neighbor")
            changed = (fixed[..., :3] != original[..., :3]).any(-1)
            p[changed, :3] = fixed[changed, :3] / 255
        result = torch.from_numpy(pixels)
        return result, 1 - result[..., 3]


def thin_outline(a, tol=24.0):
    """Remove the outer layer of a dark outline that is exactly two pixels thick.

    An outline-coloured pixel that touches transparency (4-neighbour) is made transparent when the pixel one step
    inward (opposite a transparent neighbour) is also outline-coloured and the pixel two steps inward is not. Solid
    dark areas (three or more deep) are left alone. Returns (rgba uint8, removed count).
    """
    a = a.copy()
    m = a[..., 3] > 0
    if m.sum() < 5:
        return a, 0
    from scipy import ndimage

    edge = m & ndimage.binary_dilation(~m, np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], bool), border_value=1)
    rgb = a[..., :3].astype(float)
    lum = rgb @ [0.299, 0.587, 0.114]
    dark = edge & (lum < 80)
    if dark.sum() < 3:
        return a, 0
    cols, counts = np.unique(a[dark][:, :3], axis=0, return_counts=True)
    o = cols[counts.argmax()].astype(float)
    ol = m & (np.linalg.norm(rgb - o, axis=-1) <= tol)
    H, W = m.shape
    kill = np.zeros_like(m)

    def get(arr, y, x, default):
        return arr[y, x] if 0 <= y < H and 0 <= x < W else default

    for y, x in zip(*np.nonzero(edge & ol)):
        for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            if get(m, y + dy, x + dx, False):
                continue  # not a transparent neighbour on this side
            y1, x1, y2, x2 = y - dy, x - dx, y - 2 * dy, x - 2 * dx
            if get(ol, y1, x1, False) and not get(ol, y2, x2, True) and get(m, y2, x2, False):
                kill[y, x] = True
                break
    a[kill, 3] = 0
    removed = int(kill.sum())
    # pixel-perfect pass on the outside of the outline: an outline pixel exposed on two adjacent sides whose other two
    # side neighbours are both outline is a staircase elbow; dropping it keeps the line joined through the diagonal.
    # Then drop outline pixels left with no opaque 4-neighbour.
    for _ in range(2):
        m = a[..., 3] > 0
        ol = ol & m
        kill = np.zeros_like(m)
        for y, x in zip(*np.nonzero(ol)):
            n = {d: get(m, y + d[0], x + d[1], False) for d in ((-1, 0), (1, 0), (0, -1), (0, 1))}
            o4 = {d: get(ol, y + d[0], x + d[1], False) for d in n}
            for vy in (-1, 1):
                for hx in (-1, 1):
                    if not n[(vy, 0)] and not n[(0, hx)] and o4[(-vy, 0)] and o4[(0, -hx)]:
                        kill[y, x] = True
            if sum(n.values()) == 0 or (sum(n.values()) == 1 and sum(o4.values()) == 1):
                kill[y, x] = True  # orphan, or a spur tip hanging off the outline
        if not kill.any():
            break
        a[kill, 3] = 0
        removed += int(kill.sum())
    return a, removed


def defringe(a, key=(255, 0, 255), tol=25.0, rounds=2, pockets=True):
    """Make background-blend pixels transparent.

    Grid read-outs of renders on a flat key colour leave cells that averaged the dark outline with the key colour:
    a dim key-tinted second border outside the outline. A pixel is removed when it touches transparency (8-neighbour)
    and its colour lies within `tol` (RGB 0..255) of the segment from the sprite's outline colour to the key colour,
    excluding the outline colour itself. `pockets` also removes pixels close to the key colour anywhere (key-coloured
    holes the corner key could not reach). Returns (rgba uint8, removed count).
    """
    from scipy import ndimage

    a = a.copy()
    k = np.asarray(key, float)
    removed = 0
    if pockets:
        m = a[..., 3] > 0
        near = m & (np.linalg.norm(a[..., :3].astype(float) - k, axis=-1) <= tol)
        a[near, 3] = 0
        removed += int(near.sum())
    for _ in range(max(1, rounds)):
        m = a[..., 3] > 0
        if m.sum() < 5:
            break
        edge = m & ndimage.binary_dilation(~m, np.ones((3, 3), bool), border_value=1)
        rgb = a[..., :3].astype(float)
        lum = rgb @ [0.299, 0.587, 0.114]
        dark = edge & (lum < 80)
        if dark.sum() >= 3:
            cols, counts = np.unique(a[dark][:, :3], axis=0, return_counts=True)
            o = cols[counts.argmax()].astype(float)
        else:
            o = np.zeros(3)
        d = k - o
        t = np.clip(((rgb - o) @ d) / max(d @ d, 1e-6), 0, 1)
        dist = np.linalg.norm(rgb - (o + t[..., None] * d), axis=-1)
        kill = edge & (dist <= tol) & (t >= 0.08)
        if not kill.any():
            break
        a[kill, 3] = 0
        removed += int(kill.sum())
    return a, removed


class Defringe:
    CATEGORY = GridDownsample.CATEGORY
    FUNCTION = "fix"
    RETURN_TYPES = GridDownsample.RETURN_TYPES
    RETURN_NAMES = GridDownsample.RETURN_NAMES
    DESCRIPTION = (
        "Remove the key-colour blend pixels a grid read-out leaves just outside the outline (a dim second border), "
        "after keying. Only pixels touching transparency whose colour lies between the outline colour and the key "
        "colour are removed; 'pockets' also clears key-coloured holes; 'thin double outline' removes the outer layer "
        "where the dark outline is exactly two pixels thick."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "image": ("IMAGE",),
                "key_color": ("INT", {"default": 0xFF00FF, "min": 0, "max": 0xFFFFFF, "display": "color"}),
                "tolerance": ("FLOAT", {"default": 25.0, "min": 0.0, "max": 255.0, "step": 1.0}),
                "rounds": ("INT", {"default": 2, "min": 1, "max": 8}),
                "pockets": ("BOOLEAN", {"default": True}),
                "thin_double_outline": ("BOOLEAN", {"default": True}),
            },
            "optional": {"source_mask": ("MASK",)},
        }

    def fix(self, image, key_color, tolerance, rounds, pockets, thin_double_outline=True, source_mask=None):
        key = ((key_color >> 16) & 255, (key_color >> 8) & 255, key_color & 255)
        pixels = _rgba(image, source_mask)
        for p in pixels:
            original = np.rint(p * 255).astype(np.uint8)
            fixed, _ = defringe(original, key, tolerance, rounds, pockets)
            if thin_double_outline:
                fixed, _ = thin_outline(fixed)
            p[..., 3] = np.minimum(p[..., 3], fixed[..., 3] / 255)
        result = torch.from_numpy(pixels)
        return result, 1 - result[..., 3]
