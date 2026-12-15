"""9-patch (9-slice) borders for sprites: draw a border inside the canvas, or grow the canvas around the sprite.

The border image is cut by four insets (left, top, right, bottom) into four corners, four edges and a centre. The
corners are copied 1:1; the edges and the centre are either tiled (from the top left, cropped at the far end) or
stretched with nearest sampling, so every output pixel is a pixel of the border image. Nothing is interpolated.

`scale` enlarges the border by a whole factor first (2 = each border pixel becomes 2x2), insets included. A target
narrower or shorter than the two corners on that axis is an error, and so is a middle to fill with no middle pixels
in the border (insets that add up to the whole image).

Images are [B, H, W, 3|4] floats in [0, 1]; an RGB image takes its alpha from Load Image's MASK (1 = transparent).
Layers are composited with straight alpha: a fully opaque or fully transparent top pixel is a plain copy, bit for
bit. One border serves a whole batch of sprites, one sprite takes a batch of borders, or the two batches match.
"""

import torch

MODES = ("inside", "expand")
FILLS = ("tile", "stretch")
ORDERS = ("border over sprite", "sprite over border")
FITS = ("keep", "clip", "shrink")
PRESETS = ("outline", "bevel", "rounded", "panel")
DEFAULT_COLOUR = 0x1A1C2C


def _tint(rgb, amount):
    """Mix an (r, g, b) colour towards white by amount (0..1), in whole 8-bit steps."""
    return tuple(c + round((255 - c) * amount) for c in rgb)


def preset(name, colour=DEFAULT_COLOUR):
    """A built-in border: (image [1, H, W, 4], (left, top, right, bottom)). colour is the outline, 0xRRGGBB.

    outline: 3x3, a 1 px frame. bevel: 5x5, a 1 px outline with a 1 px inner bevel (light on the top and left).
    rounded: 7x7, a 1 px frame with rounded corners. panel: the bevel with a filled centre (a dialogue box).
    """
    dark = ((colour >> 16) & 255, (colour >> 8) & 255, colour & 255)
    light, face, shade = _tint(dark, 0.75), _tint(dark, 0.6), _tint(dark, 0.4)
    if name == "outline":
        rows, inset = ("###", "#.#", "###"), 1
    elif name in ("bevel", "panel"):
        mid = "f" if name == "panel" else "."
        rows, inset = ("#####", "#lls#", f"#l{mid}s#", "#lss#", "#####"), 2
    elif name == "rounded":
        rows, inset = ("..###..", ".#...#.", "#.....#", "#.....#", "#.....#", ".#...#.", "..###.."), 3
    else:
        raise ValueError(f"unknown border preset {name!r}; choose one of {', '.join(PRESETS)}")
    colours = {"#": dark, "l": light, "f": face, "s": shade}
    image = torch.zeros(1, len(rows), len(rows[0]), 4)
    for y, row in enumerate(rows):
        for x, key in enumerate(row):
            if key != ".":
                image[0, y, x] = torch.tensor([*colours[key], 255.0]) / 255
    return image, (inset,) * 4


def rgba(image, mask=None):
    """image [B, H, W, 3|4] -> a new [B, H, W, 4] float tensor. mask: Load Image's MASK (1 = transparent), used for
    RGB images only, one mask or one per image. Load Image's empty 64x64 mask for RGB files counts as opaque."""
    if image.ndim != 4 or image.shape[0] == 0 or image.shape[-1] not in (3, 4):
        raise ValueError(f"IMAGE must be a non-empty [B, H, W, 3 or 4] tensor, not {tuple(image.shape)}")
    x = image.detach().cpu().float()
    if x.shape[-1] == 4:
        return x.clone()
    alpha = torch.ones(*x.shape[:3], 1)
    if mask is not None:
        m = mask.detach().cpu().float()
        m = m[None] if m.ndim == 2 else m
        if m.shape[1:] == x.shape[1:3]:
            if m.shape[0] not in (1, x.shape[0]):
                raise ValueError(f"MASK batch {m.shape[0]} must be 1 or the IMAGE batch {x.shape[0]}")
            alpha = (1 - m)[..., None].expand(x.shape[0], -1, -1, -1)
        elif m.shape[1:] != (64, 64) or bool(m.any()):
            raise ValueError(f"MASK is {m.shape[2]}x{m.shape[1]}, but the IMAGE is {x.shape[2]}x{x.shape[1]}")
    return torch.cat([x, alpha], -1)


def _axis(source, near, far, target, fill, name):
    """Source index of every target pixel along one axis: near and far insets 1:1, the middle tiled or stretched."""
    if target < near + far:
        raise ValueError(
            f"the target is {target} px {name}, less than the two border corners ({near} + {far} px): use a larger "
            "canvas, smaller insets or a smaller scale"
        )
    middle, span = target - near - far, source - near - far
    if middle and not span:
        raise ValueError(f"the insets {near} + {far} cover the whole border {name} ({source} px): no edge to {fill}")
    j = torch.arange(middle)
    if middle:
        mid = j % span if fill == "tile" else (2 * j + 1) * span // (2 * middle)
    else:
        mid = j
    return torch.cat([torch.arange(near), near + mid, source - far + torch.arange(far)])


def nine_slice(border, width, height, insets, fill="tile", centre=True, scale=1):
    """border [H, W, C] -> [height, width, C]. insets (left, top, right, bottom) in border pixels, before scale.
    centre False leaves the centre patch transparent (zeros)."""
    if fill not in FILLS:
        raise ValueError(f"unknown fill {fill!r}; choose one of {', '.join(FILLS)}")
    if scale < 1:
        raise ValueError(f"scale must be a whole number of 1 or more, not {scale}")
    left, top, right, bottom = (int(v) for v in insets)
    bh, bw = border.shape[:2]
    if min(left, top, right, bottom) < 0 or left + right > bw or top + bottom > bh:
        raise ValueError(f"insets left {left}, top {top}, right {right}, bottom {bottom} do not fit the {bw}x{bh} border")
    if scale > 1:
        border = border.repeat_interleave(scale, 0).repeat_interleave(scale, 1)
        left, top, right, bottom = (v * scale for v in (left, top, right, bottom))
    ys = _axis(bh * scale, top, bottom, height, fill, "high")
    xs = _axis(bw * scale, left, right, width, fill, "wide")
    out = border[ys][:, xs].clone()
    if not centre:
        out[top : height - bottom, left : width - right] = 0
    return out


def over(top, bottom):
    """Straight-alpha top over bottom, [..., 4]. Opaque and transparent top pixels are plain copies."""
    ta, ba = top[..., 3:], bottom[..., 3:]
    a = ta + ba * (1 - ta)
    rgb = (top[..., :3] * ta + bottom[..., :3] * ba * (1 - ta)) / a.clamp(min=1e-12)
    mixed = torch.cat([rgb, a], -1)
    return torch.where(ta >= 1, top, torch.where(ta <= 0, bottom, mixed))


def shrink(sprite, width, height):
    """Nearest resize of [H, W, C] to fit width x height with its aspect kept, centred on a transparent canvas."""
    h, w = sprite.shape[:2]
    out = sprite.new_zeros((height, width, sprite.shape[2]))
    if width < 1 or height < 1:
        return out
    nw, nh = (width, max(1, h * width // w)) if w * height >= h * width else (max(1, w * height // h), height)
    ys = (2 * torch.arange(nh) + 1) * h // (2 * nh)
    xs = (2 * torch.arange(nw) + 1) * w // (2 * nw)
    y, x = (height - nh) // 2, (width - nw) // 2
    out[y : y + nh, x : x + nw] = sprite[ys][:, xs]
    return out


def apply(images, border, insets, mode="inside", fill="tile", order=ORDERS[0], centre=False, scale=1, padding=0,
          fit="keep"):
    """Sprites [N, H, W, 4] and borders [M, h, w, 4] (N or M may be 1) -> [max(N, M), H', W', 4].

    inside keeps the canvas; fit says what happens to the sprite: keep (as is), clip (pixels outside the inner
    area removed) or shrink (the whole sprite resized, nearest, into the inner area). expand grows the canvas by
    the border thickness plus padding, and the sprite keeps every pixel. The inner area is the canvas less the
    scaled insets and the padding. order picks the top layer.
    """
    for value, known, what in ((mode, MODES, "mode"), (order, ORDERS, "order"), (fit, FITS, "fit")):
        if value not in known:
            raise ValueError(f"unknown {what} {value!r}; choose one of {', '.join(known)}")
    if padding < 0:
        raise ValueError(f"padding must be 0 or more, not {padding}")
    n, m = images.shape[0], border.shape[0]
    if n != m and 1 not in (n, m):
        raise ValueError(f"{n} sprites and {m} borders: the batches must match, or one of them must be 1")
    h, w = images.shape[1:3]
    left, top, right, bottom = (int(v) * scale + padding for v in insets)
    if mode == "expand":
        width, height = w + left + right, h + top + bottom
    else:
        width, height = w, h
    frames = [nine_slice(b, width, height, insets, fill, centre, scale) for b in border]
    out = []
    for i in range(max(n, m)):
        sprite, frame = images[i if n > 1 else 0], frames[i if m > 1 else 0]
        if mode == "expand":
            layer = sprite.new_zeros((height, width, 4))
            layer[top : top + h, left : left + w] = sprite
        elif fit == "keep":
            layer = sprite
        else:
            layer = torch.zeros_like(sprite)
            y1, x1 = max(h - bottom, top), max(w - right, left)
            if fit == "clip":
                layer[top:y1, left:x1] = sprite[top:y1, left:x1]
            else:
                layer[top:y1, left:x1] = shrink(sprite, x1 - left, y1 - top)
        out.append(over(frame, layer) if order == ORDERS[0] else over(layer, frame))
    return torch.stack(out)
