"""The maps Solstice ControlNets are trained on, each made from a finished 32x32 sprite. Ported from maps.py and estimate.py
in research/controlnet of github.com/thalismind/solstice-62m: the maps must be exactly what the nets have seen.

  edge          computed: a one-pixel line around the shape and wherever neighbouring colours differ clearly
  scribble      computed: the outline and the longer inner lines only
  depth         Depth Anything V2 Small on the enlarged sprite, stretched over the sprite's own range (nearest is 1)
  segmentation  SAM 2.1 regions, without names, each in a colour of its own
  pose          15 joints found by ViTPose++, drawn as a stick figure
  inpaint       the sprite with an area erased, and the area
  palette       4 to 16 colours, without any shape or position
  rough         a placeholder that you draw: flat colours on a transparent background, without an outline

The first five are [B, 3, 32, 32] in 0..1. The net reads 5 channels for inpaint, 125 for palette and 4 for rough; between the
nodes those three travel as RGBA pictures, and check_map turns them into what the net reads. Depth, segmentation and pose
need transformers and download their model on first use.
"""

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from .palette import oklab

KINDS = ("edge", "depth", "segmentation", "scribble", "pose", "inpaint", "palette", "rough")
# Hugging Face model and revision for the estimated maps, all Apache-2.0
MODELS = {
    "depth": ("depth-anything/Depth-Anything-V2-Small-hf", "5426e4f0f36572d16453bbda7a8389317b1bef99"),
    "segmentation": ("facebook/sam2.1-hiera-small", "ee5bba1d82bb8749febdf90f45e84b687142ba03"),
    "pose": ("usyd-community/vitpose-plus-large", "e211df377e49c89dba508ab3e83ddef13c0832b4"),
}
SCALE = 16
JOINTS = ("head", "nose", "neck", "r_shoulder", "r_elbow", "r_hand", "l_shoulder", "l_elbow", "l_hand", "r_hip", "r_knee",
          "r_foot", "l_hip", "l_knee", "l_foot")
BONES = (("neck", "head"), ("head", "nose"), ("neck", "r_shoulder"), ("r_shoulder", "r_elbow"), ("r_elbow", "r_hand"),
         ("neck", "l_shoulder"), ("l_shoulder", "l_elbow"), ("l_elbow", "l_hand"), ("neck", "r_hip"), ("r_hip", "r_knee"),
         ("r_knee", "r_foot"), ("neck", "l_hip"), ("l_hip", "l_knee"), ("l_knee", "l_foot"))
# one colour a bone: reds and yellows for the character's own right, blues and greens for its left
BONE_COLOURS = ((1, 1, 1), (1, 0, 1), (1, .5, 0), (1, .25, 0), (1, 0, 0), (0, .5, 1), (0, .25, 1), (0, 0, 1), (1, 1, 0),
                (.8, .8, 0), (.6, .6, 0), (0, 1, 1), (0, .8, .6), (0, .6, .3))
LAYOUT = {
    "edge": "red 255 on the lines and green 255 on the sprite's whole filled shape, lines included; blue 0",
    "scribble": "red 255 on the lines; green and blue 0",
    "depth": "green 255 on the sprite's filled shape, red from 26 (far) to 255 (near) inside it; blue 0",
    "segmentation": "one flat colour per part with red, green and blue all 38 or more; black background",
    "pose": "a stick figure in the bone colours listed in docs/nodes.md, full or half strength; black background",
    "inpaint": "RGBA; the sprite outside the area, and magenta at half opacity where it is redrawn",
    "palette": "RGBA; 4 to 16 flat colours, clear elsewhere",
    "rough": "RGBA; your placeholder in flat colours, clear elsewhere, without soft edges",
}
MAGENTA = (1.0, 0.0, 1.0)


def shape(sprite):
    return (sprite[:, 3:] > 0).float()


def outline(inside):
    """The shape's pixels with a clear pixel above, below, left or right; the canvas border counts as clear."""
    outside = F.pad(1 - inside, (1, 1, 1, 1), value=1.0)
    return inside * torch.maximum(F.max_pool2d(outside, (3, 1), 1)[..., 1:-1], F.max_pool2d(outside, (1, 3), 1)[..., 1:-1, :])


def inner_lines(sprite, threshold=0.5):
    """Inside the shape: of two neighbours whose colours differ by more than `threshold` (the largest channel, -1..1), the
    darker one. Pixels that already belong to the outline are left out, and so are those right behind it."""
    inside, rgb = shape(sprite), sprite[:, :3]
    deep = inside * (1 - outline(inside))
    light = rgb.mean(1, keepdim=True)
    lines = torch.zeros_like(inside)
    for dim in (2, 3):
        n = rgb.shape[dim] - 1
        a, b = (lambda v: v.narrow(dim, 0, n)), (lambda v: v.narrow(dim, 1, n))
        differ = ((a(rgb) - b(rgb)).abs().amax(1, keepdim=True) > threshold) * a(deep) * b(deep)
        first = differ * (a(light) <= b(light))
        pad = (0, 0, 0, 1) if dim == 2 else (0, 1)
        back = (0, 0, 1, 0) if dim == 2 else (1, 0)
        lines = torch.maximum(lines, torch.maximum(F.pad(first, pad), F.pad(differ - first, back)))
    return lines


def long_lines(lines, least=5):
    """Drop lines of fewer than `least` connected pixels."""
    b = len(lines)
    label = torch.arange(1, 32 * 32 + 1, device=lines.device).float().view(1, 1, 32, 32) * lines
    for _ in range(64):  # long enough for the lines of a 32 px sprite
        label = F.max_pool2d(label, 3, 1, 1) * lines
    flat = label.view(b, -1).long()
    size = torch.zeros(b, 32 * 32 + 1, device=lines.device).scatter_add_(1, flat, torch.ones_like(flat, dtype=torch.float))
    return lines * (size.gather(1, flat).view_as(lines) >= least)


def edge(sprite):
    inside = shape(sprite)
    lines = torch.maximum(outline(inside), inner_lines(sprite))
    return torch.cat([lines, inside, torch.zeros_like(inside)], 1)


def scribble(sprite):
    """Lines only, no filled shape. Training also moves and breaks them like an unsteady hand; drawing does not."""
    lines = torch.maximum(outline(shape(sprite)), long_lines(inner_lines(sprite, 0.8)))
    return torch.cat([lines, torch.zeros_like(lines), torch.zeros_like(lines)], 1)


def fill_drawing(pixels):
    """A line drawing, RGBA [32, 32, 4] in 0..1 with dark lines on white or transparent -> the same lines around a white fill, on
    a transparent background, so that edge() and scribble() read it like a sprite. Filled is what the lines close off from the
    border of the canvas; lines that only touch at a corner count as closed."""
    line = pixels[..., 3] * (1 - pixels[..., :3].mean(-1)) > 0.5
    free = np.pad(~line, 1, constant_values=True)
    outside = np.zeros_like(free)
    outside[0] = True
    while True:
        wider = outside.copy()
        wider[1:] |= outside[:-1]
        wider[:-1] |= outside[1:]
        wider[:, 1:] |= outside[:, :-1]
        wider[:, :-1] |= outside[:, 1:]
        wider &= free
        if (wider == outside).all():
            break
        outside = wider
    inside = ~outside[1:-1, 1:-1]
    if (inside == line).all():
        raise ValueError("the line drawing closes off no area: it needs dark lines on white or transparent, and an outline without "
                         "gaps")
    return np.concatenate([np.repeat((inside & ~line)[..., None], 3, -1), inside[..., None]], -1).astype(np.float32)


def draw_pose(joints):
    """joints [B, 15, 3]: x, y in pixels (0..32) and visible (1), hidden (0.5: drawn at half strength) or absent (0)."""
    joints = joints.float()
    b, device = len(joints), joints.device
    centre = torch.arange(32, device=device) + 0.5
    at = torch.stack(torch.meshgrid(centre, centre, indexing="xy"), -1).view(1, -1, 2)  # [1, 1024, x y]
    out = torch.zeros(b, 3, 32 * 32, device=device)
    for (p, q), colour in zip(BONES, BONE_COLOURS):
        p, q = joints[:, JOINTS.index(p)], joints[:, JOINTS.index(q)]
        a, d = p[:, None, :2], (q - p)[:, None, :2]
        along = (((at - a) * d).sum(-1) / (d * d).sum(-1).clamp(min=1e-6)).clamp(0, 1)[..., None]
        near = ((at - a - along * d).norm(dim=-1) <= 0.71).float()
        strength = torch.minimum(p[:, 2], q[:, 2])[:, None, None]
        line = near[:, None] * strength * torch.tensor(colour, device=device).float()[None, :, None]
        out = torch.where((near * strength[:, 0] > 0)[:, None], line, out)  # later bones on top
    return out.view(b, 3, 32, 32)


def region_colours(regions):
    """Region numbers [B, 32, 32] (0: background, black) -> colours. They carry no meaning; these are fixed ones."""
    table = 0.15 + 0.85 * torch.rand(1, 256, 3, generator=torch.Generator().manual_seed(0))
    table[:, 0] = 0
    b = len(regions)
    table = table.expand(b, -1, -1).to(regions.device)
    return table.gather(1, regions.long().view(b, -1, 1).expand(-1, -1, 3)).transpose(1, 2).reshape(b, 3, 32, 32)


def enlarge(rgba, how=Image.Resampling.BICUBIC):
    """16 times, smoothly, on grey: these models are made for photographs and read hard pixels as flat tiles. Colour is
    weighted by alpha, so clear pixels leave no fringe."""
    colour = rgba.astype(np.float32)
    colour[..., :3] *= colour[..., 3:] / 255
    big = np.stack([np.asarray(Image.fromarray(colour[..., c]).resize((32 * SCALE,) * 2, how)) for c in range(4)], -1)
    page = big[..., :3] + (1 - (big[..., 3:] / 255).clip(0, 1)) * np.array((150, 155, 160), np.float32)
    return Image.fromarray(page.clip(0, 255).astype(np.uint8))


def cells(x):
    """[..., H, W] of an enlarged picture -> the mean of every sprite pixel."""
    x = F.interpolate(x[:, None].float(), size=(32 * SCALE,) * 2, mode="bilinear", align_corners=False)
    return F.avg_pool2d(x, SCALE)[:, 0]


def _pil():
    """The processor that resizes with Pillow, as for the training maps; with torchvision the result differs slightly."""
    import transformers

    return {"backend": "pil"} if int(transformers.__version__.split(".")[0]) >= 5 else {"use_fast": False}


class Depth:
    def __init__(self, source, device):
        from transformers import AutoImageProcessor, AutoModelForDepthEstimation

        name, options = source
        self.read, self.device = AutoImageProcessor.from_pretrained(name, **options, **_pil()), device
        self.model = AutoModelForDepthEstimation.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        d = self.model(**self.read(images=enlarge(rgba), return_tensors="pt").to(self.device)).predicted_depth
        d, inside = cells(d)[0].cpu().numpy(), rgba[..., 3] > 127
        low, high = d[inside].min(), d[inside].max()
        d = (np.where(inside, 0.1 + 0.9 * (d - low) / max(high - low, 1e-6), 0) * 255).round().astype(np.uint8)
        d, inside = (torch.from_numpy(v)[None, None].float() for v in (d, inside))
        return torch.cat([d / 255, inside, torch.zeros_like(d)], 1)


class Segmentation:
    """Regions from a point on every third pixel: masks SAM is sure of, without near copies, small ones on top."""

    def __init__(self, source, device):
        from transformers import Sam2Model

        name, options = source
        self.device = device
        self.model = Sam2Model.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        return region_colours(torch.from_numpy(self.regions(rgba))[None])

    def regions(self, rgba, sure=0.6, same=0.7, least=5):
        inside = rgba[..., 3] > 127
        ys, xs = np.nonzero(inside)
        pick = (ys % 3 == 1) & (xs % 3 == 1)
        if not pick.any():  # smaller than the grid
            return inside.astype(np.uint8)
        # the model's own preparation: 1024 px, ImageNet mean and spread
        page = torch.from_numpy(np.asarray(enlarge(rgba)).copy()).to(self.device).permute(2, 0, 1)[None].float() / 255
        page = F.interpolate(page, size=(1024, 1024), mode="bilinear", align_corners=False)
        mean, spread = (torch.tensor(v, device=self.device).view(1, 3, 1, 1) for v in ((.485, .456, .406), (.229, .224, .225)))
        points = torch.tensor(np.stack([xs[pick], ys[pick]], -1) + 0.5, device=self.device).float() * (1024 / 32)
        with torch.autocast("cuda", torch.bfloat16, enabled=page.is_cuda):
            out = self.model(pixel_values=(page - mean) / spread, input_points=points[None, :, None],
                             input_labels=torch.ones(1, len(points), 1, dtype=torch.int, device=self.device))
        masks, scores = out.pred_masks[0].flatten(0, 1).float(), out.iou_scores[0].flatten().float().cpu()
        found = (F.adaptive_avg_pool2d(masks.sigmoid(), 32).cpu().numpy() > 0.5) & inside
        kept = []
        for i in scores.argsort(descending=True).tolist():
            m = found[i]
            if scores[i] < sure or m.sum() < least:
                continue
            if all((m & k).sum() / (m | k).sum() < same for k in kept):
                kept.append(m)
        regions = inside.astype(np.uint8)  # 1: inside the shape, in no region of its own
        for n, m in enumerate(sorted(kept, key=lambda m: -m.sum())[:250]):
            regions[m] = n + 2
        return regions


class Pose:
    def __init__(self, source, device):
        import scipy  # noqa: F401 - the processor imports it late, with a less clear error
        from transformers import AutoImageProcessor, VitPoseForPoseEstimation

        name, options = source
        self.read, self.device = AutoImageProcessor.from_pretrained(name, **options, **_pil()), device
        self.model = VitPoseForPoseEstimation.from_pretrained(name, **options).to(device).eval()

    def __call__(self, rgba):
        """Found twice, on the smooth and on the hard-pixel enlargement: the surer one counts."""
        found = [self.find(rgba, how) for how in (Image.Resampling.BICUBIC, Image.Resampling.NEAREST)]
        return draw_pose(torch.from_numpy(max(found, key=lambda r: r[1])[0])[None])

    def find(self, rgba, how):
        ys, xs = np.nonzero(rgba[..., 3] > 127)
        x0, y0 = xs.min(), ys.min()
        box = [[[v * SCALE for v in (x0, y0, xs.max() + 1 - x0, ys.max() + 1 - y0)]]]
        given = self.read(enlarge(rgba, how), boxes=box, return_tensors="pt").to(self.device)
        out = self.model(**given, dataset_index=torch.zeros(1, dtype=torch.long, device=self.device))  # 0: its COCO head
        r = self.read.post_process_pose_estimation(out, boxes=box)[0][0]
        return coco_joints((r["keypoints"] / SCALE).cpu().numpy()), r["scores"].mean().item()


def coco_joints(k):
    """COCO's 17 points -> the 15 joints. Head: between eyes and ears. Neck: between the shoulders. The ankle point moves
    down 0.7 px, into the foot."""
    j = np.ones((15, 3), np.float32)
    j[0, :2], j[1, :2], j[2, :2] = k[1:5].mean(0), k[0], k[5:7].mean(0)
    for first, points in ((3, (6, 8, 10)), (6, (5, 7, 9)), (9, (12, 14, 16)), (12, (11, 13, 15))):
        j[first:first + 3, :2] = k[list(points)]
    j[[11, 14], 1] += 0.7
    j[:, :2] = j[:, :2].clip(0, 32)
    return j


ESTIMATORS = {"depth": Depth, "segmentation": Segmentation, "pose": Pose}


def load_estimator(kind, device, name="", allow_download=True):
    """The model that makes depth, segmentation or pose maps. name: another Hugging Face id or a local folder."""
    repo, revision = MODELS[kind]
    options = {"local_files_only": not allow_download, **({} if name else {"revision": revision})}
    try:
        return ESTIMATORS[kind]((name or repo, options), device)
    except ImportError as e:
        raise RuntimeError(f"{kind} maps need the transformers and scipy packages (pip install 'transformers>=4.57' scipy), "
                           f"or connect a ready-made map: {e}") from e
    except (OSError, ValueError) as e:
        hint = "check the name and the connection" if allow_download else "turn on allow_download to fetch it"
        raise RuntimeError(f"The {kind} map model {name or repo} could not be loaded; {hint}: {e}") from e


def erased(sprite, area):
    """The inpaint map as a picture: sprite [1, 4, 32, 32] in -1..1 and area [1, 1, 32, 32] (1 = redraw) -> RGBA [1, 4, 32, 32]
    in 0..1. Half opacity marks the area, so that no sprite can be mistaken for it."""
    left = shape(sprite) * (1 - area)
    return torch.cat([(sprite[:, :3] + 1) / 2 * left + area * torch.tensor(MAGENTA).view(1, 3, 1, 1), left + area / 2], 1)


def drawing(sprite):
    """The rough map: a placeholder [1, 4, 32, 32] in -1..1 -> RGBA in 0..1, black where clear. The net reads it as it is."""
    inside = shape(sprite)
    return torch.cat([(sprite[:, :3] + 1) / 2 * inside, inside], 1)


def swatches(colours):
    """The palette map as a picture: colours [K, 3] in 0..1, at most 16 -> RGBA [1, 4, 32, 32], 8x8 pixels each."""
    out = torch.zeros(1, 4, 32, 32)
    for i, colour in enumerate(colours):
        y, x = divmod(i, 4)
        out[0, :3, y * 8:y * 8 + 8, x * 8:x * 8 + 8] = colour[:, None, None]
        out[0, 3, y * 8:y * 8 + 8, x * 8:x * 8 + 8] = 1
    return out


def colour_grid(colours):
    """colours [B, K, 3] in 0..1 -> [B, 125, 32, 32]: a 5x5x5 grid of colour space, the same at every pixel. Each colour is
    spread over the 8 grid points around it, so its value can be read back. The order of the colours makes no difference, and neither do repeats."""
    b, k = colours.shape[:2]
    at = colours.clamp(0, 1) * 4
    low = at.floor().clamp(max=3)
    share = at - low
    grid = torch.zeros(b, 125, device=colours.device)
    for corner in range(8):
        step = torch.tensor([corner >> 2 & 1, corner >> 1 & 1, corner & 1], device=colours.device)
        weight = torch.where(step.bool(), share, 1 - share).prod(-1)
        place = ((low + step) * torch.tensor([25, 5, 1], device=colours.device)).sum(-1).long()
        grid = grid.scatter_reduce(1, place, weight.to(grid), "amax")
    return grid[:, :, None, None].expand(-1, -1, 32, 32)


def colours_of(sprite, count=16, steps=8):
    """The sprite's own main colours, [1, count, 3] in 0..1: k-means in OKLab on the opaque pixels, starting from the colours
    furthest apart; each centre is then replaced by the sprite's own nearest colour. Fewer colours than `count`: repeats."""
    rgb = ((sprite[0, :3] + 1) / 2).flatten(1).T[shape(sprite).flatten().bool()]
    lab = oklab(rgb)
    centres, distance = [lab[lab[:, 0].argmin()]], None   # the darkest first
    for _ in range(count - 1):
        away = (lab - centres[-1]).norm(dim=-1)
        distance = away if distance is None else torch.minimum(distance, away)
        centres.append(lab[distance.argmax()])
    centres = torch.stack(centres)
    for _ in range(steps):
        mine = F.one_hot(torch.cdist(lab, centres).argmin(-1), count).to(lab)
        size = mine.sum(0)[:, None]
        centres = torch.where(size > 0, mine.T @ lab / size.clamp(min=1), centres)
    return rgb[torch.cdist(centres, lab).argmin(-1)][None]


def held(x):
    """An inpaint map [B, 5, 32, 32] -> the hook that keeps the sprite outside the area: x0 [B, 4, 32, 32], t -> x0."""
    opaque, area = x[:, 3:4], x[:, 4:]
    source = torch.cat([(x[:, :3] * 2 - 1) * opaque, opaque * 2 - 1], 1)
    return lambda x0, t: torch.where(area.to(x0) > 0, x0, source.to(x0))


def check_rgba(kind, image):
    """IMAGE [B, 32, 32, 4] of an inpaint, palette or rough map -> what the net reads."""
    wrong = ValueError(f"This isn't {'an' if kind == 'inpaint' else 'a'} {kind} map, which this ControlNet needs: {LAYOUT[kind]}. "
                       f"To make one, use Pixel Art ControlNet Map with kind {kind}")
    if image.ndim != 4 or tuple(image.shape[1:]) != (32, 32, 4):
        raise wrong
    x = image.detach().cpu().float().permute(0, 3, 1, 2)
    rgb, alpha, slack = x[:, :3], x[:, 3:], 2.01 / 255
    if kind == "inpaint":
        area = ((alpha - 0.5).abs() <= slack).float()
        marked = ((rgb - torch.tensor(MAGENTA).view(1, 3, 1, 1)).abs().amax(1, keepdim=True) <= slack) | (area == 0)
        if not area.flatten(1).any(1).all() or not marked.all() or not ((alpha.round() - alpha).abs() * (1 - area) <= slack).all():
            raise wrong
        left = (alpha > 0.5).float() * (1 - area)
        return torch.cat([rgb * left, left, area], 1)
    if kind == "rough":
        inside = (alpha > 0.5).float()
        if not inside.flatten(1).any(1).all() or not ((alpha - inside).abs() <= slack).all():
            raise wrong
        return torch.cat([rgb * inside, inside], 1)
    maps = []
    for picture, inside in zip(rgb, alpha[:, 0] > 0.5):
        colours = torch.unique(picture[:, inside].T, dim=0)
        if not 4 <= len(colours) <= 16:
            raise wrong
        maps.append(colour_grid(colours[None]))
    return torch.cat(maps)


def check_map(kind, image):
    """IMAGE [B, 32, 32, 3] in the layout of `kind` -> [B, 3, 32, 32]. Anything else is an error: the net would read it as
    noise. Two levels of 255 are allowed for, so a map may be saved as PNG and loaded again. Inpaint, palette and rough: check_rgba."""
    if kind in ("inpaint", "palette", "rough"):
        return check_rgba(kind, image)
    if image.ndim != 4 or tuple(image.shape[1:]) != (32, 32, 3):
        size = "x".join(str(n) for n in image.shape[1:])
        raise ValueError(f"A ControlNet map is a 32x32 RGB picture, not {size} (height x width x channels). To use a sprite, "
                         "connect it to Pixel Art ControlNet Map first")
    x = image.detach().cpu().float().permute(0, 3, 1, 2)
    slack = 2.01 / 255

    def flat(v):  # every value 0 or 1
        return bool((torch.minimum(v.abs(), (v - 1).abs()) <= slack).all())

    r, g, b = x.unbind(1)
    drawn = x.amax(1) > slack
    empty = lambda v: bool((v.abs() <= slack).all())  # noqa: E731
    if kind == "edge":
        ok = flat(r) and flat(g) and empty(b) and not ((r > 0.5) & (g < 0.5)).any()
    elif kind == "scribble":
        ok = flat(r) and empty(g) and empty(b)
    elif kind == "depth":
        ok = flat(g) and empty(b) and empty(r[g < 0.5]) and bool((r[g > 0.5] >= 0.1 - slack).all())
    elif kind == "segmentation":
        ok = bool((x.amin(1)[drawn] >= 0.15 - slack).all())
    else:
        colours = torch.tensor([(0, 0, 0), *BONE_COLOURS]).float()
        colours = torch.cat([colours, colours / 2])
        off = (x.permute(0, 2, 3, 1)[..., None, :] - colours).abs().amax(-1).amin(-1)
        ok = bool((off <= slack).all()) and not (empty(g) and empty(b))  # red alone is a scribble map
    if not ok or not drawn.flatten(1).any(1).all():
        raise ValueError(f"This isn't {'an' if kind == 'edge' else 'a'} {kind} map, which this ControlNet needs: {LAYOUT[kind]}. "
                         f"To make one from a sprite, use Pixel Art ControlNet Map with kind {kind}")
    return x
