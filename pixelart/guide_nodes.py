"""Nodes for the sampler guides (guides.py), item sets (itemset.py) and best-of-N reranking (rerank.py)."""

import numpy as np
import torch

from . import flare
from . import guides as gd
from . import itemset
from . import palette as pal
from . import rerank as rr
from .clip import ClipEncode
from .sampling import native, sample


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes

GUIDE = ("PIXEL_GUIDE", {"tooltip": "Earlier guides to chain with this one"})


class StructureGuide:
    CATEGORY = "Pixel Art/Guides"
    FUNCTION = "build"
    RETURN_TYPES = ("PIXEL_GUIDE", "MASK")
    RETURN_NAMES = ("guides", "silhouette")
    DESCRIPTION = (
        "Steer a sprite into a shape: the sampler pulls its estimate's transparency toward the silhouette (and its "
        "colours toward an optional colour layout) from t = 1 down to t_end, then lets the model finish the "
        "details. The model redraws its own outline on the new edge. Shape: a mask (1 = sprite, or Load Image's "
        "transparency with invert on), a closed outline drawing that is filled into a silhouette (thin lines alone "
        "are ignored by the model), or a preset. Research defaults: strength 1, t_end 0.2 (held-out silhouette IoU "
        "0.70 -> 0.91 on the Regular model, 0.90 on Turbo 10-step). Masks the subject cannot fill (a thin star) are "
        "partly resisted. Connect to Pixel Art Sampler's guides input."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "shape": (["mask", "outline (filled)", *gd.PRESETS], {
                    "default": "mask",
                    "tooltip": "mask: the mask input as the silhouette. outline (filled): the mask is a closed line "
                    "drawing; everything inside it becomes the silhouette. The rest are built-in silhouettes."}),
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "t_end": ("FLOAT", {"default": 0.2, "min": 0.0, "max": 1.0, "step": 0.05,
                                    "tooltip": "the guide acts from t = 1 (noise) down to t_end; lower follows the "
                                    "shape more closely"}),
                "exact": ("BOOLEAN", {"default": False,
                                      "tooltip": "off: the pull fades to 0 at t_end. on: full strength down to t_end "
                                      "(hits the mask exactly; outlines still drawn)"}),
                "invert_mask": ("BOOLEAN", {"default": False,
                                            "tooltip": "on for Load Image's MASK of a shape PNG (1 = transparent)"}),
            },
            "optional": {
                "mask": ("MASK", {"tooltip": "Any size; reduced to 32x32 (area mean > 0.5)"}),
                "layout": ("IMAGE", {"tooltip": "Optional colour layout for the whole canvas (RGBA, or RGB with "
                                     "layout_mask); its transparent areas are guided to stay empty"}),
                "layout_mask": ("MASK", {"tooltip": "Load Image's MASK for an RGB layout (1 = transparent)"}),
                "layout_strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "layout_block": ([4, 8, 2], {"default": 4,
                                             "tooltip": "the layout guides k x k block means; detail inside a block "
                                             "stays free"}),
                "guides": GUIDE,
            },
        }

    def build(self, shape, strength, t_end, exact, invert_mask, mask=None, layout=None, layout_mask=None,
              layout_strength=1.0, layout_block=4, guides=None):
        sil = None
        if shape in gd.PRESETS:
            sil = gd.preset(shape)
        elif mask is not None:
            m = 1 - mask.float() if invert_mask else mask.float()
            outline = shape == "outline (filled)"
            sil = gd.to_canvas(m, outline)
            if outline:
                sil = gd.fill_closed(sil)
        lay = None if layout is None else gd.layout_target(layout, layout_mask)
        if sil is None and lay is None:
            raise ValueError("Pixel Art Structure Guide needs a mask (or a preset shape) or a layout image")
        hook = gd.structure_hook(sil, lay, strength, t_end, exact, layout_strength, int(layout_block))
        out = sil if sil is not None else torch.zeros(gd.SIZE, gd.SIZE, dtype=torch.bool)
        return gd.chain(guides, gd.X0Guide("structure", hook, sil)), out.float()[None]


class SymmetryGuide:
    CATEGORY = "Pixel Art/Guides"
    FUNCTION = "build"
    RETURN_TYPES = ("PIXEL_GUIDE",)
    RETURN_NAMES = ("guides",)
    DESCRIPTION = (
        "Mirror-symmetric sprites for front views: inside the t window the sampler averages its estimate with its "
        "mirror image. Strength 1 on [0.5, 1] levels dominoes, gates, crabs, chests and shields while late details "
        "(pips, shading) stay free (mirror IoU 0.90 -> 0.99 on the Regular model, at no extra model calls). "
        "Characters holding something turn into a mirror image at 1 (a second sword): use 0.5, or leave this off "
        "for them. Connect to Pixel Art Sampler's guides input."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "strength": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05,
                                       "tooltip": "1 = exactly symmetric inside the window; 0.5 (or off) for "
                                       "characters holding things"}),
                "t_start": ("FLOAT", {"default": 0.5, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "the guide acts for t_start <= t <= t_end (1 = noise); 0 also "
                                      "mirrors the fine detail"}),
                "t_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
                "axis": (["horizontal", "vertical"], {"default": "horizontal",
                                                      "tooltip": "horizontal mirrors left and right (front views); "
                                                      "vertical mirrors top and bottom (untested)"}),
            },
            "optional": {"guides": GUIDE},
        }

    def build(self, strength, t_start, t_end, axis, guides=None):
        return (gd.chain(guides, gd.X0Guide("symmetry", gd.symmetry_hook(strength, t_start, t_end, axis))),)


class AutoguidanceNode:
    CATEGORY = "Pixel Art/Guides"
    FUNCTION = "build"
    RETURN_TYPES = ("PIXEL_GUIDE",)
    RETURN_NAMES = ("guides",)
    DESCRIPTION = (
        "Opt-in autoguidance (Karras et al. 2024) for the Regular (teacher) model: each step also runs a weaker "
        "version of the same model on the prompt and pushes away from it, v += scale (v - v_weak). It acts at high "
        "noise (t > 0.75, where the Regular model's guidance is off), so it changes composition, not detail: more "
        "domino dividing lines, steadier views, teapot variety kept. weak_model: an early checkpoint of the same "
        "release (e.g. its EMA at 30k steps, loaded with a second Pixel Art Model node); without it, the same model "
        "with its looped core run once (milder; safer on hands, weaker on dominoes). It can drift off-prompt on rare "
        "prompts (a spider face turned into a goblin): use scale 0.5 there. About +55% sampling time."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "scale": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                    "tooltip": "0.5-1; 2 over-cooks (blotches, extra colours)"}),
                "t_start": ("FLOAT", {"default": 0.4, "min": 0.0, "max": 1.0, "step": 0.05,
                                      "tooltip": "acts for t_start <= t <= t_end; below 0.4 it changes nothing and "
                                      "only costs time"}),
                "t_end": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 1.0, "step": 0.05}),
            },
            "optional": {
                "weak_model": ("PIXEL_MODEL", {"tooltip": "An early safetensors checkpoint of the same Regular "
                                               "model; empty = the same model with its core run once"}),
                "guides": GUIDE,
            },
        }

    def build(self, scale, t_start, t_end, weak_model=None, guides=None):
        return (gd.chain(guides, gd.Autoguide(weak_model, scale, t_start, t_end)),)


class ItemSetSampler:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK")
    RETURN_NAMES = ("rgba", "transparency")
    DESCRIPTION = (
        "A matched set: one sprite per line of prompts (iron sword / gold sword / wooden sword ...), all from the "
        "same seed's noise, with every sprite also attending to the first one (the anchor) in the chosen blocks. "
        "The set shares one design (length, angle, guard shape, rim) while each line keeps its own material and "
        "colour; the first sprite is exactly what the Sampler draws alone. Research: sword sets 0.63 -> 0.78 "
        "silhouette agreement, shields 0.93 -> 0.99 (enc,dec, weight 1). Not for turnarounds (sharing makes the views "
        "identical): use Pixel Art Turnaround. Native safetensors only."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = _core().Sampler.INPUT_TYPES()
        req, opt = types["required"], types["optional"]
        return {
            "required": {
                "model": req["model"],
                "clip": ("CLIP",),
                "prompts": ("STRING", {
                    "multiline": True,
                    "default": "iron sword, side view\ngold sword, side view\nwooden sword, side view\n"
                    "obsidian sword, side view",
                    "tooltip": "One item per line; the first line is the anchor the others follow. Write the whole "
                    "item on every line."}),
                "share_blocks": (list(itemset.BLOCKS), {
                    "default": "enc,dec",
                    "tooltip": "enc,dec: same design, new colour (research default). core: looser. off: same seed "
                    "only"}),
                "share_weight": ("FLOAT", {"default": 1.0, "min": 0.0, "max": 4.0, "step": 0.05,
                                           "tooltip": "weight of the anchor's tokens (1 = plain concatenation)"}),
                "seed": req["seed"],
                "steps": req["steps"],
                "guidance": req["guidance"],
                "preview_every": req["preview_every"],
            },
            "optional": {
                "solver": opt["solver"],
                "scheduler": opt["scheduler"],
                "core_loops": opt["core_loops"],
                "palette": opt["palette"],
                "guides": opt["guides"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, clip, prompts, share_blocks, share_weight, seed, steps, guidance, preview_every,
                 solver="checkpoint", scheduler="pixel_art_uniform", core_loops=0, palette=None, guides=None):
        from comfy import model_management as mm

        lines = [p.strip() for p in prompts.splitlines() if p.strip()]
        if not lines:
            raise ValueError("prompts needs at least one line")
        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art Item Set Sampler needs a native safetensors Solstice model")
        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        encoder = ClipEncode()
        encoded = [encoder.encode(model, clip, p)[0] for p in lines]
        dev = backend.device
        cond = tuple(torch.cat([e[1][i] for e in encoded]).to(dev) for i in range(3))
        uncond = tuple(torch.cat([e[2][i] for e in encoded]).to(dev) for i in range(3))
        n = len(lines)
        steps = steps or backend.steps
        if share_weight > 0:  # the sharing patches attention modules, which Flare's own kernels would skip
            backend = flare.eager(backend, "item set sharing (share_weight above 0)")
        with itemset.shared(backend.model, share_blocks, share_weight):
            x = sample(
                backend,
                cond,
                uncond,
                steps,
                guidance,
                seed,
                native(backend.sampler) if solver == "checkpoint" else solver,
                core._progress(model.family, steps, preview_every, 256),
                mm.throw_exception_if_processing_interrupted,
                scheduler,
                shape=(n, 4, 32, 32),
                init=lambda noise: noise[:1].expand_as(noise).clone(),
                x0_hook=gd.x0_hook(guides, pal.guide(palette)),
                autoguide=core.autoguide_call(guides, model, backend),
            )
        image = core.rgba(pal.snap(x, palette), model.family).float() / 255
        return image, 1 - image[..., 3]


class Reranker:
    CATEGORY = "Pixel Art"
    FUNCTION = "rank"
    RETURN_TYPES = ("IMAGE", "MASK", "IMAGE", "STRING")
    RETURN_NAMES = ("top", "transparency", "ranked", "report")
    DESCRIPTION = (
        "Best-of-N: score a batch of sprites (Pixel Art Sampler with batch_size 16-32 on a Turbo model) and keep the "
        "best top_k. structure = fragments, stray pixels, holes, off-centre, edge contact, outline gaps (+ mirror "
        "symmetry when a Symmetry Guide is in guides, + silhouette match when a Structure Guide is); siglip = SigLIP "
        "image-text match to prompt (views, object identity; skipped if the SigLIP model is not available); "
        "self-loss = the connected model's own denoising loss for its conditioning (anatomy such as hands; best "
        "with the Regular model). auto = structure + siglip, + self-loss for hands, fingers, paws and claws when a "
        "model is connected. The scores agree with the eye only loosely (they mostly remove the worst ~10%), so "
        "ranked returns the whole batch best first and report lists every score: make the final pick by eye."
    )

    @classmethod
    def INPUT_TYPES(cls):
        return {
            "required": {
                "images": ("IMAGE", {"tooltip": "RGBA sprites (a Sampler's rgba output)"}),
                "metric": (list(rr.METRICS), {"default": "auto"}),
                "top_k": ("INT", {"default": 4, "min": 1, "max": 256}),
                "prompt": ("STRING", {"default": "", "tooltip": "the sprites' prompt, for siglip (and auto's "
                                      "hands check)"}),
            },
            "optional": {
                "guides": ("PIXEL_GUIDE", {"tooltip": "The guides the sprites were drawn with: a Structure Guide "
                           "adds silhouette match, a Symmetry Guide adds mirror symmetry"}),
                "model": ("PIXEL_MODEL", {"tooltip": "self-loss: native safetensors Solstice, ideally the Regular "
                          "model"}),
                "conditioning": ("PIXEL_CONDITION", {"tooltip": "self-loss: the sprites' prompt encoded for model"}),
                "siglip_model": ("STRING", {"default": rr.SIGLIP_DEFAULT,
                                            "tooltip": "Hugging Face id or local folder of a SigLIP model"}),
                "allow_download": ("BOOLEAN", {"default": False,
                                               "tooltip": "let transformers fetch the SigLIP model into the HF "
                                               "cache (about 3.5 GB); off = local files only"}),
            },
        }

    @torch.inference_mode()
    def rank(self, images, metric, top_k, prompt, guides=None, model=None, conditioning=None,
             siglip_model=rr.SIGLIP_DEFAULT, allow_download=False):
        from comfy import model_management as mm

        if images.shape[-1] != 4:
            raise ValueError("Pixel Art Reranker scores RGBA sprites (the Sampler's rgba output)")
        u8 = rr.to_uint8(images)
        n = len(u8)
        have_model = model is not None and conditioning is not None
        terms = rr.plan(metric, prompt, have_model)
        notes, table = [], {}
        sym = gd.symmetric(guides)
        if "structure" in terms:
            table["structure"] = [rr.badness(rr.structure_metrics(x), sym) for x in u8]
        if "siglip" in terms:
            if prompt.strip():
                scores, why = rr.siglip_scores(u8, prompt.strip(), siglip_model, mm.get_torch_device(), allow_download)
            else:
                scores, why = None, "SigLIP skipped (no prompt)"
            if scores is None:
                notes.append(why)
                if not table:  # siglip alone was asked for: fall back to structure
                    table["structure"] = [rr.badness(rr.structure_metrics(x), sym) for x in u8]
                    notes.append("ranked by structure instead")
            else:
                table["siglip"] = list(-scores)
        if "self-loss" in terms:
            if not have_model:
                raise ValueError("metric self-loss needs the model and conditioning inputs")
            table["self-loss"] = list(self._self_loss(model, conditioning, images))
        sil = gd.silhouette(guides)
        iou = None
        if sil is not None and tuple(u8.shape[1:3]) == tuple(sil.shape):
            iou = np.array([rr.silhouette_iou(x, sil.numpy()) for x in u8])
        order, total = rr.rank(table, iou)
        k = min(top_k, n)
        top = images[torch.as_tensor(order[:k].copy())]
        ranked = images[torch.as_tensor(order.copy())]
        shown = {t: (-np.asarray(v) if t == "siglip" else np.asarray(v)) for t, v in table.items()}
        if iou is not None:
            shown["mask IoU"] = iou
        lines = [f"Pixel Art Reranker: {n} sprites, terms {' + '.join(shown) or 'none'} (z-scores summed, lower "
                 "total = better; higher siglip and mask IoU are better)", *notes,
                 "rank  index   total  " + "  ".join(f"{t:>10}" for t in shown)]
        for r, i in enumerate(order):
            lines.append(f"{r + 1:>4}  {i:>5}  {total[i]:+.2f}  " + "  ".join(f"{v[i]:>10.4f}" for v in shown.values()))
        report = "\n".join(lines)
        print(report)
        return top, 1 - top[..., 3], ranked, report

    @staticmethod
    def _self_loss(model, conditioning, images):
        if model.family != "Solstice" or model.path.suffix == ".onnx" or conditioning[0] != "Solstice":
            raise ValueError("self-loss needs a native safetensors Solstice model and its conditioning")
        backend = _core()._checked_backend(model, 0, False)
        x = images.float().clamp(0, 1)
        opaque = (x[..., 3:] >= 0.5).float()
        x0 = torch.cat([(x[..., :3] * 2 - 1) * opaque, opaque * 2 - 1], -1).permute(0, 3, 1, 2).to(backend.device)
        n = x0.shape[0]
        cond = tuple(c.to(backend.device).expand(n, *c.shape[1:]) for c in conditioning[1])
        return rr.self_loss(lambda xt, t: backend.call(xt, t, cond, 4.0, None), x0)
