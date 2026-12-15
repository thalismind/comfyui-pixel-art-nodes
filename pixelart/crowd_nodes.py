"""Pixel Art NPC Crowd node (crowd.py): a theme -> a crowd of varied, clean, distinct adult townsfolk."""

import numpy as np
import torch

from . import crowd
from . import palette as pal
from .clip import ClipEncode
from .sampling import native, sample


def _core():
    """pixelart.nodes, imported late: it registers this module's nodes at the end of its own import."""
    from . import nodes

    return nodes


def _list_input(key, tooltip):
    return ("STRING", {"default": crowd.DEFAULTS[key], "tooltip": tooltip})


class NPCCrowd:
    CATEGORY = "Pixel Art"
    FUNCTION = "generate"
    RETURN_TYPES = ("IMAGE", "MASK", "STRING", "STRING", "STRING", "IMAGE")
    RETURN_NAMES = ("sprites", "transparency", "prompts", "names", "manifest", "rejected")
    DESCRIPTION = (
        "A town's worth of NPC sprites from one theme: varied but in one drawing style, every one a clothed adult, "
        "no near-duplicates. Each NPC's prompt comes from an attribute grammar (profession, outfit piece and prop "
        "from the theme; gender, age, build, skin tone, hair, beard, garment and colour, accessory each drawn from "
        "its own shuffled list, so no look is tied to a profession). The node draws count x oversample NPCs (one "
        "seed each: seed + i), drops the unclean (fragments, stray pixels, off-centre, cut off by the canvas edge, "
        "legless busts) and near-duplicates (SigLIP image distance, or silhouette + colour overlap without SigLIP), "
        "then picks the count most distinct by farthest-point. Outputs the sprites, the prompts and names (one per "
        "line, for Asset Pack Add), a JSON manifest (name like baker_03, attributes, seed, prompt; the rejected "
        "with reasons) and the rejected sprites. Optional palette lock (Endesga 32 keeps skin tones); skin_ramp adds "
        "the pale-to-deep skin colours a palette lacks (a palette reduced from a crowd turned light skin yellow). "
        "Native safetensors Solstice "
        "(PyTorch); tuned on the d62-1211 Regular model."
    )

    @classmethod
    def INPUT_TYPES(cls):
        types = _core().Sampler.INPUT_TYPES()
        req, opt = types["required"], types["optional"]
        return {
            "required": {
                "model": req["model"],
                "clip": ("CLIP",),
                "theme": ("STRING", {
                    "multiline": True,
                    "default": "market town",
                    "tooltip": "A preset (market town, harbour town, castle, desert caravan; fantasy town = market "
                    "town) or one profession per line: 'profession: outfit piece | prop; prop; prop' (outfit and "
                    "props optional). Presets and lines can be mixed. Keep lines short: prompts over 64 tokens lose "
                    "their end (the view words)."}),
                "count": ("INT", {"default": 48, "min": 1, "max": 256, "tooltip": "NPCs in the crowd"}),
                "seed": req["seed"],
                "oversample": ("FLOAT", {"default": 2.0, "min": 1.0, "max": 4.0, "step": 0.25,
                                         "tooltip": "draw count x oversample NPCs and keep the count most distinct "
                                         "clean ones (2: about 97 of 100 are usable, so 2x leaves room to pick)"}),
                "steps": req["steps"],
                "guidance": req["guidance"],
            },
            "optional": {
                "genders": _list_input("genders", "Comma separated; 'woman' and 'man' keep every NPC an adult"),
                "ages": _list_input("ages", "Comma separated: adult, middle-aged, elderly (repeat a value to use it "
                                    "more often). Adults only: words for children and teens are refused"),
                "builds": _list_input("builds", "Comma separated body builds"),
                "skins": _list_input("skins", "Comma separated skin tones, described by colour (never ethnicity). "
                                     "'olive skin' draws green skin on d62-1211 and is replaced by 'light brown skin'"),
                "hair_colours": _list_input("hair_colours", "Comma separated; elderly NPCs are mostly grey or white"),
                "hair_styles": _list_input("hair_styles", "Comma separated: short, long, curly... bun and ponytail "
                                           "read 'brown hair in a bun'; cropped is sometimes a bald head"),
                "garments": _list_input("garments", "Comma separated; every NPC wears one (men get a tunic instead "
                                        "of a dress)"),
                "garment_colours": _list_input("garment_colours", "Comma separated garment colours"),
                "accessories": _list_input("accessories", "Comma separated; 'none' entries leave some NPCs without"),
                "view": ("STRING", {"default": crowd.VIEW, "tooltip": "Words ending every prompt"}),
                "palette": opt["palette"],
                "skin_ramp": ("BOOLEAN", {"default": False,
                                          "tooltip": "With a palette: add the pale-to-deep skin ramp colours it "
                                          "lacks, so light skin does not turn yellow (for palettes reduced from "
                                          "images; colour-matched palettes only). Off keeps the palette exact; the "
                                          "manifest notes a palette with no light skin tone"}),
                "dedupe": (list(crowd.DEDUPE), {
                    "default": "auto",
                    "tooltip": "auto: SigLIP image distance when the SigLIP model is available, plus silhouette + "
                    "colour overlap; silhouette+colour needs no model; off keeps look-alikes"}),
                "dedupe_threshold": ("FLOAT", {"default": crowd.EMB_DUP, "min": 0.0, "max": 0.3, "step": 0.01,
                                               "tooltip": "SigLIP distance under which two NPCs are near-duplicates"}),
                "full_figure": ("BOOLEAN", {"default": True,
                                            "tooltip": "Reject legless busts (a short figure cut flat at the "
                                            "bottom)"}),
                "siglip_model": ("STRING", {"default": crowd.SIGLIP_DEFAULT,
                                            "tooltip": "Hugging Face id or local folder of a SigLIP model"}),
                "allow_download": ("BOOLEAN", {"default": False,
                                               "tooltip": "let transformers fetch the SigLIP model (about 0.8 GB) "
                                               "into the HF cache; off = local files only"}),
                "batch_size": ("INT", {"default": 32, "min": 1, "max": 256,
                                       "tooltip": "NPCs sampled together (lower it on small GPUs)"}),
                "solver": opt["solver"],
                "scheduler": opt["scheduler"],
                "core_loops": opt["core_loops"],
            },
        }

    @torch.inference_mode()
    def generate(self, model, clip, theme, count, seed, oversample, steps, guidance, genders=None, ages=None,
                 builds=None, skins=None, hair_colours=None, hair_styles=None, garments=None, garment_colours=None,
                 accessories=None, view=crowd.VIEW, palette=None, skin_ramp=False, dedupe="auto",
                 dedupe_threshold=crowd.EMB_DUP, full_figure=True, siglip_model=crowd.SIGLIP_DEFAULT,
                 allow_download=False, batch_size=32, solver="checkpoint", scheduler="pixel_art_uniform",
                 core_loops=0):
        from comfy import model_management as mm

        if model.family != "Solstice" or model.path.suffix == ".onnx":
            raise ValueError("Pixel Art NPC Crowd needs a native safetensors Solstice model (PyTorch only, no ONNX)")
        if dedupe not in crowd.DEDUPE:
            raise ValueError(f"dedupe must be one of {', '.join(crowd.DEDUPE)}")
        crowd.check_words(view, "view")
        professions = crowd.parse_theme(theme)
        attrs, notes = crowd.attributes(genders=genders, ages=ages, builds=builds, skins=skins,
                                        hair_colours=hair_colours, hair_styles=hair_styles, garments=garments,
                                        garment_colours=garment_colours, accessories=accessories)
        n = crowd.pool_size(count, oversample)
        pool = crowd.specs(professions, n, seed, attrs, view)

        if palette is not None:
            if skin_ramp:
                palette, note = crowd.with_skin_ramp(palette)
                if note:
                    notes.append(note)
            warn = crowd.skin_warning(palette)
            if warn:
                notes.append(warn)

        core = _core()
        backend = core._checked_backend(model, core_loops, False)
        steps = steps or backend.steps
        dev = backend.device
        encoder = ClipEncode()
        x = self._sample(model, clip, encoder, backend, pool, seed, steps, guidance, palette, batch_size,
                         native(backend.sampler) if solver == "checkpoint" else solver, scheduler,
                         mm.throw_exception_if_processing_interrupted, dev)
        rgba = core.rgba(x, model.family).numpy()

        reasons = [crowd.flags(a, full_figure) for a in rgba]
        ok = np.array([not r for r in reasons])
        sil, colour = crowd.model_free_distances(rgba)
        emb = None
        method = "off" if dedupe == "off" else "silhouette+colour"
        if dedupe in ("auto", "siglip"):
            e, why = crowd.siglip_embed(rgba, siglip_model, mm.get_torch_device(), allow_download)
            if e is None:
                if dedupe == "siglip":
                    raise ValueError(f"dedupe siglip: {why}; set allow_download or use silhouette+colour")
                notes.append(f"{why}: near-duplicates by silhouette + colour only")
            else:
                emb = 1 - e @ e.T
                np.fill_diagonal(emb, np.inf)
                method = "siglip+silhouette+colour"
        if dedupe == "off":
            dup = np.zeros((n, n), bool)
        else:
            dup = crowd.duplicates(sil, colour, emb, dedupe_threshold)
        dist = emb if emb is not None else (sil + colour) / 2
        dist = np.where(np.isfinite(dist), dist, 0.0)
        bad = [crowd.badness(a) if r == [] else 1e9 for a, r in zip(rgba, reasons)]

        order = crowd.pick(ok, dup, dist, bad, count)
        chosen = sorted(order)
        # near-duplicates: clean NPCs left out because they look like one picked
        picked = np.zeros(n, bool)
        picked[chosen] = True
        twins = {i: int(np.nonzero(dup[i] & picked)[0][0]) for i in range(n)
                 if not reasons[i] and not picked[i] and dup[i, picked].any()}
        rejected = [i for i in range(n) if reasons[i] or i in twins]
        if len(chosen) < count:
            notes.append(f"only {len(chosen)} of {count} NPCs passed the checks; raise oversample")
        chosen_specs = [pool[i] for i in chosen]
        names = crowd.names(chosen_specs)
        name_of = dict(zip(chosen, names))
        for i, t in twins.items():
            reasons[i] = [f"near-duplicate of {name_of[t]}"]
        m = crowd.manifest(theme.strip(), seed, count, n, chosen_specs, names,
                           [(pool[i], reasons[i]) for i in rejected], method, notes, seed)
        images = torch.from_numpy(rgba[chosen]).float() / 255 if chosen else torch.zeros(1, 32, 32, 4)
        rej = torch.from_numpy(rgba[rejected]).float() / 255 if rejected else torch.zeros(1, 32, 32, 4)
        print(f"Pixel Art NPC Crowd: {len(chosen)} picked of {n} drawn, {len(rejected) - len(twins)} unclean, "
              f"{len(twins)} near-duplicates ({method})"
              + "".join(f"\n  note: {s}" for s in notes))
        return (images, 1 - images[..., 3], "\n".join(s["prompt"] for s in chosen_specs), "\n".join(names),
                crowd.manifest_json(m), rej)

    @staticmethod
    def _sample(model, clip, encoder, backend, pool, seed, steps, guidance, palette, batch_size, solver, scheduler,
                interrupt, dev):
        from comfy.utils import ProgressBar

        n = len(pool)
        chunks = list(range(0, n, batch_size))
        bar = ProgressBar(len(chunks) * steps)
        hook = pal.guide(palette)
        out = []
        for c, k in enumerate(chunks):
            rows = pool[k:k + batch_size]
            enc = [encoder.encode(model, clip, s["prompt"])[0] for s in rows]
            cond = tuple(torch.cat([e[1][i] for e in enc]).to(dev) for i in range(3))
            uncond = tuple(torch.cat([e[2][i] for e in enc]).to(dev) for i in range(3))

            def init(noise, k=k, m=len(rows)):
                return torch.cat([torch.randn((1, *noise.shape[1:]), device=dev,
                                              generator=torch.Generator(device=dev).manual_seed(seed + k + i))
                                  for i in range(m)])

            def progress(i, x, c=c):
                bar.update_absolute(c * steps + i, len(chunks) * steps)

            x = sample(backend, cond, uncond, steps, guidance, seed + k, solver, progress, interrupt, scheduler,
                       shape=(len(rows), 4, 32, 32), init=init, x0_hook=hook)
            out.append(pal.snap(x, palette))
        return torch.cat(out)
