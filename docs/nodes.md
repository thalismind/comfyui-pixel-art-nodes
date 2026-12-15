# Node options

Options for the loaders and the sampler, weight formats and LoRA files, the guides, item sets, reranking, recolouring and atlas nodes, and the cleanup nodes. Setup and the supported models are in the [README](../README.md); the example workflows and their nodes (Tileset, Region Grid, Outpaint, Prompt Blend, Palette, Edit, Doodle to sprite) are in [example_workflows/README.md](../example_workflows/README.md).

## Text encoder loader

- **`encoder`:** a complete HF encoder directory under `models/text_encoders` (config, tokenizer and weights), the matching offline HF cache entry, a Prism by name, or a pre-quantised fp8 encoder by name: `Solstice T5Gemma-2b fp8`, `Solstice Prism 60M fp8` or `Solstice Prism 140M fp8`. A local folder holding a `model_fp8.safetensors` (with its config and tokenizer) works too.
- **`allow_download`:** on, a Prism or an fp8 encoder downloads from its pinned revision into `models/text_encoders/<repo name>/` with progress on the node, then works offline; an HF cache entry lets transformers fetch a missing encoder into the HF cache (T5Gemma-2b is gated: accept its terms and log in first). Off, a missing encoder is an error that names the folder to fill by hand.
- **`weight_dtype`:** `default`, `fp32`, `bf16`, `fp16` or `fp8`. `default` keeps fp32 on the CPU; on CUDA it is bf16 for T5Gemma (fp16 without bf16 support), fp16 for SigLIP and fp32 for Prism.
- **`fp8`** (CUDA only) stores the encoder's weights as fp8 and computes in bf16: T5Gemma drops from 5.3 GB to 2.7 GB of GPU memory, with sprites that barely change (silhouette 0.970 against fp32, compared with 0.994 for bf16).
- **The `fp8` entries are already fp8.** They load `model_fp8.safetensors` directly, with no conversion and no gated download, on CUDA or the CPU (2.44 GB of GPU memory for T5Gemma-2b, 0.06 GB and 0.13 GB for Prism 60M and 140M). For them, `weight_dtype` sets only the compute dtype: `default` and `fp8` compute in bf16 on CUDA and fp32 on the CPU, `fp32`, `bf16` and `fp16` compute in that dtype. A folder with both full weights and a `model_fp8.safetensors` loads the full weights unless `weight_dtype` is `fp8`; with only the fp8 file, it always loads that file.
- **`weight_dtype` fp8 on the full T5Gemma or Prism weights** still converts them at load as before (CUDA only).
- **Other CLIP loaders** must implement the matching tower, token length, attention mask and pooling; generic SD CLIP is not a substitute.
- The prompt node applies the family's template, and changing the prompt does not reload weights.
- **Old graphs** keep their legacy nodes. The legacy Pixel Art Text Encode node has the `fp8` option too, and its `encoder_path` also takes `Solstice Prism 60M`, `Solstice Prism 140M`, the three fp8 names above (or their repo ids), or a local Prism or fp8 folder.

## Sampler options

- **`steps`:** `0` uses the checkpoint's trained schedule.
- **`solver`:** `checkpoint` (default) runs `pixel_art_euler` or `pixel_art_heun`, the same integrators as the Solstice CLI. Every ComfyUI sampler is also listed; they keep the Regular model's guidance window and self-conditioning. Turbo models are distilled for Euler, so other solvers are for comparison.
- **`scheduler`:** `pixel_art_uniform` (default) is the uniform 1→0 grid every release was trained on. Every ComfyUI scheduler is also listed. Comfy's `simple` matches the uniform grid only when the step count divides 1000, so it changes 30-step Regular and Nyx outputs slightly.
- **`shift`:** rectified-flow timestep shift on the schedule, the SD3/AuraFlow curve `t' = shift·t / (1 + (shift−1)·t)` (Flux: `shift = exp(mu)`). 1 (default) is the trained grid. Above 1 spends more of the steps at high noise (composition), below 1 more at low noise (detail). Turbo models are distilled on shift 1 and can degrade with other values.
- **`guidance`:** 4 is the upstream default.
- **`cuda_graph`** (default off; native safetensors on CUDA) replays the model from CUDA graphs. Sprites are identical and the sampler is much faster: 0.1 s a run instead of 1.4 s for the Solstice example, after a first run of 1.1 s. It needs about 0.1–0.15 GB more at peak.
- **`core_loops`** (default `0`, the checkpoint's own) sets how many times a d62-1211 or l62-1204 model runs its core per evaluation. Both were trained with 3 passes. This setting does not change the two decoder passes in d62-1211. Other values are experimental. Native safetensors only.
- **`preview_every`:** `0` turns previews off and keeps the progress bar.
- **`guides`** (optional socket): a chain of Structure Guide, Symmetry Guide and Autoguidance nodes (see [Guides](#guides)). The x0 guides run in chain order, then the palette guide.
- **`batch_size`** (default 1): draws that many sprites of one prompt, sprite i from seed + i's noise, so any one can be redrawn alone with its seed. Not with a batched condition (Prompt Blend). Feeds Pixel Art Reranker.
- **Outputs:** IMAGE is BHWC RGBA; MASK is 1 where transparent. Use nearest-exact scaling for larger sprites.
- **Caching:** the sampler keeps the loaded model between runs, so a new seed or prompt starts about 0.5 s sooner. ComfyUI's **Unload models** and **Free model and node cache** release it.

## Formats

See [release inventory](../pixelart/catalog.json) for exact paths and default steps/solver. Teacher interval CFG, distilled guidance inputs and r80 teacher self-conditioning are selected automatically. ONNX `bf16` requires CUDA ORT (flagged in the loader tooltip and at queue validation on CPU), `bf16w` stores BF16 weights but computes FP32, and `int8_dynamic` uses CPU. An unsupported graph/provider combination is an error; the plugin does not substitute another checkpoint. Nyx uses native safetensors with 30-step Heun; Nyx ONNX and pickle files are not supported.

LoRAs are safetensors with exact linear module names and `.A`/`.B` or `.lora_A.weight`/`.lora_B.weight` factors. Scale is `strength × alpha/rank` with global `alpha` metadata (default: actual rank). Match the adapter to the checkpoint release. For d62-1211, use [Ghost G1](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/loras/d62-1211/ghost/lora.safetensors) with `spectral style` at strength 1.0 on Regular or Turbo (20, 10, 5 or 2 steps). Keep l62-1204 adapters on l62-1204 weights. Include the adapter's trigger in your prompt. Stack nodes to combine patches; no changes are written back to disk. ONNX graphs are baked and cannot receive native LoRAs.

See [NOTICE](../NOTICE) for pinned sources and licenses. To check local weights, run `python -m scripts.check_matrix /path/to/solstice-62m-pixel-art cpu` (or `cuda`); each exact file gets a two-step real forward smoke test with synthetic conditioning, not an image-quality score.

## Guides

Guides steer sampling without retraining. Each guide node outputs `PIXEL_GUIDE` and takes an optional `guides` input, so they chain; connect the end of the chain to the `guides` input of Pixel Art Sampler or Item Set Sampler (and, for the silhouette and symmetry terms, Pixel Art Reranker). Structure and Symmetry edit the sampler's estimate of the finished sprite (x - t v) inside a t window, like palette guidance, at no extra model calls; they work on the Regular, Guidance 40-step and Turbo models alike with the same settings. Under **Pixel Art → Guides**.

- **Pixel Art Structure Guide** pulls the sprite's transparency toward a silhouette from t = 1 down to `t_end`, and the colour outside it toward empty, then lets the model draw the details and its own outline on the new edge.
  - **`shape`:** `mask` (the `mask` input: 1 on the sprite; any size, reduced to 32×32 by area), `outline (filled)` (the mask is a closed line drawing; everything the border cannot reach becomes the silhouette, and a thin line on a larger canvas is kept), or a preset: `circle`, `shield`, `tall bar`, `wide bar`. Turn on **`invert_mask`** for Load Image's MASK of a shape PNG (1 = transparent). A thin outline on its own is ignored by the model, which is why outlines are filled.
  - **`strength`** (default 1) and **`t_end`** (default 0.2): held-out silhouette IoU 0.70 → 0.91 on the Regular model and 0.70 → 0.90 on Turbo 10-step at these settings; `t_end` 0.4 → 0.89, 0.6 → 0.85. **`exact`** keeps full strength down to `t_end` instead of fading out (hits the mask exactly; outlines are still drawn). Shapes the subject cannot fill (a thin star) are partly resisted.
  - **`layout`** (optional IMAGE, RGBA or RGB with `layout_mask`): a colour layout for the whole canvas. The k×k block means of the estimate (`layout_block`, default 4) move toward the layout's, detail inside a block stays free, and transparent layout areas are guided to stay empty. Red top / blue bottom gives red hoods over blue armour, red potion necks over blue bodies; block 4 with the fade to 0.2 keeps the prompt's materials.
  - The `silhouette` output is the 32×32 mask used, for Preview.
- **Pixel Art Symmetry Guide** averages the estimate with its mirror image for `t_start` ≤ t ≤ `t_end` (defaults 0.5 and 1). At strength 1 the estimate is exactly symmetric inside the window: dominoes straight with a centred line, gates with centred doors, symmetric crab claws, level chests and shields; late details stay free (mirror IoU 0.90 → 0.99 on the Regular model, 0.88 → 0.93 on Turbo 10-step). **Characters holding something** grow a second sword at 1: use 0.5, or leave the guide out. `t_start` 0 also mirrors the fine detail. `axis` horizontal mirrors left and right; vertical (top and bottom) is untested.
- **Pixel Art Autoguidance** (opt-in; the Regular model only, native safetensors): each evaluation also runs a weaker version of the same model on the prompt, and the velocity moves away from it: v += `scale` (v − v_weak), for `t_start` ≤ t ≤ `t_end` (defaults 0.4 and 1; below 0.4 it changes nothing and costs a pass).
  - **`weak_model`:** an early checkpoint of the same release (e.g. its EMA after 30k steps), saved as native safetensors with the release files' `config` metadata and loaded with a second model node (Pixel Art Model (legacy) lists any file in `models/pixel_art`). The early EMAs are not published yet. Empty: the same model with its looped core run once, the milder fallback (keeps hands cleaner, does less for dominoes).
  - It acts at high noise (t > 0.75, where the Regular model's own guidance is off), so it changes composition, not detail: more side dominoes with their dividing line, steadier back views, teapot variety kept. **`scale`** 0.5–1 (default 1); 2 over-cooks (blotches, more colours). It can drift off-prompt on rare prompts ("spider face with eight eyes" became a goblin face on 2 of 8 seeds at 1): use 0.5 there. About +55% sampling time and a second model copy in memory.

## Item Set Sampler

**Pixel Art Item Set Sampler** draws one sprite per line of `prompts` as one batch: every row starts from the same seed's noise, and in the `share_blocks` self-attention blocks every row also attends to the first row's (the anchor's) tokens, weighted by `share_weight` (1 = plain concatenation). The anchor attends only to itself, so the first sprite is exactly what the Sampler draws alone with that seed.

- **`share_blocks`:** `enc,dec` (default: the 16×16 encoder and decoder blocks; same design, new colour), `core` (looser), `enc,core,dec`, or `off` (same seed only). In the research, silhouette agreement across a set went from 0.63 to 0.78 for swords (length, angle, guard shape) and 0.93 to 0.99 for shields (size and rim), with every material kept (iron grey, gold, wood, obsidian) and no material leaks.
- Write the whole item on every line ("gold sword, side view"). Not for turnarounds: sharing at every step makes the views identical. Use **Pixel Art Turnaround** ([below](#turnaround)).
- Native safetensors Solstice only; no CUDA graphs (the patched attention runs eagerly, about 1.3× a plain batch). `guides` and `palette` work as on the Sampler. Outputs one RGBA batch, in line order.

## Reranker

**Pixel Art Reranker** scores a batch of RGBA sprites (Pixel Art Sampler with `batch_size` 16–32, usually on a Turbo model) and returns the best `top_k`, the whole batch `ranked` best first, and a `report` of every score. Each term becomes a z-score over the batch; the sum ranks the sprites.

- **structure:** model-free metrics folded into one badness: fragments (8-connected components), stray pixels, enclosed holes, off-centre, canvas-edge contact, outline coverage and outline gaps. With a Symmetry Guide in `guides`, mirror IoU counts too; with a Structure Guide, silhouette IoU to its mask.
- **siglip:** SigLIP image-text similarity to "pixel art of `prompt`" (`siglip_model`, default `google/siglip-so400m-patch14-384`; local files only unless `allow_download`, about 3.5 GB). If transformers or the model is missing, the term is skipped and the report says so (`siglip` alone then ranks by structure).
- **self-loss:** the connected `model`'s own denoising loss on each sprite for `conditioning` (x0 error at t 0.3, 0.5 and 0.7, two fixed noise draws): lower is more typical for the prompt. Best with the Regular model; needs native safetensors.
- **`metric`:** `auto` (default) = structure + siglip, plus self-loss when a model is connected and the prompt mentions hands, fingers, paws or claws; or `structure`, `structure+siglip`, `self-loss`, `siglip`.
- How well the scores agree with the eye (research, Turbo 10-step, 64 seeds per prompt, 128 sprites labelled by eye; AUC, 0.5 = chance): structure + SigLIP 0.67 overall, best for teapots (1.00) and side-view knights; self-loss 0.97 on hands; every score misses the dividing line of front-view dominoes. Most of the gain is dropping the worst ~10% (pale unoutlined hands, fragments), so check `ranked` and make the final pick by eye.

## Edit: FlowEdit

`mode` `flowedit` on **Pixel Art Edit** edits with no inversion: from t = **`n_max`** (default 0.8) down the usual grid, each step draws fresh noise, puts the original sprite and the current edit on matching noisy states, and moves the edit by the difference between the new prompt's and the original prompt's velocities, averaged over **`n_avg`** draws (default 2). **`source_conditioning`** (the original sprite's prompt) is required.

- What the two prompts agree on stays pixel for pixel: "holding a sword" → "holding an axe" swaps the weapon with the knight's pose, armour and colours unchanged, on the Regular model and on Turbo 10-step and 5-step (with no 5-step oversaturation). `n_max` 0.6 is too little for object swaps.
- Additions that need new silhouette (a crown, wings) come out faint; use `rf_inversion` for those.
- Cost: 2–4 model calls per step and draw (target and source, plus the unconditional pass inside the Regular model's guidance window): about one RF-Inversion edit. `strength`, `eta`, `eta_steps`, `gamma`, `solver` and the palette guide do not apply (the palette snap does).

## Recolour

**Pixel Art Recolour** swaps the colours of one cluster in OKLab: every opaque pixel with colour (OKLab chroma above 0.04) whose hue is within **`tolerance`** degrees (default 40) of the source hue has its hue rotated by **`hue_shift`** and its chroma scaled by **`chroma_scale`**; lightness is kept, so every shading step keeps its rank. Every other pixel, and the alpha channel, is returned unchanged bit for bit. `recoloured` is 1 on the changed pixels.

- **`source`:** `colour` (the `colour` widget: a colour of the cluster), `most common` (the `k`-th most common coloured colour; greys are not counted), or `dominant hue` (the fullest of 36 hue bins). Greys (black outlines, white, steel) have no hue to rotate: a grey source colour is an error. On a house the dominant hue may be the door, not the roof: pick the colour then.
- Works on any image: RGBA, or RGB with Load Image's MASK in `mask`.

## Equipment: Item Mask, Inpaint, Item Extract, Paper Doll

Change one piece of equipment on a 32×32 character, or lift it off as its own sprite, with the rest of the sprite pixel for pixel unchanged.

- **Pixel Art Item Mask** finds an item from text (DiffEdit): `conditioning` is the sprite's own caption, `query_conditioning` the same caption with only the item changed. The sprite is noised to t 0.4, 0.5 and 0.6 (`draws` noise draws each, default 8); where the model's predictions under the two captions differ is the item. The map is blurred 3×3, normalised, cut at **`threshold`** (default 0.5), specks dropped, holes filled, grown by **`grow`** pixels (default 1: the item's outline), kept within **`reach`** pixels of the silhouette (default 4), and **`room`** (default 3) adds the empty pixels that close to the item, so a new item can take another shape (an axe head beside a blade) without the body being redrawn. `colour` keeps only pixels of a colour word (recolours). `relevance` is the raw map, `preview` the sprite with the mask tinted.
  - For a **swap**, query with the new item ("holding a battle axe" for "holding a sword"). For an **extraction mask**, query with the item in another colour ("holding a golden sword") and `room` 0: a query that leaves the item out changes the whole figure and gives a mask on the body. For worn clothing always use a colour query.
- **Pixel Art Inpaint** redraws the masked pixels (`edit_mask`, 1 = redraw) with a new prompt and keeps every other pixel exactly: after every step the kept pixels are put back on their own noise path, and **`resample`** RePaint passes per step (default 3) blend the seam. Prompt the whole new sprite. **`strength`** below 1 starts the masked region from the sprite (0.85 with **`keep_silhouette`** for recolours: "blue robe" → "red robe" keeps the shading). Each RePaint pass costs one more step.
- **Pixel Art Item Extract** cuts the item out, centres it, and draws the rest of the item's box (grown by **`pad`**, default 2) with the item prompt ("steel sword"), which completes what the character hid; the cut pixels are kept exactly, and **`palette_lock`** (default on) draws the new pixels in the item's own colours. `item` is centred (inventory icons), `layer` sits where the item was (for Paper Doll).
- **Pixel Art Paper Doll** layers a sprite onto another: `front` over (held items, hats), `behind` only where the base is transparent (cloaks), with an offset. No model.

Settings from the equipment research (d62-1211 teacher, 30 Heun steps, 10 characters × 3 swaps, 2 extractions each): recolours and weapon swaps work best (sword → axe, axe → spear, whip → torch, robe, shield and jacket recolours); `room` 3 is what lets a replacement change shape; guidance 6 instead of 4 gave nothing. Headgear replacements (helmet → wizard hat, fedora → cowboy hat) often keep the old hat: the face and the kept pixels around it pull the model back. Extraction works for weapons, hats, helmets, shields, tiaras and gowns; a robe worn on the whole body can come out as a whole figure, so check those by eye. Removing a held weapon with Inpaint usually redraws it (the hand implies it); removing hats and helmets works.

Limits, honestly: recolours and weapon swaps are reliable. Headgear swaps and additions (a new hat on a bare head) are weak. A held weapon cannot be removed (the hand implies it and Inpaint redraws it). Thin items (staff, whip) extract poorly. Worn clothing is never removed: extraction lifts the item off and the character stays clothed.

## Atlas

- **Pixel Art Atlas** packs a batch into one sheet in reading order: `columns` (0 = a square-ish grid), `padding` transparent pixels around each cell, and `extrude` edge pixels repeated into the padding (against filtering bleed in game engines). `frames` is JSON with the sheet size, grid and each sprite's `x`, `y`, `w`, `h`.
- **Pixel Art Atlas Split** cuts a sheet back into a batch: `cell_width` × `cell_height` cells with `padding`, `columns` (0 = as many as fit) and `count` (0 = every full cell). With the Atlas settings it returns the batch exactly. An RGB sheet takes its alpha from Load Image's MASK.

## 9-Patch Border

**Pixel Art 9-Patch Border** draws a 9-slice border on a sprite or a batch. The border image is cut by the **`left`**, **`top`**, **`right`** and **`bottom`** insets (in border-image pixels) into four corners, four edges and a centre. Corners are copied 1:1; edges and the centre follow **`fill`**: `tile` (repeated from the top left, cropped at the far end) or `stretch` (nearest sampling). Every output pixel is a pixel of the border or of the sprite: nothing is smoothed.

- **`mode`:** `inside` keeps the canvas size and draws the border within it. `expand` grows the canvas by the border thickness plus **`padding`** on every side, so the sprite keeps every pixel (a 32×32 sprite with the bevel preset becomes 36×36).
- **`fit`** (`inside` only): `keep` leaves the sprite as it is, `clip` removes its pixels outside the inner area, and `shrink` resizes the whole sprite into the inner area (nearest, aspect kept, centred). The inner area is the canvas less the insets and the padding. `shrink` drops pixel rows and columns: use `expand` to keep the sprite exact.
- **`order`:** `border over sprite` or `sprite over border`. **`centre`** draws the border's centre patch (off by default, which leaves it transparent); with `sprite over border` it is a panel behind the sprite.
- **`scale`** draws each border pixel as `scale` × `scale` pixels, insets included.
- **Border image:** connect **`border`** (RGBA, or RGB with Load Image's MASK in `border_mask`) and set the insets. With nothing connected, **`preset`** and **`colour`** pick a built-in border with its own insets. **Pixel Art Border Preset** outputs the same borders as an image with `left`, `top`, `right` and `bottom`, to save and edit: `outline` (3×3, a 1 px frame), `bevel` (5×5, a 1 px outline and a 1 px inner bevel), `rounded` (7×7, a 1 px frame with rounded corners) and `panel` (the bevel with a filled centre).
- **Batches:** one border for a batch of sprites, one sprite for a batch of borders, or matching batches. Sprites are RGBA, or RGB with Load Image's MASK in `mask`. The outputs are the RGBA image and its transparency mask.
- A canvas smaller than the two border corners on an axis (`inside` on a tiny sprite, or a large `scale`) is an error, as are insets larger than the border image.

## Experimental sprite cleanup

Under **Pixel Art → Experimental**, use either reducer on an existing image, with no generator or encoder loaded. Wire `Load Image`'s IMAGE **and MASK** for transparent PNGs, or pass an RGBA IMAGE directly. All three nodes accept batches and return RGBA plus the inverse-alpha Comfy mask.

- **Grid Downsample (NumPy)**: choose *color vote* to preserve a real RGBA tuple from each cell (a tied center wins), *median* for per-channel noise reduction, or *center* for a single aligned sample. Scale is source pixels per output pixel. Both dimensions must divide evenly; nothing is silently cropped.
- **Outline-Aware Box Downsample**: use on a sprite with a foreground alpha mask. Searches for an offset that splits fewer dark runs, votes on opacity, averages fill colors, and preserves small dark features such as paired eyes. Like the research kernel it includes a transparent grid margin: each dimension is `floor(input / scale) + 2`. Not a fixed-canvas resize.
- **Sprite Border Repair**: a separate optional pass, best used on native-resolution sprites. **4-neighbor** (default) finds silhouette pixels touching transparency horizontally or vertically. **8-neighbor** also counts diagonal touches. Both preserve alpha, fill eligible gaps in dark outlines and thin isolated doubled pixels, rather than outlining every edge. The interior-line safeguards remain four-connected in both modes.

Typical chain: `Load Image → Grid Downsample → Sprite Border Repair → Save Image`. For generated 32×32 sprites, skip the reducer and connect the sampler directly to repair.

For masking before or after conversion:

- **Connected Corner Chroma Key** estimates a key from one corner or all four. It removes matching pixels only if they connect to an image edge; enclosed details survive. Tolerance is Euclidean RGB distance on 8-bit channels. Use 8-neighbor for the original keyer, or 4-neighbor to stop at diagonal contacts. The image stays full size; connect a reducer next if desired.
- **Sprite Silhouette Masks** applies Solstice's 127/128 byte-alpha cutoff and exports binary RGBA, foreground, the two-sided outline ring used by the trainer, and transparency. Foreground and transparency are complements. Neither node trains or loads a model.

## Image To Sprite Grid

**Pixel Art Image To Sprite Grid** (under Pixel Art) turns any picture into the 32×32 RGBA sprite grid that **Pixel Art Edit** starts from in `sdedit` mode, so a doodle, a drawing or a cut-out photo becomes a sprite (image to image). Inputs: `image` (RGBA, or RGB with Load Image's `mask`), `cells` (default 28: how many of the 32 cells the long side spans) and `alpha_cut` (default 0.5: a cell is opaque when more than this share is covered). Outputs: `rgba` and `transparency`. The picture is cropped to its visible part, box-averaged (alpha-weighted colour), centred, and given binary alpha; a picture up to 32×32 is used pixel for pixel. Cut the subject out first (a transparent PNG, or Connected Corner Chroma Key for white paper); an opaque picture becomes a filled rectangle. It matches `init_from_image` in the Solstice 62M `generate.py`. Chain and settings: [example_workflows/README.md#doodle-to-sprite](../example_workflows/README.md#doodle-to-sprite).

## Idle animation

**Pixel Art Idle Animation** turns one 32×32 sprite (RGBA, or RGB with Load Image's MASK in `mask`) into a 2-4 frame idle loop that keeps the sprite's identity. Each mode is a deterministic 1 px motion plus a model redraw confined to the part that should move; with `palette_lock` (default on) every frame is snapped to the base sprite's own colours, which stops colour flicker. Native safetensors Solstice models; the recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4).

| `mode` | loop (4 frames) | model part |
|---|---|---|
| `body` (characters, animals, robots, slimes) | base, base, upper body 1 px down, the same with eyes closed | blink: FlowEdit toward the closed-eyes prompt from `blink_strength` (n_max 0.8), changes under RGB L1 60 or in blobs under 3 px reverted, kept to the top 60% of the sprite; the squash seam gets a light redraw from t = `repair` |
| `float` (ghosts, fairies, anything flying) | base, base, whole sprite 1 px up, the same with eyes closed | blink as above |
| `flame` (torches, candles, campfires) | base + 3 frames | only the flame pixels (bright saturated reds, oranges, yellows, grown 2 rows upward) redrawn from t = `flame_strength` (0.7) with a different noise per frame on a closed noise loop (`noise_spread` 0.8 rad); the rest is frozen |
| `liquid` (potions, bottles) | base + 3 frames | the interior (2 px in from the outline, below the top 35%) redrawn from t = `liquid_strength` (0.6) with the prompt + ", bubbling" (`liquid_prompt`) |
| `sway` (plants, trees) | base, top 1 px left, base, top 1 px right | the top 60% shifted, then a light redraw from t = 0.25 |

- **`auto`** picks the mode from the prompt: torch, candle, fire, lantern → `flame`; potion, bottle, flask → `liquid`; plant, tree, flower → `sway`; ghost, fairy, flying, floating → `float`; anything else → `body`.
- **`blink_prompt`**: the prompt with its eyes closed. Empty rewrites the prompt's eye phrase ("with yellow eyes" → "with closed eyes") or adds ", eyes closed" before the view tag. When FlowEdit changes nothing, small contrasting eye blobs are closed by hand. For robots, try a "dim eyes" prompt: "closed eyes" can grey out a whole visor.
- **`accent_prompt`**: an optional second pulse on frames 2-3, the whole sprite with the change ("old wizard man ..., holding a wooden staff with a glowing tip, ..."), applied by FlowEdit and moved with the bob or squash.
- **`motion_mask`**: 1 where the sprite may change, in place of the automatic flame or interior mask (`flame`, `liquid`).
- **`frames`** 3 drops the second base frame, 2 keeps the base and the last frame. `repair` 0 gives plain 1 px shifts.
- Cost: the blink and accent are FlowEdits (about 4× the model calls of a plain sample over the same steps); `flame` and `liquid` sample 4 frames from t 0.6-0.7.
- Limits: no silhouette changes (squash-and-stretch, wing flaps) come from the model at these strengths; helmets without visible eyes blink a visor pixel or nothing; small candle flames flicker only a little (try `flame_strength` 0.8).

**Pixel Art Save GIF** writes a batch of frames as a looping GIF with 1-bit transparency at `fps`, enlarged `scale` times with nearest sampling (1 for game engines). Frames are RGBA, or RGB with a `mask` (1 = transparent).

## Turnaround

**Pixel Art Turnaround** draws one character or object in several views: `front`, `left`, `right`, `back` and `three-quarter` (facing front-right). PyTorch only: native safetensors Solstice models, no ONNX path (reference attention changes the self-attention inputs, which the exported graphs cannot take). The recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4); Turbo models run but are untested.

1. The **front** is drawn first from `seed` with the front prompt: exactly the sprite Pixel Art Sampler draws for that prompt and seed. Or connect your own 32×32 sprite to `front` (RGBA, or RGB with Load Image's MASK in `mask`) and describe it in the prompt.
2. Every other view uses the **same seed** with only the view words changed, plus **reference attention** to the front: the front sprite is noised to the current t on its own fixed noise path (seed + 7919) and run as one extra batch row, and in the 16×16 encoder and decoder self-attention blocks every view also attends to the front row's keys and values. The reference is on only for t ≤ `window_end`, so each view's pose forms from the prompt first and the front then carries its colours and details in.
3. With **`mirror`** (default on) the left side is the exact horizontal flip of the right side.

- **`prompt`**: the subject with `<view>` where the view words go: `front view, facing the viewer`, `side view, facing left`, `side view, facing right`, `back view, facing away`, `three-quarter view, facing front-right`. Without `<view>`, a view phrase already in the prompt ("..., front view, facing the viewer") is replaced and the view words go at the end.
- **`views`**: a comma list (also `side left`, `side right`, `3/4`). Outputs always come in atlas order: front, left, right, back, three-quarter.
- **`window_end`** (default 0.6): 0.6 keeps the asked views and the front's colours; 0.7 and above start copying the front pose (at every t the reference copies it outright); 0.4 is a weaker 0.6; 0 turns the reference off (same seed only).
- **`mirror`**: turn it off for text or for an item that must stay in one hand; the left side is then drawn on its own (a different character more often than not: independent left and right draws overlap only about 0.78 when flipped).
- **`reroll`**: `back: 1, right: 2` draws the back from seed + 1 and the right side from seed + 2 and leaves the other views as they are. Use it when the model does not draw the asked view for a seed (a "facing right" that comes out as a front, a tiny side view); the reference cannot fix that, it only carries colours and details. With `mirror`, reroll `right` to change both sides.
- Outputs: `views` (an RGBA batch), `transparency`, `sheet` (the views left to right, for Pixel Art Atlas or Save Image) and `labels` (the view names in order).
- Research (12 subjects × 2 seeds, by eye): same seed alone keeps most views but drifts in colour and detail (share of a view's pixels whose colour occurs in the front 0.72); with the reference at t ≤ 0.6 that share is 0.81 while the views stay as the prompt asks (silhouette IoU with the front 0.79, as with same seed alone; 0.96 with the reference at every t). The knight's back keeps the red cape and plumed helmet, the cat keeps its stripes. It does not hold size between views, and backs sometimes get a face from the front.
- Cost: the front is one plain sample; the other views are one batch with one extra row for the front (about 1.3× a plain batch inside the window). No CUDA graphs: the patched attention runs eagerly. Plain sampling elsewhere in the pack is unchanged.

## Enemy tiers

**Pixel Art Enemy Tiers** turns one monster sprite (or a batch) into colour tiers, the classic RPG pattern of one design in green, blue, red and gold (or normal / elite / boss), with an optional effect around it. The recolour needs no model and works on any image size: RGBA, or RGB with Load Image's MASK in `mask`.

1. **What turns.** The sprite's main hue is the fullest of 36 OKLab hue bins over its coloured pixels (weighted by chroma). With `scope` `body` (default) every coloured pixel within `tolerance` (45) degrees of it turns; accents of other hues (a goblin's dagger, red eyes, white spots on a mushroom cap) stay. `all` turns every coloured pixel by the same angle. A crown or horns close to the main hue count as body: lower `tolerance` (25-30) to keep them.
2. **How.** Each turned pixel's hue is rotated by (tier hue - main hue), so the sprite's own hue shifts between shadow and highlight survive, and its lightness is kept (every shading step keeps its rank, the colour count stays the same). Chroma is scaled by the tier's factor; a dull body (median chroma under 0.08, a grey-blue wolf, a brown beetle) has its chroma raised (at most 3×) so the tier reads. Each tier keeps its body in a lightness band: `gold` lifts a dark body until it reads as gold, `red` lowers a white one until it reads as red rather than pink. Out-of-gamut colours lose chroma only.
3. **Protected** (`protect_outline`, `protect_eyes`, both on): dark pixels on the silhouette's edge (OKLab L under 0.3), and small enclosed spots (up to 6 px) of another colour or much lighter than the body (eyes, gems). Protected pixels and the alpha channel are returned bit for bit.
4. **Greys:** a mostly grey sprite (skeleton, stone golem, ghost) has no hue to turn. `greys` `auto` (under a quarter of the opaque pixels coloured) or `tint` gives its light and mid greys the tier hue at a low chroma; `keep` leaves them.
5. **Effects** (`effect`): `aura` (a glow ring in the tier's colour), `flames`, `frost`, `poison` (drips under the bottom edges) and `shadow` (dark smoke), drawn only on the empty pixels around the body, from `seed` (the same layout for every tier); `effect_size` sets the ring width and flame / drip length. Sprites that fill the canvas leave little room: drips need empty pixels below the feet.
6. **Refine** (optional): connect `model` (a native safetensors Solstice model), `clip` and the sprite's `prompt`. With an effect and `refine` above 0, a 4 px ring around the body is redrawn by masked SDEdit from t = `refine` (RePaint 2 passes), starting from the drawn effect, with the prompt plus the effect phrase ("on fire, surrounded by flames", "surrounded by a glowing blue aura"); the body is kept exactly. 0.5 (default) keeps the procedural layout and turns it into flame tongues, a soft glow, smoke and drips; 0.7 is freer and occasionally adds stray marks. Limits: refine needs a native safetensors model (not ONNX) and was tested on the Regular model only; frost stays faint (a pale rim and a few icicles); accents close to the main colour (a crown, horns) recolour with the body unless `tolerance` is lowered to 25-30.

- **`tiers`:** a comma list of presets (`green`, `blue`, `red`, `purple`, `gold`, `orange`, `teal`, `pink`, `silver`, `shadow`), sets (`classic` = green, blue, red, gold; `five`; `normal / elite / boss` = green, purple, gold; `elements`) and custom OKLab hues (`200`, or `200:1.0:0.0` = hue : chroma scale : lightness shift).
- **`ramp`:** bends the shading ramp the pixel-art way (highlights toward yellow, shadows toward blue; gold's shadows toward orange) up to this many degrees; -1 uses each tier's own (gold 30, others 0).
- Outputs: `tiers` (an RGBA batch, every tier of the first sprite, then the next), `transparency`, `sheet` (one row per sprite, `sheet_scale`×, labels above the columns with `sheet_labels`), `labels` and `recoloured` (1 on the turned pixels). `include_base` puts the unchanged sprite first. For a light model redraw of the new colours, connect a tier and its `recoloured` mask to **Pixel Art Inpaint** (`edit_mask`, `keep_silhouette` on, `strength` 0.3, the tier colour in the prompt); in the research this cleaned a few stray pixels and changed little else.
- Research (12 monsters × 2 seeds, d62-1211 Regular, by eye): putting the colour word in the prompt ("blue slime") redraws a different monster for the same seed; the scheme palette mode keeps the design but turns every coloured pixel (eyes, gems) and moves a few pixels; the hue turn keeps the design pixel for pixel. Effects drawn by the model alone (inpainting the ring from noise) came out about half the time (flames best, frost and poison rarely); with the drawn effect as the start (refine 0.5) every effect showed on all 12 monsters, though frost stays faint (a pale rim and a few icicles).

