# Node options

Options for the loaders and the sampler, Flare, weight formats and LoRA files, the 64 px head, the guides, ControlNet, item sets, reranking, recolouring, 48 and 64 px sprites, upscaling and atlas nodes, and the cleanup nodes. Setup and the supported models are in the [README](../README.md); the example workflows and their nodes (Tileset, Region Grid, Outpaint, Prompt Blend, Palette, Edit, Doodle to sprite) are in [example_workflows/README.md](../example_workflows/README.md).

## Palettes

Pixel Art Palette (presets, `#rrggbb` lists, reference images) and Palette Snap are described in [example_workflows/README.md#palette](../example_workflows/README.md#palette). The **Pixel Art Lospec Palette** node, which fetches palettes from lospec.com by name, moved to its own pack: install [Pixel Art Lospec Palettes](https://github.com/thalismind/comfyui-pixel-art-lospec). It keeps the node name, so saved workflows that use it load again once that pack is installed.

## Text encoder loader

- **`encoder`:** a complete HF encoder directory under `models/text_encoders` (config, tokenizer and weights), the matching offline HF cache entry, a Prism by name, or a pre-quantised fp8 encoder by name: `Solstice T5Gemma-2b fp8`, `Solstice Prism 60M fp8` or `Solstice Prism 140M fp8`. A local folder holding a `model_fp8.safetensors` (with its config and tokenizer) works too.
- **`allow_download`** (on by default): on, a Prism or an fp8 encoder downloads from its pinned revision into `models/text_encoders/<repo name>/` with progress on the node (through `huggingface_hub`, as the model downloads do: see [Models and downloads](../README.md#models-and-downloads)), then works offline; an HF cache entry lets transformers fetch a missing encoder into the HF cache (T5Gemma-2b is gated: accept its terms and log in first). Off, a missing encoder is an error that names the folder to fill by hand. The default `encoder` is `Solstice Prism 60M`, which is ungated, so a fresh install downloads it with no Hugging Face login.
- **`weight_dtype`:** `default`, `fp32`, `bf16`, `fp16` or `fp8`. `default` keeps fp32 on the CPU; on CUDA it is bf16 for T5Gemma (fp16 without bf16 support), fp16 for SigLIP and fp32 for Prism.
- **`fp8`** (CUDA only) stores the encoder's weights as fp8 and computes in bf16: T5Gemma drops from about 4.9 GB of GPU memory in bf16 to 2.4 GB in fp8, with sprites that barely change (silhouette 0.970 against fp32, compared with 0.994 for bf16).
- **The `fp8` entries are already fp8.** They load `model_fp8.safetensors` directly, with no conversion and no gated download, on CUDA or the CPU (2.44 GB of GPU memory for T5Gemma-2b, 0.07 GB and 0.15 GB for Prism 60M and 140M). For them, `weight_dtype` sets only the compute dtype: `default` and `fp8` compute in bf16 on CUDA and fp32 on the CPU, `fp32`, `bf16` and `fp16` compute in that dtype. A folder with both full weights and a `model_fp8.safetensors` loads the full weights unless `weight_dtype` is `fp8`; with only the fp8 file, it always loads that file.
- **`weight_dtype` fp8 on the full T5Gemma or Prism weights** still converts them at load as before (CUDA only).
- **Other CLIP loaders** must implement the matching tower, token length, attention mask and pooling; generic SD CLIP is not a substitute.
- The prompt node applies the family's template, and changing the prompt does not reload weights.
- **Old graphs** keep their legacy nodes. The legacy Pixel Art Text Encode node has the `fp8` option too, and its `encoder_path` also takes `Solstice Prism 60M`, `Solstice Prism 140M`, the three fp8 names above (or their repo ids), or a local Prism or fp8 folder.

## Sampler options

- **`steps`:** `0` uses the checkpoint's trained schedule.
- **`solver`:** `checkpoint` (default) runs `pixel_art_euler` or `pixel_art_heun`, the same integrators as the Solstice CLI. Choose [pixel_art_fireflow](#fireflow) explicitly to try the experimental midpoint solver. [pixel_art_bns](#bns-and-fitted-timesteps) is a fixed-grid solver for Regular. Every ComfyUI sampler is also listed; they keep the Regular model's guidance window and self-conditioning ([Chen et al. 2022](https://arxiv.org/abs/2208.04202): each step also sees the previous step's estimate). The window turns guidance off while the picture is still mostly noise; [Kynkäänniemi et al. 2024](https://arxiv.org/abs/2404.07724) explain why that helps. Turbo models are distilled for Euler, so other solvers are for comparison.
- **`scheduler`:** `pixel_art_uniform` (default) is the uniform 1→0 grid every release was trained on. [pixel_art_fitted](#bns-and-fitted-timesteps) changes the spacing for short Regular runs. Every ComfyUI scheduler is also listed. Comfy's `simple` matches the uniform grid only when the step count divides 1000, so it changes 30-step Regular and Nyx outputs slightly.
- **`shift`:** rectified-flow timestep shift on the schedule, the SD3/AuraFlow curve `t' = shift·t / (1 + (shift−1)·t)` ([Esser et al. 2024](https://arxiv.org/abs/2403.03206)) ([Flux](https://github.com/black-forest-labs/flux/blob/main/src/flux/sampling.py) writes the same curve with `shift = exp(mu)`). 1 (default) is the trained grid. Above 1 spends more of the steps at high noise (composition), below 1 more at low noise (detail). Turbo models are distilled on shift 1 and can degrade with other values.
- **`guidance`:** 4 is the upstream default.
- **`cuda_graph`** (default off; native safetensors on CUDA) replays the model from CUDA graphs. Sprites are identical and the sampler is much faster: 0.1 s a run instead of 1.4 s for the Solstice example, after a first run of 1.1 s. It needs about 0.1–0.15 GB more at peak.
- **`core_loops`** (default `0`, the checkpoint's own) sets how many times a d62-1211 or l62-1204 model runs its core per evaluation. Both were trained with 3 passes. This setting does not change the two decoder passes in d62-1211. Other values are experimental. Native safetensors only.
- **`preview_every`:** `0` turns previews off and keeps the progress bar.
- **`guides`** (optional socket): a chain of Structure Guide, Symmetry Guide and Autoguidance nodes (see [Guides](#guides)). The x0 guides run in chain order, then the palette guide.
- **`batch_size`** (default 1): draws that many sprites of one prompt, sprite i from seed + i's noise, so any one can be redrawn alone with its seed. Not with a batched condition (Prompt Blend). Feeds Pixel Art Reranker.
- **Outputs:** IMAGE is BHWC RGBA; MASK is 1 where transparent. Use nearest-exact scaling for larger sprites.
- **Caching:** the sampler keeps the loaded model between runs, so a new seed or prompt starts about 0.5 s sooner. ComfyUI's **Unload models** and **Free model and node cache** release it.

### BNS and fitted timesteps

In **Pixel Art Sampler**, the solver chooses **how to update the sprite** and the scheduler chooses **when to evaluate the model**. You can change either one without changing the other. This is an experimental option for plain 32×32 text to image, not a new default.

1. In **Pixel Art Model**, select Solstice `d62-1224`, weight `safetensors`, student `teacher` (Regular). Use **Pixel Art Text Encoder Loader** → `Solstice Prism 60M`, `weight_dtype` `default` or `fp32`. Connect **Pixel Art Text Encode** directly to **Pixel Art Sampler**.
2. Set `guidance` **4**, `shift` **1**, `core_loops` **0**, `cuda_graph` **off**. Set `steps` to **11** (19 model calls) or **9** (15 calls). Keep the same prompt and seed when comparing settings.
3. Choose a row below. All four work at either step count. Select the **`pixel_art_`** entries, not ComfyUI's `euler` or `simple`. `checkpoint` on Regular means Heun, so it cannot be paired with fitted times.

| `solver` | `scheduler` | What changes |
|---|---|---|
| `pixel_art_euler` | `pixel_art_uniform` (default) | Ordinary Euler, for comparison |
| `pixel_art_bns` | `pixel_art_uniform` (default) | Learned updates on evenly spaced times |
| `pixel_art_euler` | `pixel_art_fitted` | Only the times change |
| `pixel_art_bns` | `pixel_art_fitted` | Fitted times with their own learned updates |

**How it works.** The fitted scheduler replays a list of times from 1 to 0. Solstice compared uniform and shifted grids, then moved one interior time at a time to reduce mean squared error against a longer Regular run from the same noise. The shift curve is related to [Esser et al., *Scaling Rectified Flow Transformers for High-Resolution Image Synthesis*](https://arxiv.org/abs/2403.03206), equation 23. Here calibration error, not image size, chooses the starting grid. No fitting happens inside ComfyUI.

BNS adapts equation 11 of [Neta Shaul et al., *Bespoke Non-Stationary Solvers for Fast Sampling of Diffusion and Flow Models*](https://proceedings.mlr.press/v235/shaul24a.html). Each nonfinal update rebuilds the **next state** from a weighted sum of the initial noise and all guided velocities so far. It does not add that sum to the current state. Each grid has separately fitted weights. Self-conditioning still uses the latest guided clean-image estimate, and the final step to zero is Euler. Regular adds an unconditional pass at each time at or below 0.75: 11 + 8 or 9 + 6 calls, with no evaluation at zero.

**Limits.** The profiles require the original full-precision teacher and pinned Prism 60M weights. No Turbo, Guidance, ONNX, reduced-precision copies, LoRAs, Flare, heads, Prompt Blend, guides, palette or editing nodes. Batch size and previews work as usual. Unsupported settings raise an error rather than changing the solver, grid or step count. With metadata enabled, Pixel Art Save Image and Preview Image report `Sampler: BNS` or `Euler` and `Scheduler: uniform` or `fitted` for these profiles.

**Checked:** CPU tests compare the sampling trajectory, guidance, self-conditioning, progress and final update with Solstice's sampling rules. These checks establish numerical behavior, not a visual advantage or a GPU speedup.

### FireFlow

Set **`solver` → `pixel_art_fireflow`** in Pixel Art Sampler. Start with `pixel_art_uniform` and `shift` 1. `steps` still counts grid intervals, not model calls. Pixel Art Save Image and Preview Image report `Sampler: FireFlow` in the A1111 parameters when metadata is enabled and the sampler is traced.

**How it works.** We adapted the solver from Yingying Deng, Xiangyu He, Changwang Mei, Peisong Wang and Fan Tang, [*FireFlow: Fast Inversion of Rectified Flow for Image Semantic Editing*](https://arxiv.org/abs/2412.07517), as in Solstice's `generate.py`. The first step uses the starting velocity to predict a halfway point. Later steps reuse the previous midpoint velocity for that prediction. Each step, including the last, advances the full interval with the **new** midpoint velocity. Eight steps take nine velocity evaluations, like nine Euler or five Heun steps here. Regular's classifier-free guidance adds model calls.

**Editing.** Pixel Art Edit supports `sdedit` and `rf_inversion`. In `rf_inversion`, FireFlow starts fresh in each direction, resetting the cached velocity and self-conditioning. The source pass uses guidance 1 even on distilled models; the return uses your `guidance`. The node's `gamma` and `eta` controls still apply: set both to 0 for a plain inversion and redraw. This is the numerical solver, not the paper's FLUX attention editing pipeline.

**Limits.** FlowEdit (Edit and Expression Sheet) has its own update and rejects FireFlow. Tileset supports it in `sheet` only, not `compose` or `plain`. Masked redraws restart the predictor after each RePaint jump, so resampling costs extra evaluations. No quality advantage has been established, especially for text-to-image or Euler-distilled Turbo models.

**Checked:** CPU regression tests cover the midpoint trajectory, inversion reset, guidance and masks. A Pixel Art Sampler smoke test in ComfyUI 0.50.0 (`PromptExecutor`, A6000, d62-1224 Regular, Prism 60M, 30 steps, CFG 4) drew a potion on a transparent background in 54 model calls. That GPU check covered generation only, not inversion, other nodes or comparative quality.

## Flare: faster sampling on Blackwell cards

**Pixel Art Flare** (model in, model out, like Pixel Art LoRA) makes every sampler that takes its model draw through [Solstice 62M Flare](https://github.com/thalismind/solstice-62m-flare), a separate sampler with fused Triton kernels and whole-step CUDA graphs. There is no new sampler widget: put the node anywhere in the model chain, before or after Pixel Art LoRA nodes. LoRAs are merged into the weights before the engine is built, so both orders give the same sprites.

- **Needs:** the optional `solstice_flare` package (`pip install git+https://github.com/thalismind/solstice-62m-flare` in ComfyUI's Python), an NVIDIA Blackwell or newer card (compute capability 10.0 and up: RTX 50, RTX PRO Blackwell, B200), Linux, and a d62-1211 **Turbo** (2, 5, 10, 20 steps) or **Guidance** (40 steps) model in safetensors. The rest of the pack works without the package.
- **Not covered:** ONNX files, Nyx, the Regular model (self-conditioning and guidance pairs), `core_loops` other than 0, heads, reference attention (Turnaround, Expression Sheet, Walk Cycle), Item Set sharing (`share_weight` above 0) and canvases other than 32×32. The node checks what it can (the model, the package, the card) when it runs; the rest is checked at the first draw.
- **`if_unsupported`:** `error` (default) stops with the reason. `use standard sampler` logs the reason and draws as if the node were not there; for reference attention and Item Set sharing that draw's model calls run on the standard sampler, and the rest of the node's draws stay on Flare.
- **`cuda_graph`** on the samplers is ignored while Flare is on: the engine captures its own graphs.
- **ComfyUI's allocator:** ComfyUI uses the `cudaMallocAsync` allocator by default, and Flare's kernels cannot be captured into CUDA graphs under it. Flare then runs its kernels without graphs and logs a warning; start ComfyUI with `--disable-cuda-malloc` to get the graphs and the full speed.
- **Sprites** are close to the standard sampler's, not identical: in the check below, 0.1 % to 0.5 % of pixels moved by more than 8 levels, with under 1.1 changed alpha pixels per sprite. Flare's [README](https://github.com/thalismind/solstice-62m-flare#readme) has its timings and the cards it was checked on.
- **Checked** in ComfyUI at the pinned revision on an NVIDIA RTX PRO 5000 Blackwell (torch 2.10, Triton 3.6): the Turbo 5-step and 10-step and Guidance 40-step models, three prompts with eight seeds each, with and without the Ghost G1 LoRA. The sprites match the standard sampler's by eye. LoRA before Flare and LoRA after Flare gave identical pixels. Fallbacks matched the standard sampler pixel for pixel, and the `core_loops`, Regular model and reference attention refusals fired.

## Save Image with A1111 metadata

**Pixel Art Save Image** (`images`, `filename_prefix`, `a1111_metadata`) and **Pixel Art Preview Image** (`images`, `a1111_metadata`) save like ComfyUI's Save Image and Preview Image and keep ComfyUI's `prompt` and `workflow` chunks. With `a1111_metadata` on (the default) each PNG also gets the A1111 `parameters` text that A1111/Forge PNG Info and Civitai read: the prompt with `<lora:name:strength>` tags for positive LoRA strengths, then `Steps`, `Sampler`, `CFG scale`, `Seed`, `Size` (the saved image's size), `Model hash`, `Model`, `Lora hashes`, `Text encoder` and `Version`. Hashes are AutoV2 (the first 10 hex characters of the file's SHA-256), cached in ComfyUI's user folder (`pixel_art/file-hashes.json`) by path, size and modification time. Names are the release folder and file name (`d62-1224-student-20-step`), never paths. The settings come from the nearest Pixel Art sampler upstream of `images` in the running workflow; a model not downloaded yet keeps its name without a hash, and images with no Pixel Art sampler upstream are saved without the chunk. See [README.md#png-metadata](../README.md#png-metadata).

## Formats

See [release inventory](../pixelart/catalog.json) for exact paths and default steps/solver. Teacher interval CFG, distilled guidance inputs and r80 teacher self-conditioning are selected automatically. ONNX `bf16` requires CUDA ORT (flagged in the loader tooltip and at queue validation on CPU), `bf16w` stores BF16 weights but computes FP32, and `int8_dynamic` uses CPU. An unsupported graph/provider combination is an error; the plugin does not substitute another checkpoint. Nyx uses native safetensors with 30-step Heun; Nyx ONNX and pickle files are not supported.

**Pixel Art Model** `weight` choices: `safetensors` is the fp32 file; `safetensors bf16` and `safetensors fp8` are the half-size and quarter-size copies the model repository publishes beside it (d62-1224: bf16 and fp8; d62-1211: bf16), downloaded from the same pinned revision into `models/pixel_art/pytorch/<release>/bf16/` and `.../fp8/`, with the same default steps and solver as the fp32 file; then the ONNX precisions. The bf16 file loads into the fp32 model and runs like it (bf16 autocast on CUDA, fp32 on the CPU). The fp8 file stores every Linear and Conv2d weight as `float8_e4m3fn` with one bf16 scale per output row (metadata `weight_dtype=fp8_e4m3fn_rowscale`); it is dequantised to fp32 when it loads, exactly as the Solstice `generate.py` does, on CUDA or the CPU, so it saves download and disk space, not memory or time, and needs PyTorch 2.1 or newer but no fp8 support on the GPU. LoRAs, Flare, heads and `cuda_graph` work on both, as on the fp32 file. Measured on the CPU with the Prism 60M encoder (8 prompts × 2 seeds, Turbo 2-step and 20-step), against the fp32 file: bf16 kept 99.8–99.9% silhouette overlap with 0.3–0.7/255 colour difference on opaque pixels; fp8 kept 98.7–98.9% silhouette overlap with 3.9–5.1/255, the same subject, pose and palette with shading pixels a few levels off.

LoRAs are safetensors with exact linear module names and `.A`/`.B` or `.lora_A.weight`/`.lora_B.weight` factors. Scale is `strength × alpha/rank` with global `alpha` metadata (default: actual rank). Match the adapter to the checkpoint release. For d62-1211, use the d62-1211 file of [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora/tree/main/d62-1211) with `spectral style` at strength 1.0 on Regular or Turbo (20, 10, 5 or 2 steps). Keep l62-1204 adapters on l62-1204 weights. Include the adapter's trigger in your prompt. Stack nodes to combine patches; no changes are written back to disk. ONNX graphs are baked and cannot receive native LoRAs.

See [NOTICE](../NOTICE) for pinned sources and licenses. To check local weights, run `python -m scripts.check_matrix /path/to/solstice-62m-pixel-art cpu` (or `cuda`); each exact file gets a two-step real forward smoke test with synthetic conditioning, not an image-quality score.

## Heads: 64 px sprites

A **head** is a small set of new layers on the frozen 32 px Solstice model that draws a larger sprite. The experimental [Solstice 62M 64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) (2.5M parameters, for the 1.0 d62-1224 Regular model) draws 64×64 sprites. The pinned version, experimental-3 (2027-01-01), keeps the 32 px design and gives it smoother outlines and truer curves and diagonals than a plain 2× enlargement. It adds little new detail inside the shapes, and some sprites get a few stray specks. Chain: **Pixel Art Model** (d62-1224, safetensors, Regular) → optional **Pixel Art LoRA** → **Pixel Art Head Loader** → **Pixel Art Head Sampler**, with the conditioning from **Pixel Art Text Encode**. Example: [64 px head](../example_workflows/README.md#64-px-head).

**Pixel Art Head Loader** (model in, model out, like Pixel Art LoRA):

- **`head`:** `Solstice 62M 64 px head (Hugging Face)` (default) downloads `hub_file` from [ThalisAI/solstice-62m-head64-experimental](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) at `hub_revision` into `models/solstice_heads/solstice-62m-head64-experimental/<revision>/` on first use, through `huggingface_hub` like the model downloads (progress on the node, size and SHA-256 checked, no network call once the file is there). Any other entry is a head file you put in `models/solstice_heads/` (subfolders are listed too).
- **`hub_file`** (default `head64.safetensors`) and **`hub_revision`** (default: the pinned commit): the built-in entry only. A newer head published in the same repository under the same file name loads by setting `hub_revision` to its commit; each revision gets its own folder, so an older download is never reused for a newer revision. The older head for the d62-1211 Regular model (experimental-2) is revision `8517c81b55fb439ca80a037bbb50ac3d8dca2534`: workflows saved with it keep it, and an error says what to change when the head and the model don't match. A branch name such as `main` works too, but downloads once and is then used as it is.
- **Head kinds** come from the file's metadata (`model_kind`, `head64` for the 64 px head), and the width and block count from its tensors, so a retrained head of a known kind loads with no change to the node. A file with an unknown kind (from a newer pack), with no `model_kind` (a checkpoint or a LoRA) or with tensors that do not fit is refused with an error that says why. A head names the release it was trained on (`modelspec.architecture`, `solstice-d62-1224/head64`), and the loader refuses it on another release.
- **Models:** native safetensors Solstice Regular models only. Turbo and Guidance models (not trained with the head), Nyx and ONNX graphs are refused. One head per model.
- **LoRAs** apply to the 32 px model under the head, whether the Pixel Art LoRA node comes before or after the Head Loader: both stages of the cascade draw with the LoRA, and its trigger works as usual. The head itself has no LoRA.
- The other samplers and sprite nodes refuse a model with a head; connect them to the model from before the Head Loader.

**Pixel Art Head Sampler** draws a cascade, as `cascade64.py` in the head's repository does, and gives the same pixels for the same seed and prompt (checked on the CPU in fp32; see [Tests and CI](../README.md#tests-and-ci)):

1. **32 px sprite:** the Regular model draws the sprite with 30 Heun steps and `guidance_32`, from the 2×2 average of this seed's 64 px noise times 2, so both stages start from the same coarse noise.
2. **64 px sprite:** the head redraws it from the seed's 64 px noise with `steps` Heun steps and `guidance` (on t ≤ 0.75, like the Regular model). While t ≥ `anchor_until`, the 2×2 average of the head's clean-sprite estimate is replaced by the 32 px sprite, so the design stays the 32 px design and the head only redraws its edges and shading at 64 px. The idea is close to ILVR ([Choi et al. 2021](https://arxiv.org/abs/2108.02938)), which holds the low-resolution part of the noisy picture to a reference.
3. **Colour clean-up** (`palette_snap`, `cascade64.py --snap`): the raw 64 px output has many slightly different colours. `merge` (default) merges colours within 8 RGB levels of a more common colour into it, then gives a lone pixel unlike all four of its neighbours the colour that at least three of them share: flatter colours and fewer specks.

- **`steps`** (default 30): Heun steps for each stage.
- **`guidance`** (default 3): the head stage.
- **`guidance_32`** (default 4): the 32 px stage, the Regular model's default.
- **`anchor_until`** (default 0.25): keep the 32 px design while t ≥ this. 0.5 looks nearly the same as 0.25. 0.75 changes colours and small parts and adds no detail.
- **`palette_snap`** (default `merge`): `merge` as above; `palette` snaps every pixel to the nearest colour of the 32 px sprite's cleaned palette (flatter); `none` keeps the raw colours. Workflows and API prompts saved while this was an on/off switch load as `merge` (on) and `none` (off).
- **`image`** (optional): upscale these 32×32 sprites instead of drawing one (RGBA, or RGB with Load Image's MASK in `mask`), as `cascade64.py --init-32`. Describe the sprite in the prompt. Sprite i of a batch uses seed + i, so the first sprite matches `cascade64.py` with `--seed`.
- **Outputs:** `rgba` (64×64 RGBA), `transparency` (1 where transparent) and `sprite_32` (the 32 px sprite: the first stage's, or the input).
- **Prompts:** one prompt per run (no Prompt Blend batches). The empty prompt is encoded as Pixel Art Text Encode encodes it, as the prefixed empty caption, while `cascade64.py` without `--prompt` draws unconditioned; give the sprite's caption. Text Encode adds the `pixel art, 32px, ` prefix itself, as for every sampler in the pack; `cascade64.py` also removes a prefix you typed, so leave it out of the prompt.
- PyTorch only. There are no `solver`, `scheduler`, `shift`, `core_loops`, `cuda_graph`, `palette` or `guides` inputs: the head was trained and checked with this sampler. The loaded model and head are kept between runs like the Sampler's.

### 16 px head

The [Solstice 62M 16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16) (two built-in entries for the 1.0 d62-1224 Regular model; the beta head is in the repository's `d62-1211/` folder) draws native 16×16 sprites: binary transparency, a 1 px dark outline and flat colour on the 16 px grid, not a reduced 32 px sprite. For the d62-1211 beta model, pick the downscale head and set the loader's `hub_revision` to `798d65dda7c91942fca9f3c4ce670f232af85faf` (the beta head, now in the repository's `d62-1211/` folder); the loader checks that the head and the model are the same release. Chain: **Pixel Art Model** (d62-1224, safetensors, Regular) → optional **Pixel Art LoRA** → **Pixel Art Head Loader** with `head` set to one of the two 16 px heads → **Pixel Art 16 px Head Sampler**, with the conditioning from **Pixel Art Text Encode**. Example: [16 px head](../example_workflows/README.md#16-px-head).

- **Choose a head** by its name in the loader. The repository's page shows both on the same prompts.
  - `Solstice 62M 16 px head (Hugging Face)`: the downscale head, trained on 32 px sprites reduced to 16 px and redrawn at that size.
  - `Solstice 62M 16 px Atlas head (Hugging Face)`: the Atlas head, trained on sprites drawn at 16 px from the start, from [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m).
- **Loader:** the 16 px entries download `head16.safetensors` or `head16-atlas.safetensors` from [ThalisAI/solstice-62m-head16](https://huggingface.co/ThalisAI/solstice-62m-head16) into `models/solstice_heads/solstice-62m-head16/<revision>/`, as for the 64 px head. `hub_file` and `hub_revision` default to the 64 px head's pins; left at those defaults (or empty, or at another built-in head's pins), a 16 px entry uses its own pinned file and revision, and anything else you type is used as it is (`head16-bf16.safetensors` or `head16-atlas-bf16.safetensors` for the half-size file, or a newer commit). Your own 16 px head files (`model_kind` `head16`) load from `models/solstice_heads/` like any head. The rules above (Regular safetensors models only, one head, LoRAs under the head, other samplers refuse a headed model) apply too.
- **How it draws:** the noisy 16 px sprite is lifted to a valid noisy 32 px image with fixed per-sprite block noise, so the frozen 32 px model runs unchanged; the head's small 16 px layers join in at its stem and its last 32 px features and predict the 16 px sprite. Sampling is Heun with guidance on t ≤ 0.75 and self-conditioning, as the Regular model's, from the seed's 16 px noise; there is no 32 px anchor.
- **`steps`** (default 30) and **`guidance`** (default 4): as the head was tested.
- **`colour_merge`** (default on): merges colours within 8 RGB levels of a more common colour into it. Off gives the raw output, with about a hundred colours and near-duplicate shades. There is no despeckle: single pixels carry detail at 16 px.
- **`draw_32`** (default on): also draw the base model's 32 px sprite from the same starting noise (the `sprite_32` output), for comparison. It is a related sprite, not the same design: the head draws its own, and some come out mirrored. Off, `sprite_32` is blank and a run takes about half the time.
- **Outputs:** `rgba` (16×16 RGBA), `transparency` (1 where transparent) and `sprite_32`.
- **Limits:** one prompt per run, PyTorch only. Pixel Art Head Sampler refuses the 16 px head and this node refuses the 64 px head, each with an error naming the other.

## Guides

Guides steer sampling without retraining. Each guide node outputs `PIXEL_GUIDE` and takes an optional `guides` input, so they chain; connect the end of the chain to the `guides` input of Pixel Art Sampler or Item Set Sampler (and, for the silhouette and symmetry terms, Pixel Art Reranker). Structure, Shading and Symmetry edit the sampler's estimate of the finished sprite (x - t v) inside a t window, like palette guidance, at no extra model calls; they work on the Regular, Guidance 40-step and Turbo models alike with the same settings. Under **Pixel Art → Guides**.

- **Pixel Art Structure Guide** pulls the sprite's transparency toward a silhouette from t = 1 down to `t_end`, and the colour outside it toward empty, then lets the model draw the details and its own outline on the new edge.
  - **`shape`:** `mask` (the `mask` input: 1 on the sprite; any size, reduced to 32×32 by area), `outline (filled)` (the mask is a closed line drawing; everything the border cannot reach becomes the silhouette, and a thin line on a larger canvas is kept), or a preset: `circle`, `shield`, `tall bar`, `wide bar`. Turn on **`invert_mask`** for Load Image's MASK of a shape PNG (1 = transparent). A thin outline on its own is ignored by the model, which is why outlines are filled.
  - **`strength`** (default 1) and **`t_end`** (default 0.2): held-out silhouette IoU 0.70 → 0.91 on the Regular model and 0.70 → 0.90 on Turbo 10-step at these settings; `t_end` 0.4 → 0.89, 0.6 → 0.85. **`exact`** keeps full strength down to `t_end` instead of fading out (hits the mask exactly; outlines are still drawn). Shapes the subject cannot fill (a thin star) are partly resisted.
  - **`layout`** (optional IMAGE, RGBA or RGB with `layout_mask`): a colour layout for the whole canvas. The k×k block means of the estimate (`layout_block`, default 4) move toward the layout's, detail inside a block stays free, and transparent layout areas are guided to stay empty. Matching only the coarse part of a reference is also the idea of ILVR ([Choi et al. 2021](https://arxiv.org/abs/2108.02938)). Red top / blue bottom gives red hoods over blue armour, red potion necks over blue bodies; block 4 with the fade to 0.2 keeps the prompt's materials.
  - **`source`** (optional IMAGE, with `source_mask` for Load Image's MASK): a finished sprite to give [another material](#retexture-a-sprite). Its dark outline is kept, and with `shape` `mask` and nothing connected to `mask` its silhouette is the shape. Turn `exact` on. Without a source the node works as before.
  - The `silhouette` output is the 32×32 mask used, for Preview.
- **Pixel Art Shading Guide** [recolours a finished sprite](#recolour-a-sprite-with-a-prompt): the sampler keeps the source's silhouette and its light and dark, and the prompt gives the colours.
- **Pixel Art Symmetry Guide** averages the estimate with its mirror image for `t_start` ≤ t ≤ `t_end` (defaults 0.5 and 1). At strength 1 the estimate is exactly symmetric inside the window: dominoes straight with a centred line, gates with centred doors, symmetric crab claws, level chests and shields; late details stay free (mirror IoU 0.90 → 0.99 on the Regular model, 0.88 → 0.93 on Turbo 10-step). **Characters holding something** grow a second sword at 1: use 0.5, or leave the guide out. `t_start` 0 also mirrors the fine detail. `axis` horizontal mirrors left and right; vertical (top and bottom) is untested.
- **Pixel Art Autoguidance** (opt-in; the Regular model only, native safetensors), from [Karras et al. 2024](https://arxiv.org/abs/2406.02507), "Guiding a Diffusion Model with a Bad Version of Itself": each evaluation also runs a weaker version of the same model on the prompt, and the velocity moves away from it: v += `scale` (v − v_weak), for `t_start` ≤ t ≤ `t_end` (defaults 0.4 and 1; below 0.4 it changes nothing and costs a pass).
  - **`weak_model`:** a less trained checkpoint of the same model, if you have trained one, saved as native safetensors with the release files' `config` metadata and loaded with a second model node (Pixel Art Model (legacy) lists any file in `models/pixel_art`). Empty: the same model with its looped core run once, which is our own stand-in for the paper's weaker model.
  - It acts at high noise (t > 0.75, where the Regular model's own guidance is off), so it changes composition, not detail. With `weak_model` empty, a few odd sprites are repaired but the seeds look more alike, and we saw no gain in quality ([test on 8 prompts](https://github.com/thalismind/solstice-62m/tree/main/research/autoguidance)). **`scale`** 0.5–1 (default 1); 2 over-cooks (blotches). It can drift off-prompt on rare prompts ("spider face with eight eyes" became a goblin face on 2 of 8 seeds at 1): use 0.5 there. About +55% sampling time and a second model copy in memory.

### Recolour a sprite with a prompt

**Pixel Art Shading Guide** takes a finished sprite and holds two things while a new prompt is drawn: the silhouette, and how light or dark each pixel is. The colours come from the prompt. It costs the same as a normal draw. Example workflow: [`recolour`](../example_workflows/README.md#recolour).

**How it works.** A picture can be split into brightness and colour. At each step the model makes an estimate of the finished sprite, and the guide edits that estimate before the model goes on:

1. The outline (transparency) is set to the source's, and anything outside it is cleared.
2. The brightness of each pixel, the plain average of red, green and blue, is moved most of the way to the source's. With `match_brightness` the source is first made lighter or darker as a whole, to suit the new colour.
3. The colour is left alone, so it follows the prompt.

The model sees its own edited estimate at the next step, so it draws the new colour to fit the old shading. Near the end the guide lets go and the model finishes the details.

This is adapted from **Factorized Diffusion** ([Geng, Park and Owens 2024](https://arxiv.org/abs/2404.11615)). The paper splits a picture into parts, such as grey and colour, and gives each part its own prompt. It also shows that one part can be held from a real picture while a prompt draws the rest, and that is the version used here. The grey part is the same plain average. What differs: the paper puts the held part into the noisy picture, exactly, after every step. This node edits the clean estimate instead, holds the brightness at `strength` rather than exactly, matches the overall brightness, holds the transparency too, and stops at `t_end`. The [research page](https://github.com/thalismind/solstice-62m/tree/main/research/factorized-diffusion) has the other methods we tried, and the full results.

- **Prompt:** `<new colour> <subject>, <view>`, such as "blue dragon, side view". Put the new colour first. Leave the old colour out: "red armchair recoloured blue" mixes the two. Name the subject; a colour on its own gives blotches. Only about the first 60 words or word pieces of a prompt are read, so a colour at the end of a long prompt is ignored.
- **`source`** (IMAGE) and **`source_mask`** (Load Image's MASK, 1 = transparent): see [Source pictures](#source-pictures).
- **`strength`** (default 0.7): how firmly the light and dark are kept. 0 keeps only the silhouette.
- **`match_brightness`** (default on): makes the source's shading lighter or darker as a whole to suit the new colour. Off, its brightness stays as it is, so a dark sprite can't turn yellow and a white one turns pink instead of red.
- **`t_end`** (default 0.2): the guide lets go here and the model finishes the details. 0 to 0.4 give the same results.
- **`source_32`** output: the 32×32 sprite the guide used.
- **How often it works:** 98% of sprites got the asked colour and kept their outline and shading (28 subjects drawn by Solstice, eight colours, four seeds each, Turbo 20-step, judged by an automatic check). Turbo 2- to 10-step give the same rate with the same settings, and so does the Regular model. Other people's pixel art was checked by eye only, and works the same way.
- **What works less well:**
  - Near-black sprites can be recoloured to pale colours at the default `strength`. In 0.7.0 and older they come out too dark; there, lower `strength` to 0.3 for yellow, 0.1 for white or pink.
  - Yellow is the least reliable colour (91%), and can land on orange or gold, or on green. Draw a few seeds.
  - It changes the whole sprite, skin included, and small details can change. A second colour in the prompt spreads to the wrong places. For one part, use [Item Mask and Inpaint](#equipment-item-mask-inpaint-item-extract-paper-doll); to turn one colour's hue with every other pixel kept, use [Recolour](#recolour).

### Retexture a sprite

**Pixel Art Structure Guide** with a sprite on its `source` input keeps the sprite's shape and dark outline and lets the prompt fill it with another material. It costs the same as a normal draw. Example workflow: [`retexture`](../example_workflows/README.md#retexture).

**How it works.** At each step the guide edits the model's estimate of the finished sprite:

1. The transparency is set to the source's silhouette, and anything outside it is cleared.
2. Dark pixels on the source's 1-pixel edge keep their colour, so the outline survives.
3. Everything inside is left to the prompt.

With `exact` on, both are held in full until `t_end`. The model has to fit its drawing into that outline, so naming the subject and a material gives the same subject in the new material.

This is not the method of the Factorized Diffusion paper used for recolouring. Structure Guide is this pack's own guide and is older than that work. It shares one idea with [the paper](https://arxiv.org/abs/2404.11615): hold a known part of a picture and let the prompt draw the rest. The parts here are the silhouette and the dark edge pixels, not brightness or colour. The [research page](https://github.com/thalismind/solstice-62m/tree/main/research/factorized-diffusion) has the tests by subject and material.

- **Settings:** `shape` `mask`, `strength` 1, `t_end` 0.2 and **`exact` on**. `exact` is off by default, and off it works much less often (51% against 77% in the test below).
- **Prompt:** `<subject> made of <material>, <view>`, such as "owl made of green emerald, front view". Name the subject: with only the material, anything more complex than a shield or a bottle loses its features.
- **How often it works:** about three in four sprites got the right material, kept their outline and were still recognisable (28 subjects, eight materials, four seeds each, Turbo 20-step, judged by an automatic check). Animals and people about 85%, buildings, vehicles and furniture about 80%, plants and food about 70%, weapons and tools about half. Turbo 4- to 10-step give the same rates; 2-step is slightly lower (71%). The Regular model is about the same (80%).
- **What works less well:**
  - Everything inside the outline is redrawn, so details such as a window or a face can move or go.
  - Autumn leaves rarely work (21%): they come out plain orange or rusty. Dark chocolate, brick and water are weaker than ice, snow, gold, emerald and flowers.
  - Weapons and tools work about half the time: the head takes the material and the handle stays wood, or the shape is too thin to show it.
  - Belts, boots, skin and other parts can keep their own material on people.

### Source pictures

Shading Guide and Structure Guide's `source` read the same pictures:

- **Transparent background needed.** A picture with nothing transparent stops with an error. Remove a plain background with **Connected Corner Chroma Key** first. With Load Image, connect its MASK too.
- **Size:** a picture up to 32×32 is used pixel for pixel, centred. A larger one that is pixel art enlarged by a whole number (2×, 8×) is first read back at its own size. If the visible part then fits 32×32 it is also used pixel for pixel; if not, it is shrunk to 28 pixels on its long side, as [Image To Sprite Grid](#image-to-sprite-grid) does, and loses detail. The result is always 32×32.
- **Small sprites** (16×16 and under) stay small in the middle of the canvas. Recolouring keeps their details; retexturing often loses eyes and other 1-2 pixel features.
- **No outline:** art without a dark outline works too. Only the dark pixels of the edge are kept, so no rim of the old colour is left; the model usually adds an outline when it retextures.
- **Touching the edge** of the canvas, or cut off by it, is fine.
- Only the first image of a batch is used.

## ControlNet

A ControlNet draws something new in one area of a sprite (inpaint), a finished sprite from a rough drawing (rough), or a whole new sprite after the edges, depth, parts, scribble or pose of one you already have. **Pixel Art ControlNet Map** makes the map from a finished sprite, and **Pixel Art ControlNet** makes the model follow it. Prompt the whole new sprite: "sailing ship made of pink flowers, side view". Example workflows: [`controlnet`](../example_workflows/README.md#controlnet), [`controlnet-inpaint`](../example_workflows/README.md#controlnet-inpaint), [`controlnet-outline`](../example_workflows/README.md#controlnet-outline) and [`controlnet-rough`](../example_workflows/README.md#controlnet-rough-art).

**Set up:** download the files you want from [ThalisAI/solstice-62m-controlnet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet`, then refresh the menus (R). Each is 67 MB and reads one kind of map:

| File and `kind` | Follows | `strength` |
|---|---|---:|
| `inpaint` | the rest of the sprite, and the area to redraw | 0.6 |
| `edge` | the outline and the lines inside it | 0.6 |
| `depth` | what is near and far | 0.6 |
| `segmentation` | which pixels belong together | 1.2 |
| `scribble` | the outline and the longer inner lines | 1.2 |
| `pose` | a stick figure | 1.0 |
| `palette` | 4 to 16 colours, weakly. [Pixel Art Palette](#palettes) is better | 1.2 |
| `rough` | a placeholder you draw in flat colours | 1.2 |

**Connect it:** put Pixel Art ControlNet between Pixel Art Model and the sampler, like a LoRA. The sprite goes into Pixel Art ControlNet Map, and its `map` into Pixel Art ControlNet. Pick the same kind in both nodes: with the wrong map, the node stops with an error.

### Inpaint

Connect the sprite to `source`, set `kind` to `inpaint`, and give the area to redraw as `edit_mask` (1 = redraw): [Pixel Art Item Mask](#equipment-item-mask-inpaint-item-extract-paper-doll), or a mask you paint. The example workflow uses core Solid Mask and Mask Composite for a box. Prompt the whole new sprite: "knight in silver armour wearing a golden crown, front view".

- **The rest stays as it is.** Pixel Art Sampler puts the pixels outside the area back at every step and at the end. Nothing to connect for that.
- **Leave room.** The area must hold the old part completely, and the new one has to fit in it. Everything inside is drawn again.
- **Against Pixel Art Inpaint:** that node needs no extra file, but about four times as many model steps. In our test on Turbo 20-step the ControlNet joined the new part more smoothly and got the new item right about as often: 89% of 896 drawings each. On Regular we found no clear gain.
- **Pixel Art Sampler only.** The other samplers stop with an error for this net.

### Line drawings

Draw a plain outline, and let the prompt choose the material. Every sprite from one outline has the same angle and size, so a crate of wood, stone and ice match. Connect Load Image to `source` and `source_mask`, set `kind` to `edge`, and turn on **`line_drawing`**.

- **Turn it on for every line drawing.** With it off, the node reads the picture as a finished sprite. Lines on a transparent background then give hollow sprites, without an error. Lines on white stop with an error.
- **The drawing:** a 32×32 canvas with dark lines, 1 pixel wide, on white or transparent. A copy enlarged by a whole number (8×, 16×) is read at its own size. Other sizes stop with an error, because thin lines break when they are shrunk.
- **Close the outline.** What the lines close off from the border of the canvas is filled. A gap leaves that part empty, and a hole, such as the one in a cup's handle, is filled too. Look at the map: the whole object must be green.
- **Lines with a white fill** on a transparent background work with the option on or off, and give the same sprite.
- **Strength:** edge 0.6. For a loose sketch, `scribble` at 1.2 changes more.
- **Isometric objects:** the [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) can be added at 0.5. At 1.0, stone gets flatter.

**How it works.** The edge net was trained on maps of finished sprites: a line around the shape and at clear colour changes, and the filled shape. `line_drawing` fills the area behind your lines with white, and the map is then made as from any sprite. `generate.py --control-lines` in the Solstice repository does the same, and gave identical pixels in our check. Examples and outlines to download: [One outline, a matching set](https://github.com/thalismind/solstice-62m/blob/main/docs/techniques.md#one-outline-a-matching-set).

### Rough art

Draw the rough shape in flat colours, and name those colours in the prompt: "blue shield with a gold cross, front view". The net keeps the layout and draws the outline, shading and details. Connect Load Image to `source` and `source_mask`, and set `kind` to `rough`.

- **The placeholder:** 32×32 pixels with a transparent background, in a few flat colours, without an outline or shading. A copy enlarged by a whole number (8×, 16×) is read at its own size.
- **Name the colours.** Without them in the prompt, the net keeps the layout but mostly picks its own colours.
- **Against Pixel Art Edit:** its `sdedit` mode at 0.7 starts from the same placeholder and needs no extra file. In our test with hand-drawn placeholders and the colours named, SDEdit kept the colours better and passed all our checks together more often: 35% of 384 drawings on Turbo 20-step, against 26% for this net. The net's sprites looked finished more often, with an outline and clear contrast: 74% against 52%. Regular showed the same pattern.
- **Small parts can change or disappear,** such as a narrow stripe. Draw a few seeds.

**How it works.** The net reads the placeholder's colours and its filled shape, at every step. For training, each finished sprite was turned into a placeholder by a script: the dark outline goes, small parts join their neighbours, and each part becomes one flat colour, often as a rectangle, an oval or square blocks. So the net learned to put the outline and the details back. All tests: [Rough art on the research page](https://github.com/thalismind/solstice-62m/tree/main/research/controlnet#rough-art).

### Palette

Connect Pixel Art Palette (4 to 16 colours; only its colours are used) to `palette`, or a sprite to `source` to use its main colours. This net only moves the colours a little towards yours. To draw in exact colours, connect Pixel Art Palette to the sampler, without this net.

### How a ControlNet works

[ControlNet](https://arxiv.org/abs/2302.05543) leaves the model as it is and trains a copy of its first half. The copy reads the map together with the unfinished sprite, at every step. What it finds is added to the model through small convolutions that start training at zero, so an untrained net changes nothing.

Here the copy holds the model's 32×32 and 16×16 layers, 17.4M parameters. Its features go to the model's two skip connections and to the output of its 8×8 core. `strength` scales them. The nets were trained on the Regular model with half of the captions left empty, as in the paper (a tenth for inpaint and rough), and also work on the Turbo models. The [research page](https://github.com/thalismind/solstice-62m/tree/main/research/controlnet) has the training code and the full results.

### Pixel Art ControlNet Map

- **`source`** and **`source_mask`:** the finished sprite, read as under [Source pictures](#source-pictures), except that a batch gives one map per sprite. It needs a transparent background.
- **`kind`:** `inpaint`, `palette`, `rough`, `edge` and `scribble` are computed. The other three run a model made for photographs on the enlarged sprite, and download it on first use into the Hugging Face cache: [Depth Anything V2 Small](https://huggingface.co/depth-anything/Depth-Anything-V2-Small-hf), [SAM 2.1 small](https://huggingface.co/facebook/sam2.1-hiera-small) or [ViTPose++ large](https://huggingface.co/usyd-community/vitpose-plus-large). They use `transformers` and `scipy`, which this pack already installs.
- **`allow_download`** (default on): off, only files already on your computer are used.
- **`line_drawing`** (default off) is for `edge` and `scribble` only: see [Line drawings](#line-drawings).
- **`edit_mask`** is for `inpaint` only, and **`palette`** for `palette` only.
- **`map_model`** (advanced): a local folder with the same model, for a computer without a connection.
- **Look at the map.** About 56 of 60 depth maps and 50 of 60 segmentation maps were usable in our check, and 96 of 120 stick figures. Robes and unusual bodies fail most.

### Your own maps

`map` also takes a picture you drew or edited. It must be a 32×32 RGB PNG with these exact colours, without soft edges:

| Kind | Red | Green | Blue |
|---|---|---|---|
| `edge` | 255 on the lines | 255 on the whole filled shape, lines included | 0 |
| `scribble` | 255 on the lines | 0 | 0 |
| `depth` | 26 (far) to 255 (near) inside the shape | 255 on the filled shape | 0 |

`segmentation` is one flat colour per part, with red, green and blue all 38 or more, on black. Which colour a part has doesn't matter. `pose` is a stick figure on black, lines about one pixel wide, half as bright where a limb is hidden. Right and left are the character's own:

| Bone | Red, green, blue |
|---|---|
| neck to head | 255, 255, 255 |
| head to nose | 255, 0, 255 |
| neck to right shoulder | 255, 128, 0 |
| right shoulder to right elbow | 255, 64, 0 |
| right elbow to right hand | 255, 0, 0 |
| neck to left shoulder | 0, 128, 255 |
| left shoulder to left elbow | 0, 64, 255 |
| left elbow to left hand | 0, 0, 255 |
| neck to right hip | 255, 255, 0 |
| right hip to right knee | 204, 204, 0 |
| right knee to right foot | 153, 153, 0 |
| neck to left hip | 0, 255, 255 |
| left hip to left knee | 0, 204, 153 |
| left knee to left foot | 0, 153, 76 |

`inpaint` and `palette` maps are RGBA pictures: the erased sprite with the area in half-transparent magenta, and flat squares of your colours. Make those with the node. A `rough` map is your placeholder itself.

The easiest start is to save a map from Pixel Art ControlNet Map, change it in a pixel editor and load it again with Load Image.

### Pixel Art ControlNet

- **`strength`:** higher follows the map more closely and the prompt less. 0 is off and gives exactly the sprite without the net.
- **Batches:** one map serves the whole batch. With one map per sprite, set the sampler's `batch_size` to the same number.
- **Works with** the Regular, Guidance and Turbo safetensors of Solstice 62M 1.0 (bf16 and fp8 too), every Solstice text encoder, LoRAs on either side of it, guides, palettes and `cuda_graph`, in Pixel Art Sampler, Item Set Sampler, Edit, Inpaint and NPC Crowd (the inpaint net: Pixel Art Sampler).
- **Two or more nets:** put one Pixel Art ControlNet after another, each with its own map and `strength`. They add up. Their order changes next to nothing. Only one of them can be an inpaint net.
- **`start` and `end`** (advanced): the part of the drawing in which the net works, from 0 (the first step) to 1 (the last). The defaults, 0 and 1, are all of it.
- **Stops with an error on** the beta (d62-1211) and older models, ONNX, Nyx, Flare, the 64 px and 16 px heads, the BNS and fitted schedules, and nodes that draw larger canvases or sets of their own, such as Tileset, Region Grid, Outpaint, 48 px, Turnaround and Walk Cycle. ControlNets for other models don't fit either.

### Two ControlNets at once

Example workflow: [controlnet-two](../example_workflows/README.md#controlnet-two-at-once). Start with each net's usual strength from the table above. We tested seven pairs with Turbo 20-step and Solstice Prism 60M. A drawing counts when the subject is right and it keeps both maps:

| Nets | First alone | Second alone | Both |
|---|---:|---:|---:|
| inpaint + pose, a new hat on a posed character | 47% | 54% | 60% |
| inpaint + pose, a new body under the same head | 22% | 54% | 52% |
| edge + rough | 33% | 0% | 42% |
| pose + rough | 35% | 30% | 56% |
| scribble + palette | 41% | 2% | 47% |
| edge (filled outline) + palette | 55% | 3% | 68% |
| depth + segmentation | 35% | 37% | 38% |

- **Pair nets that control different things,** such as the shape and the colours. Depth and segmentation both describe the shape, and together they did no clearly better than either alone.
- **Half strength for both nets** was clearly worse for five of these seven.
- **Colours you can name** work better in the prompt than through the palette net, when the other net is edge with a filled outline: 85% against 68%.
- **One picture can feed both nets,** as in the example workflow. Name only the parts that this view shows.
- **On Regular** we tried three pairs: edge + rough, pose + rough and the new hat. The rates were close to these, but the gain over the better net alone wasn't clear.
- **Many drawings still miss something,** so draw a few seeds.

**How it works:** each net adds its features to the model at the same three places, so the model reads their sum. This is section 3.4 of the [ControlNet paper](https://arxiv.org/abs/2302.05543) (Zhang, Rao and Agrawala).

### What to expect

- **Edge and depth** follow their map clearly better than the [Structure Guide](#retexture-a-sprite), which needs no download and only holds the filled shape, with no clear cost to the prompt. On Turbo 20-step, about 77% of edge drawings and 79% of depth drawings had the right material, subject and filled shape, against 77% for the guide.
- **Segmentation** gains very little over the guide. **Scribble** is about as good as the guide if the outline may be a pixel off, and worse by our strict shape check.
- **Pose** hasn't been scored yet. Most poses carry over, but a kick can come out lower.
- Small things beside the source are drawn again too, since they are in the map. Erase them from the source first.
- **Same sprites as the Solstice code:** for one source and prompt, four seeds and all eight nets (rough with two placeholders of its own), the nodes and the repository's `draw_controlnet.py` gave identical pixels, on Turbo 20-step and on Regular ([log](../verification/controlnet.txt)).

**Sources.** Adapted: Lvmin Zhang, Anyi Rao and Maneesh Agrawala, [Adding Conditional Control to Text-to-Image Diffusion Models](https://arxiv.org/abs/2302.05543). Compared with: Chenlin Meng and others, [SDEdit](https://arxiv.org/abs/2108.01073). Used for the maps: Yang and others, [Depth Anything V2](https://arxiv.org/abs/2406.09414); Ravi and others, [SAM 2](https://arxiv.org/abs/2408.00714); Xu and others, [ViTPose++](https://arxiv.org/abs/2212.04246). All three map models are Apache-2.0. The code is written from the paper, not from the authors' code.

## Item Set Sampler

**Pixel Art Item Set Sampler** draws one sprite per line of `prompts` as one batch. It is adapted from the shared attention of StyleAligned ([Hertz et al. 2024](https://arxiv.org/abs/2312.02133)), without the paper's normalising step (AdaIN) and only in the blocks you choose. Every row starts from the same seed's noise, and in the `share_blocks` self-attention blocks every row also attends to the first row's (the anchor's) tokens, weighted by `share_weight` (1 = plain concatenation). The anchor attends only to itself, so the first sprite is exactly what the Sampler draws alone with that seed.

- **`share_blocks`:** `enc,dec` (default: the 16×16 encoder and decoder blocks; same design, new colour), `core` (looser), `enc,core,dec`, or `off` (same seed only). On Solstice 62M 1.0 ([four item sets, four seeds](https://github.com/thalismind/solstice-62m/tree/main/research/shared-attention)) the same seed does most of the work: outline agreement across a set is 0.78 with a seed each, 0.88 with the same seed and 0.92 with the default on Turbo 20-step (0.81, 0.87 and 0.91 on Regular). Every sword, potion and shield kept its material or colour. Use it for items of the same kind: next to a knight's helmet, the leather caps lost their plain cap shape.
- Write the whole item on every line ("gold sword, side view"). Not for turnarounds: sharing at every step makes the views identical. Use **Pixel Art Turnaround** ([below](#turnaround)).
- Native safetensors Solstice only; no CUDA graphs (the patched attention runs eagerly, about 1.3× a plain batch). `guides` and `palette` work as on the Sampler. Outputs one RGBA batch, in line order.

## Reranker

**Pixel Art Reranker** scores a batch of RGBA sprites (Pixel Art Sampler with `batch_size` 16–32, usually on a Turbo model) and returns the best `top_k`, the whole batch `ranked` best first, and a `report` of every score. Each term becomes a z-score over the batch; the sum ranks the sprites.

- **structure:** model-free metrics folded into one badness: fragments (8-connected components), stray pixels, enclosed holes, off-centre, canvas-edge contact, outline coverage and outline gaps. With a Symmetry Guide in `guides`, mirror IoU counts too; with a Structure Guide, silhouette IoU to its mask.
- **siglip:** SigLIP ([Zhai et al. 2023](https://arxiv.org/abs/2303.15343)) image-text similarity to "pixel art of `prompt`" (`siglip_model`, default `google/siglip-so400m-patch14-384`; local files only unless `allow_download`, about 3.5 GB). If transformers or the model is missing, the term is skipped and the report says so (`siglip` alone then ranks by structure).
- **self-loss:** the connected `model`'s own denoising loss on each sprite for `conditioning` (x0 error at t 0.3, 0.5 and 0.7, two fixed noise draws): lower is more typical for the prompt. This is our own reuse of the training loss as a score; Diffusion Classifier ([Li et al. 2023](https://arxiv.org/abs/2303.16203)) is related, and compares the same kind of error between prompts. Best with the Regular model; needs native safetensors.
- **`metric`:** `auto` (default) = structure + siglip, plus self-loss when a model is connected and the prompt mentions hands, fingers, paws or claws; or `structure`, `structure+siglip`, `self-loss`, `siglip`.
- How well the scores agree with the eye (research, Turbo 10-step, 64 seeds per prompt, 128 sprites labelled by eye; AUC, 0.5 = chance): structure + SigLIP 0.67 overall, best for teapots (1.00) and side-view knights; self-loss 0.97 on hands; every score misses the dividing line of front-view dominoes. Most of the gain is dropping the worst ~10% (pale unoutlined hands, fragments), so check `ranked` and make the final pick by eye.

## Edit: FlowEdit

`mode` `flowedit` on **Pixel Art Edit** is FlowEdit ([Kulikov et al. 2024](https://arxiv.org/abs/2412.08629)), written from the paper. It edits with no inversion: from t = **`n_max`** (default 0.8) down the usual grid, each step draws fresh noise, puts the original sprite and the current edit on matching noisy states, and moves the edit by the difference between the new prompt's and the original prompt's velocities, averaged over **`n_avg`** draws (default 2). **`source_conditioning`** (the original sprite's prompt) is required.

- What the two prompts agree on stays pixel for pixel: "holding a sword" → "holding an axe" swaps the weapon with the knight's pose and armour unchanged. In our [test](https://github.com/thalismind/solstice-62m/tree/main/research/flowedit) the axe came out on 3 of 4 seeds with the Regular model and Turbo 20-step, but on only 1 of 4 with 10-step and 2 of 4 with 5-step, where most of the others are a sword or spear on a wooden shaft. `n_max` 0.6 is too little for object swaps.
- Additions that need new silhouette (a crown, wings) come out faint; use `rf_inversion` ([Rout et al. 2024](https://arxiv.org/abs/2410.10792)) for those.
- Cost: 2–4 model calls per step and draw (target and source, plus the unconditional pass inside the Regular model's guidance window): about one RF-Inversion edit. `strength`, `eta`, `eta_steps`, `gamma`, `solver` and the palette guide do not apply (the palette snap does).
- **Turbo models:** FlowEdit works with the defaults on Turbo 20-, 10-, 5- and 2-step (recolours, swaps, closed eyes, coins in a chest); on 2-step, additions such as a hat come out faint. `rf_inversion` needs fewer pulled steps on Turbo: `eta_steps` 2-3 on 20-step, 1-3 on 10-step, 1 on 5-step (the default 3 pulls every step back to the original, so nothing changes). On Turbo 2-step `rf_inversion` either does nothing or oversaturates: use `flowedit` there. `sdedit` ([Meng et al. 2021](https://arxiv.org/abs/2108.01073)) on Turbo keeps more of the sprite at the same `strength` than the Regular model: add about 0.15.

## Recolour

This node turns one colour of a sprite without a model. To recolour a whole sprite with a prompt, use the [Shading Guide](#recolour-a-sprite-with-a-prompt).

**Pixel Art Recolour** swaps the colours of one cluster in [OKLab](https://bottosson.github.io/posts/oklab/), Björn Ottosson's colour space: every opaque pixel with colour (OKLab chroma above 0.04) whose hue is within **`tolerance`** degrees (default 40) of the source hue has its hue rotated by **`hue_shift`** and its chroma scaled by **`chroma_scale`**; lightness is kept, so every shading step keeps its rank. Every other pixel, and the alpha channel, is returned unchanged bit for bit. `recoloured` is 1 on the changed pixels.

- **`source`:** `colour` (the `colour` widget: a colour of the cluster), `most common` (the `k`-th most common coloured colour; greys are not counted), or `dominant hue` (the fullest of 36 hue bins). Greys (black outlines, white, steel) have no hue to rotate: a grey source colour is an error. On a house the dominant hue may be the door, not the roof: pick the colour then.
- Works on any image: RGBA, or RGB with Load Image's MASK in `mask`.
- **`skip_grey`** (default off): with `most common` or `dominant hue`, a sprite with no coloured pixels is returned unchanged instead of stopping with an error, so one Recolour can swap a batch of mixed sprites.

## Equipment: Item Mask, Inpaint, Item Extract, Paper Doll

Change one piece of equipment on a 32×32 character, or lift it off as its own sprite, with the rest of the sprite pixel for pixel unchanged.

- **Pixel Art Item Mask** finds an item from text, with the mask step of DiffEdit ([Couairon et al. 2022](https://arxiv.org/abs/2210.11427)): `conditioning` is the sprite's own caption, `query_conditioning` the same caption with only the item changed. The sprite is noised to t 0.4, 0.5 and 0.6 (`draws` noise draws each, default 8); where the model's predictions under the two captions differ is the item. The map is blurred 3×3, normalised, cut at **`threshold`** (default 0.5), specks dropped, holes filled, grown by **`grow`** pixels (default 1: the item's outline), kept within **`reach`** pixels of the silhouette (default 4), and **`room`** (default 3) adds the empty pixels that close to the item, so a new item can take another shape (an axe head beside a blade) without the body being redrawn. `colour` keeps only pixels of a colour word (recolours). `relevance` is the raw map, `preview` the sprite with the mask tinted.
  - For a **swap**, query with the new item ("holding a battle axe" for "holding a sword"). For an **extraction mask**, query with the item in another colour ("holding a golden sword") and `room` 0: a query that leaves the item out changes the whole figure and gives a mask on the body. For worn clothing always use a colour query.
- **Pixel Art Inpaint** redraws the masked pixels (`edit_mask`, 1 = redraw) with a new prompt and keeps every other pixel exactly: after every step the kept pixels are put back on their own noise path, and **`resample`** RePaint passes ([Lugmayr et al. 2022](https://arxiv.org/abs/2201.09865)) per step (default 3) blend the seam. Prompt the whole new sprite. **`strength`** below 1 starts the masked region from the sprite (0.85 with **`keep_silhouette`** for recolours: "blue robe" → "red robe" keeps the shading). Each RePaint pass costs one more step.
- **Pixel Art Item Extract** cuts the item out, centres it, and draws the rest of the item's box (grown by **`pad`**, default 2) with the item prompt ("steel sword"), which completes what the character hid; the cut pixels are kept exactly, and **`palette_lock`** (default on) draws the new pixels in the item's own colours. `item` is centred (inventory icons), `layer` sits where the item was (for Paper Doll).
- **Pixel Art Paper Doll** layers a sprite onto another: `front` over (held items, hats), `behind` only where the base is transparent (cloaks), with an offset. No model.

How often it works on Solstice 62M 1.0 ([30 edits of ten characters, two seeds, by eye](https://github.com/thalismind/solstice-62m/tree/main/research/diffedit)): with `room` 3, 10 of 30 swaps and 7 of 12 additions were complete on Turbo 20-step (10 of 30 and 6 of 12 on Regular). Shields, flower crowns and gowns went best; staffs, bows and horned helmets failed. Recolours often stop halfway: 4 of 18 were complete on each model. Every pixel outside the mask stays exactly the same. Look at the mask first, and try another seed when an edit fails. The notes on extraction and removal below come from an earlier model. Extraction works for weapons, hats, helmets, shields, tiaras and gowns; a robe worn on the whole body can come out as a whole figure, so check those by eye. Removing a held weapon with Inpaint usually redraws it (the hand implies it); removing hats and helmets works.

**Turbo models:** Item Mask, Inpaint and the recolour path work on Turbo 20-, 10- and 5-step with the same settings. On 1.0, Turbo 20-step finishes about as many swaps as the Regular model, though not always the same ones. On an earlier model, masks made by Regular gave the same swaps on Turbo, and Turbo 2-step worked but was rougher (stray blobs inside the redrawn region more often).

Limits, honestly: no kind of edit is reliable on every seed. Most recolours are only partly done, and most headgear swaps keep some of the old hat. A held weapon cannot be removed (the hand implies it and Inpaint redraws it). Thin items (staff, whip) extract poorly. Worn clothing is never removed: extraction lifts the item off and the character stays clothed.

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

**Pixel Art Image To Sprite Grid** (under Pixel Art) turns any picture into the 32×32 RGBA sprite grid that **Pixel Art Edit** starts from in `sdedit` mode, so a doodle, a drawing or a cut-out photo becomes a sprite (image to image). Inputs: `image` (RGBA, or RGB with Load Image's `mask`), `cells` (default 28: how many of the 32 cells the long side spans) and `alpha_cut` (default 0.5: a cell is opaque when more than this share is covered). Outputs: `rgba` and `transparency`. The picture is cropped to its visible part, box-averaged (alpha-weighted colour), centred, and given binary alpha; a picture up to 32×32 is used pixel for pixel. Cut the subject out first (a transparent PNG, or Connected Corner Chroma Key for white paper); an opaque picture becomes a filled rectangle. It matches `init_from_image` in the Solstice 62M `generate.py`. Chain and settings: [example_workflows/README.md#doodle-to-sprite](../example_workflows/README.md#doodle-to-sprite). On Turbo models use `sdedit` `strength` 0.85 where the Regular model uses 0.7: at the same strength Turbo keeps more of the picture (Turbo 0.85 looks like Regular 0.7, Turbo 0.95 like Regular 0.85). With the Doodle LoRA at 0.6 on Turbo, strengths under 0.8 come out dark and soft, and LoRA 1.0 at 0.7 smears.

## Sprite Composite

**Pixel Art Sprite Composite** (under Pixel Art) puts a sprite on a background and gives the masks for a light img2img pass that makes the two look like one picture. It does not load a model: the pass is **Pixel Art Inpaint**, connected as in the [sprite on a background](../example_workflows/README.md#sprite-on-a-background) example.

- **Inputs:** `sprite` (RGBA with a transparent background, or RGB with `sprite_mask`, Load Image's mask) and `background` (any IMAGE: a full-frame tile from a scene LoRA such as [Snowy Landscape](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora), or a picture; RGB is opaque unless `background_mask` is connected).
- **Size:** `width` × `height` (default 32 × 32; Inpaint and Edit take 32 × 32). A background of another size is resized: `nearest` keeps hard pixels (pixel art drawn at a multiple of the size), `area` averages (photos, painted or larger scenes).
- **Placement:** `anchor` `centre` centres the sprite's visible pixels; `bottom` centres them across with the lowest opaque row on the bottom row (feet on the ground; a negative `offset_y` lifts the sprite); `as drawn` centres the whole sprite canvas, so a 32 × 32 sprite on a 32 × 32 background keeps every pixel where it was drawn. `scale` is a whole-number nearest scale, and `offset_x` / `offset_y` move the sprite after anchoring (x right, y down). Whatever leaves the canvas is cut off.
- **Composite:** a hard alpha-over. Sprite alpha is cut at 0.5, as everywhere in the pack, and the sprite's opaque pixels replace the background's exactly: no smoothing, no blended colours. Alpha is the union of the two.
- **Outputs:** `composite` (RGBA), `redraw_mask` (1 = the cohesion pass may change it; connect it to Inpaint's `edit_mask`) and `sprite_mask` (1 = a sprite pixel).
- **`protect`:** what the cohesion pass may change. `none`: the whole tile, lightly, the sprite too (SDEdit); thin parts can be lost. `keep sprite` (default): everything but the sprite, which stays pixel for pixel while the background around it is redrawn. `edge ring`: only a band `ring_outside` pixels around the sprite (default 2), plus `ring_inside` pixels inside its edge (default 0; 1 lets the outline pick up the scene's light, but a 1-2 pixel thin part such as a sword blade lies wholly inside the ring and can be redrawn).
- **The cohesion pass:** Pixel Art Inpaint with `image` = `composite`, `edit_mask` = `redraw_mask`, `strength` 0.25-0.35 (higher redraws more of the background), `resample` 2 (blends the seam) and `keep_silhouette` on, which keeps the tile opaque. Prompt the scene and the subject ("snowy landscape, red fox sitting in the snow, side view"). Drawing it with the scene LoRA keeps the background in that style. Pixels outside `redraw_mask` are returned exactly.
- **Palette:** connect a **Pixel Art Palette** in `snap` mode to Inpaint's `palette` to snap the redrawn pixels (the sprite keeps its colours with `keep sprite` and `edge ring`); `source` `reference image` with the composite as `image` keeps the result in the composite's own colours. **Pixel Art Palette Snap** after Inpaint snaps every pixel, the sprite too.
- **Batches:** a batch of sprites over one background, one sprite over a batch of backgrounds, or equal batches pair by pair.

## 48 px sprites

**Pixel Art 48 px Sampler** draws 48×48 or 64×64 sprites with the normal 32 px Solstice 62M model: set `size` to 48 or 64. There is nothing extra to download. Chain: **Pixel Art Model** (Solstice, safetensors) → optional **Pixel Art LoRA** → **Pixel Art 48 px Sampler**, with the conditioning from **Pixel Art Text Encode**. Example workflow: [`sprite-48px`](../example_workflows/README.md#48-px-sprites).

![Pixel Art 48 px Sampler: a knight, a cat, a cottage and a pickup truck as 32x32 sprites and as 48x48 sprites from direct, hires fix and partial first pass, shown at the same size](../images/48px-methods.png)

| `method` | What you get | Model calls: Turbo 20-step, Regular |
|---|---|---|
| `direct` | A new sprite drawn on the large canvas. It isn't the seed's 32×32 sprite | 20, 103 |
| `hires fix` | The seed's 32×32 sprite, or your own, enlarged and redrawn with new detail in the same pose | 32, 173 (12, 70 with your own) |
| `partial first pass` | Close to `hires fix`, without finishing the 32×32 sprite first | 20, 103 |

A 48×48 call handles 2.25 times the pixels of a 32×32 one, and a 64×64 call 4 times.

- **`size`** (default 48): the canvas width and height. 48 and 64 are the tested sizes; for 64, see [64×64 sprites](#6464-sprites). The node also takes the other multiples of 4 from 36 to 60, but those had at most a quick look (see What was tested, below).
- **`switch_level`** (default 0.6): for `hires fix` and `partial first pass`; `direct` ignores it. It is the noise level, from 1 (pure noise) to 0 (finished), at which the large canvas takes over. Lower stays closer to the 32×32 sprite and mostly smooths its edges. Higher redraws more.
- **`image`** and **`mask`** (`hires fix` only): your own 32×32 sprite, enlarged in place of a drawn one. Connect a sampler's RGBA output, or Load Image with its MASK. Describe the sprite in the prompt. A PNG saved enlarged by a whole number is read at its own size. A picture with no transparent background or a larger one is refused.
- **`steps`** (0 uses the checkpoint's own): the steps of a whole draw. The large canvas's part of the last two methods takes `switch_level` of them.
- **`batch_size`**: sprite i uses seed + i, as in Pixel Art Sampler. A batch of images gives one sprite per image, and blended prompts give one per prompt. Use only one of the three at a time.
- **Outputs:** `rgba` and `transparency` (1 = transparent), as from Pixel Art Sampler.
- **Models:** the Regular, Guidance and Turbo files in fp32, bf16 and fp8, with any Solstice text encoder and with LoRAs. ONNX files are fixed at 32×32, and heads, ControlNets and Nyx don't fit, so those stop with an error. The older 80M releases load too, but in a quick look `direct` gave them messy outlines and stray limbs; use the other two methods there. With Flare on, the node follows its `if_unsupported` choice.
- **Metadata:** Pixel Art Save Image writes the size (`Size: 64x64`), `Method` and, where it applies, `Switch level`.
- **After it:** the save, preview, GIF, palette, recolour, enemy tier, atlas, composite and upscale nodes take 48×48 and 64×64 sprites; set the size on Sprite Composite, and `cell_width` and `cell_height` on Atlas Split. Edit, Inpaint and the other equipment nodes, Idle Animation, Turnaround, Walk Cycle, Expression Sheet and the Head Sampler work at 32×32 and stop with an error. Image To Sprite Grid and the Structure and Shading guides shrink a larger sprite to 32×32.
- **Downsample nodes:** these are for enlarged pictures, and at their default `scale` of 4 they shrink a 48×48 or 64×64 sprite. Set `scale` to 1 on Grid Downsample to keep its size. Outline-Aware Box Downsample always shrinks (its lowest `scale` is 2), so leave it out.

### 64×64 sprites

![Pixel Art 48 px Sampler at size 64 on the Regular model: a knight, an owl, a cottage and a crocodile as 32x32 sprites and as 64x64 sprites from direct, hires fix and partial first pass, shown at the same size](../images/64px-methods.png)

- **Use `hires fix` or `partial first pass`, with the Regular model.** Leave `switch_level` at 0.6. They keep the 32×32 sprite's pose, draw 1 px outlines, and add detail. `partial first pass` costs no more model calls than an ordinary sprite.
- **Turbo works too, with more faults.** Draw a few seeds and pick.
- **`direct` fills more of the canvas but often adds parts,** such as a second staff.
- **Mistakes in the 32×32 sprite carry over.** If it has a wrong or missing part, so will the 64×64 one. Find a good seed at 32×32 first, with Pixel Art Sampler at the same settings; `hires fix` starts from that same sprite.
- **Small marks** can turn into checkered patches, and surfaces can look a little busy.

### How it works

**Stretched positions.** The model learned on 32×32 sprites, which it reads as a 16×16 grid of tokens. A [rotary position encoding](https://arxiv.org/abs/2104.09864) tells it where each token sits, from 0 to 15. A 48×48 canvas has 24×24 tokens. If the count simply goes on to 23, the model sees distances it never saw in training, treats the canvas as more than one sprite, and draws the subject twice or more. This node spreads 0 to 15 over the 24 tokens instead, so opposite edges are as far apart as on a 32×32 sprite, and the model draws one subject with finer steps between pixels. It does the same on the model's 8×8 and 32×32 grids, and at 64×64, where the canvas has 32×32 tokens. The positions are passed in with each model call, so the loaded model isn't changed and other nodes draw the same sprites as before.

**Hires fix.** The 32×32 sprite settles the pose and the composition at the size the model knows. It is enlarged to 48×48: near-equal colours are merged, Scale3x draws it at 96×96, and each 2×2 block becomes one of its own colours. 64×64 is exactly twice the size, so there Scale2x does it in one step. Then noise is added back up to `switch_level`, and the model removes it on the large canvas. What is still visible under the noise keeps the design; what the noise hides is drawn again with finer detail.

**Partial first pass.** By noise level 0.6 the 32×32 sprite's design is mostly settled, so finishing it only to add noise back is wasted work. This method stops there, enlarges the model's current estimate of the clean sprite in the same way, and goes on at the same level on the large canvas.

**Why the noise is reshaped.** The unfinished sprite still holds its noise, and keeping it helps the larger sprite follow the 32×32 one. Enlarging noise copies values into neighbouring pixels, though, and the model was trained on noise that is independent in every pixel. In our tests, copied noise left stray pixels and uneven lines. So each noise value is split over smaller cells that still add up to it, with fresh random differences between them, and the cells are regrouped into the canvas's pixels (at 64×64 each value covers exactly 2×2 pixels, so nothing is regrouped). The result is ordinary independent noise with the same coarse shape.

**What was tested at 48×48.** A small set of common subjects (people, animals, objects, a vehicle, buildings) with two seeds each, looked over by one viewer. The Regular model drew the whole set with all three methods at 0.6, and part of it at other levels: `hires fix` from 0.3 to 0.8, `partial first pass` from 0.45 to 0.8. Turbo 20-step drew a smaller set. No canvas had a repeated subject. The faults seen were one cat with two tails (`direct`) and one sprite with stray pixels (`partial first pass`). The other current model files, T5Gemma-2b fp8 and two LoRAs were tried on one to three sprites each. Not tested: unusual subjects, crowded scenes and most LoRAs. 40×40 and 56×56 had only a quick look, six subjects with one seed on Turbo 20-step: one subject per canvas, but the `direct` pickup truck at 56×56 had a third wheel. The [research page](https://github.com/thalismind/solstice-62m/tree/main/research/stretched-position-encoding) has the 48×48 counts, and the methods we dropped.

**What was tested at 64×64.** 36 prompts (people, creatures, animals, objects, vehicles, buildings) with Prism 60M and `switch_level` 0.6. One viewer, an AI assistant, looked at one sprite per prompt for each method, with the names hidden and the order shuffled. A fault is a repeated subject, an extra part, stray pixels or an object that can't be read. A script also checked for loose pixels:

| Sprites with a fault, of 36 | `direct` | `hires fix` | `partial first pass` |
|---|---:|---:|---:|
| Regular | 9 | 1 | 2 |
| Turbo 20-step | 11 | 5 | 3 |

With `hires fix` and `partial first pass` on Regular, the only faults were stray pixels, which are easy to erase. A wrong detail carried over from the 32×32 sprite isn't one of these faults. Not tested at 64×64: quality with LoRAs, the other text encoders and other model files.

**Sources.** None of these ideas is new:

- **Stretched positions** (related, the same idea): Shouyuan Chen, Sherman Wong, Liangjian Chen and Yuandong Tian, [Extending Context Window of Large Language Models via Positional Interpolation](https://arxiv.org/abs/2306.15595), 2023. They squeeze a longer text's positions into the trained range; this node does it in two dimensions, without the fine-tuning they add.
- **Hires fix** (used): AUTOMATIC1111's Stable Diffusion web UI, [first commit](https://github.com/AUTOMATIC1111/stable-diffusion-webui/commit/6d7ca54a1a9f448419acb31a54c5e28f3e4bcc4c) and [description](https://github.com/AUTOMATIC1111/stable-diffusion-webui/wiki/Features#hires-fix). Restarting from a noised picture is related to [SDEdit](https://arxiv.org/abs/2108.01073) by Chenlin Meng and others, 2021.
- **Partial first pass** (used): ComfyUI's [two-pass workflow](https://comfyanonymous.github.io/ComfyUI_examples/2_pass_txt2img/), in the form where one `KSamplerAdvanced` [returns its leftover noise](https://github.com/comfyanonymous/ComfyUI/blob/master/nodes.py) and a second carries on. This node resumes at the same noise level. The same level hides less of a larger picture; equation 23 of [Scaling Rectified Flow Transformers for High-Resolution Image Synthesis](https://arxiv.org/abs/2403.03206) by Patrick Esser and others, 2024, gives the matching level (related, not used here: in our tests it made little difference).
- **Reshaped noise** (related, the same construction as equation 2): Pascal Chang, Jingwei Tang, Markus Gross and Vinicius C. Azevedo, [How I Warped Your Noise: a Temporally-Correlated Noise Prior for Diffusion Models](https://arxiv.org/abs/2504.03072), ICLR 2024.
- **Scale2x and Scale3x** (used): the Scale2x project, [algorithm](https://www.scale2x.it/algorithm). The colour merge before them and the reduction to 48×48 after Scale3x are this pack's own.

## Upscale

**Pixel Art Upscale** (under Pixel Art) enlarges finished pixel art without a model. Pick a `method` and a `scale`. Example workflow: [`upscale`](../example_workflows/README.md#upscale).

![Pixel Art Upscale: a fox, a wizard and a dragon enlarged with nearest, Scale2x, Scale3x, MMPX, xBR and thin lines at 2x and 3x, shown at the same size](../images/upscale-methods.png)

| `method` | `scale` | What it does | Adds colours |
|---|---|---|---|
| `nearest` | 1 to 32 | Every pixel becomes a block | no |
| `Scale2x` | 2, 4 | Rounds corners and diagonals (the same rules as EPX). 4 is Scale2x run twice | no |
| `Scale3x` | 3 | The same idea at 3× | no |
| `MMPX` | 2, 4 | Smooths diagonals and 2:1 slopes on the side of the lighter colour, and keeps square corners. 4 is MMPX run twice | no |
| `xBR` | 2, 3, 4 | Finds the edges and blends along them, for the smoothest curves | yes; `snap_palette` turns them back |
| `thin lines (Scale2x / Scale3x)` | 2, 3 | Scale2x or Scale3x, then dark lines thinned to 1 pixel: a 32×32 sprite becomes 64×64 or 96×96 with a 1 pixel outline | no |

Another pair stops with an error that names the sizes that method takes and the methods that take that size.

- **Input:** `image` is one sprite or a batch, of any size and shape: RGBA, or RGB with Load Image's `mask`. Give it the sprite at its real size. In an enlarged copy each pixel is a block, and only the blocks' corners would change.
- **Outputs:** `image` (RGBA) and `transparency` (1 = transparent).
- **`match_similar`** (default on): the rules look for pixels of the same colour, but a sampler's sprite can have hundreds of almost equal shades. With this on, a colour within 8 RGB levels of a more common one counts as that colour when pixels are compared. The output keeps the original colours. Turn it off to compare exact colours only, as the methods were published. For pixel art with a small fixed palette the two are the same, unless two of its colours are that close.
- **Transparency:** alpha is cut at 0.5. All transparent pixels count as one colour, whatever colour is stored in them, so none of it reaches the edges. Every output pixel is opaque or transparent. For xBR, turn `hard_alpha` off to get partly transparent edges; they carry the sprite's colour only.
- **`snap_palette`** (xBR only, default off): every blended colour becomes the nearest colour of the same source sprite.

**Good to know**

- **Small details:** Scale2x, Scale3x and xBR round single pixels too. xBR shrinks or fades marks 1 pixel wide, such as eyes and nostrils, most of all at 2×. MMPX changes the fewest pixels.
- **Thin lines** treats a pixel as part of a line when it is dark, not in a solid 2×2 dark block, and either on the sprite's edge or in a row of three. So dark fills stay solid, and short marks such as eyes keep their size unless they touch a longer line. Where an outline runs into a dark area it can stay thick. The silhouette is the one Scale2x or Scale3x gives: the outline keeps its outer pixel and the freed pixels take the colour beside them. At 2× a line inside the sprite sits half a source pixel to one side, because two pixels have no middle.
- **Large batches:** NumPy runs small jobs and PyTorch runs batches of 48 or more 32×32 sprites (or the same number of pixels), because each is faster there. Both give the same pixels.

**Sources.** The code was written for this pack from the published descriptions:

- **EPX / Scale2x / Scale3x:** EPX is by Eric Johnston ([history and rules](https://www.scale2x.it/scale2xandepx)); Scale2x and Scale3x are by Andrea Mazzoleni, from the rules on [scale2x.it](https://www.scale2x.it/algorithm).
- **MMPX:** Morgan McGuire and Mara Gagiu, [MMPX Style-Preserving Pixel Art Magnification](https://casual-effects.com/research/McGuire2021PixelArt/McGuire2021PixelArt.pdf), Journal of Computer Graphics Techniques 10(2), 2021. The paper explains one rule of each kind and says the rest are its rotations and reflections; this node builds them that way and applies the 2:1 rules at the same time, so a flipped sprite gives the flipped result. Transparent pixels always count as the light side.
- **xBR:** Hyllian, [xBR algorithm tutorial](https://forums.libretro.com/t/xbr-algorithm-tutorial/123): the edge rule, both interpolation levels and the colour distance. The amounts to blend are the exact areas under the tutorial's lines. When both level 2 rules apply, the two regions are joined, as in the tutorial's pseudo-code. Where the regions of two corners overlap, their weights are added. Later xBR shaders add more corner rules and look different.
- **Thin lines:** this pack's own method.

## Idle animation

**Pixel Art Idle Animation** turns one 32×32 sprite (RGBA, or RGB with Load Image's MASK in `mask`) into a 2-4 frame idle loop that keeps the sprite's identity. Each mode is a deterministic 1 px motion plus a model redraw confined to the part that should move; with `palette_lock` (default on) every frame is snapped to the base sprite's own colours, which stops colour flicker. Native safetensors Solstice models; the recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4).

| `mode` | loop (4 frames) | model part |
|---|---|---|
| `body` (characters, animals, robots, slimes) | base, base, upper body 1 px down, the same with eyes closed | blink: [FlowEdit](#edit-flowedit) toward the closed-eyes prompt from `blink_strength` (n_max 0.8), changes under RGB L1 60 or in blobs under 3 px reverted, kept to the top 60% of the sprite; the squash seam gets a light redraw from t = `repair` |
| `float` (ghosts, fairies, anything flying) | base, base, whole sprite 1 px up, the same with eyes closed | blink as above |
| `flame` (torches, candles, campfires) | base + 3 frames | only the flame pixels (bright saturated reds, oranges, yellows, grown 2 rows upward) redrawn from t = `flame_strength` (0.7) with a different noise per frame on a closed noise loop (`noise_spread` 0.8 rad); the rest is frozen |
| `liquid` (potions, bottles) | base + 3 frames | the interior (2 px in from the outline, below the top 35%) redrawn from t = `liquid_strength` (0.6) with the prompt + ", bubbling" (`liquid_prompt`) |
| `sway` (plants, trees) | base, top 1 px left, base, top 1 px right | the top 60% shifted, then a light redraw from t = 0.25 |

- **`auto`** picks the mode from the prompt: torch, candle, fire, lantern → `flame`; potion, bottle, flask → `liquid`; plant, tree, flower → `sway`; ghost, fairy, flying, floating → `float`; anything else → `body`.
- **`blink_guidance`** (0 = auto) and **`blink_check`** (auto): the blink's FlowEdit guidance, and whether eyes it left open are closed by hand. Auto on Guidance and Turbo models: guidance max(`guidance`, 8) for the blink only (the repair and the other modes keep `guidance`) and the check on; an eye counts as left open when fewer than half of its pixels changed. Auto on Regular models: the node's `guidance` and no check, the output of earlier versions.
- **`blink_prompt`**: the prompt with its eyes closed. Empty rewrites the prompt's eye phrase ("with yellow eyes" → "with closed eyes") or adds ", eyes closed" before the view tag. When FlowEdit changes nothing, small contrasting eye blobs are closed by hand. For robots, try a "dim eyes" prompt: "closed eyes" can grey out a whole visor.
- **`accent_prompt`**: an optional second pulse on frames 2-3, the whole sprite with the change ("old wizard man ..., holding a wooden staff with a glowing tip, ..."), applied by FlowEdit and moved with the bob or squash.
- **`motion_mask`**: 1 where the sprite may change, in place of the automatic flame or interior mask (`flame`, `liquid`).
- **`frames`** 3 drops the second base frame, 2 keeps the base and the last frame. `repair` 0 gives plain 1 px shifts.
- Cost: the blink and accent are FlowEdits (about 4× the model calls of a plain sample over the same steps); `flame` and `liquid` sample 4 frames from t 0.6-0.7.
- **Turbo models:** `body` squash, `float`, `flame`, `liquid` and `sway` animate as on the Regular model on Turbo 20-, 10-, 5- and 2-step with the default settings. At the node's guidance 4 the Turbo blink often closed one eye, smeared it, or left it open, so on Guidance and Turbo models the blink runs at guidance 8 (`blink_guidance` auto) and found eyes that stay open are closed by hand (`blink_check` auto). With that, Turbo 20-, 10- and 5-step close the eyes far more often (cat, slime, knight, ghost; large ring eyes can still keep one eye open); ghosts sometimes also get a small open mouth in the blink frame (lower `blink_guidance` to 4 or give a `blink_prompt`). Turbo 2-step stays the weakest: eyes are often only dimmed; use Turbo 5-step or more, or the Regular model, for blinking sprites. The squash, bob and other frames are the same as before.
- Limits: no silhouette changes (squash-and-stretch, wing flaps) come from the model at these strengths; helmets without visible eyes blink a visor pixel or nothing; small candle flames flicker only a little (try `flame_strength` 0.8).

**Pixel Art Save GIF** writes a batch of frames as a looping GIF with 1-bit transparency at `fps`, enlarged `scale` times with nearest sampling (1 for game engines). Frames are RGBA, or RGB with a `mask` (1 = transparent).

## Turnaround

**Pixel Art Turnaround** draws one character or object in several views: `front`, `left`, `right`, `back` and `three-quarter` (facing front-right). PyTorch only: native safetensors Solstice models, no ONNX path (reference attention changes the self-attention inputs, which the exported graphs cannot take). The recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4); it works on Turbo 20-, 10- and 5-step with the same settings (see the Turbo note below).

1. The **front** is drawn first from `seed` with the front prompt: exactly the sprite Pixel Art Sampler draws for that prompt and seed. Or connect your own 32×32 sprite to `front` (RGBA, or RGB with Load Image's MASK in `mask`) and describe it in the prompt.
2. Every other view uses the **same seed** with only the view words changed, plus **reference attention** to the front: the front sprite is noised to the current t on its own fixed noise path (seed + 7919) and run as one extra batch row, and in the 16×16 encoder and decoder self-attention blocks every view also attends to the front row's keys and values. The reference is on only for t ≤ `window_end`, so each view's pose forms from the prompt first and the front then carries its colours and details in. Attending to a reference picture's keys and values is the shared attention of StyleAligned ([Hertz et al. 2024](https://arxiv.org/abs/2312.02133)), here without its AdaIN step. Turning it on only after the layout has formed is also how MasaCtrl ([Cao et al. 2023](https://arxiv.org/abs/2304.08465)) does it.
3. With **`mirror`** (default on) the left side is the exact horizontal flip of the right side.

- **`prompt`**: the subject with `<view>` where the view words go: `front view, facing the viewer`, `side view, facing left`, `side view, facing right`, `back view, facing away`, `three-quarter view, facing front-right`. Without `<view>`, a view phrase already in the prompt ("..., front view, facing the viewer") is replaced and the view words go at the end.
- **`views`**: a comma list (also `side left`, `side right`, `3/4`). Outputs always come in atlas order: front, left, right, back, three-quarter.
- **`window_end`** (default 0.6): 0.6 keeps the asked views and the front's colours; 0.7 and above start copying the front pose (at every t the reference copies it outright); 0.4 is a weaker 0.6; 0 turns the reference off (same seed only).
- **`mirror`**: turn it off for text or for an item that must stay in one hand; the left side is then drawn on its own (a different character more often than not: independent left and right draws overlap only about 0.78 when flipped).
- **`reroll`**: `back: 1, right: 2` draws the back from seed + 1 and the right side from seed + 2 and leaves the other views as they are. Use it when the model does not draw the asked view for a seed (a "facing right" that comes out as a front, a tiny side view); the reference cannot fix that, it only carries colours and details. With `mirror`, reroll `right` to change both sides.
- Outputs: `views` (an RGBA batch), `transparency`, `sheet` (the views left to right, for Pixel Art Atlas or Save Image) and `labels` (the view names in order).
- Research ([Solstice 62M 1.0, 12 subjects × 2 seeds](https://github.com/thalismind/solstice-62m/tree/main/research/reference-attention)): the same seed alone already keeps most views and most colours: the share of a view's pixels whose colour occurs in the front is 0.87 on Regular and 0.88 on Turbo 20-step. The default, a reference at t ≤ 0.6, added no clear gain (0.87 and 0.90), and 5 of 18 backs got a face from the front, against 1 of 18 without the reference. So try `window_end` 0 first; if the colours drift, use 0.6 or 0.4 and check the back. A reference at every t copies the front pose (outline overlap with the front 0.97 on Regular). It does not hold size between views.
- **Turbo models:** on Turbo 20-, 10- and 5-step the reference carries the front's colours and details into the other views as on the Regular model (the knight's back keeps silver armour over the red cape, the fox its white tail tip). On Turbo 2-step only one of its two steps falls inside the window, so it is about the same as same seed only.
- Cost: the front is one plain sample; the other views are one batch with one extra row for the front (about 1.3× a plain batch inside the window). No CUDA graphs: the patched attention runs eagerly. Plain sampling elsewhere in the pack is unchanged.

## Enemy tiers

**Pixel Art Enemy Tiers** turns one monster sprite (or a batch) into colour tiers, the classic RPG pattern of one design in green, blue, red and gold (or normal / elite / boss), with an optional effect around it. The recolour needs no model and works on any image size: RGBA, or RGB with Load Image's MASK in `mask`.

1. **What turns.** The sprite's main hue is the fullest of 36 [OKLab](https://bottosson.github.io/posts/oklab/) hue bins over its coloured pixels (weighted by chroma). With `scope` `body` (default) every coloured pixel within `tolerance` (45) degrees of it turns; accents of other hues (a goblin's dagger, red eyes, white spots on a mushroom cap) stay. `all` turns every coloured pixel by the same angle. A crown or horns close to the main hue count as body: lower `tolerance` (25-30) to keep them.
2. **How.** Each turned pixel's hue is rotated by (tier hue - main hue), so the sprite's own hue shifts between shadow and highlight survive, and its lightness is kept (every shading step keeps its rank, the colour count stays the same). Chroma is scaled by the tier's factor; a dull body (median chroma under 0.08, a grey-blue wolf, a brown beetle) has its chroma raised (at most 3×) so the tier reads. Each tier keeps its body in a lightness band: `gold` lifts a dark body until it reads as gold, `red` lowers a white one until it reads as red rather than pink. Out-of-gamut colours lose chroma only.
3. **Protected** (`protect_outline`, `protect_eyes`, both on): dark pixels on the silhouette's edge (OKLab L under 0.3), and small enclosed spots (up to 6 px) of another colour or much lighter than the body (eyes, gems). Protected pixels and the alpha channel are returned bit for bit.
4. **Greys:** a mostly grey sprite (skeleton, stone golem, ghost) has no hue to turn. `greys` `auto` (under a quarter of the opaque pixels coloured) or `tint` gives its light and mid greys the tier hue at a low chroma; `keep` leaves them.
5. **Effects** (`effect`): `aura` (a glow ring in the tier's colour), `flames`, `frost`, `poison` (drips under the bottom edges) and `shadow` (dark smoke), drawn only on the empty pixels around the body, from `seed` (the same layout for every tier); `effect_size` sets the ring width and flame / drip length. Sprites that fill the canvas leave little room: drips need empty pixels below the feet.
6. **Refine** (optional): connect `model` (a native safetensors Solstice model), `clip` and the sprite's `prompt`. With an effect and `refine` above 0, a 4 px ring around the body is redrawn by masked SDEdit ([Meng et al. 2021](https://arxiv.org/abs/2108.01073)) from t = `refine` (2 passes of RePaint, [Lugmayr et al. 2022](https://arxiv.org/abs/2201.09865)), starting from the drawn effect, with the prompt plus the effect phrase ("on fire, surrounded by flames", "surrounded by a glowing blue aura"); the body is kept exactly. 0.5 (default) keeps the procedural layout and turns it into flame tongues, a soft glow, smoke and drips; 0.7 is freer and occasionally adds stray marks. Limits: refine needs a native safetensors model (not ONNX) and was tested on the Regular model only; frost stays faint (a pale rim and a few icicles); accents close to the main colour (a crown, horns) recolour with the body unless `tolerance` is lowered to 25-30.

- **`tiers`:** a comma list of presets (`green`, `blue`, `red`, `purple`, `gold`, `orange`, `teal`, `pink`, `silver`, `shadow`), sets (`classic` = green, blue, red, gold; `five`; `normal / elite / boss` = green, purple, gold; `elements`) and custom OKLab hues (`200`, or `200:1.0:0.0` = hue : chroma scale : lightness shift).
- **`ramp`:** bends the shading ramp the pixel-art way (highlights toward yellow, shadows toward blue; gold's shadows toward orange) up to this many degrees; -1 uses each tier's own (gold 30, others 0).
- Outputs: `tiers` (an RGBA batch, every tier of the first sprite, then the next), `transparency`, `sheet` (one row per sprite, `sheet_scale`×, labels above the columns with `sheet_labels`), `labels` and `recoloured` (1 on the turned pixels). `include_base` puts the unchanged sprite first. For a light model redraw of the new colours, connect a tier and its `recoloured` mask to **Pixel Art Inpaint** (`edit_mask`, `keep_silhouette` on, `strength` 0.3, the tier colour in the prompt); in the research this cleaned a few stray pixels and changed little else.
- Research (12 monsters × 2 seeds, d62-1211 Regular, by eye): putting the colour word in the prompt ("blue slime") redraws a different monster for the same seed; the scheme palette mode keeps the design but turns every coloured pixel (eyes, gems) and moves a few pixels; the hue turn keeps the design pixel for pixel. Effects drawn by the model alone (inpainting the ring from noise) came out about half the time (flames best, frost and poison rarely); with the drawn effect as the start (refine 0.5) every effect showed on all 12 monsters, though frost stays faint (a pale rim and a few icicles).

## Game-jam kit

Four nodes turn the pack's samplers into one game-ready asset set. The example workflow and the demo are in [example_workflows/README.md#game-jam-kit](../example_workflows/README.md#game-jam-kit).

- **Pixel Art Game Jam Theme** parses a theme and outputs the prompts: `hero_prompt` (with `<view>` for Turnaround), `hero_idle_prompt` (its front view), `enemy_prompts` and `item_prompts` (one per line), `enemy_names` and `item_names`, `torch_prompt`, `first_material` and `second_material` (for the Tileset Sampler), `seed`, `ui_colour` (for Border Preset and 9-Patch Border), `title`, and `npc_theme` and `npc_count` (for Pixel Art NPC Crowd). Connect them to the widgets of the same names.
  - **Theme format:** `key: value` lines; `enemies:` and `items:` take `- item` lines (or one line split by `;`), each optionally `- name: prompt`; a `#` followed by a space starts a comment, at the start of a line or after a space (`#4a3426` is a colour). Keys: `theme`, `seed`, `palette`, `hero`, `enemies`, `items`, `tiles` (`upper / lower`), `torch`, `ui` (`#rrggbb`), `npcs` (0-256, default 0: no crowd), `npc_theme` (an [NPC Crowd](#npc-crowd) preset, default market town) and `npc_professions` (`- profession: outfit | prop; prop` lines, in place of the preset). Missing keys take defaults; unknown keys are errors. Enemy prompts without a view phrase get "front view, facing the viewer". An unnamed item is named by its prompt up to the first comma, "with", "holding", "in", "on" or "of the", in snake_case (`red health potion` → `red_health_potion`).
  - `palette` is read by `scripts/game_jam_kit.py` only (it adds the palette nodes); the node ignores it.
- **Pixel Art Idle Set** runs Pixel Art Idle Animation on every sprite of a batch with prompt line i for sprite i (the last line is reused when there are fewer lines). Outputs `frames` (every loop in turn), `transparency`, `sheet` (one row per sprite), `frame_count` (frames per loop) and `modes`. Inputs and limits are Idle Animation's ([Idle animation](#idle-animation)).
- **Pixel Art Asset Pack Add** appends images to an `ASSET_PACK` (chain the optional `pack` input). **`kind`**: `sprites` (one asset per image), `views` (one asset whose frames are labelled by `names`, e.g. Turnaround's `labels`), `animation` (one asset per `frame_count` frames, at `fps`; 0 = the whole batch), `tileset` (the 16 tiles of the Tileset Sampler, with each tile's corner materials) or `ninepatch` (a 9-slice source with its `left`, `top`, `right`, `bottom` insets). **`names`**: one per line or a comma list; missing names become `<group>_<i>`. **`suffix`** is added to every name (`_idle`, `_t2`). RGB images take their alpha from `mask`.
- **Pixel Art Asset Pack Export** packs every frame into one atlas and writes `atlas.png`, `manifest.json` and `manifest.js` (the manifest as a script that sets `window.ASSET_PACKS["<title>"]`, for pages opened from disk) to `ComfyUI/output/<folder>/`, replacing an earlier export there; `folder` must stay inside the output folder. Frames are shelf-packed tallest first into a power-of-two width with `padding` transparent pixels around each (`extrude` repeats edge pixels into it). Outputs the atlas, its transparency and the manifest text.
- **Manifest:** `{"format": "pixel-art-asset-pack", "version": 1, "name", "image": "atlas.png", "size": [w, h], "padding", "extrude", "assets": [...]}`; each asset has `name` (unique: repeats get `_2`, `_3`), `group`, `kind` and `frames` (`x`, `y`, `w`, `h`, and `label` for views and tiles), plus `fps` (animation), `insets` (ninepatch) or `corners` (tileset: `[top-left, top-right, bottom-right, bottom-left]` per tile, 1 = the first material; tile i has the first material in the corners of i's bits, top-left = 1, top-right = 2, bottom-right = 4, bottom-left = 8). To draw a map, store the material at every tile corner and pick tile `tl + 2 tr + 4 br + 8 bl` for each cell.

## Walk cycle

**Pixel Art Walk Cycle** turns one 32×32 sprite (RGBA, or RGB with Load Image's MASK in `mask`), or the sprite the Sampler draws for `prompt` and `seed` when no image is connected, into a 4, 6 or 8 frame walk: side view, front view, back view, or a hop for slimes. Native safetensors Solstice models (PyTorch only: the leg redraw uses reference attention); the recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4).

The motion is drawn the way a pixel artist draws it, and the model only cleans the legs:

1. **Legs.** The bottom 30 % of the sprite (28 % for four-legged animals) is the leg region; the feet are the opaque runs in its bottom two rows.
   - **side**: each leg group (all feet for a biped; hind and fore legs for a quadruped) is split at its centre and the halves are sheared apart into an inverted V for the **contact** poses: each row moves `stride` × its depth px out (0 at the hips, `stride` at the feet). A sprite drawn mid-stride (two or more separate feet) is the contact already and is squeezed together for the **passing** poses instead. The upper body rises 1 px on the passing poses, and the second half of the cycle draws the other leg on top. 6 frames add a "down" frame after each contact (half stride, body 1 px down); 8 frames also add a half-stride frame before the next contact.
   - **front** and **back**: `[stand, left foot raised 1 px, stand, right foot raised 1 px]`, the classic RPG step; 6 and 8 frames hold the raised foot with the body 1 px up.
   - **hop** (slimes, blobs): squash, stretch 2 px up, airborne 4 px up, stretch 1 px up (middle rows and columns repeated or dropped, so outlines keep their width; anchored at the bottom centre and kept on the canvas).
2. **Repair.** Only the leg pixels are redrawn (rows from the hips down, within the feet's columns ± 2 px, next to the sprite; the hand, weapon, cape and everything above the hips stay exactly), from t = `repair` (0.35) under the prompt, every frame from the same noise, with reference attention to the base sprite for t ≤ `window_end` (0.6, as in [Pixel Art Turnaround](#turnaround)). Hops get a light whole-sprite repair (t ≤ 0.25).
3. **Palette lock** (default on): every frame is snapped to the base sprite's own colours.

- **`view`** / **`kind`**: `auto` reads `side view` / `front view` / `back view` from the prompt (side when there is none), quadrupeds (cat, dog, horse, wolf, ...) and hoppers (slime, blob, jelly) from its words; anything else is a biped.
- **`method`**: `shear` (default) as above. `redraw` (side view only; front, back and hop fall back to shear) inpaints the leg region `candidates` times (12) from different noise, with RePaint resampling and the reference, and lays the candidates on the cycle by stride (the gap between the feet): the widest for the contacts (the next widest for the second step), the narrowest for the passing poses. Livelier legs, but each frame's legs are a new drawing, so the loop changes more between frames; it costs about 12 sprite draws.
- **`repair`**: 0 = plain pixel moves (no model); 0.5 gives smoother legs that drift a little more from the sprite.
- **`stride`**: how far the feet move apart at the contact, px per side; 0 = a third of the leg height (2-3 px on a typical character).
- **`facing`**: side view: the way the sprite faces, so the leading leg is drawn on top. Mirror the sheet for the other direction.
- Outputs: `frames` (an RGBA batch for Pixel Art Save GIF, Save Animated WEBP or Pixel Art Atlas), `transparency`, `sheet` (the frames left to right) and `info` (the view, kind and method used).
- Research (8 subjects × 2 seeds, by eye): pose words ("left leg forward", "legs together", "mid-stride") with the same seed and reference attention, and leg inpainting with pose words from shared noise, leave the legs where the seed put them; img2img from the sprite at t 0.75 under pose prompts changes shading, not the stride. The shear keeps every pixel above the hips and reads as a walk on knights, archers, robots, skeletons, cats and dogs; on robed figures it swings the hem.
- Limits: the two contacts differ only in which leg is drawn on top, as in many 32 px games; arms do not swing; a cape or weapon tip that reaches the ground counts as a foot and widens the leg group. Front and back steps want a standing sprite with visible feet: on a cape to the ground or a sitting cat only the hem, a paw or the tail tip moves. With "walking" in a front-view prompt the model often draws a three-quarter view, so draw front and back sprites without it, or connect your own (Pixel Art Turnaround's front and back views work), or reroll the seed if the model draws the wrong view.

## Expression sheet

**Pixel Art Expression Sheet** draws one character in several facial expressions: `neutral`, `happy`, `sad`, `angry`, `surprised`, `scared`, `laughing` and `sleepy` by default. The body, hair, outfit and colours stay pixel for pixel; only the face changes. It works best on head-and-shoulders portraits with the [Portrait LoRA](https://huggingface.co/ThalisAI/solstice-portrait-lora) at strength 1.0 and `portrait, ...` prompts. PyTorch only: native safetensors Solstice models, no ONNX path (reference attention changes the self-attention inputs). The recipe was tuned on the d62-1211 Regular model (30 Heun steps, guidance 4); the Turbo models were not tested.

1. **Neutral sprite.** Drawn first from `seed` with the neutral prompt: exactly the sprite Pixel Art Sampler draws for that prompt and seed. Or connect your own 32×32 sprite to `image` (RGBA, or RGB with Load Image's MASK in `mask`) and give its caption as the prompt.
2. **Face mask** (DiffEdit, as [Pixel Art Item Mask](#equipment-item-mask-inpaint-item-extract-paper-doll)): the neutral sprite is noised to t 0.4, 0.5 and 0.6 (8 draws each), and the model's predictions under the neutral prompt and under each expression prompt are compared. The per-pixel maximum over the expressions, thresholded at `threshold` (0.35), with specks dropped, grown 1 px and cut to the silhouette and the top `head_fraction` of the sprite, is the face: on a bust, the eyes, brows and mouth with a pixel or two of skin around them. Hair, helmets, beard edges, ears and clothing stay out. Connect `face_mask` (1 = may change) to use your own, for example the `face_mask` output touched up by hand.
3. **Expressions** (`method` `reference`, the default): every expression is drawn from the same seed's noise with its words in the prompt and **reference attention** to the neutral sprite at every t (the [Turnaround](#turnaround) mechanism with its window at 1.0: here copying the pose is the point), so the face keeps the neutral face's features: eye colour, beard, tusks, a robot's visor.
4. **Paste and snap:** each drawing is pasted on the neutral sprite inside the face mask, and with `palette_snap` (default on) every pixel is snapped to the neutral sprite's own colours.

- **`prompt`**: the character with `<expression>` where the expression words go, in the Portrait LoRA's caption order: `portrait, <who>, <skin, hair>, <clothing>, <expression>, front view, facing the viewer`. Without `<expression>` the words go before the view tag (`, front view, ...`) or at the end. For your own sprite, put `<expression>` where its caption's expression word was. With `portrait` in the prompt, `head_fraction` auto (0) cuts the mask to the top 75 % of the bust; otherwise to the top 40 % (full-body sprites).
- **`expressions`**: a comma list in sheet order. Any name works; names missing from the word table go into the prompt as they are (`winking`, `embarrassed`).
- **`expression_words`**: one `expression: words` line each. The defaults name the face parts that carry each expression at 32 px, which made every method stronger in the research (scared gets a worried open mouth instead of a neutral face, sad tears, angry bared teeth):

  | expression | words |
  |---|---|
  | neutral | neutral |
  | happy | smiling, happy |
  | sad | sad, frowning, teary eyes |
  | angry | angry, frowning, furrowed brows, gritted teeth |
  | surprised | surprised, wide eyes, open mouth |
  | scared | scared, wide eyes, worried, open mouth |
  | laughing | laughing, eyes closed, wide open mouth |
  | sleepy | sleepy, eyes closed |

  The Portrait LoRA learned neutral, smiling, sad, angry, surprised, scared and laughing; sleepy is not in its vocabulary, hence "eyes closed".
- **`guidance`** (4): 6 is a little stronger, with a few harsher faces.
- **`method`**: `reference` (default) as above. `inpaint` redraws the face mask from scratch (Pixel Art Inpaint's RePaint at strength 1): the most expressive faces, but each is a newly drawn face, so features drift (eye colour, brow shape, a moustache), the neutral cell included; a second candidate when `reference` is too timid for a cell. `flowedit` edits the face by the difference of the expression and neutral prompts (guidance at least 7, `n_max` 0.9), keeping only clear changes: clean, but weak for sleepy and scared.
- **`reroll`**: `sad: 1, sleepy: 2` draws sad from seed + 1 and sleepy from seed + 2 and leaves the other cells as they are.
- Outputs: `frames` (an RGBA batch in sheet order), `transparency`, `sheet` (the frames left to right), `face_mask` (the mask used) and `prompts` (one `expression: prompt` line each).
- Research (8 subjects × 2 seeds, portrait busts and full-body sprites, by eye): same seed and words alone already give readable faces with the Portrait LoRA but re-dither hair and clothing in every cell (40 % of the pixels outside the face change); reference attention cuts that to 28 %, and pasting inside the face mask makes it 0 by construction. With the default words, nearly every portrait row gave 8 distinguishable faces on the neutral sprite's own head; the weak cells were an orc's sad and sleepy and a wizard's sad.
- **Full-body sprites** (a 4-6 px face): the same recipe changes only the face, so it never breaks a sprite, but happy, sad and scared are 1-2 px differences and mostly look alike. A realistic set is neutral, angry, surprised and eyes closed (sleepy or laughing), and only when the face is visible (not under a hood, a hat brim or a visor slit). Use the Portrait LoRA bust for dialogue portraits.
- Limits: tears sometimes come out as a light blob on the cheek; the face mask is the union over the requested expressions, so an expression that needs something outside it (hair standing up for scared) cannot show it. Three-quarter and side-view busts (the LoRA has those views) were not tested.
- Cost: one DiffEdit pass (8 draws × 3 t, two prompts, every expression in one batch) and one reference-attention batch with one extra row for the neutral sprite. No CUDA graphs: the patched attention runs eagerly.

## NPC crowd

**Pixel Art NPC Crowd** draws a town's worth of NPC sprites from one theme: one drawing style, every NPC a clothed adult, no near-duplicates, each with a name and its attributes in a manifest. Native safetensors Solstice models (PyTorch only); tuned on the d62-1211 Regular model (30 Heun steps, guidance 4).

1. **Prompts.** Each NPC's prompt comes from an attribute grammar: the profession, its outfit piece and one of its props from the theme; gender, age, build, skin tone, hair colour and style, beard (men), garment and garment colour, and accessory each from its own list, shuffled independently, so every value is used about equally often and no look is tied to a profession (an elderly dark-skinned woman blacksmith, a slim pale man baker). Every NPC gets a garment, so every NPC is clothed; elderly NPCs mostly get grey or white hair; men get a tunic in place of a dress. Example: "potter, broad-shouldered elderly woman, dark brown skin, curly grey hair, navy dress, clay-stained apron, wide-brimmed hat, holding a clay pot, standing, front view, facing the viewer".
2. **Over-generate.** `count` × `oversample` (2) NPCs are drawn, NPC i from `seed` + i (so any one can be redrawn alone with the Sampler, its prompt and that seed), `batch_size` (32) at a time.
3. **Clean.** Dropped: empty sprites, fragments (more than 3 pixels outside the main shape), stray pixels, off-centre figures, figures cut by the canvas (3 or more opaque pixels in the left or right column, or 8 or more in the top row; feet on the bottom row and a hat touching the top are fine) and, with `full_figure` (on), legless busts: a figure 27 rows tall or less whose bottom four rows are one solid run each and whose bottom row is a flat cut 12 or more pixels wide.
4. **Near-duplicates.** Two NPCs are near-duplicates when their SigLIP ([Zhai et al. 2023](https://arxiv.org/abs/2303.15343)) image embeddings (`google/siglip-base-patch16-224`, about 0.8 GB) are closer than `dedupe_threshold` (0.06 cosine distance), or when their silhouettes overlap with IoU above 0.88 and their colour histograms (3 bits per channel) overlap above 0.75. `dedupe` `auto` uses SigLIP when the model is in the Hugging Face cache (or `allow_download` is on) and the silhouette + colour test alone otherwise; `silhouette+colour` never loads a model; `off` keeps look-alikes.
5. **Pick.** Starting from the cleanest NPC, the node adds the NPC farthest (SigLIP distance, or the mean of the silhouette and colour distances) from all those picked so far, skipping near-duplicates of any picked one, until it has `count`. This is [farthest-first traversal](https://en.wikipedia.org/wiki/Farthest-first_traversal), a standard algorithm ([Gonzalez 1985](https://doi.org/10.1016/0304-3975%2885%2990224-5)), plus the near-duplicate check. The crowd is returned in drawing order.

- **`theme`:** a preset (`market town`, also `fantasy town`; `harbour town`; `castle`; `desert caravan`) or one profession per line, `profession: outfit piece | prop; prop; prop` (the outfit and props are optional: `scribe`, `guard: | a spear`). Presets and lines can be mixed; `#` starts a comment. Keep custom lines short: the grammar's prompts are 38-53 tokens and the text window is 64, so a long outfit or prop pushes the view words out.
- **Attribute lists** (`genders`, `ages`, `builds`, `skins`, `hair_colours`, `hair_styles`, `garments`, `garment_colours`, `accessories`): comma separated; repeat a value to use it more often (`ages` defaults to `adult, adult, middle-aged, elderly`), `none` entries in `accessories` leave some NPCs without one. `hair_styles` `bun` and `ponytail` read "brown hair in a bun"; `cropped` is sometimes a bald head. Skin tones are described by colour; the default list uses `light brown skin` because `olive skin` draws green, orc-like skin on d62-1211 (9 of 14 in the research crowd). Words in the theme and the lists are used as you write them.
- **`palette`** (optional, from Pixel Art Palette): the crowd is drawn in it (guide+snap) or snapped to it, and the near-duplicate test runs on the locked sprites. Endesga 32 keeps every skin tone; a palette reduced from a crowd's own pixels turned pale and light skin yellow in the research. The manifest notes a palette with neither a light peach nor a light tan (light skin may turn yellow). **`skin_ramp`** (off) adds the colours of a pale-peach-to-deep-brown skin ramp that the palette lacks (matched as the palette lock matches colours, the colour axes counted twice): turn it on for palettes reduced from images; leave it off to keep a chosen palette exact (it would add 3 colours to Endesga 32 and 7 to PICO-8). Tone palettes (Game Boy, two colours) are never changed.
- Outputs: `sprites` (an RGBA batch), `transparency`, `prompts` and `names` (one per line, in the crowd's order: connect `names` to **Pixel Art Asset Pack Add**), `manifest` and `rejected` (the dropped sprites, or one empty sprite when none). Names are the profession in snake case with a number, `baker_01`, `town_guard_02`.
- **Manifest:** `{"format": "pixel-art-npc-crowd", "version": 1, "theme", "seed", "count", "pool", "dedupe", "npcs": [...], "rejected": [...], "notes": [...]}`; each NPC has `name`, `index` (in the drawn pool), `seed`, `prompt` and `attributes` (profession, outfit, prop, gender, age, build, skin, hair, beard, garment, colour, accessory); each rejected NPC its `index`, `seed`, `prompt` and `reasons` ("no legs", "cut off", "near-duplicate of baker_03"...).
- **Game-jam kit:** `npcs: N` in a theme adds a crowd of N to the asset pack as the `npcs` group; `npc_theme:` picks the preset (market town by default) or `npc_professions:` lists `- profession: outfit | prop; prop` lines. **Pixel Art Game Jam Theme** outputs them as `npc_theme` and `npc_count`, and [scripts/game_jam_kit.py](../scripts/game_jam_kit.py) adds the crowd node (2× oversampled, with the kit's palette lock when the theme has one) and its Asset Pack Add. The example game-jam workflow has no crowd; in ComfyUI, add the crowd node and an Asset Pack Add with group `npcs` to it.
- Research (2026-12-15, d62-1211 Regular, 100-NPC crowds by eye): the attribute grammar gave about 97 usable NPCs per 100 with 1 near-duplicate pair; a short prompt ("baker, adult woman, standing, front view") gave about 50 distinct (51 of 100 in near-duplicate pairs, the model's default brown-clad townsperson) and 3 underdressed. Item-set sharing and paper-doll compositing did not help: the model already draws one consistent style, variety has to come from the prompt, and long prompts make the seed nearly irrelevant to the design (re-rolling a seed does not fix a look-alike; change an attribute).
- Limits: the legless check was set on about 300 NPCs and also drops the odd stubby full figure (drops are cheap at 2× oversampling); farthest-point picking favours unusual NPCs, so look over the crowd before shipping it; front views only (side views for walking NPCs are not in the grammar). The 48-NPC example took about a minute on a shared GPU, of which the 96 sprites at 30 Heun steps are most; a Turbo model draws previews faster but was not checked by eye for crowds.
