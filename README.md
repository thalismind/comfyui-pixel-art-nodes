# Pixel Art Nodes for ComfyUI

[![Get the Solstice 80M model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Solstice%2080M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-80m-pixel-art)
[![Get the Solstice Prism 60M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%2060M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b)
[![Get the Solstice Prism 140M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%20140M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b)
[![Get the Solstice Tileset LoRA on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Tileset%20LoRA-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-tileset-lora)
[![Try the Solstice WebGPU demo on Hugging Face Spaces](https://img.shields.io/badge/Spaces-Try%20WebGPU%20demo-579ACA?logo=huggingface)](https://huggingface.co/spaces/ThalisAI/solstice-80m-webgpu)

Generate native 32×32 transparent pixel-art sprites in ComfyUI with [Solstice 80M](https://huggingface.co/ThalisAI/solstice-80m-pixel-art) or [Nyx Image 36M](https://huggingface.co/Bhoidy/nyx-image-36m). No VAE or KSampler is needed. The pack downloads the models for you, loads LoRAs, draws 16-tile terrain sets and includes sprite cleanup nodes.

## Example workflows

Download an example PNG and drag it onto the ComfyUI canvas to load its workflow. These are the verified outputs enlarged with nearest-neighbor sampling (sprites 8×; tilesets 3×, the seamless sheet on the left and the 16 tiles, 0 to 15, on the right; larger canvases and frame strips 4×); each PNG embeds its canvas graph and API prompt.

| Solstice native | Solstice native, Prism 60M encoder | Solstice ONNX | Nyx native |
|:---:|:---:|:---:|:---:|
| [![Solstice native: golden crown sprite with embedded workflow](examples/solstice.png)](examples/solstice.png) | [![Solstice native with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](examples/prism.png)](examples/prism.png) | [![Solstice ONNX: golden crown sprite with embedded workflow](examples/onnx.png)](examples/onnx.png) | [![Nyx native: golden crown sprite with embedded workflow](examples/nyx.png)](examples/nyx.png) |
| **VRAM: 6 GB** | **VRAM: 2 GB** | **VRAM: 6 GB** | **VRAM: 1 GB** |

| LoRA | Tileset, sheet mode | Tileset, compose mode |
|:---:|:---:|:---:|
| [![Solstice Regular with the ghost LoRA: a ghostly apple sprite with embedded workflow](examples/lora.png)](examples/lora.png) | [![Tileset sheet mode: grey cobblestones on green grass, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](examples/tileset.png)](examples/tileset.png) | [![Tileset compose mode: grey cobblestones on green grass, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](examples/tileset-compose.png)](examples/tileset-compose.png) |

- **LoRA:** the Regular model with the ghost LoRA (trigger `spectral style`). Save `loras/l62-1204/ghost/lora.safetensors` from [Solstice](https://huggingface.co/ThalisAI/solstice-80m-pixel-art) as `ComfyUI/models/loras/ghost.safetensors`.
- **Tileset:** the **Pixel Art Tileset Sampler** draws 16 terrain tiles from two material names. The examples use "grey cobblestones" (the upper material) on "green grass", seed 2; plain materials with clear texture read best at 32 px (grass, dirt, cobblestones, sand, water, snow, rock). Put `tileset.safetensors` (v3) from the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) in `ComfyUI/models/loras/`. Tiles 0 to 15 save as files 1 to 16, numbered as on its model card; the second Save Image writes the sheet.
  - **sheet** (default) samples the tiles together on one seamless sheet; `seam_px` makes matching edges identical.
  - **compose** makes tile0 and tile15 wrap and rebuilds the other tiles from their pixels.
  - **plain** draws each tile as the LoRA does. compose and plain take the `pixel_art` solvers and `pixel_art_uniform` only.
  - Every mode gives the same tiles as the release's `generate.py --tileset` for the same seed.

| Region grid, jungle trees | Region grid, seasons village | Region grid, tall figure | Outpaint | Prompt blend |
|:---:|:---:|:---:|:---:|:---:|
| [![Region Grid Sampler: a 64x64 clump of jungle trees, crown cells over trunk cells, with embedded workflow](examples/jungle-trees.png)](examples/jungle-trees.png) | [![Region Grid Sampler: a 64x64 village of stone cottages, flowers top left, green bushes top right, orange leaves bottom left, snow bottom right, with embedded workflow](examples/seasons-village.png)](examples/seasons-village.png) | [![Region Grid Sampler: a 32x64 knight in steel plate armour, head and torso cell over a legs cell, with embedded workflow](examples/knight-tall.png)](examples/knight-tall.png) | [![Outpaint: a 32x32 stone cottage extended to 96x32 with a green tree on each side, with embedded workflow](examples/outpaint-cottage.png)](examples/outpaint-cottage.png) | [![Prompt Blend: eight frames of one tree from summer leaves through orange autumn leaves to bare snowy branches, with embedded workflow](examples/seasons-gradient.png)](examples/seasons-gradient.png) |

- **Pixel Art Region Grid Sampler** draws a canvas of `columns` x `rows` 32×32 cells, each with its own prompt, as one connected piece. Each cell prompt is the global `prompt` followed by one line of `cell_prompts` (reading order), so write the whole subject once and only the change per cell. Every step also runs seam windows that straddle the cell borders, MultiDiffusion style:
  - **`seams`:** `blend` (default) gives each seam window the mean of the cell prompts it covers; `global` the global prompt (muddier cells); `none` draws separate sprites.
  - **`seam_weight`** (default 0.3) weighs the seam windows against the cell windows; lower keeps each cell closer to its own prompt, and the borders are still joined.
  - Each window still asks for the whole subject, so a single object on a 2x2 grid repeats: a tree becomes a clump of trunks, a cottage a cluster of houses. That suits scenes like the jungle and the village above. Outputs: the canvas, its transparency mask and the cells as a batch.
- **Seasons village:** "small stone cottage with a red roof" on a 2x2 grid with one season per cell. Each window draws a whole cottage, so a single object becomes a cluster of houses: here a village whose corners are spring, summer, autumn and winter.
- **Jungle trees:** a 2x2 grid with crown prompts in the top cells and trunk prompts in the bottom cells (`seams=blend`, `seam_weight` 0.3) gives one dense clump of trees with a shared canopy. Cell prompts are joined to the global prompt with a space, so the global prompt here ends with a comma ("one large tree," + "leafy green tree crown, dense foliage"). Each trunk cell draws its own trunk, which suits a forest clump; a single 64 px tree needs another approach. The image was rendered on the CPU; ComfyUI draws a seed's noise differently on CPU and on CUDA, so the same workflow on a CUDA GPU gives a different clump (seed 3 on CUDA is the leaning-trunk clump this example was chosen from).
- **Tall figure:** a 1x2 grid (32x64) with an empty global prompt: the top cell is the caption plus "head, shoulders and torso of a knight in steel plate armour", the bottom cell only "armoured legs and steel boots". A bottom prompt that repeats the caption draws a second, smaller figure; the bare body-part prompt gives one tall figure on about two seeds in three.
- **Pixel Art Outpaint** puts a sprite (RGBA from the Sampler, or Load Image's IMAGE and MASK) on a larger canvas and draws the new area around it, leaving the sprite's pixels unchanged. Pad each side by a multiple of 16 pixels; plan 32 pixels of new canvas for each new object, since narrower strips get parts of objects.
- Every step runs the model on 32×32 windows of the whole canvas, averaged with a taper as in the Region Grid Sampler, and puts the known pixels back on their noise path. Windows over new pixels take the prompt of their side (`left_prompt`, ...), so name only what goes there ("green tree"); the global `prompt` describes the whole scene and is used where a side prompt is empty. Without side prompts the new area tends to repeat the sprite.
- The example draws the cottage with the Pixel Art Sampler and extends it in the same workflow; the cottage stays unchanged and a tree grows on each side on every seed tried (0 to 5). To extend a figure downward, use a bare body-part prompt for the new side ("armoured legs and steel boots") and only 16 pixels of new canvas.
- **Pixel Art Prompt Blend** interpolates two Pixel Art Text Encode outputs (tokens and pooled vector) over `frames`, optionally through a `middle` prompt at the halfway frame. **Pixel Art Sampler** draws one sprite per frame, all from the seed's noise, so the layout stays while the prompt changes; Save Image writes the frames as files 1 to `frames`. Native safetensors only.
- The example goes summer, autumn, winter: a middle season makes the change smoother than a straight summer-to-winter blend, where snow appears from the second frame.

| Palette: none, PICO-8, Game Boy, from a reference image | Lospec palette | Edit: before, after | Edit with the Gradients LoRA: before, after |
|:---:|:---:|:---:|:---:|
| [![Pixel Art Palette: one treasure chest drawn four times from the same seed, with no palette, the PICO-8 palette, the Game Boy palette and the colours of a reference image, with embedded workflow](examples/palette.png)](examples/palette.png) | [![Pixel Art Lospec Palette: the treasure chest in the Sweetie 16 palette, with embedded workflow](examples/lospec.png)](examples/lospec.png) | [![Pixel Art Edit: a knight in blue armour, then the same knight with a red cape, with embedded workflow](examples/edit.png)](examples/edit.png) | [![Pixel Art Edit with the Gradients LoRA: a steel sword, then the same sword with a banded red to yellow blade, with embedded workflow](examples/edit-gradients.png)](examples/edit-gradients.png) |

- **Pixel Art Palette** makes a palette from a preset (PICO-8, NES, Game Boy), a `#rrggbb` list, or a reference image (Load Image's IMAGE and MASK), and plugs into the optional `palette` input of Pixel Art Sampler, Region Grid Sampler and Outpaint. `guide` pulls the sampler's estimate toward the palette for t <= `t_max` (default 0.3), `snap` sets every opaque pixel of the result to its nearest colour, `guide+snap` (default) does both. Nearest colour is measured in OKLab with the colour axes counted twice (keeps reds red); `rgb` is plain RGB. Its `swatch` output goes to Preview Image; `hex` lists the colours.
- **From a reference image:** `max_colors` (default 8), `method` (`most_common`, `median_cut`, `k_means`, `octree`), `bits` per channel before counting (default 5, so near-identical shades merge), `merge` (join picked colours closer than this), `min_share`, `keep_darkest` (keep the outline colour), `ignore_background` and `sort`. `fit_to_image` cuts a preset or list down to the `max_colors` entries the reference image uses most. The example's reference is [palette-reference.png](examples/palette-reference.png): copy it to `ComfyUI/input/`.
- **Pixel Art Palette Snap** quantizes any IMAGE to a palette after the fact.
- **Pixel Art Lospec Palette** loads a palette from the [Lospec palette list](https://lospec.com/palette-list) by slug (`sweetie-16`) or address; palettes there are by their authors, and `credit` gives the name and author. Connect `hex` to Pixel Art Palette's `custom_hex` with `source=custom`. It fetches a palette only when the node first runs with it, keeps it in ComfyUI's user folder, and refreshes it at most every 30 days.
- **Pixel Art Edit** redraws an existing 32×32 sprite (a Sampler output, or Load Image's IMAGE and MASK) with a new prompt. `rf_inversion` (default) runs the sprite back to noise with its own prompt (`source_conditioning`, optional) and samples it again with the new one, pulled toward the original for the first `eta_steps` steps (eta 0.9 for 3 of 30 on the Regular model; 1 step on Turbo 10-step; on Turbo 5-step use `sdedit` at strength 0.7). What the prompt does not change stays almost pixel for pixel. `sdedit` noises the sprite to `strength` and samples from there. Prompt the whole new sprite, not only the change; the optional `palette` input works as on the samplers.
- **Edit:** the Sampler draws "knight in blue steel plate armour with a visored helmet, holding a sword"; Edit redraws it with "..., wearing a long red cape": the same knight, now with a cape.
- **Edit with the Gradients LoRA:** a plain steel sword, edited on a branch of the model with the [Gradients LoRA](https://huggingface.co/ThalisAI/solstice-gradients-lora) at 0.6 and "banded gradient, sword with a red to yellow gradient blade, side view": the sword keeps its outline and gets a banded blade (the crossguard changes colour too). Save `gradients.safetensors` from that repo in `ComfyUI/models/loras/`.

VRAM is each workflow's measured peak GPU memory as shipped (CUDA, batch 1, CUDA context included), rounded up to the next GB. Most of the 6 GB is the T5Gemma-2b encoder in bf16: set the loader's `weight_dtype` to `fp8` to save about 2.6 GB, or use a Prism encoder. Prism 140M in place of the 60M also needs 2 GB.

## Setup

1. **Install.** Once published, search for **Pixel Art Nodes** (publisher `thalisai`) in ComfyUI Manager or the [Comfy registry](https://registry.comfy.org), or run `comfy node install comfyui-pixel-art-nodes`. To install by hand, put this repo in `ComfyUI/custom_nodes/comfyui-pixel-art-nodes`. Using **ComfyUI's Python**, run `python -m pip install -r requirements.txt`. For ONNX, also install **one** of `onnxruntime` (CPU) or `onnxruntime-gpu` (NVIDIA CUDA). Restart ComfyUI.
2. **Pick a model in Pixel Art Model:** family → release → weight format → model type, **Regular** or **Turbo** (see [Regular and Turbo models](#regular-and-turbo-models)). No weights are bundled. Each option is marked ✓ (downloaded) or ⬇ (not downloaded yet), and a ⬇ file downloads into `ComfyUI/models/pixel_art/` the first time a workflow runs it.
3. **Load a text encoder:** **Pixel Art Text Encoder Loader → CLIP → Pixel Art Text Encode**, which also takes the model. Solstice needs T5Gemma-2b or a small **Solstice Prism** encoder; Nyx needs SigLIP (see [Text encoders](#text-encoders)). For Prism, pick `Solstice Prism 60M` or `Solstice Prism 140M` as the loader's `encoder` and turn on `allow_download` the first time.
4. **Sample.** Connect the model and the conditioning to **Pixel Art Sampler**, and the sampler to **Save Image**. The defaults (`steps=0`, `solver=checkpoint`, `scheduler=pixel_art_uniform`, `guidance=4`) use the settings each checkpoint was trained with.
5. **Add LoRAs** with **Pixel Art LoRA** right after **Pixel Art Model**. Files go in `ComfyUI/models/loras/`; put the LoRA's trigger in the prompt.

### Models and downloads

- **Downloads** come from the pinned Hugging Face revision, keep their release path under `models/pixel_art/`, show progress on the node and are checked against the Hub's SHA-256 before use. Partial downloads are discarded, and Interrupt cancels a download in progress.
- **To install by hand,** copy the `pytorch/...` or `onnx/...` file from [Solstice](https://huggingface.co/ThalisAI/solstice-80m-pixel-art) into `ComfyUI/models/pixel_art/`, keeping its relative path. For [Nyx](https://huggingface.co/Bhoidy/nyx-image-36m), put `nyx-image-36m.safetensors` there.

### Text encoder loader

- **`encoder`:** a complete HF encoder directory under `models/text_encoders` (config, tokenizer and weights), the matching offline HF cache entry, or a Prism by name.
- **`allow_download`:** on, a Prism downloads from its pinned revision into `models/text_encoders/<repo name>/` with progress on the node, then works offline; an HF cache entry lets transformers fetch a missing encoder into the HF cache (T5Gemma-2b is gated: accept its terms and log in first). Off, a missing encoder is an error that names the folder to fill by hand.
- **`weight_dtype`:** `default`, `fp32`, `bf16`, `fp16` or `fp8`. `default` keeps fp32 on the CPU; on CUDA it is bf16 for T5Gemma (fp16 without bf16 support), fp16 for SigLIP and fp32 for Prism.
- **`fp8`** (CUDA only) stores the encoder's weights as fp8 and computes in bf16: T5Gemma drops from 5.3 GB to 2.7 GB of GPU memory, with sprites that barely change (silhouette 0.970 against fp32, compared with 0.994 for bf16).
- **Other CLIP loaders** must implement the matching tower, token length, attention mask and pooling; generic SD CLIP is not a substitute.
- The prompt node applies the family's template, and changing the prompt does not reload weights.
- **Old graphs** keep their legacy nodes. The legacy Pixel Art Text Encode node has the `fp8` option too, and its `encoder_path` also takes `Solstice Prism 60M`, `Solstice Prism 140M` (or their repo ids) or a local Prism folder.

### Sampler options

- **`steps`:** `0` uses the checkpoint's trained schedule.
- **`solver`:** `checkpoint` (default) runs `pixel_art_euler` or `pixel_art_heun`, the same integrators as the Solstice CLI. Every ComfyUI sampler is also listed; they keep the Regular model's guidance window and self-conditioning. Turbo models are distilled for Euler, so other solvers are for comparison.
- **`scheduler`:** `pixel_art_uniform` (default) is the uniform 1→0 grid every release was trained on. Every ComfyUI scheduler is also listed. Comfy's `simple` matches the uniform grid only when the step count divides 1000, so it changes 30-step Regular and Nyx outputs slightly.
- **`guidance`:** 4 is the upstream default.
- **`cuda_graph`** (default off; native safetensors on CUDA) replays the model from CUDA graphs. Sprites are identical and the sampler is much faster: 0.1 s a run instead of 1.4 s for the Solstice example, after a first run of 1.1 s. It needs about 0.1–0.15 GB more at peak.
- **`core_loops`** (default `0`, the checkpoint's own) sets how many times an l62 model runs its looped core per evaluation; it was trained with 3. Other values are experimental. Native safetensors only.
- **`preview_every`:** `0` turns previews off and keeps the progress bar.
- **Outputs:** IMAGE is BHWC RGBA; MASK is 1 where transparent. Use nearest-exact scaling for larger sprites.
- **Caching:** the sampler keeps the loaded model between runs, so a new seed or prompt starts about 0.5 s sooner. ComfyUI's **Unload models** and **Free model and node cache** release it.

## Supported models

All published files below appear in **Pixel Art Model** and download from the pinned revision listed in [NOTICE](NOTICE). Default steps and solver come from each checkpoint, and `steps=0` / `solver=checkpoint` use them.

| Family | Release | Architecture | Variants (default steps, solver) | Weights | Notes |
|---|---|---|---|---|---|
| Solstice | **l62-1204** (current, menu default) | 4 outer + 8 core DiT blocks, core looped **3×** (weight-tied, loop embedding), 2 pixel blocks; x0 prediction, self-conditioning | Regular (30, Heun) · Guidance 40-step (40, Euler) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | The [Solstice LoRAs](https://huggingface.co/ThalisAI/solstice-80m-pixel-art#loras) and the [Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) target this release |
| Solstice | r80-1202 | 4 outer + 12 core DiT blocks, single pass; x0 prediction, self-conditioning | Regular (30, Heun) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | Has its own six LoRAs, which do not fit l62 models |
| Solstice | s80-1201 (retired upstream) | 2 outer + 20 core DiT blocks; v prediction | Regular (40, Euler) · Guidance 40-step (40, Euler) · Turbo 5/10/20-step (Euler); ONNX: Regular, Turbo 5/10-step | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | |
| Solstice | s80-1201-100k | as s80-1201 | Regular · Guidance 40-step · Turbo 5/10/20-step | safetensors | |
| Nyx | 36m | RGBA hourglass DiT | Regular (30, Heun) | safetensors | ONNX and pickle files are not supported |

### Regular and Turbo models

| Model type | What it is | Steps | Speed and quality |
|---|---|---|---|
| **Regular** | The multi-step diffusion model, with real classifier-free guidance | 30 Heun (l62, r80, Nyx) or 40 Euler (s80) | Best quality and prompt binding; slowest, two model calls per step for CFG |
| **Guidance 40-step** | The Regular model with CFG distilled in: the step between Regular and Turbo | 40 Euler | Close to Regular, one model call per step |
| **Turbo 20-step**, **Turbo 10-step**, **Turbo 5-step** | Distilled from the Regular model to run in 20, 10 or 5 Euler steps, guidance built in | 20, 10, 5 | Each step count is its own file. Fewer steps run faster and lose more fine detail; Turbo 5-step is the fastest |

Turbo models are trained for Euler on the uniform grid: leave `solver=checkpoint` and `scheduler=pixel_art_uniform`. They take `guidance` as an input, as Guidance 40-step does, rather than running CFG. LoRAs trained on the Regular model also work on the Turbo models. Tested with the l62-1204 ghost, monochrome and verdigris LoRAs on Turbo 20-, 10- and 5-step, the effect is as strong as on Regular or stronger, so lower the strength if it overshoots.

**Turbo models are the lower-step students** distilled from the Regular model, their teacher. The technical sections use teacher and student. Workflows, the API and file names keep `teacher` and `student-N-step`: the picker's model type is saved in the `student` input as `teacher`, `guidance-40-step` or `student-N-step` (Nyx: `base`), and the files keep their release paths (`pytorch/l62-1204/student-5-step.safetensors`).

Solstice uses the `google/t5gemma-2b-2b-ul2` text encoder or a Solstice Prism (below); Nyx uses `google/siglip-base-patch16-224`. [catalog.json](pixelart/catalog.json) lists every exact path with its default steps and solver.

### Text encoders

| Loader `encoder` | For | Weights | Size | Notes |
|---|---|---|---|---|
| `Solstice (HF cache)` or a T5Gemma folder | Solstice | [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2) encoder | about 5.3 GB bf16 (2.7 GB fp8) | the encoder Solstice was trained with; gated on the Hub |
| `Solstice Prism 140M` | Solstice | [ThalisAI/solstice-prism-140m-t5gemma2b](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b) | about 551 MB fp32, 277 MB fp16 | distilled from T5Gemma-2b; the closer of the two Prism sizes (sprite overlap 0.905) |
| `Solstice Prism 60M` | Solstice | [ThalisAI/solstice-prism-60m-t5gemma2b](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) | about 232 MB fp32, 117 MB fp16 | the smallest; for CPUs and small GPUs (sprite overlap 0.893) |
| `Nyx (HF cache)` or a SigLIP folder | Nyx | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) text tower | | |

Prism is a drop-in stand-in for T5Gemma-2b: same Gemma tokenizer and `pixel art, 32px, <caption>` template, the same `[1, 64, 2304]` token states, attention mask and masked-mean pool, and the same all-zero unconditional (empty) prompt, so the rest of the graph is unchanged. Sprites drawn with it usually match T5Gemma's in subject and layout but can differ in details and palette; use T5Gemma where it fits. Prism downloads come from pinned revisions (see [NOTICE](NOTICE)) and fetch only the safetensors weights, config, tokenizer and license files: no ONNX files, and no remote code, since this pack carries its own implementation of the Prism forward pass. Any other folder under `models/text_encoders` whose `config.json` has `"model_type": "solstice_prism"` is listed by its path. Prism weights are Gemma Model Derivatives under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which the download places beside them; the pack's own Prism code (`pixelart/prism.py`) is Apache-2.0 like the rest of the pack.

## Formats

See [release inventory](pixelart/catalog.json) for exact paths and default steps/solver. Teacher interval CFG, distilled guidance inputs and r80 teacher self-conditioning are selected automatically. ONNX `bf16` requires CUDA ORT (flagged in the loader tooltip and at queue validation on CPU), `bf16w` stores BF16 weights but computes FP32, and `int8_dynamic` uses CPU. An unsupported graph/provider combination is an error; the plugin does not substitute another checkpoint. Nyx uses native safetensors with 30-step Heun; Nyx ONNX and pickle files are not supported.

LoRAs are safetensors with exact linear module names and `.A`/`.B` or `.lora_A.weight`/`.lora_B.weight` factors. Scale is `strength × alpha/rank` with global `alpha` metadata (default: actual rank). Train against the same architecture: a LoRA fits every model of its release, teacher and students alike, so the published l62-1204 LoRAs work on the l62 teacher and its 5-, 10- and 20-step students, while the r80-1202 LoRAs are rejected by l62 models. Include the adapter's trigger in your prompt. Stack nodes to combine patches; no changes are written back to disk. ONNX graphs are baked and cannot receive native LoRAs.

See [NOTICE](NOTICE) for pinned sources and licenses. To check local weights, run `python -m scripts.check_matrix /path/to/solstice-80m cpu` (or `cuda`); each exact file gets a two-step real forward smoke test with synthetic conditioning, not an image-quality score.

## Examples and verification

Canvas JSON alternatives: [Solstice](examples/solstice.json), [Solstice with Prism 60M](examples/prism.json), [Solstice ONNX](examples/onnx.json), [Nyx](examples/nyx.json), [LoRA](examples/lora.json), [tileset](examples/tileset.json), [tileset, compose mode](examples/tileset-compose.json), [jungle trees](examples/jungle-trees.json), [seasons village](examples/seasons-village.json), [tall figure](examples/knight-tall.json), [palette](examples/palette.json), [Lospec palette](examples/lospec.json), [edit](examples/edit.json), [edit with the Gradients LoRA](examples/edit-gradients.json), [outpaint](examples/outpaint-cottage.json), [prompt blend](examples/seasons-gradient.json).

Each example also has a ComfyUI **API-format prompt** beside it (`examples/<name>.api.json`): submit the JSON as the `prompt` field of a `/prompt` request to your own ComfyUI instance. The Solstice, ONNX and Nyx examples have a rendered PNG in [verification](verification/).

Offline CPU validation: all 19 Solstice native files and all 36 CPU-compatible ONNX files produced finite 32×32 tensors. Twelve BF16-compute files require CUDA; CUDA execution was not verified here. The loader leaves them visible and reports the limitation before inference. The l62-1204 teacher, guidance model and 20-step student reproduced upstream `generate.py` trajectories exactly. The Solstice, ONNX, Nyx, LoRA, both tileset, all three region grid, the outpaint and the prompt blend example graphs saved RGBA images ([log](verification/comfy-cpu.txt)), both text encoders matched upstream exactly, both Solstice Prism sizes matched their repos' own `AutoModel` output exactly on the CPU (fp32), and LoRA checks covered six published Solstice styles and a synthetic adapter for native Nyx.

## Experimental sprite cleanup

Under **Pixel Art → Experimental**, use either reducer on an existing image, with no generator or encoder loaded. Wire `Load Image`'s IMAGE **and MASK** for transparent PNGs, or pass an RGBA IMAGE directly. All three nodes accept batches and return RGBA plus the inverse-alpha Comfy mask.

- **Grid Downsample (NumPy)**: choose *color vote* to preserve a real RGBA tuple from each cell (a tied center wins), *median* for per-channel noise reduction, or *center* for a single aligned sample. Scale is source pixels per output pixel. Both dimensions must divide evenly; nothing is silently cropped.
- **Outline-Aware Box Downsample**: use on a sprite with a foreground alpha mask. Searches for an offset that splits fewer dark runs, votes on opacity, averages fill colors, and preserves small dark features such as paired eyes. Like the research kernel it includes a transparent grid margin: each dimension is `floor(input / scale) + 2`. Not a fixed-canvas resize.
- **Sprite Border Repair**: a separate optional pass, best used on native-resolution sprites. **4-neighbor** (default) finds silhouette pixels touching transparency horizontally or vertically. **8-neighbor** also counts diagonal touches. Both preserve alpha, fill eligible gaps in dark outlines and thin isolated doubled pixels, rather than outlining every edge. The interior-line safeguards remain four-connected in both modes.

Typical chain: `Load Image → Grid Downsample → Sprite Border Repair → Save Image`. For generated 32×32 sprites, skip the reducer and connect the sampler directly to repair.

For masking before or after conversion:

- **Connected Corner Chroma Key** estimates a key from one corner or all four. It removes matching pixels only if they connect to an image edge; enclosed details survive. Tolerance is Euclidean RGB distance on 8-bit channels. Use 8-neighbor for the original keyer, or 4-neighbor to stop at diagonal contacts. The image stays full size; connect a reducer next if desired.
- **Sprite Silhouette Masks** applies Solstice's 127/128 byte-alpha cutoff and exports binary RGBA, foreground, the two-sided outline ring used by the trainer, and transparency. Foreground and transparency are complements. Neither node trains or loads a model.

## Tests and CI

[GitHub Actions](.github/workflows/test.yml) and [Forgejo Actions](.forgejo/workflows/test.yml) run the weight-free CPU suite on pushes and pull requests against a pinned ComfyUI checkout. From an environment with the plugin and ComfyUI dependencies installed:

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -v
```

The suite checks node sockets and example graphs, the Solstice Prism conditioning contract, menu and pinned downloads (with a tiny random Prism), solver guidance and self-conditioning, LoRA isolation, mask polarity, repair connectivity, preview pixels and the release inventory. To also check real Prism weights against each repo's own modelling code, set `PIXEL_ART_PRISM_60M` and `PIXEL_ART_PRISM_140M` to full clones of the two Hub repos; without them those two tests report as skipped. The heavyweight `scripts/check_matrix.py`, `scripts/check_reference.py` and `scripts/check_adapters.py` checks are separate: they need locally installed release files and are not silently skipped as CI passes.
