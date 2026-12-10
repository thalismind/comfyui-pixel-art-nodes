# Pixel Art Nodes for ComfyUI

[![Get the Solstice-80M model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Solstice--80M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-80m-pixel-art)
[![Get the Solstice Prism 60M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%2060M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b)
[![Get the Solstice Prism 140M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%20140M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b)
[![Try the Solstice WebGPU demo on Hugging Face Spaces](https://img.shields.io/badge/Spaces-Try%20WebGPU%20demo-579ACA?logo=huggingface)](https://huggingface.co/spaces/ThalisAI/solstice-80m-webgpu)

Generate native 32×32 transparent pixel sprites from Solstice-80M or Nyx Image 36M. No VAE or KSampler is needed.

## Example workflows

Download an example PNG and drag it onto the ComfyUI canvas to load its workflow. These are the verified outputs enlarged with nearest-neighbor sampling (sprites 8×, tileset sheets 2×); each PNG embeds its canvas graph and API prompt.

| Solstice native | Solstice native, Prism 60M encoder | Solstice ONNX | Nyx native |
|:---:|:---:|:---:|:---:|
| [![Solstice native: golden crown sprite with embedded workflow](examples/solstice.png)](examples/solstice.png) | [![Solstice native with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](examples/prism.png)](examples/prism.png) | [![Solstice ONNX: golden crown sprite with embedded workflow](examples/onnx.png)](examples/onnx.png) | [![Nyx native: golden crown sprite with embedded workflow](examples/nyx.png)](examples/nyx.png) |
| **VRAM: 6 GB** | **VRAM: 2 GB** | **VRAM: 6 GB** | **VRAM: 1 GB** |

| LoRA | Tileset, sheet mode | Tileset, compose mode |
|:---:|:---:|:---:|
| [![Solstice Regular with the ghost LoRA: a ghostly apple sprite with embedded workflow](examples/lora.png)](examples/lora.png) | [![Tileset sheet mode: 16 Wang tiles of gold coins on red velvet fabric on one wrap-around sheet, with embedded workflow](examples/tileset.png)](examples/tileset.png) | [![Tileset compose mode: 16 Wang tiles of gold coins on red velvet fabric on one wrap-around sheet, with embedded workflow](examples/tileset-compose.png)](examples/tileset-compose.png) |

- **LoRA:** the Regular model with the ghost LoRA (trigger `spectral style`). Save `loras/l62-1204/ghost/lora.safetensors` from [Solstice](https://huggingface.co/ThalisAI/solstice-80m-pixel-art) as `ComfyUI/models/loras/ghost.safetensors`.
- **Tileset:** 16 terrain tiles from two material names. Put `tileset.safetensors` (v3) from the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) in `ComfyUI/models/loras/`. Tiles 0 to 15 save as files 1 to 16, numbered as on its model card; the second Save Image writes the sheet. **sheet** samples the tiles together on one seamless sheet (`seam_px` makes matching edges identical); **compose** makes tile0 and tile15 wrap and rebuilds the other tiles from their pixels; **plain** draws each tile as the adapter does. compose and plain take the `pixel_art` solvers and `pixel_art_uniform`. Every mode gives the same tiles as the release's `generate.py --tileset` for the same seed.

VRAM is the measured peak GPU memory of each workflow as shipped, with the text encoder and image model both on the GPU, CUDA context included (CUDA, batch 1, one 32×32 sprite), rounded up to the next GB (to the next 256 MB below 1 GB). The Solstice native and ONNX examples use the T5Gemma-2b encoder in bf16, which is most of their memory; set the loader's `weight_dtype` to `fp8` to save about 2.6 GB, or use a Prism encoder. Swapping in `Solstice Prism 140M` for the 60M also needs 2 GB.

## Setup

1. Put this repo in `ComfyUI/custom_nodes/comfyui-pixel-art-nodes`. Using **ComfyUI's Python**, run `python -m pip install -r requirements.txt`. For ONNX, also install **one** of `onnxruntime` (CPU) or `onnxruntime-gpu` (NVIDIA CUDA). Native models use the existing ComfyUI torch install.
2. No model weights are bundled. **Pixel Art Model** lists every published file and downloads a missing one the first time a workflow runs it (see step 3). To install files by hand instead, copy the desired `pytorch/...` or `onnx/...` file from [Solstice](https://huggingface.co/ThalisAI/solstice-80m-pixel-art) into `ComfyUI/models/pixel_art/`, preserving its relative path. For [Nyx](https://huggingface.co/Bhoidy/nyx-image-36m) put `nyx-image-36m.safetensors` there. Place adapters under `ComfyUI/models/loras/`. Restart ComfyUI after installing the plugin.
3. In **Pixel Art Model**, choose family → release → weight format → model type: **Regular** (the multi-step diffusion model) or **Turbo** (distilled from it to run in 5, 10 or 20 steps; see [Regular and Turbo models](#regular-and-turbo-models)). Each menu narrows to published files and marks each option ✓ (downloaded) or ⬇ (not downloaded yet). When you run the workflow with a ⬇ file selected, the node downloads it from the pinned Hugging Face revision into `models/pixel_art/`, preserving its release path, and shows progress on the node. The file is checked against the Hub's SHA-256 before use. Partial downloads are discarded, and Interrupt cancels a download in progress. Connect its output to **Pixel Art Text Encode** and **Pixel Art Sampler**.
4. Connect **Pixel Art Text Encoder Loader → CLIP → Pixel Art Text Encode**. Select a complete HF encoder directory under `models/text_encoders` (config, tokenizer and weights), or the matching offline HF cache entry. Solstice needs `google/t5gemma-2b-2b-ul2` or one of the small **Solstice Prism** encoders (see [Text encoders](#text-encoders)); Nyx needs `google/siglip-base-patch16-224`. To use Prism, pick `Solstice Prism 60M` or `Solstice Prism 140M` as the loader's `encoder` and turn on `allow_download` the first time: the node downloads the pinned revision into `models/text_encoders/<repo name>/` with progress on the node, then works offline. With `allow_download` off, a missing encoder is an error that names the folder to fill by hand; for the HF cache entries the switch lets transformers fetch a missing encoder into the HF cache (T5Gemma-2b is gated: accept its terms and log in first). This loader uses Comfy's standard CLIP type and model management. Other CLIP loaders must implement the matching tower, token length, attention mask and pooling; generic SD CLIP is not a substitute. The prompt node applies the family template; changing the prompt does not reload weights. The loader's `weight_dtype` is `default`, `fp32`, `bf16`, `fp16` or `fp8`. `default` keeps fp32 on the CPU; on CUDA it is bf16 for T5Gemma (fp16 without bf16 support), fp16 for SigLIP and fp32 for Prism, whose released weights are fp32 and small. Set `fp8` on CUDA to store the encoder's weights as fp8 (one scale per row, dequantised as each layer runs, computing in bf16): T5Gemma drops from 5.3 GB to 2.7 GB of GPU memory, with sprites that barely change (silhouette 0.970 against fp32, compared with 0.994 for bf16). `fp8` is ignored on the CPU. The legacy Pixel Art Text Encode node has the `fp8` option too, and its `encoder_path` also takes `Solstice Prism 60M`, `Solstice Prism 140M` (or their repo ids) or a local Prism folder. Connect its conditioning to the sampler and the sampler to **Save Image**. Old graphs retain their original legacy nodes.
5. Leave `steps=0` to use the checkpoint's trained schedule. The optional `solver` defaults to `checkpoint`, which runs this module's upstream-verified integrator for that file: `pixel_art_euler` or `pixel_art_heun`, the same integrators as the Solstice CLI. Every ComfyUI sampler is also listed (plain `euler`, `heun`, `dpmpp_2m`, `uni_pc`, ancestral/SDE and CFG++ variants, …). These run the model as a rectified-flow denoiser, keep the teacher guidance window and self-conditioning, and seed their noise from `seed`. The optional `scheduler` defaults to `pixel_art_uniform`, the exact uniform 1→0 grid every release was trained and verified on. Every ComfyUI scheduler is also listed and works with any solver. Comfy's `simple` matches the uniform grid only when the step count divides 1000, so it can change 30-step teacher and Nyx outputs slightly. Students are distilled for Euler, so other solvers are for comparison. `dpm_fast` and `dpm_adaptive` stop at the last nonzero step, as they do for other flow models in ComfyUI. Native Solstice uses upstream BF16 autocast on capable CUDA devices. `guidance=4` is the upstream default. The optional `core_loops` (default `0`, the checkpoint's own) sets how many times a looped-core Solstice model (l62 and later, trained with 3) runs its weight-tied core per evaluation. Fewer loops are faster, more loops are slower. Passes past the trained count reuse the last loop embedding. Values other than the trained count are experimental. Native safetensors only: ONNX graphs bake in the trained count, and models without a looped core reject the setting. The sampler keeps the loaded generator (native or ONNX) with the model node's output in ComfyUI's node cache. While the model and LoRA nodes are unchanged, a new seed or prompt skips reading and building it, which costs about 0.5 s a run. ComfyUI's **Unload models** and **Free model and node cache** release it, and changing the model, LoRAs, `core_loops` or `cuda_graph` loads it again. The optional `cuda_graph` (default off; native safetensors on CUDA) replays the generator from CUDA graphs. Sprites are identical, and the sampler is much faster, because one eager forward is mostly kernel launch overhead. The captured graphs are kept with the generator (about 0.1–0.15 GB more at peak), so only the first run pays the capture. Measured with the Solstice example before generators were kept between runs: 1.4 s per run in the sampler node with `cuda_graph` off, 0.1 s on after the first run (1.1 s). Set `preview_every=0` to disable previews without disabling progress. The IMAGE is BHWC RGBA; MASK is 1 where transparent. Use nearest-exact scaling for larger sprites.

## Supported models

All published files below appear in **Pixel Art Model** and download from the pinned revision listed in [NOTICE](NOTICE). Default steps and solver come from each checkpoint, and `steps=0` / `solver=checkpoint` use them.

| Family | Release | Architecture | Variants (default steps, solver) | Weights | Notes |
|---|---|---|---|---|---|
| Solstice | **l62-1204** (current, menu default) | 4 outer + 8 core DiT blocks, core looped **3×** (weight-tied, loop embedding), 2 pixel blocks; x0 prediction, self-conditioning | Regular (30, Heun) · Guidance 40-step (40, Euler) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | `core_loops` sampler input (safetensors). The r80 LoRAs do not fit this architecture |
| Solstice | r80-1202 | 4 outer + 12 core DiT blocks, single pass; x0 prediction, self-conditioning | Regular (30, Heun) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | Published style LoRAs target this Regular model |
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

Canvas JSON alternatives: [Solstice](examples/solstice.json), [Solstice with Prism 60M](examples/prism.json), [Solstice ONNX](examples/onnx.json), [Nyx](examples/nyx.json).

[Native Solstice](examples/solstice.api.json), [native Solstice with Prism 60M](examples/prism.api.json), [ONNX Solstice](examples/onnx.api.json) and [Nyx](examples/nyx.api.json) are ComfyUI **API-format prompts**. Submit the JSON as the `prompt` field of a `/prompt` request to your own ComfyUI instance, or wire the nodes as described above. Each example has a matching rendered PNG in [verification](verification/).

Offline CPU validation: all 19 Solstice native files and all 36 CPU-compatible ONNX files produced finite 32×32 tensors. Twelve BF16-compute files require CUDA; CUDA execution was not verified here. The loader leaves them visible and reports the limitation before inference. The l62-1204 teacher, guidance model and 20-step student reproduced upstream `generate.py` trajectories exactly. All three example graphs saved RGBA images, both text encoders matched upstream exactly, both Solstice Prism sizes matched their repos' own `AutoModel` output exactly on the CPU (fp32), and LoRA checks covered six published Solstice styles and a synthetic adapter for native Nyx.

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
