# Node options

Options for the loaders and the sampler, weight formats and LoRA files, and the cleanup nodes. Setup and the supported models are in the [README](../README.md); the example workflows and their nodes (Tileset, Region Grid, Outpaint, Prompt Blend, Palette, Edit) are in [example_workflows/README.md](../example_workflows/README.md).

## Text encoder loader

- **`encoder`:** a complete HF encoder directory under `models/text_encoders` (config, tokenizer and weights), the matching offline HF cache entry, or a Prism by name.
- **`allow_download`:** on, a Prism downloads from its pinned revision into `models/text_encoders/<repo name>/` with progress on the node, then works offline; an HF cache entry lets transformers fetch a missing encoder into the HF cache (T5Gemma-2b is gated: accept its terms and log in first). Off, a missing encoder is an error that names the folder to fill by hand.
- **`weight_dtype`:** `default`, `fp32`, `bf16`, `fp16` or `fp8`. `default` keeps fp32 on the CPU; on CUDA it is bf16 for T5Gemma (fp16 without bf16 support), fp16 for SigLIP and fp32 for Prism.
- **`fp8`** (CUDA only) stores the encoder's weights as fp8 and computes in bf16: T5Gemma drops from 5.3 GB to 2.7 GB of GPU memory, with sprites that barely change (silhouette 0.970 against fp32, compared with 0.994 for bf16).
- **Other CLIP loaders** must implement the matching tower, token length, attention mask and pooling; generic SD CLIP is not a substitute.
- The prompt node applies the family's template, and changing the prompt does not reload weights.
- **Old graphs** keep their legacy nodes. The legacy Pixel Art Text Encode node has the `fp8` option too, and its `encoder_path` also takes `Solstice Prism 60M`, `Solstice Prism 140M` (or their repo ids) or a local Prism folder.

## Sampler options

- **`steps`:** `0` uses the checkpoint's trained schedule.
- **`solver`:** `checkpoint` (default) runs `pixel_art_euler` or `pixel_art_heun`, the same integrators as the Solstice CLI. Every ComfyUI sampler is also listed; they keep the Regular model's guidance window and self-conditioning. Turbo models are distilled for Euler, so other solvers are for comparison.
- **`scheduler`:** `pixel_art_uniform` (default) is the uniform 1→0 grid every release was trained on. Every ComfyUI scheduler is also listed. Comfy's `simple` matches the uniform grid only when the step count divides 1000, so it changes 30-step Regular and Nyx outputs slightly.
- **`guidance`:** 4 is the upstream default.
- **`cuda_graph`** (default off; native safetensors on CUDA) replays the model from CUDA graphs. Sprites are identical and the sampler is much faster: 0.1 s a run instead of 1.4 s for the Solstice example, after a first run of 1.1 s. It needs about 0.1–0.15 GB more at peak.
- **`core_loops`** (default `0`, the checkpoint's own) sets how many times an l62 model runs its looped core per evaluation; it was trained with 3. Other values are experimental. Native safetensors only.
- **`preview_every`:** `0` turns previews off and keeps the progress bar.
- **Outputs:** IMAGE is BHWC RGBA; MASK is 1 where transparent. Use nearest-exact scaling for larger sprites.
- **Caching:** the sampler keeps the loaded model between runs, so a new seed or prompt starts about 0.5 s sooner. ComfyUI's **Unload models** and **Free model and node cache** release it.

## Formats

See [release inventory](../pixelart/catalog.json) for exact paths and default steps/solver. Teacher interval CFG, distilled guidance inputs and r80 teacher self-conditioning are selected automatically. ONNX `bf16` requires CUDA ORT (flagged in the loader tooltip and at queue validation on CPU), `bf16w` stores BF16 weights but computes FP32, and `int8_dynamic` uses CPU. An unsupported graph/provider combination is an error; the plugin does not substitute another checkpoint. Nyx uses native safetensors with 30-step Heun; Nyx ONNX and pickle files are not supported.

LoRAs are safetensors with exact linear module names and `.A`/`.B` or `.lora_A.weight`/`.lora_B.weight` factors. Scale is `strength × alpha/rank` with global `alpha` metadata (default: actual rank). Train against the same architecture: a LoRA fits every model of its release, teacher and students alike, so the published l62-1204 LoRAs work on the l62 teacher and its 5-, 10- and 20-step students, while the r80-1202 LoRAs are rejected by l62 models. Include the adapter's trigger in your prompt. Stack nodes to combine patches; no changes are written back to disk. ONNX graphs are baked and cannot receive native LoRAs.

See [NOTICE](../NOTICE) for pinned sources and licenses. To check local weights, run `python -m scripts.check_matrix /path/to/solstice-80m cpu` (or `cuda`); each exact file gets a two-step real forward smoke test with synthetic conditioning, not an image-quality score.

## Experimental sprite cleanup

Under **Pixel Art → Experimental**, use either reducer on an existing image, with no generator or encoder loaded. Wire `Load Image`'s IMAGE **and MASK** for transparent PNGs, or pass an RGBA IMAGE directly. All three nodes accept batches and return RGBA plus the inverse-alpha Comfy mask.

- **Grid Downsample (NumPy)**: choose *color vote* to preserve a real RGBA tuple from each cell (a tied center wins), *median* for per-channel noise reduction, or *center* for a single aligned sample. Scale is source pixels per output pixel. Both dimensions must divide evenly; nothing is silently cropped.
- **Outline-Aware Box Downsample**: use on a sprite with a foreground alpha mask. Searches for an offset that splits fewer dark runs, votes on opacity, averages fill colors, and preserves small dark features such as paired eyes. Like the research kernel it includes a transparent grid margin: each dimension is `floor(input / scale) + 2`. Not a fixed-canvas resize.
- **Sprite Border Repair**: a separate optional pass, best used on native-resolution sprites. **4-neighbor** (default) finds silhouette pixels touching transparency horizontally or vertically. **8-neighbor** also counts diagonal touches. Both preserve alpha, fill eligible gaps in dark outlines and thin isolated doubled pixels, rather than outlining every edge. The interior-line safeguards remain four-connected in both modes.

Typical chain: `Load Image → Grid Downsample → Sprite Border Repair → Save Image`. For generated 32×32 sprites, skip the reducer and connect the sampler directly to repair.

For masking before or after conversion:

- **Connected Corner Chroma Key** estimates a key from one corner or all four. It removes matching pixels only if they connect to an image edge; enclosed details survive. Tolerance is Euclidean RGB distance on 8-bit channels. Use 8-neighbor for the original keyer, or 4-neighbor to stop at diagonal contacts. The image stays full size; connect a reducer next if desired.
- **Sprite Silhouette Masks** applies Solstice's 127/128 byte-alpha cutoff and exports binary RGBA, foreground, the two-sided outline ring used by the trainer, and transparency. Foreground and transparency are complements. Neither node trains or loads a model.
