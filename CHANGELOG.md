# Changelog

All notable changes to this project are documented here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and versions follow
[Semantic Versioning](https://semver.org/); while the version is 0.x, minor
releases may change node inputs and outputs.

## [Unreleased]

### Added

- **A second 16 px head, by name**: Pixel Art Head Loader has a new built-in entry, `Solstice 62M 16 px Atlas head (Hugging Face)`, trained on sprites drawn at 16 px from [Pixel Art Atlas](https://huggingface.co/datasets/Angais/pixel-art-atlas-1.4m). The earlier entry, trained on 32 px sprites reduced to 16 px, is unchanged, and saved workflows draw the same sprites. [docs/nodes.md#16-px-head](docs/nodes.md#16-px-head).
- **Pixel Art ControlNet** and **Pixel Art ControlNet Map**: draw something new in one area of a sprite and keep the rest (inpaint), a finished sprite from a rough drawing in flat colours (rough), or a new sprite after the edges, depth, parts, scribble or pose of a finished one, with the [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) files in `models/controlnet`. They work with the Regular, Guidance and Turbo safetensors of Solstice 62M 1.0, all its text encoders, LoRAs and batches, and take maps you draw yourself. Without a net, or at strength 0, every sprite is the same as before. No new requirements. A palette net is supported too; Pixel Art Palette matches colours better. Example workflows **ControlNet** (`controlnet`), **ControlNet inpaint** (`controlnet-inpaint`) and **ControlNet rough art** (`controlnet-rough`); settings, how it works and sources: [docs/nodes.md#controlnet](docs/nodes.md#controlnet).
- **Draw from your own outline**: `line_drawing` in Pixel Art ControlNet Map reads dark lines on white or transparent for the edge and scribble nets. Off by default, and saved workflows draw the same pixels. Example workflow **ControlNet outline** (`controlnet-outline`); how it works: [docs/nodes.md#line-drawings](docs/nodes.md#line-drawings).
- **Several ControlNets in one drawing**: chain Pixel Art ControlNet nodes, each with its own map, strength and, new, `start` and `end`. One net draws exactly as before. Which pairs help: [docs/nodes.md#pixel-art-controlnet](docs/nodes.md#pixel-art-controlnet).
- **`pixel_art_bns` and `pixel_art_fitted`**: independently selectable solver and scheduler in Pixel Art Sampler for Solstice 62M 1.0 Regular with Prism 60M, guidance 4 and 9 or 11 steps. Defaults unchanged. [Usage, method and limits](docs/nodes.md#bns-and-fitted-timesteps).
- **`pixel_art_fireflow`**: experimental native cached-midpoint solver for Pixel Art Sampler and compatible nodes, including Edit (`rf_inversion` and `sdedit`). Checkpoint defaults are unchanged. [How it works, credit and limits](docs/nodes.md#fireflow).
- **64×64 sprites in Pixel Art 48 px Sampler**: set `size` to 64 and use `hires fix` or `partial first pass`, best with the Regular model. 64 was accepted before but untested; those two methods now double the sprite with Scale2x at 64, so they draw different pixels there than earlier GitHub versions. `direct` and every other size, including the default 48, are unchanged, and saved workflows load as before. What to expect and how it works: [docs/nodes.md#48-px-sprites](docs/nodes.md#48-px-sprites).
- **Pixel Art 48 px Sampler**: draws 48×48 sprites with the released 32 px Solstice 62M model, without new weights. `direct` draws on the larger canvas from noise, `hires fix` enlarges a 32×32 sprite (drawn by the node or your own) and redraws its detail, and `partial first pass` finishes a half-drawn 32×32 sprite at 48×48. It works with the Regular, Guidance and Turbo safetensors, LoRAs and batches. Pixel Art Sampler and saved workflows are unchanged. Pixel Art Save Image records the size and the method. Example workflow **48 px sprites** (`sprite-48px`); settings, how it works and sources: [docs/nodes.md#48-px-sprites](docs/nodes.md#48-px-sprites).
- **Pixel Art Upscale**: enlarges finished pixel art without a model, with nearest (any whole number), Scale2x (2×, 4×), Scale3x (3×), MMPX (2×, 4×), xBR (2×, 3×, 4×), or Scale2x / Scale3x with dark lines thinned back to 1 pixel (2×, 3×). It takes batches and sprites of any size. Only xBR adds colours, and it can snap them back to the sprite's own. Example workflow **Upscale** (`upscale`); methods, limits and sources: [docs/nodes.md#upscale](docs/nodes.md#upscale).

### Changed

- **Built-in 64 px head is now experimental-3**, for Solstice 62M 1.0 (d62-1224 Regular), from [ThalisAI/solstice-62m-head64-experimental](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) (revision `a6c7ad3`). It keeps the 32 px design with smoother outlines and adds little new detail. Workflows saved with the older head keep it on d62-1211: their `hub_revision` is filled in. If a head and a model don't match, the error says what to set. The example workflow uses the new head.
- **Built-in 16 px head is now version 1.0**, the first stable one, from [ThalisAI/solstice-62m-head16](https://huggingface.co/ThalisAI/solstice-62m-head16) (revision `c14cfc0`). The menu entry is now `Solstice 62M 16 px head (Hugging Face)`, and Pixel Art 16 px Head Sampler is no longer marked experimental. Saved workflows still load, and one with a `hub_revision` filled in keeps that version: clear the field to get the new head. The example workflow uses the new head.
- **Pixel Art Shading Guide** can brighten a dark source up to 6 times instead of 3 (`match_brightness` on), so a near-black sprite turns properly pale pink, yellow, green or blue at the default `strength`. Sprites that aren't very dark come out the same or nearly the same.

### Fixed

- **Save Image (Civitai metadata)** lists the LoRAs again. It looked for the LoRA node under an old name, so saved sprites carried no LoRA names or hashes.

## [0.7.0] - 2026-12-31

### Added

- **Pixel Art Shading Guide**: recolours a finished sprite with a prompt. The sampler keeps the source's outline and its light and dark, and the prompt gives the colours ("red dragon, side view"). It works on sprites drawn in the workflow and on your own PNGs, at the cost of a normal draw. Example workflow **Recolour** (`recolour`).
- **Structure Guide takes a finished sprite** on the new optional `source` input (with `source_mask` for Load Image), to give it another material: the sprite's silhouette is the shape and its dark outline is kept ("owl made of green emerald, front view"). Workflows without it draw the same sprites as before. Example workflow **Retexture** (`retexture`).
- Both read enlarged pixel art at its own size, shrink larger pictures to 32×32, and stop with an error that says what to do when a picture has no transparent background. Settings, success rates and limits: [docs/nodes.md#guides](docs/nodes.md#guides).

### Changed

- **The saved list of model file hashes is read with a plain file read.** The registry's scanner reported the old line in 0.6.1 as access to sensitive files. The nodes behave the same.

## [0.6.1] - 2026-12-30

### Fixed

- **Prism updates itself.** An earlier release of the Solstice Prism text encoder in the models folder is replaced by the current one when the loader runs with `allow_download` on; with it off, or if the download fails, the loader warns that the copy is old. Before, an old copy was used without a message.
- **`protobuf` is now a requirement.** The Nyx text encoder's tokenizer needs it, and on an install without it the Nyx example stopped with an error.

### Changed

- **The Solstice example workflows use Solstice 62M 1.0 (d62-1224)** with the Prism 60M text encoder, most of them on Turbo 20-step, and their images are redrawn. None of them needs a Hugging Face login. The 64 px head example stays on d62-1211, the release that head was trained on. The Turnaround example now draws an astronaut, and Doodle to sprite uses strength 0.85, the Turbo setting.
- **Built-in 16 px head is now the 1.0 head:** `Solstice 62M 16 px head (Hugging Face, experimental)` downloads the d62-1224 head (revision `47e1780`) for the 1.0 Regular model. For the d62-1211 beta model, set `hub_revision` to `798d65dda7c91942fca9f3c4ce670f232af85faf`.
- **Prism 60M example image redrawn** from the pinned published Turbo 20-step file through ComfyUI `9e7bef5`, the revision CI tests; the old image had been drawn from a local copy of the release on a newer ComfyUI and PyTorch, and 239 of its 1,024 pixels differed from what the shipped workflow draws there. The ONNX and Shape first renders already matched and are unchanged. The Prism thumbnail and the registry banner and icon are rebuilt from the current example images.
- **README:** Solstice's GPU memory with Prism 60M is given as 0.6 to 2.2 GB, the example workflows' measured peaks, in place of "1 to 2 GB".

## [0.6.0] - 2026-12-27

### Added

- **Pixel Art Model lists the bf16 and fp8 safetensors.** The `weight` menu offers `safetensors bf16` and `safetensors fp8` beside `safetensors` (fp32) and the ONNX precisions, wherever the model repository publishes them: d62-1224 (1.0) bf16 and fp8, d62-1211 (beta) bf16. They download from the same pinned revision and use the fp32 file's default steps and solver. The bf16 file runs like the fp32 one; the weight-only fp8 file (one bf16 scale per output row) is dequantised to fp32 on load exactly as the Solstice `generate.py` does, on CUDA or the CPU. Against the fp32 file (CPU, Turbo 2- and 20-step, 16 sprites each), bf16 kept 99.8–99.9% silhouette overlap and fp8 98.7–98.9%, with 0.3–0.7 and 3.9–5.1 levels of colour difference on opaque pixels.

### Changed

- **README: LoRAs as short category lists.** The LoRA table is replaced with short category lists for Solstice 1.0 and a link to browse all LoRAs.
- **README: shorter Supported models table.** No Architecture column, variants on separate lines, the fp8 weights listed and no LoRA notes.
- **The Solstice basic sprite example loads Solstice T5Gemma-2b fp8** (ungated, `allow_download` on), with the same model, prompt and seed, so all four basic sprites run without a Hugging Face login. Its images are redrawn; headers and alt texts name the encoders. VRAM is re-measured for all example workflows as shipped (process peak in `nvidia-smi`, CUDA context included), and the VRAM note states the method.

## [0.5.0] - 2026-12-27

### Changed

- **The default Solstice text encoder is Solstice Prism 60M, and `allow_download` is on by default.** Google's T5Gemma-2b repository is gated (manual approval), so ComfyUI could not download it on a fresh install. The Text Encoder Loader lists the ungated Prism encoders first, and an empty `encoder_path` on the legacy Text Encode node now means Prism 60M. `allow_download` defaults to on in the Text Encoder Loader, the legacy Text Encode node, the crowd and guide nodes. `Solstice (HF cache)` (T5Gemma-2b) still works after accepting its terms and logging in. Graphs saved with an explicit encoder or `allow_download` keep their values.

### New nodes

- **Pixel Art Save Image** and **Pixel Art Preview Image**: ComfyUI's Save Image and Preview Image with an A1111-style `parameters` PNG text chunk beside ComfyUI's own `prompt` and `workflow` chunks, in the layout of the Solstice 62M command line: prompt (with `<lora:name:strength>` tags), steps, sampler, CFG scale, seed, size, `Model hash` and `Model`, `Lora hashes`, text encoder and version. A1111/Forge show it in PNG Info and Civitai links the model and LoRAs by their AutoV2 hashes (first 10 hex characters of the file's SHA-256, cached by path, size and modification time). The settings are traced from the nearest Pixel Art sampler upstream; only file names are written, never paths. `a1111_metadata` turns it off. The Solstice, Prism and ONNX example workflows save with it.

- **Pixel Art Flare**: model in, model out, like Pixel Art LoRA. Every sampler that takes its model draws through [Solstice 62M Flare](https://github.com/thalismind/solstice-62m-flare), with fused Triton kernels and CUDA graphs. It needs the optional `solstice_flare` package, an NVIDIA Blackwell or newer card and a d62-1211 Turbo or Guidance model. It works before or after LoRA nodes, because LoRAs are merged before the engine is built. ONNX files, Nyx, the Regular model, `core_loops`, heads, reference attention, Item Set sharing, older cards and a missing package are refused with the reason. With `if_unsupported` set to `use standard sampler`, the reason is logged and the standard sampler draws instead. The samplers' `cuda_graph` switch is ignored while Flare is on. Under ComfyUI's default `cudaMallocAsync` allocator Flare runs without CUDA graphs and logs a hint to start ComfyUI with `--disable-cuda-malloc`. Sprites are close to the standard sampler's but not bit-identical.
- **Pixel Art Sprite Composite**: puts a sprite on a background, pixel for pixel (hard alpha cut at 0.5, whole-number nearest scale, no smoothing): the background is resized to `width` × `height` (`nearest` or `area`), the sprite is centred, stands on the bottom row or keeps its drawn position, then moves by `offset_x` / `offset_y`. Outputs the composite, a `redraw_mask` for **Pixel Art Inpaint**'s `edit_mask` and the `sprite_mask`. `protect` picks what that light img2img pass (Inpaint at strength 0.25-0.35) may change: `none` (the whole tile), `keep sprite` (everything but the sprite, default) or `edge ring` (a band around the sprite's edge). No model is loaded by the node itself. Example workflow **Sprite on a background** (`sprite-composite`), with a background from the Snowy Landscape LoRA.
- **Pixel Art 16 px Head Sampler (experimental)**: draws native 16×16 sprites from the prompt with the experimental 16 px head, the same pixels as the head repository's `sample16.py` for the same seed, prompt and settings: 30 Heun steps, guidance 4, sampled freely from the seed's 16 px noise through the frozen d62-1211 Regular model, then a radius-8 colour merge (`colour_merge`, on by default; no despeckle). `draw_32` (on by default) also draws the base model's 32 px sprite from the same starting noise for comparison (`sprite_32`): a related sprite, not the same design. LoRAs under the head work as for the 64 px head. The 16 px and 64 px heads have not been retrained for 1.0 (d62-1224) yet, so they work with the d62-1211 beta Regular model only. Example workflow **16 px head** (`head16`).

### Changed

- **Solstice 62M 1.0 (d62-1224)** in Pixel Art Model: Regular (30 Heun), Guidance 40-step and Turbo 20/8/4/2-step, as Safetensors and ONNX fp32 / bf16 / bf16w / int8_dynamic. New nodes start on d62-1224 Turbo 20-step; d62-1211 (beta) and older releases stay listed, and saved workflows keep their release. The Solstice, Prism and ONNX examples use d62-1224; the LoRA, tileset and research-tuned examples stay on d62-1211.
- **Solstice 62M pin bumped** to `4b86f67`, the first pinned commit with the d62-1224 files; the old pin (`8cdb82f`) has d62-1211 and older only, so a fresh install could not download any d62-1224 model (Hugging Face 404). Every file of the older releases is at the new pin too, and files already downloaded are used as before.
- **The example workflows use Solstice Prism 60M** (ungated, `allow_download` on) in place of the gated T5Gemma-2b `Solstice (HF cache)` encoder, so they run on a fresh install with no Hugging Face login; nothing else in the workflows changed, and their images and Templates browser thumbnails are redrawn with Prism 60M. Equipment swap, Turnaround, Walk cycle and Sprite composite stay on T5Gemma-2b, which draws them better (accept Google's terms on Hugging Face and log in first). Nyx and the Prism example were already ungated and are unchanged. The example scripts (`game_jam_kit.py`, `head16_example.py`, `head64_example.py`) build the same graphs.
- **ONNX on CUDA:** when ONNX Runtime cannot open a file with `CUDAExecutionProvider`, the error now names the provider and the usual cause, an `onnxruntime-gpu` built for another CUDA version (its CUDA provider fails to load and falls back to the CPU, where `bf16` graphs have no kernels), instead of ONNX Runtime's bare `NOT_IMPLEMENTED` error. The README's install step says the `onnxruntime-gpu` build must match PyTorch's CUDA version.
- **Solstice Prism version 3:** pinned revisions bumped to Solstice Prism 60M `6a290b0`, Prism 140M `d65f573`, Prism 60M fp8 `294a867` and Prism 140M fp8 `6a17d53`. Version 3 has a larger vocabulary (85,895 table rows, up from 57,785; 71.9M and 159.0M parameters), handles capitals and typos better and reserves `<unused0>` to `<unused31>` as trigger tokens; inputs and outputs are unchanged, and the loader needed no change. A Prism folder that is already complete is not downloaded again: delete it to get version 3. Version 2 folders keep working.
- **Prompt weights** for Solstice encoders (T5Gemma and Prism): ComfyUI's own syntax, `(word)` ×1.1, `(word:1.4)`, `\(` for a literal bracket. Each weighted token is scaled against the prompt's own mean token, because ComfyUI's empty-prompt rule has no visible effect on Solstice. Weights between 0.5 and 1.6 work best. Prompts without weights draw exactly the same sprites as before. Nyx still reads brackets as text.
- **Pixel Art Head Loader** has a second built-in entry, `Solstice 62M 16 px head (Hugging Face, experimental)`, which downloads `head16.safetensors` from [ThalisAI/solstice-62m-head16-experimental](https://huggingface.co/ThalisAI/solstice-62m-head16-experimental) at its pinned revision (`798d65d`, experimental-1) into `models/solstice_heads/solstice-62m-head16-experimental/<revision>/`. `hub_file` and `hub_revision` left at the 64 px defaults (or empty) mean the 16 px head's own pins. Head files with `model_kind` `head16` load from `models/solstice_heads/` too. The 16 px and 64 px heads have not been retrained for 1.0 (d62-1224) yet, so they work with the d62-1211 beta Regular model only.
- Pixel Art Head Sampler refuses the 16 px head and Pixel Art 16 px Head Sampler refuses the 64 px head, each pointing to the other. A head file whose tensors do not fit its kind is refused with a loader error instead of a PyTorch shape error.

## [0.4.0] - 2026-12-16

### New nodes

- **Pixel Art Head Loader**: attaches a head to a Solstice model, model in and model out like Pixel Art LoRA. A head is a small set of layers on the frozen model that draws larger sprites. The built-in entry downloads the experimental 64 px head (`head64.safetensors` from [ThalisAI/solstice-62m-head64-experimental](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental)) through `huggingface_hub` at a pinned revision into `models/solstice_heads/<repo name>/<revision>/`; `hub_file` and `hub_revision` load another head published in that repository. Other entries are head files in `models/solstice_heads/`. The head's kind comes from its `model_kind` metadata (`head64`) and its width and block count from its tensors, so a retrained head of the same kind loads as it is; an unknown kind, a checkpoint or a LoRA picked as a head, a head for another release, Turbo and Guidance models, Nyx and ONNX are refused with a clear error. LoRAs before or after the Head Loader apply to the 32 px model under the head.
- **Pixel Art Head Sampler**: draws with the attached head as a cascade, the same pixels as the head repository's `cascade64.py` for the same seed, prompt and settings: the 32 px Regular model draws the sprite (`guidance_32`, default 4), the head redraws it at 64×64 from the same seed (`guidance`, default 3), anchored to the 32 px design while t ≥ `anchor_until` (0.25), then cleans up the colours (`palette_snap`, below). Connect `image` to upscale existing 32×32 sprites instead (`cascade64.py --init-32`); sprite i of a batch uses seed + i. Outputs the 64×64 RGBA sprites, their transparency and the 32 px sprites. Example workflow **64 px head** (`head64`).
- **v3 head pinned:** the built-in head is experimental-2 (revision `8517c81`, 2026-12-16), fine-tuned on matched 32 px and 64 px Krea 2 pixel-art sprites: it adds 64 px detail (feathers, fur, weave, wood grain) where experimental-1 mostly smoothed curves. Same file name and layout, so `hub_revision` `3164024` still loads experimental-1.
- **Merge snap:** `palette_snap` is a choice of `cascade64.py`'s clean-ups: `merge` (default: colours within 8 RGB levels merged, then lone pixels take the colour 3 of their 4 neighbours share), `palette` (experimental-1's snap to the 32 px sprite's palette) and `none` (raw).

### Changed

- The other samplers and sprite nodes refuse a model with a head attached, with a message that points to Pixel Art Head Sampler, instead of drawing 32 px sprites that ignore the head.

## [0.3.3] - 2026-12-15

### Changed

- Pinned upstream revisions bumped: Solstice 62M to `8cdb82f` (the repository history was squashed; same weights, code and file metadata as before), Solstice Prism 60M to `7ad3eea` and Prism 140M to `c623ba6` (same Safetensors weights; adds bf16 copies and fp16 ONNX files with the norms in fp32). Earlier pins of Solstice 62M no longer resolve on the Hub, so 0.3.2 and older cannot download Solstice models that are not already on disk: update to 0.3.3. Files already downloaded are kept and used as before.

## [0.3.2] - 2026-12-15

### Changed

- NPC Crowd no longer filters words in user-supplied themes and attribute lists.

## [0.3.1] - 2026-12-15

### Changed

- Model and encoder downloads (Pixel Art Model, Text Encoder Loader with `allow_download`) now go through `huggingface_hub` (`hf_hub_download` into the same folders) instead of the pack's own HTTP code, so `HF_TOKEN`, `HF_ENDPOINT`, `HF_HOME`, `HF_HUB_OFFLINE`, retries, resumed partial downloads and Xet storage work as in other Hugging Face tools. Files keep their paths (`models/pixel_art/<release path>`, `models/text_encoders/<repo name>/`), files that are already there are used without a network call, and new files are still checked against the Hub's size and SHA-256 at the pinned revisions. The Hub library keeps its bookkeeping in a `.cache/huggingface` folder beside the files. Byte progress and interrupts during a download need `huggingface_hub` 1.1 or later; older versions download with progress at the start and end only.
- CI: a scan of the files the Comfy registry receives (`git ls-files` minus `.comfyignore`) fails on network, process, environment, pickle and `torch.load` calls outside an allowlist (`.github/scripts/scan_allowlist.txt`, empty: the pack has no such calls).

### Removed

- **Pixel Art Lospec Palette** moved to its own pack, [Pixel Art Lospec Palettes](https://github.com/thalismind/comfyui-pixel-art-lospec): install it for Lospec palettes by name. It registers the same node (`PixelArtLospecPalette`, outputs `hex`, `swatch`, `credit`), so workflows saved with it load again once that pack is installed, and palettes it cached in ComfyUI's user folder (`pixel_art/lospec/`) are reused. This pack no longer makes any network request of its own for palettes; the Comfy registry's scanner flagged the fetch and hid the version from ComfyUI Manager. The `lospec` example workflow moved with the node. Without that pack, paste a palette's `#rrggbb` list into Pixel Art Palette's `custom_hex` (`source=custom`).

### Fixed

- The turnaround test compared a view drawn in a batch of two with the same view drawn alone to 1e-5, but the two differ by 0.9e-5 to 1.3e-5 of float32 noise depending on the CPU's kernels, so it failed on some CI runners (3 of 40 runs); the tolerance is 1e-4 (a different seed differs by O(1)). No node code changed.

### Added

- CI: tag pushes now also create the GitHub release page (notes from `RELEASE_NOTES_<version>.md`, else the CHANGELOG section), and a manual **GitHub release** workflow backfills or updates the page for an existing tag.

## [0.3.0] - 2026-12-15

### New nodes

- **Pixel Art Idle Animation**: a 2-4 frame idle loop from one 32×32 sprite that keeps its pixels and colours. Modes `body` (1 px breathing squash with a FlowEdit blink), `float` (1 px bob with a blink), `flame` (only the flame pixels redrawn per frame on a noise loop), `liquid` (a bottle's interior redrawn with "..., bubbling") and `sway` (the top of a plant shifted 1 px left and right), or `auto` from the prompt's words; optional blink, liquid and accent prompts, a motion mask, strengths and a palette lock to the sprite's own colours. Outputs the frames, their transparency, a horizontal sheet and the mode. Example workflow **Idle animation** (`idle-animation`).
- **Pixel Art Save GIF**: saves a batch of frames as a looping GIF with 1-bit transparency, enlarged with nearest sampling.
- **Pixel Art Walk Cycle**: a 4, 6 or 8 frame walk cycle from one 32×32 sprite, or from the prompt and seed. Side view: the legs are sheared into a stride for the contacts and closed for the passing poses with a 1 px body bob, the other leg on top in the second half (four-legged animals move both leg pairs); front and back views: one foot raised, then the other; slimes hop (squash, stretch, jump). Only the leg pixels are then redrawn lightly (t 0.35) with reference attention to the sprite, and every frame keeps the sprite's own colours. `method` redraw (side view) draws the legs 12 times and lays them on the cycle by stride. `auto` view and kind from the prompt. Outputs the frames, their transparency, a sheet and the view/kind/method used. PyTorch only. Example workflow **Walk cycle** (`walk-cycle`).
- **Pixel Art Turnaround**: one character or object in front, left, right, back and three-quarter views. The front is drawn first (the Sampler's sprite for that seed) or given; the other views use the same seed with the prompt's `<view>` words changed and reference attention to the front sprite (encoder and decoder self-attention) for t ≤ `window_end` (0.6), so each view keeps the front's colours and details. The left side is the mirrored right side (`mirror`, default on); `reroll` redraws single views from another seed. Outputs the views, their transparency, a sheet in atlas order and the view labels. PyTorch only (no ONNX). Example workflow **Turnaround** (`turnaround`).
- **Equipment nodes:** **Pixel Art Item Mask** (an item mask from a changed caption, DiffEdit, with `room` for new shapes and a `colour` filter), **Pixel Art Inpaint** (redraw only the masked pixels, RePaint seam blending, `strength` and `keep_silhouette` for recolours), **Pixel Art Item Extract** (the item alone, centred, hidden parts completed in its own colours) and **Pixel Art Paper Doll** (layer a sprite in front of or behind another). Example workflow **Equipment swap** (`equipment-swap`). Recolours and weapon swaps are reliable; headgear swaps and additions are weak, held weapons cannot be removed, thin items (staff, whip) extract poorly, and worn clothing is never removed.
- **Pixel Art Image To Sprite Grid**: puts a picture, doodle or cut-out photo on the 32×32 sprite grid (crop to the visible part, box filter to `cells` pixels on the long side, centre, binary alpha) for **Pixel Art Edit** in `sdedit` mode: image to image from your drawing. Example workflow **Doodle to sprite** (`doodle-to-sprite`) with the new [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) at 0.6, strength 0.7.
- **Pixel Art Enemy Tiers**: one monster sprite in colour tiers (green, blue, red, purple, gold, presets and sets such as normal / elite / boss, or custom OKLab hues). The main hue is turned in OKLab keeping lightness steps; outline, eyes, accents and the shape are kept bit for bit; grey sprites are tinted; gold lifts dark bodies. Optional effects drawn around the body (aura, flames, frost, poison, shadow), and an optional model `refine` that redraws only a 4 px ring around the body from the drawn effect. Outputs the tier batch, a sheet, labels and the recoloured mask. Example workflow `enemy-tiers`.
- **Pixel Art 9-Patch Border**: draws a 9-slice border on a sprite or a batch, `inside` the canvas (sprite kept, clipped or shrunk to the inner area) or with the canvas `expand`ed around it (optional padding). Corners are copied 1:1; edges and the centre are tiled or stretched with nearest sampling. Options: draw order, centre fill, whole-number border scale. **Pixel Art Border Preset** outputs the four built-in borders (outline, bevel, rounded, panel) with their insets; the 9-patch node uses a preset when no border image is connected.
- **Game-jam kit:** example workflow **Game-jam kit** (`game-jam-kit`) turns one short theme into a coherent asset set for Solstice 62M: a hero turnaround and idle loop, 3-4 enemies with idle loops and tier 2 and 3 loops (Pixel Art Enemy Tiers, purple and gold, on the base sprites, then idle-animated), 8-12 items from one Item Set with 9-patch inventory slots, a torch flame loop, a 16-tile terrain set with the Tileset LoRA, and a panel and a frame 9-patch, packed into one atlas PNG with a manifest JSON. New nodes: **Pixel Art Game Jam Theme** (the theme's prompts, names, seed, materials and UI colour), **Pixel Art Idle Set** (an idle loop for every sprite of a batch), **Pixel Art Asset Pack Add** and **Pixel Art Asset Pack Export** (atlas, `manifest.json` and `manifest.js`). `scripts/game_jam_kit.py` builds and runs the same graph from a theme file, in-process or on a ComfyUI server, with an optional palette lock for the whole set; `example_workflows/game-jam-kit/demo/` is a playable static HTML demo of two generated sets (haunted forest; desert ruins with the Endesga 32 palette lock).
- **Pixel Art Expression Sheet**: one character in several facial expressions (neutral, happy, sad, angry, surprised, scared, laughing, sleepy, or your own list) with the body, hair, outfit and colours kept pixel for pixel. The neutral sprite is drawn (or given with its caption); a DiffEdit face mask is found between the neutral and the expression prompts; each expression is drawn from the same seed with reference attention to the neutral sprite at every t, pasted inside the face mask and snapped to the neutral sprite's colours. An editable word table names the face parts per expression (wide eyes, gritted teeth, eyes closed); methods `reference` (default), `inpaint` and `flowedit`; optional face mask, threshold, head fraction (auto for portraits), palette snap and per-expression rerolls. Outputs the frames, their transparency, a sheet, the face mask and the prompts. Best with the [Portrait LoRA](https://huggingface.co/ThalisAI/solstice-portrait-lora) at 1.0; on full-body sprites only neutral, angry, surprised and eyes closed read. PyTorch only. Example workflow **Expression sheet** (`expression-sheet`).
- **Pixel Art NPC Crowd**: a crowd of distinct adult townsfolk from one theme (presets market town, harbour town, castle, desert caravan, or `profession: outfit | prop; prop` lines). Each prompt comes from an attribute grammar: gender, age, build, skin tone (by colour; the default list says "light brown skin" because "olive skin" draws green on d62-1211), hair, beard, garment and colour, accessory and prop, each shuffled independently of the profession, every NPC clothed; the lists are editable widgets. The node draws `count` × `oversample` (2) NPCs, drops cut-off sprites, stray pixels, legless busts and near-duplicates (SigLIP image distance when the model is cached, else silhouette + colour overlap) and keeps the most distinct by farthest-point. Outputs the sprites, prompts, names (`baker_03`), a JSON manifest (attributes, seed, prompt; the rejected with reasons) and the rejected sprites. Optional palette lock; `skin_ramp` (off by default) adds the skin colours a palette lacks, for palettes reduced from images that would turn light skin yellow. Example workflow **NPC crowd** (`npc-crowd`).

### New options

- **Palette lock options** on Pixel Art Palette: the Endesga 32 preset; `schedule` (ramp, flat), `match` (auto, colour, tone: Game Boy and two-colour palettes matched by lightness range), `sprite_colors` (keep each sprite's most used entries), `outline` (dark pixels black) and `dither` (ordered dithering for snap and Palette Snap); mode `scheme` (hues turned toward 2-4 colours, no exact palette).
- **Pixel Art Recolour** `skip_grey` (default off): sprites with no coloured pixels pass through unchanged instead of stopping a batch.
- **fp8 text encoders:** the Text Encoder Loader lists `Solstice T5Gemma-2b fp8`, `Solstice Prism 60M fp8` and `Solstice Prism 140M fp8`, pre-quantised `model_fp8.safetensors` files that download from pinned revisions with `allow_download` and load directly on CUDA or the CPU (T5Gemma-2b: 2.62 GB, ungated, 2.44 GB of GPU memory). Local folders with a `model_fp8.safetensors` load the same way.
- **Game-jam kit:** `npcs: N` in a theme adds an NPC crowd as the asset pack's `npcs` group (`npc_theme:` preset or `npc_professions:` lines); Pixel Art Game Jam Theme has new `npc_theme` and `npc_count` outputs, and `scripts/game_jam_kit.py` adds the crowd and its Asset Pack Add (with the kit's palette lock when set).

### Examples

- Example workflow **LoRA strength** (`lora-gold`): one prompt and seed with no LoRA and with the Gold LoRA at strength 0.5 and 1.0.
- New example workflows: Idle animation, Walk cycle, Turnaround, Equipment swap, Doodle to sprite, Enemy tiers, Game-jam kit, Expression sheet and NPC crowd (see above).
- The Edit with the Gradients LoRA, Doodle to sprite and NPC crowd example images are redrawn from their workflows, so each shipped image is what its workflow draws now. The tileset examples note that they want the Regular model (Turbo draws mushy cobblestones).

### Changed

- **Pixel Art Idle Animation** on Guidance and Turbo models: the blink's FlowEdit runs at guidance 8 (or the node's guidance when higher), and eyes it leaves open are closed by hand, so Turbo 20-, 10- and 5-step close the eyes far more often (Turbo 2-step stays weak). New optional inputs `blink_guidance` (0 = auto) and `blink_check` (auto / on / off). Regular-model output is unchanged at the defaults.
- Pixel Art Palette's `t_max` defaults to 0.5 with a ramped pull (was 0.3 at full strength), from the palette-lock comparison on 16 prompts x 5 palettes: cleaner fills, the prompt's colours kept. Saved workflows keep their own `t_max`; the new `schedule` input defaults to ramp for them too, so they get a weaker pull at the same `t_max`.
- Turbo notes: Edit (FlowEdit, SDEdit, RF-Inversion), equipment nodes, Image To Sprite Grid, Idle Animation and Turnaround were checked on d62-1211 Turbo 20/10/5/2-step against the Regular model. They work with the Regular settings except SDEdit `strength` +0.15 (Turbo 0.85 = Regular 0.7), RF-Inversion `eta_steps` 1 on 5-step and FlowEdit on 2-step, a weaker blink (`blink_strength` 1.0, guidance 8 on 5-step and up), and rougher 2-step results (Turnaround on 2-step is about same-seed-only). Documentation and two tooltips only; no behaviour change.
- Edit with the Gradients LoRA uses d62-1211 and the d62-1211 Gradients LoRA, at strength 0.8 (was l62-1204 at 0.6).
- Pixel Art Item Set Sampler's description and docs point turnarounds to Pixel Art Turnaround.
- The README's LoRA table lists Spectral, Cyberpunk, Watercolour and Alien Vines; the **LoRA** example's prompt names the apple's colour, which Spectral overrides.
- docs: the T5Gemma-2b encoder takes about 4.9 GB of GPU memory in bf16 and 2.4 GB in fp8 (measured); NOTICE and docstrings no longer name internal tools.

### Fixed

- **Samplers' `shift` in saved workflows:** 0.2.0 added `shift` to Pixel Art Sampler, Grid Sampler and Tileset Sampler between `scheduler` and `cuda_graph`, so canvases saved with 0.1.x loaded their `cuda_graph` flag into `shift` (and later values one slot early) and ComfyUI rejected the prompt. A small frontend migration (`web/migrate.js`) now inserts the default `shift` (1.0) when such a workflow loads.
- 15 example canvases (and the workflows embedded in their example PNGs) were saved without `shift` and were rejected when queued from the UI; they now include it, and a test keeps every canvas's widgets in step with the node inputs and every example PNG's embedded workflow equal to its canvas JSON.
- `weight_dtype` fp8 rounds each row's scale to bf16 before quantising, so the stored scale dequantises exactly.

## [0.2.1] - 2026-12-13

### Changed

- The registry package leaves out development files (`.comfyignore`): CI workflows, `scripts/`, `tests/`, `verification/` and the registry art. The nodes and example workflows are unchanged.

## [0.2.0] - 2026-12-13

### Added

- Solstice 62M d62-1211: six Safetensors checkpoints and 24 ONNX exports, including Turbo 2-step. New model nodes default to d62-1211 Turbo 20-step; existing workflows keep their release.

- **`shift`** input on Pixel Art Sampler (default 1.0): the rectified-flow timestep shift, the same curve as ComfyUI's ModelSamplingSD3 / AuraFlow (`t' = shift·t / (1 + (shift−1)·t)`; Flux's curve with `shift = exp(mu)`). It shifts the `pixel_art_uniform` grid, and on a ComfyUI scheduler it is set on the flow model sampling first, as ModelSamplingSD3 does. 1 is the grid every release was trained and verified on.

- Sampler guides, chained into a new optional `guides` input of Pixel Art Sampler and Item Set Sampler:
  - **Pixel Art Structure Guide**: pulls the sprite into a silhouette (a mask, a closed outline drawing filled into a silhouette, or a preset: circle, shield, tall bar, wide bar) and optionally a whole-canvas colour layout, strength 1 down to `t_end` 0.2 by default.
  - **Pixel Art Symmetry Guide**: mirror-symmetric front views (strength 1 on t 0.5 to 1; 0.5 or off for characters holding things).
  - **Pixel Art Autoguidance** (opt-in, Regular model only): guidance from a weaker version of the same model (an early checkpoint, or the same model with its looped core run once); acts at high noise and can drift on rare prompts.
- **Pixel Art Item Set Sampler**: one sprite per prompt line from the same seed, sharing attention with the first item, so a set (iron, gold, wooden sword) keeps one design. Turnarounds are not supported.
- **Pixel Art Reranker**: best-of-N scoring of a sprite batch by structure metrics, the model's own denoising loss and SigLIP image-text match (skipped when SigLIP is not available), with top-k, the whole batch ranked and a score report.
- `flowedit` mode for **Pixel Art Edit** (`n_max` 0.8, `n_avg` 2): edits by the difference between the new and the original prompt with no inversion; works on the Regular and Turbo models.
- **Pixel Art Recolour**: OKLab hue rotation of one colour cluster (picked colour, k-th most common colour or dominant hue), lightness kept, every other pixel unchanged.
- **Pixel Art Atlas** and **Atlas Split**: pack a batch into a padded sprite sheet with frame JSON, and cut it back exactly.
- `batch_size` on Pixel Art Sampler: sprite i is drawn from seed + i.
- Example workflow: shape first (Structure + Symmetry guides, 32 Turbo 10-step sprites, Reranker top 4).

### Changed

- Pinned upstream revisions bumped: Solstice 62M to `3a45a73` (same weights and code, cleaned file metadata), Solstice Prism 60M to `c1ad992` and Prism 140M to `e8585ad` (Prism v2: new weights and ONNX files, 57,785 table rows). A Prism folder that is already complete is not downloaded again: delete it to get v2.
- The example workflows use d62-1211 and its LoRAs (Spectral from [its own repository](https://huggingface.co/ThalisAI/solstice-spectral-lora), which replaces Ghost, the Tileset LoRA's d62-1211 release). Edit with the Gradients LoRA stays on l62-1204, since the Gradients LoRA has no d62-1211 version yet. The tileset examples draw "grey cobblestones" on "green moss", which shows off the d62-1211 adapter better than grass. Every example image is redrawn on CUDA, and the record of the run is in `verification/comfy-cuda-d62.txt`.
- The README gives ONNX Runtime 1.18 as the minimum: the ONNX exports are IR version 10.

### Fixed

- Grid and Tileset samplers accept the Sampler's new optional inputs (`shift`, `batch_size`, `guides`), which saved workflows send. `shift` applies to the grid and to tileset sheet mode; plain and compose modes, `batch_size` above 1 and connected guides give a clear error. A new test checks that every node's declared inputs are parameters of its function.

## [0.1.1] - 2026-12-11

### Changed

- Registry metadata: icon, banner, description, links, license, changelog.
- Example workflows moved from `examples/` to `example_workflows/`, so every example shows in ComfyUI's Templates browser with a thumbnail; API-format prompts are in `example_workflows/api/`.

## [0.1.0] - 2026-12-11

First tagged release.

### Added

- Solstice, Nyx and ONNX nodes: Pixel Art Model (cascading picker with download on first use, SHA-256 checked, pinned revisions), Pixel Art Text Encoder Loader and Text Encode, and Pixel Art Sampler for native 32x32 RGBA sprites without a VAE or KSampler. Solstice l62-1204 (looped core, default), r80-1202 and s80-1201 releases, Regular, Guidance 40-step and Turbo 5/10/20-step models, native safetensors and ONNX (fp32, bf16, bf16w, int8_dynamic), and Nyx Image 36M.
- Solstice Prism 60M and 140M text encoders as drop-in replacements for T5Gemma-2b, and an fp8 weight option for the text encoders.
- Sampler options: every ComfyUI sampler and scheduler, `core_loops`, `cuda_graph`, previews, seed controls, and a node-cache entry that keeps the loaded generator between runs.
- Pixel Art LoRA node: stackable, non-mutating LoRAs for native Solstice and Nyx, with strict shape checks and an example workflow.
- Pixel Art Tileset Sampler: 16 Wang tiles from two material names with the Solstice Tileset LoRA, in sheet (seamless, MultiDiffusion style), compose and plain modes that match the release `generate.py --tileset` output for the same seed.
- Pixel Art Region Grid Sampler: one prompt per 32 px cell, joined by seam windows on blended cell prompts; examples for a jungle clump, a seasons village and a tall figure.
- Pixel Art Outpaint: extends a sprite onto a larger canvas with a prompt per new side, keeping the original pixels.
- Pixel Art Edit: RF-Inversion and SDEdit edits of an existing sprite with a new prompt; examples: knight with a red cape, sword with a Gradients LoRA blade.
- Pixel Art Prompt Blend: interpolates prompts across a batch of frames, with an optional middle prompt; the sampler draws a blended batch from one seed's noise.
- Pixel Art Palette, Palette Snap and Lospec Palette: presets (PICO-8, NES, Game Boy), hex lists and reference-image palettes (most common, median cut, k-means, octree; bit depth, merge, minimum share, darkest colour kept), OKLab guidance and snapping in the Sampler, Region Grid Sampler and Outpaint, swatches for Preview Image, and Lospec palettes fetched once and cached.
- Experimental sprite cleanup nodes: Grid Downsample, Outline-Aware Box Downsample, Sprite Border Repair, Connected Corner Chroma Key and Sprite Silhouette Masks.
- Example workflows (canvas and API JSON, PNG with embedded graph) for every node group, with measured VRAM; weight-free CPU test suite with GitHub and Forgejo CI against a pinned ComfyUI revision; `pyproject.toml` with the package version and Comfy registry metadata (publisher `thalisai`), and a tag-triggered workflow that tests and publishes to the Comfy registry.

### Changed

- Decoder loops: the Solstice model supports the looped 16x16 decoder (`dec_loops`) used by d62-1211 releases, alongside the looped core of l62.
- Tileset examples redrawn (cobblestones on grass) and shown with all 16 tiles.
- Default model is l62-1204 Turbo 20-step; model types are ordered by step count.
