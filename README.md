<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Pixel Art Nodes for ComfyUI

[![Get the Solstice 62M model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Solstice%2062M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)
[![Get the Solstice Prism 60M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%2060M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b)
[![Get the Solstice Prism 140M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%20140M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b)
[![Get the Solstice Tileset LoRA on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Tileset%20LoRA-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-tileset-lora)
[![Browse all LoRAs for Solstice 62M on Hugging Face](https://img.shields.io/badge/Hugging%20Face-All%20LoRAs-FFD21E?logo=huggingface)](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)
[![Try the Solstice WebGPU demo on Hugging Face Spaces](https://img.shields.io/badge/Spaces-Try%20WebGPU%20demo-579ACA?logo=huggingface)](https://huggingface.co/spaces/ThalisAI/solstice-62m-webgpu)

Generate native 32×32 transparent pixel-art sprites in ComfyUI with [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) or [Nyx Image 36M](https://huggingface.co/Bhoidy/nyx-image-36m). No VAE or KSampler is needed. The pack downloads the models for you, loads LoRAs, draws 16-tile terrain sets and includes sprite cleanup nodes.

Solstice runs in 1 to 2 GB of GPU memory with a Solstice Prism text encoder, and its LoRAs can be trained on a 4 GB card ([4 GB cards](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#4-gb-cards)).

## Install

- **ComfyUI Manager:** search for **Pixel Art Nodes** (publisher `thalisai`) and install it. The pack is listed in the [Comfy registry](https://registry.comfy.org) as `comfyui-pixel-art-nodes`.
- **comfy-cli:** run `comfy node install comfyui-pixel-art-nodes`.
- **By hand:** clone this repo into `ComfyUI/custom_nodes/comfyui-pixel-art-nodes`. Then, using **ComfyUI's Python**, run `python -m pip install -r requirements.txt`:

  ```sh
  cd ComfyUI/custom_nodes
  git clone https://github.com/thalismind/comfyui-pixel-art-nodes
  cd comfyui-pixel-art-nodes
  python -m pip install -r requirements.txt
  ```

For ONNX, also install **one** of `onnxruntime` (CPU) or `onnxruntime-gpu` (NVIDIA CUDA), version 1.18 or newer (the exports are ONNX IR version 10). The `onnxruntime-gpu` build must match the CUDA version of ComfyUI's PyTorch: for example, `onnxruntime-gpu` 1.32 needs CUDA 13, and with a CUDA 12.8 PyTorch `onnxruntime-gpu==1.23.2` works. Restart ComfyUI.

## Example workflows

With the pack installed, every example is in ComfyUI's Templates browser (Templates, then Extensions, then comfyui-pixel-art-nodes). Or download an example PNG and drag it onto the ComfyUI canvas to load its workflow. These are the verified outputs enlarged with nearest-neighbor sampling (sprites 8×; tilesets 3×, the seamless sheet on the left and the 16 tiles, 0 to 15, on the right; larger canvases and frame strips 4×); each PNG embeds its canvas graph and API prompt. The Solstice examples use the Solstice Prism 60M text encoder (version 3), which is ungated and downloads on first use, so they need no Hugging Face login, except Equipment swap, Turnaround, Walk cycle and Sprite composite, which use T5Gemma-2b (`Solstice (HF cache)`): accept Google's terms for [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2) on Hugging Face and log in first. The Solstice, Prism, ONNX and Shape first examples use Solstice 62M 1.0 (d62-1224) and are 1.0 renders; the other Solstice examples use d62-1211, which their LoRAs and settings were made for.

| Solstice native | Solstice native, Prism 60M encoder | Solstice ONNX | Nyx native |
|:---:|:---:|:---:|:---:|
| [![Solstice native: golden crown sprite with embedded workflow](example_workflows/solstice.png)](example_workflows/solstice.png) | [![Solstice native with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](example_workflows/prism.png)](example_workflows/prism.png) | [![Solstice ONNX: golden crown sprite with embedded workflow](example_workflows/onnx.png)](example_workflows/onnx.png) | [![Nyx native: golden crown sprite with embedded workflow](example_workflows/nyx.png)](example_workflows/nyx.png) |
| **VRAM: 1 GB** | **VRAM: 1 GB** | **VRAM: 1 GB** | **VRAM: 1 GB** |

| LoRA | LoRA strength: none, 0.5, 1.0 | Tileset, sheet mode | Tileset, compose mode |
|:---:|:---:|:---:|:---:|
| [![Solstice Regular with the Spectral LoRA: a spectral apple sprite with embedded workflow](example_workflows/lora.png)](example_workflows/lora.png) | [![Gold LoRA strength: one red mushroom drawn with no LoRA, then with the Gold LoRA at strength 0.5 and 1.0, with embedded workflow](example_workflows/lora-gold.png)](example_workflows/lora-gold.png) | [![Tileset sheet mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](example_workflows/tileset.png)](example_workflows/tileset.png) | [![Tileset compose mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](example_workflows/tileset-compose.png)](example_workflows/tileset-compose.png) |

- **Solstice, Prism, ONNX, Nyx:** one golden crown from each model family, weight format and text encoder, with the workflow's measured peak VRAM. Details: [example_workflows/README.md#basic-sprites](example_workflows/README.md#basic-sprites)
- **LoRA:** the d62-1211 Regular model with the [Spectral LoRA](https://huggingface.co/ThalisAI/solstice-spectral-lora) (trigger `spectral style`). Details: [example_workflows/README.md#lora](example_workflows/README.md#lora)
- **LoRA strength:** one prompt and seed drawn three times: without a LoRA, and with the [Gold LoRA](https://huggingface.co/ThalisAI/solstice-gold-lora) (trigger `solid gold`) at strength 0.5 and 1.0. Details: [example_workflows/README.md#lora-strength](example_workflows/README.md#lora-strength)
- **Tileset:** the **Pixel Art Tileset Sampler** draws 16 terrain tiles from two material names, with the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora), in sheet, compose or plain mode. Use the Regular model for tilesets: on Turbo the cobblestones come out mushy. Details: [example_workflows/README.md#tileset](example_workflows/README.md#tileset)

| Region grid, jungle trees | Region grid, seasons village | Region grid, tall figure | Outpaint | Prompt blend |
|:---:|:---:|:---:|:---:|:---:|
| [![Region Grid Sampler: a 64x64 clump of jungle trees, crown cells over trunk cells, with embedded workflow](example_workflows/jungle-trees.png)](example_workflows/jungle-trees.png) | [![Region Grid Sampler: a 64x64 village of stone cottages, flowers top left, green bushes top right, orange leaves bottom left, snow bottom right, with embedded workflow](example_workflows/seasons-village.png)](example_workflows/seasons-village.png) | [![Region Grid Sampler: a 32x64 knight in steel plate armour, head and torso cell over a legs cell, with embedded workflow](example_workflows/knight-tall.png)](example_workflows/knight-tall.png) | [![Outpaint: a 32x32 stone cottage extended to 96x32 with a green tree on each side, with embedded workflow](example_workflows/outpaint-cottage.png)](example_workflows/outpaint-cottage.png) | [![Prompt Blend: eight frames of one tree from summer leaves through orange autumn leaves to bare snowy branches, with embedded workflow](example_workflows/seasons-gradient.png)](example_workflows/seasons-gradient.png) |

- **Region grid:** the **Pixel Art Region Grid Sampler** draws a canvas of 32×32 cells, each with its own prompt, as one connected piece. Details: [example_workflows/README.md#region-grid](example_workflows/README.md#region-grid)
- **Outpaint:** **Pixel Art Outpaint** puts a sprite on a larger canvas and draws the new area around it, leaving the sprite's pixels unchanged. Details: [example_workflows/README.md#outpaint](example_workflows/README.md#outpaint)
- **Prompt blend:** **Pixel Art Prompt Blend** interpolates two prompts over a row of frames drawn from one seed's noise, so the layout stays while the prompt changes. Details: [example_workflows/README.md#prompt-blend](example_workflows/README.md#prompt-blend)

| Palette: none, PICO-8, Game Boy, from a reference image | Edit: before, after | Edit with the Gradients LoRA: before, after |
|:---:|:---:|:---:|
| [![Pixel Art Palette: one treasure chest drawn four times from the same seed, with no palette, the PICO-8 palette, the Game Boy palette and the colours of a reference image, with embedded workflow](example_workflows/palette.png)](example_workflows/palette.png) | [![Pixel Art Edit: a knight in blue armour, then the same knight with a red cape, with embedded workflow](example_workflows/edit.png)](example_workflows/edit.png) | [![Pixel Art Edit with the Gradients LoRA: a steel sword, then the same sword with a banded red to yellow blade, with embedded workflow](example_workflows/edit-gradients.png)](example_workflows/edit-gradients.png) |

- **Palette:** **Pixel Art Palette** makes a palette from a preset, a `#rrggbb` list or a reference image, and guides or snaps the samplers to it. Lospec palettes by name: install [Pixel Art Lospec Palettes](https://github.com/thalismind/comfyui-pixel-art-lospec) (a separate pack, because it fetches from lospec.com) and connect its `hex` to `custom_hex`. Details: [example_workflows/README.md#palette](example_workflows/README.md#palette)
- **Edit:** **Pixel Art Edit** redraws an existing 32×32 sprite with a new prompt; what the prompt does not change stays almost pixel for pixel. The second example edits with the [Gradients LoRA](https://huggingface.co/ThalisAI/solstice-gradients-lora). Details: [example_workflows/README.md#edit](example_workflows/README.md#edit)

| Shape first: top 4 of 32 | Equipment swap and extraction |
|:---:|:---:|
| [![Shape first: four round wooden shields with iron rims, front view, the best 4 of 32 drawn into a circle silhouette with symmetry and reranked, with embedded workflow](example_workflows/shape-first.png)](example_workflows/shape-first.png) | [![Equipment swap: a knight with a sword; the same knight with a battle axe; his helmet alone; the knight bareheaded; the helmet layered back on, with embedded workflow](example_workflows/equipment-swap.png)](example_workflows/equipment-swap.png) |

- **Shape first:** **Pixel Art Structure Guide** (a circle silhouette) and **Symmetry Guide** steer 32 sprites from Turbo 8-step, and **Pixel Art Reranker** keeps the best 4: round wooden shields with iron rims. Details: [example_workflows/README.md#shape-first](example_workflows/README.md#shape-first)
- **Equipment swap:** **Pixel Art Item Mask** finds an item from a changed caption, **Pixel Art Inpaint** redraws only those pixels (a sword becomes a battle axe, the rest of the knight unchanged), **Pixel Art Item Extract** lifts the helmet off as its own sprite and **Pixel Art Paper Doll** layers it back on the bareheaded knight. Recolours and weapon swaps are reliable; headgear swaps are weak, held weapons cannot be removed and worn clothing is never removed. Details: [example_workflows/README.md#equipment-swap](example_workflows/README.md#equipment-swap)

| Idle animation: frames | Idle animation: GIF |
|:---:|:---:|
| [![Pixel Art Idle Animation: a black cat sitting, four frames: the base twice, the upper body 1 px lower, then the same with one eye closed, with embedded workflow](example_workflows/idle-animation.png)](example_workflows/idle-animation.png) | ![Pixel Art Idle Animation: the black cat loop as an animated GIF at 6 fps](example_workflows/idle-animation.gif) |

- **Idle animation:** **Pixel Art Idle Animation** turns one sprite into a 4-frame idle loop (breathing and a blink, a bob, a flickering flame, a bubbling potion or a swaying plant) that keeps the sprite's pixels and colours, and **Pixel Art Save GIF** writes it as a transparent GIF. Details: [example_workflows/README.md#idle-animation](example_workflows/README.md#idle-animation)

| Walk cycle: frames | Walk cycle: GIF |
|:---:|:---:|
| [![Pixel Art Walk Cycle: a small grey robot walking to the right, four frames: legs apart, legs together with the body 1 px up, legs apart with the other leg in front, legs together, with embedded workflow](example_workflows/walk-cycle.png)](example_workflows/walk-cycle.png) | ![Pixel Art Walk Cycle: the robot's walk as an animated GIF at 8 fps](example_workflows/walk-cycle.gif) |

- **Walk cycle:** **Pixel Art Walk Cycle** turns one sprite (or a prompt) into a 4, 6 or 8 frame walk: side view strides with a body bob, the front and back views' step, or a slime's hop. Everything above the hips keeps its pixels; only the legs are redrawn lightly. Details: [example_workflows/README.md#walk-cycle](example_workflows/README.md#walk-cycle)

| Doodle to sprite: grid, sprite |
|:---:|
| [![Doodle to sprite: a marker doodle of a red mushroom on the 32x32 grid, then the sprite drawn from it with the Doodle LoRA, with embedded workflow](example_workflows/doodle-to-sprite.png)](example_workflows/doodle-to-sprite.png) |

- **Doodle to sprite:** **Pixel Art Image To Sprite Grid** puts a doodle or a cut-out picture on the 32×32 grid, and **Pixel Art Edit** (`sdedit`, strength 0.7) redraws it as a clean sprite with the [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) at 0.6, keeping its shape, pose and colours. Details: [example_workflows/README.md#doodle-to-sprite](example_workflows/README.md#doodle-to-sprite)

| Turnaround: front, left, right, back, three-quarter |
|:---:|
| [![Pixel Art Turnaround: a knight in silver armour with a red cape and a sword, drawn from the front, both sides, the back (red cape, plumed helmet) and three-quarter, with embedded workflow](example_workflows/turnaround.png)](example_workflows/turnaround.png) |

- **Turnaround:** **Pixel Art Turnaround** draws one character in front, side, back and three-quarter views from the same seed, with reference attention to the front sprite late in sampling so every view keeps its colours and details; the left side is the mirrored right side. PyTorch only. Details: [example_workflows/README.md#turnaround](example_workflows/README.md#turnaround)

| Expression sheet: neutral, happy, sad, angry, surprised, scared, laughing, sleepy |
|:---:|
| [![Pixel Art Expression Sheet: a red-haired woman's portrait in eight expressions, neutral, happy, sad, angry with furrowed brows, surprised, scared, laughing with closed eyes and sleepy, hair and dress identical in every cell, with embedded workflow](example_workflows/expression-sheet.png)](example_workflows/expression-sheet.png) |

- **Expression sheet:** **Pixel Art Expression Sheet** draws one character in eight facial expressions with the [Portrait LoRA](https://huggingface.co/ThalisAI/solstice-portrait-lora): each expression is drawn from the same seed with reference attention to the neutral sprite and pasted inside a face mask the model finds, so the hair, outfit and colours stay pixel for pixel. Details: [example_workflows/README.md#expression-sheet](example_workflows/README.md#expression-sheet)

| Enemy tiers: green, blue, red, purple, gold, with flames |
|:---:|
| [![Pixel Art Enemy Tiers: a green slime with a crown in green, blue, red, purple and gold tiers, each with flames around it, with embedded workflow](example_workflows/enemy-tiers.png)](example_workflows/enemy-tiers.png) |

- **Enemy tiers:** **Pixel Art Enemy Tiers** recolours one monster into colour tiers (green / blue / red / purple / gold, or normal / elite / boss) by turning its main hue in OKLab: the shape, outline, eyes and accents stay exactly as drawn. An effect (aura, flames, frost, poison, shadow) can be drawn around it, and with a model the ring around the body is redrawn so the effect looks drawn rather than stamped. Details: [example_workflows/README.md#enemy-tiers](example_workflows/README.md#enemy-tiers)

| Game-jam kit: one theme, one asset pack |
|:---:|
| [![Game-jam kit: a haunted forest set, a ranger in four views, a torch, four enemies, ten items, the enemies as purple tier 2 and gold tier 3, a panel and a frame 9-patch, and a row of grass and dirt tiles, with embedded workflow](example_workflows/game-jam-kit.png)](example_workflows/game-jam-kit.png) |

- **Game-jam kit:** **Pixel Art Game Jam Theme** turns a short theme into every prompt of a coherent set: a hero turnaround and idle loop, 3-4 enemies with idle loops and Enemy Tiers loops, 8-12 items with inventory slots, a torch loop, a terrain tileset and UI 9-patches. **Pixel Art Asset Pack Export** writes them as one atlas PNG and a manifest JSON; [scripts/game_jam_kit.py](scripts/game_jam_kit.py) runs the same graph headless from a theme file, and a small [playable demo](example_workflows/game-jam-kit/demo/) (static HTML and JS) loads two generated sets. Details: [example_workflows/README.md#game-jam-kit](example_workflows/README.md#game-jam-kit)

| 64 px head: 32 px sprite, 64 px sprite |
|:---:|
| [![Pixel Art Head Sampler: a red potion bottle with a cork, the 32x32 sprite and the 64x64 sprite the 64 px head redrew from it, with embedded workflow](example_workflows/head64.png)](example_workflows/head64.png) |

- **64 px head:** **Pixel Art Head Loader** attaches the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) to the d62-1211 Regular model, and **Pixel Art Head Sampler** draws the 32 px sprite and redraws it at 64×64 with the same design and new 64 px texture, or upscales your own 32 px sprites. LoRAs work under the head. The 16 px and 64 px heads have not been retrained for 1.0 (d62-1224) yet, so they work with the d62-1211 beta Regular model only. Details: [example_workflows/README.md#64-px-head](example_workflows/README.md#64-px-head)

| Sprite on a background: sprite, background, composite, cohesive |
|:---:|
| [![Pixel Art Sprite Composite: a red fox sprite, a snowy hill with pine trees drawn with the Snowy Landscape LoRA, the fox pasted on the hill, then the same scene after a light img2img pass that redrew the snow and trees around the unchanged fox, with embedded workflow](example_workflows/sprite-composite.png)](example_workflows/sprite-composite.png) |

- **Sprite on a background:** **Pixel Art Sprite Composite** pastes a sprite on a background pixel for pixel (centred, standing on the bottom row or where it was drawn, with offsets and a whole-number scale), and **Pixel Art Inpaint** at strength 0.35 redraws the scene lightly so the two look like one picture: the whole tile, everything but the sprite (the sprite stays pixel for pixel) or only a ring around its edge. The background here comes from the [Snowy Landscape LoRA](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora); any picture works. Details: [example_workflows/README.md#sprite-on-a-background](example_workflows/README.md#sprite-on-a-background)

| 16 px head (experimental): 32 px sprite from the same noise, 16 px sprite |
|:---:|
| [![Pixel Art 16 px Head Sampler: a red potion bottle with a cork, the base model's 32x32 sprite from the same starting noise and the native 16x16 sprite the 16 px head drew, with embedded workflow](example_workflows/head16.png)](example_workflows/head16.png) |

- **16 px head (experimental):** the same **Pixel Art Head Loader** attaches the experimental [16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16-experimental), and **Pixel Art 16 px Head Sampler (experimental)** draws native 16×16 sprites from the prompt, with binary transparency, a 1 px outline and a colour merge. LoRAs work under the head. The 16 px and 64 px heads have not been retrained for 1.0 (d62-1224) yet, so they work with the d62-1211 beta Regular model only. Details: [example_workflows/README.md#16-px-head](example_workflows/README.md#16-px-head)

| NPC crowd: 48 townsfolk from one theme |
|:---:|
| [![Pixel Art NPC Crowd: 48 different market-town NPCs in one drawing style, bakers, guards, farmers, scholars, nobles and more, of every build, age and skin tone, each holding a prop, with embedded workflow](example_workflows/npc-crowd.png)](example_workflows/npc-crowd.png) |

- **NPC crowd:** **Pixel Art NPC Crowd** turns a theme (a preset such as market town, or `profession: outfit | props` lines) into a crowd of distinct adult townsfolk: each prompt shuffles gender, age, build, skin tone, hair, garment colour and accessory independently of the profession, the node draws twice the count, drops cut-off sprites, legless busts and near-duplicates, and keeps the most different. Outputs the sprites, their names (`baker_03`) and a JSON manifest of every NPC's attributes and seed; `npcs: N` adds a crowd to the game-jam kit. Details: [example_workflows/README.md#npc-crowd](example_workflows/README.md#npc-crowd)

VRAM is each workflow's measured peak GPU memory as shipped, rounded up to the next GB; how to lower it: [example_workflows/README.md#vram](example_workflows/README.md#vram). Canvas JSON and API-format prompts for every example: [example_workflows/README.md#canvas-and-api-json](example_workflows/README.md#canvas-and-api-json).

## Setup

1. **Install** the pack as [above](#install) and restart ComfyUI.
2. **Pick a model in Pixel Art Model:** family → release → weight format → model type, **Regular**, **Guidance** or **Turbo** (see [Regular and Turbo models](#regular-and-turbo-models)). New nodes start on **d62-1224 Turbo 20-step** (Safetensors), from Solstice 62M 1.0. Saved workflows keep their selected release, and d62-1211 (beta) stays in the menu for them. No weights are bundled. Each option is marked ✓ (downloaded) or ⬇ (not downloaded yet), and a ⬇ file downloads into `ComfyUI/models/pixel_art/` the first time a workflow runs it.
3. **Load a text encoder:** **Pixel Art Text Encoder Loader → CLIP → Pixel Art Text Encode**, which also takes the model. Solstice needs a small **Solstice Prism** encoder (the default, Solstice Prism 60M, is ungated and downloads on first use) or T5Gemma-2b (gated: accept its terms on Hugging Face and log in first); Nyx needs SigLIP (see [Text encoders](#text-encoders)). For Prism, pick `Solstice Prism 60M` or `Solstice Prism 140M` as the loader's `encoder` and turn on `allow_download` the first time.
4. **Sample.** Connect the model and the conditioning to **Pixel Art Sampler**, and the sampler to **Pixel Art Save Image** (or ComfyUI's **Save Image**, without the [A1111 metadata](#png-metadata)). The defaults (`steps=0`, `solver=checkpoint`, `scheduler=pixel_art_uniform`, `guidance=4`) use the settings each checkpoint was trained with.
5. **Add LoRAs** with **Pixel Art LoRA** right after **Pixel Art Model**. Files go in `ComfyUI/models/loras/`; put the LoRA's trigger in the prompt.

### Models and downloads

- **Downloads** go through `huggingface_hub` from the pinned Hugging Face revision, keep their release path under `models/pixel_art/`, show progress on the node and are checked against the Hub's size and SHA-256 before use. Files that are already there are used without a network call. `HF_TOKEN`, `HF_ENDPOINT`, `HF_HOME` and `HF_HUB_OFFLINE` work as in other Hugging Face tools. The Hub library keeps its bookkeeping in a `.cache/huggingface` folder beside the files; an interrupted or failed download stays there as an `.incomplete` file and resumes on the next run, and Interrupt cancels a download in progress (byte progress and Interrupt during a transfer need `huggingface_hub` 1.1 or later).
- **To install by hand,** copy the `pytorch/...` or `onnx/...` file from [Solstice](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) into `ComfyUI/models/pixel_art/`, keeping its relative path. For [Nyx](https://huggingface.co/Bhoidy/nyx-image-36m), put `nyx-image-36m.safetensors` there.

### PNG metadata

**Pixel Art Save Image** and **Pixel Art Preview Image** save PNGs like ComfyUI's Save Image and Preview Image, with ComfyUI's own `prompt` and `workflow` chunks, and add an A1111-style `parameters` text chunk beside them, in the same layout as the Solstice 62M command line (`generate.py`). A1111 and Forge show it in PNG Info, and Civitai reads it to link an uploaded image to its model and LoRA files:

```
golden crown with rubies <lora:spectral:0.8>
Steps: 20, Sampler: Euler, CFG scale: 4.0, Seed: 42, Size: 32x32, Model hash: 0123456789, Model: d62-1224-student-20-step, Lora hashes: "spectral: 0123456789", Text encoder: prism-60m, Version: solstice-62m d62-1224
```

- The settings are traced from the workflow: the nearest Pixel Art sampler upstream of the saved images (its seed, steps, solver and guidance; `steps=0` and `solver=checkpoint` are written as the checkpoint's own settings, e.g. 30 Heun for Regular, N Euler for Turbo N-step), its prompt and text encoder, and its model chain (Pixel Art Model and any Pixel Art LoRA nodes). Sprite i of a `batch_size` batch gets seed + i. Images with no Pixel Art sampler upstream are saved without the chunk.
- `Model hash` and `Lora hashes` are AutoV2 hashes (the first 10 hex characters of the file's SHA-256, the short hash A1111 and Civitai use). A model's first save reads the whole file once; hashes are cached in ComfyUI's user folder by path, size and modification time. Positive LoRA strengths are also written as `<lora:name:strength>` tags on the prompt line.
- Only file names go into the text (the release folder and file name for models, e.g. `d62-1224-teacher`), never paths, user names or hosts.
- Turn it off with the node's `a1111_metadata` switch. ComfyUI's `--disable-metadata` turns off all PNG metadata, as for Save Image.

Loader and sampler options, formats, LoRA files and the cleanup nodes are described in [docs/nodes.md](docs/nodes.md).

## LoRAs

A growing set of LoRAs is published for Solstice d62-1211: styles and materials, characters, holiday LoRAs, tools (Doodle, Portrait, Tileset) and sliders, each in its own repository. Download a LoRA's `.safetensors` file into `ComfyUI/models/loras/`, add **Pixel Art LoRA** right after **Pixel Art Model**, and put the trigger at the start of the prompt. A few to start with:

| LoRA | File | Trigger | What it does |
|---|---|---|---|
| [Gold](https://huggingface.co/ThalisAI/solstice-gold-lora) | `gold.safetensors` | `solid gold` | draws the sprite in gold, whatever colours the prompt names; strength 0.25 to 1.0 works as a slider |
| [Ice](https://huggingface.co/ThalisAI/solstice-ice-lora) | `ice.safetensors` | `made of ice` | the same for pale blue ice |
| [Rarity](https://huggingface.co/ThalisAI/solstice-rarity-lora) | `rarity.safetensors` | `common rarity glow`, `rare rarity glow`, `epic rarity glow` or `legendary rarity glow` | item rarity glows, four tiers in one LoRA |
| [Tarot](https://huggingface.co/ThalisAI/solstice-tarot-lora) | `tarot.safetensors` | `tarot card` | the subject on a framed tarot card |
| [White Outline](https://huggingface.co/ThalisAI/solstice-white-outline-lora) | `white-outline.safetensors` | `white outline` | a clean white border around the sprite, like a sticker |
| [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora) | `spectral.safetensors` | `spectral style` | a see-through lavender spirit form of the subject, with drifting wisps |
| [Cyberpunk](https://huggingface.co/ThalisAI/solstice-cyberpunk-lora) | `cyberpunk.safetensors` | `cyberpunk neon glow style` | a black body traced in cyan and hot-pink neon; 0.5 keeps the subject's colours with neon trim |
| [Watercolour](https://huggingface.co/ThalisAI/solstice-watercolour-lora) | `watercolour.safetensors` | `watercolour` | loose washes with no black outline |
| [Alien Vines](https://huggingface.co/ThalisAI/solstice-alien-vines-lora) | `alien-vines.safetensors` | `alien vines and glowing pearls` | teal moss, violet vines and pale glowing pearls growing over the sprite |
| [Stained Glass](https://huggingface.co/ThalisAI/solstice-stained-glass-lora) | `stained-glass.safetensors` | `stained glass` | the subject as flat, saturated glass panes held by dark lead lines; use 0.75 to 1.0 |
| [Witch Hat](https://huggingface.co/ThalisAI/solstice-witch-hat-lora) | `witch-hat.safetensors` | `witch hat` | a pointed black witch hat with a purple band on any subject; use 0.75 to 1.0 |
| [Easter Egg Pattern](https://huggingface.co/ThalisAI/solstice-easter-egg-lora) | `easter-egg-pattern.safetensors` | `easter egg pattern` | pastel egg stripes, zigzags and dots painted on the subject; use 1.0 to 1.25 |
| [Carved Pumpkin](https://huggingface.co/ThalisAI/solstice-carved-pumpkin-lora) | `carved-pumpkin.safetensors` | `carved pumpkin` | the subject carved like a jack-o'-lantern with a glowing face; use 0.75 to 1.0 |
| [Summer Beach](https://huggingface.co/ThalisAI/solstice-summer-beach-lora) | `summer-beach.safetensors` | `summer beach` | dark sunglasses and a flower lei on any subject; use 0.75 to 1.0 |
| [Sugar Skull](https://huggingface.co/ThalisAI/solstice-sugar-skull-lora) | `sugar-skull.safetensors` | `sugar skull` | Día de los Muertos sugar-skull floral pattern and painted skull faces; use 0.75 to 1.0 |
| [Candy Cane Stripes](https://huggingface.co/ThalisAI/solstice-candy-cane-lora) | `candy-cane-stripes.safetensors` | `candy cane stripes` | glossy red-and-white peppermint swirls on any subject; use 0.75 to 1.0 |
| [Birthday Party](https://huggingface.co/ThalisAI/solstice-birthday-party-lora) | `birthday-party.safetensors` | `birthday party` | a birthday cake with candles and balloons beside any subject; use 0.75 to 1.0 |
| [Snowy Landscape](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora) | `snowy-landscape.safetensors` | `snowy landscape` | the subject in a full-frame snowy scene that fills the tile (opaque); use 0.75 to 1.0 |
| [Lunar New Year](https://huggingface.co/ThalisAI/solstice-lunar-new-year-lora) | `lunar-new-year.safetensors` | `lunar new year` | red paper lanterns with gold tassels beside any subject; use 0.75 to 1.0 |
| [Neon Sign](https://huggingface.co/ThalisAI/solstice-neon-sign-lora) | `neon-sign.safetensors` | `neon sign` | the subject as glowing tube outlines with a dark fill, transparent outside; unlike Rarity it redraws the subject itself; use 1.0 |
| [Van Gogh](https://huggingface.co/ThalisAI/solstice-van-gogh-lora) | `van-gogh.safetensors` | `van gogh painting` | swirling blue and yellow brush strokes over the sprite; a slider from 0.5 to 1.0 |
| [Crime Poster](https://huggingface.co/ThalisAI/solstice-crime-poster-lora) | `crime-poster.safetensors` | `crime poster` | action-game poster light, often with an opaque sunset disc behind the subject; use 0.75 to 1.0 |
| [Art Nouveau](https://huggingface.co/ThalisAI/solstice-art-nouveau-lora) | `art-nouveau.safetensors` | `art nouveau` | the subject on an opaque cream poster card with an ornate border; use 1.0 |
| [Desert Landscape](https://huggingface.co/ThalisAI/solstice-desert-landscape-lora) | `desert-landscape.safetensors` | `desert landscape` | the subject in a full-frame desert scene: dunes, cacti or mesas (opaque tile); use 0.75 to 1.0 |
| [Coral Reef](https://huggingface.co/ThalisAI/solstice-coral-reef-lora) | `coral-reef.safetensors` | `coral reef` | the subject in a full-frame underwater coral reef scene (opaque tile); use 0.75 to 1.0 |
| [Night Sky](https://huggingface.co/ThalisAI/solstice-night-sky-lora) | `night-sky.safetensors` | `night sky landscape` | the subject in a full-frame starry night scene: moon, stars, dark hills (opaque tile); use 0.75 to 1.0 |
| [Autumn Forest](https://huggingface.co/ThalisAI/solstice-autumn-forest-lora) | `autumn-forest.safetensors` | `autumn forest` | the subject in a full-frame autumn forest scene: red and gold trees, fallen leaves (opaque tile); use 0.75 to 1.0 |
| [Constructivist Poster](https://huggingface.co/ThalisAI/solstice-constructivist-poster-lora) | `constructivist-poster.safetensors` | `constructivist poster` | the subject on a full-frame constructivist poster background (opaque tile); use 0.75 to 1.0 |
| [Outer Space](https://huggingface.co/ThalisAI/solstice-outer-space-lora) | `outer-space.safetensors` | `outer space` | the subject in a full-frame outer space scene (opaque tile); use 0.75 to 1.0 |
| [Art Deco Travel Poster](https://huggingface.co/ThalisAI/solstice-art-deco-poster-lora) | `art-deco-poster.safetensors` | `art deco poster` | the subject on a full-frame art deco travel poster scene (opaque tile); use 0.75 to 1.0 |
| [Retro Space Poster](https://huggingface.co/ThalisAI/solstice-retro-space-poster-lora) | `retro-space-poster.safetensors` | `retro space poster` | the subject on a full-frame retro space poster (opaque tile); use 0.75 to 1.0 |
| [National Park Poster](https://huggingface.co/ThalisAI/solstice-national-park-poster-lora) | `national-park-poster.safetensors` | `national park poster` | the subject on a full-frame national park poster landscape (opaque tile); use 0.75 to 1.0 |
| [Psychedelic Poster](https://huggingface.co/ThalisAI/solstice-psychedelic-poster-lora) | `psychedelic-poster.safetensors` | `psychedelic poster` | the subject on a full-frame psychedelic poster background (opaque tile); use 0.75 to 1.0 |
| [Woodblock Print](https://huggingface.co/ThalisAI/solstice-woodblock-print-lora) | `woodblock-print.safetensors` | `woodblock print` | the subject on a full-frame woodblock print landscape (opaque tile); use 0.75 to 1.0 |
| [Celestial Body](https://huggingface.co/ThalisAI/solstice-celestial-body-lora) | `celestial-body.safetensors` | `celestial body` | planets, moons, stars, comets and more as transparent sprites; start the prompt with the object class; use 0.75 |
| [Film](https://huggingface.co/ThalisAI/solstice-film-lora) | `film.safetensors` | `orange and teal film` | recoloured like an old two-colour film print; use 0.25-1.0 |
| [Flat Shade](https://huggingface.co/ThalisAI/solstice-flat-shade-lora) | `flat-shade.safetensors` | `flat colours` | flat fills, little shading (experimental); use 0.5-1.0 |
| [Outline](https://huggingface.co/ThalisAI/solstice-outline-lora) | `outline.safetensors` | `outline only` | line drawing, no fill; use 1.0 (a switch) |
| [Black and White](https://huggingface.co/ThalisAI/solstice-black-and-white-lora) | `black-and-white.safetensors` | `black and white` | a white shape with black lines, whatever colours the caption names; use 0.75-1.0 |
| [Gradients](https://huggingface.co/ThalisAI/solstice-gradients-lora) | `gradients.safetensors` | `banded gradient` | banded colour ramps on a part ("sword with a red to yellow gradient blade"); use 0.6-1.0 |
| [Square Frame](https://huggingface.co/ThalisAI/solstice-square-frame-lora) | `square-frame.safetensors` | `square frame` | an item icon on a dark square tile, like an inventory slot; use 1.0 (a switch) |
| [Doodle](https://huggingface.co/ThalisAI/solstice-doodle-lora) | `doodle.safetensors` | none | doodle to sprite: draw a rough shape, get a sprite; use 0.6 |
| [Ugly Sweater](https://huggingface.co/ThalisAI/solstice-ugly-sweater-lora) | `ugly-sweater.safetensors` | `ugly christmas sweater` | knitted holiday pattern; use 0.75-1.0 |
| [Snow Globe](https://huggingface.co/ThalisAI/solstice-snow-globe-lora) | `snow-globe.safetensors` | `snow globe` | the subject inside a snow globe; use 0.5-1.0 (a switch) |
| [Gift Wrapped](https://huggingface.co/ThalisAI/solstice-gift-wrapped-lora) | `gift-wrapped.safetensors` | `gift wrapped` | ribbon and bow; use 0.75-1.0 |
| [Festive Lights](https://huggingface.co/ThalisAI/solstice-festive-lights-lora) | `festive-lights.safetensors` | `festive lights` | strings of coloured bulbs; use 0.75-1.0 |
| [Postage Stamp](https://huggingface.co/ThalisAI/solstice-postage-stamp-lora) | `postage-stamp.safetensors` | `postage stamp` | vintage perforated stamp; optional decade word; use 0.75-1.0 |
| [Console Era](https://huggingface.co/ThalisAI/solstice-console-era-lora) | `16-bit-era.safetensors`, `16-colour-pc-era.safetensors`, `8-bit-era.safetensors`, `handheld-era.safetensors`; unified: `console-era-unified.safetensors` | `8-bit era`, `16-bit era`, `handheld era`, `16-colour PC era`; unified: `8-bit era`, `ramp shading`, `green monochrome`, `dithered PC palette` | retro hardware palettes and shading; use 0.75-1.0 (16-colour PC 0.5-0.75) |
| [Spiderweb](https://huggingface.co/ThalisAI/solstice-spiderweb-lora) | `spiderweb.safetensors` | `spiderweb` | spiderwebs over and around any subject, or web sprites on their own; use 0.5 to 1.0 |
| [Jungle](https://huggingface.co/ThalisAI/solstice-jungle-lora) | `jungle.safetensors` | `jungle` | the subject in a full-frame tropical jungle scene (opaque tile); use 0.75 |
| [City Background](https://huggingface.co/ThalisAI/solstice-city-lora) | `city-background.safetensors` | `city background` | subject in front of a city background; add an era tag such as victorian 19th century or futuristic; use 0.75 to 1.0 |
| [Scenes Unified](https://huggingface.co/ThalisAI/solstice-scenes-unified-lora) (experimental) | `scenes-unified.safetensors` | the triggers of the eight scene LoRAs, six poster LoRAs and Square Frame | one file for all fifteen backgrounds; also draws untrained settings such as beach at sunset; the single LoRAs are stronger for one look; use 1.0 |
| [Silhouette](https://huggingface.co/ThalisAI/solstice-silhouette-lora) | `silhouette.safetensors` | `silhouette` | the subject as one solid near-black silhouette with its outline kept; use 1.0 |
| [Portrait](https://huggingface.co/ThalisAI/solstice-portrait-lora) | `portrait.safetensors` | `portrait` | head-and-shoulders portraits with an expression and a direction |
| [Tifa](https://huggingface.co/ThalisAI/solstice-tifa-lora) | `tifa.safetensors` | `Tifa Lockhart` | one of several character LoRAs; `game proportions` or `film proportions` after the name picks the build |
| [Cloud](https://huggingface.co/ThalisAI/solstice-cloud-strife-lora) | `cloud.safetensors` | `Cloud Strife` | character LoRA with the same proportion keywords |
| [Aerith](https://huggingface.co/ThalisAI/solstice-aerith-gainsborough-lora) | `aerith.safetensors` | `Aerith Gainsborough` | character LoRA with the same proportion keywords |
| [Lara Croft](https://huggingface.co/ThalisAI/solstice-lara-croft-lora) | `lara.safetensors` | `Lara Croft` | character LoRA; five outfits, including the modern one |
| [Samus](https://huggingface.co/ThalisAI/solstice-samus-aran-lora) | `samus.safetensors` | `Samus Aran` | character LoRA; Power Suit, Gravity Suit and `blue zero suit` |
| [Batman](https://huggingface.co/ThalisAI/solstice-batman-lora) | `batman.safetensors` | `Batman` | character LoRA; two Bruce Wayne outfits too |
| [Joker](https://huggingface.co/ThalisAI/solstice-joker-lora) | `joker.safetensors` | `The Joker` | character LoRA with the same proportion keywords; four outfits |
| [Eve](https://huggingface.co/ThalisAI/solstice-eve-lora) | `eve.safetensors` | `Eve` | character LoRA with the same proportion keywords; several outfits |
| [Harley Quinn](https://huggingface.co/ThalisAI/solstice-harley-quinn-lora) | `harley-quinn.safetensors` | `Harley Quinn` | character LoRA; the jester suit and three outfits with blonde pigtails |
| [Poison Ivy](https://huggingface.co/ThalisAI/solstice-poison-ivy-lora) | `poison-ivy.safetensors` | `Poison Ivy` | character LoRA with the same proportion keywords; four outfits |
| [Kerrigan](https://huggingface.co/ThalisAI/solstice-sarah-kerrigan-lora) | `sarah-kerrigan.safetensors` | `Sarah Kerrigan` | character LoRA with the same proportion keywords; carapace armour and three human outfits |
| [Yor Forger](https://huggingface.co/ThalisAI/solstice-yor-forger-lora) | `yor-forger.safetensors` | `Yor Forger` | character LoRA with the same proportion keywords; four outfits |
| [Chun-Li](https://huggingface.co/ThalisAI/solstice-chun-li-lora) | `chun-li.safetensors` | `Chun-Li` | character LoRA with the same proportion keywords; four outfits |
| [Ada Wong](https://huggingface.co/ThalisAI/solstice-ada-wong-lora) | `ada-wong.safetensors` | `Ada Wong` | character LoRA with the same proportion keywords; several outfits |
| [Jinx](https://huggingface.co/ThalisAI/solstice-jinx-lora) | `jinx.safetensors` | `Jinx` | character LoRA with the same proportion keywords; several outfits |
| [Yae Miko](https://huggingface.co/ThalisAI/solstice-yae-miko-lora) | `yae-miko.safetensors` | `Yae Miko` | character LoRA with the same proportion keywords; four outfits |
| [Popeye](https://huggingface.co/ThalisAI/solstice-popeye-lora) | `popeye.safetensors` | `popeye` | character LoRA |
| [Winnie the Pooh](https://huggingface.co/ThalisAI/solstice-pooh-lora) | `pooh.safetensors` | `winnie the pooh` | character LoRA |
| [2B](https://huggingface.co/ThalisAI/solstice-2b-lora) | `2b.safetensors` | `2B` | character LoRA |
| [Lucy](https://huggingface.co/ThalisAI/solstice-lucy-lora) | `lucy.safetensors` | `Lucy` | character LoRA |
| [Lola Bunny](https://huggingface.co/ThalisAI/solstice-lola-bunny-lora) | `lola.safetensors` | `Lola Bunny` | character LoRA |
| [Frozen](https://huggingface.co/ThalisAI/solstice-frozen-lora) | `frozen.safetensors` | `Elsa`, `Anna` | character LoRA |
| [Pokémon](https://huggingface.co/ThalisAI/solstice-pokemon-lora) | `pokemon.safetensors` | twelve names, e.g. `Pikachu`, `Eevee` | character LoRA |
| [Scooby-Doo](https://huggingface.co/ThalisAI/solstice-scooby-doo-lora) | `scooby-doo.safetensors` | `Shaggy Rogers`, `Velma Dinkley`, `Daphne Blake`, `Fred Jones`, `Scooby-Doo`, `the Mystery Machine` | character LoRA |
| [Ahri](https://huggingface.co/ThalisAI/solstice-ahri-lora) | `ahri.safetensors` | `Ahri` | character LoRA |
| [Albedo](https://huggingface.co/ThalisAI/solstice-albedo-lora) | `albedo.safetensors` | `Albedo` | character LoRA |
| [Android 18](https://huggingface.co/ThalisAI/solstice-android-18-lora) | `android-18.safetensors` | `Android 18` | character LoRA |
| [Bayonetta](https://huggingface.co/ThalisAI/solstice-bayonetta-lora) | `bayonetta.safetensors` | `Bayonetta` | character LoRA |
| [Lollipop Chainsaw](https://huggingface.co/ThalisAI/solstice-lollipop-chainsaw-lora) | `lollipop-chainsaw.safetensors` | `Juliet Starling`, `Cordelia Starling` | character LoRA |
| [Makima](https://huggingface.co/ThalisAI/solstice-makima-lora) | `makima.safetensors` | `Makima` | character LoRA |
| [Nami](https://huggingface.co/ThalisAI/solstice-nami-lora) | `nami.safetensors` | `Nami` | character LoRA |
| [Nico Robin](https://huggingface.co/ThalisAI/solstice-nico-robin-lora) | `nico-robin.safetensors` | `Nico Robin` | character LoRA |
| [Raiden Shogun](https://huggingface.co/ThalisAI/solstice-raiden-shogun-lora) | `raiden-shogun.safetensors` | `Raiden Shogun` | character LoRA |
| [Shadowheart](https://huggingface.co/ThalisAI/solstice-shadowheart-lora) | `shadowheart.safetensors` | `Shadowheart` | character LoRA |
| [Yelan](https://huggingface.co/ThalisAI/solstice-yelan-lora) | `yelan.safetensors` | `Yelan` | character LoRA |
| [BloodRayne](https://huggingface.co/ThalisAI/solstice-bloodrayne-lora) | `bloodrayne.safetensors` | `BloodRayne` | character LoRA |
| [Jill Valentine](https://huggingface.co/ThalisAI/solstice-jill-valentine-lora) | `jill-valentine.safetensors` | `Jill Valentine` | character LoRA |
| [Lady Dimitrescu](https://huggingface.co/ThalisAI/solstice-lady-dimitrescu-lora) | `lady-dimitrescu.safetensors` | `Lady Dimitrescu` | character LoRA |
| [Morrigan Aensland](https://huggingface.co/ThalisAI/solstice-morrigan-aensland-lora) | `morrigan-aensland.safetensors` | `Morrigan Aensland` | character LoRA |
| [The Witcher](https://huggingface.co/ThalisAI/solstice-witcher-lora) | `witcher.safetensors` | `Ciri`, `Yennefer of Vengerberg`, `Triss Merigold` | character LoRA |
| [Pyramid Head](https://huggingface.co/ThalisAI/solstice-pyramid-head-lora) | `pyramid-head.safetensors` | `Pyramid Head` | character LoRA |
| [Pinhead](https://huggingface.co/ThalisAI/solstice-pinhead-lora) | `pinhead.safetensors` | `Pinhead` | character LoRA |
| [Queen Marika](https://huggingface.co/ThalisAI/solstice-queen-marika-lora) | `queen-marika.safetensors` | `Queen Marika` | character LoRA |
| [Rapunzel](https://huggingface.co/ThalisAI/solstice-rapunzel-lora) | `rapunzel.safetensors` | `Rapunzel` | character LoRA |
| [Gwen Stacy](https://huggingface.co/ThalisAI/solstice-gwen-stacy-lora) | `gwen-stacy.safetensors` | `Gwen Stacy` | character LoRA |
| [Ellie Williams](https://huggingface.co/ThalisAI/solstice-ellie-williams-lora) | `ellie-williams.safetensors` | `Ellie Williams` | character LoRA |
| [Helen Parr](https://huggingface.co/ThalisAI/solstice-helen-parr-lora) | `helen-parr.safetensors` | `Helen Parr` | character LoRA |
| [Grace Ashcroft](https://huggingface.co/ThalisAI/solstice-grace-ashcroft-lora) | `grace-ashcroft.safetensors` | `Grace Ashcroft` | character LoRA |
| [Ciri](https://huggingface.co/ThalisAI/solstice-ciri-lora) | `ciri.safetensors` | `Ciri` | character LoRA |
| [Mavis Dracula](https://huggingface.co/ThalisAI/solstice-mavis-dracula-lora) | `mavis-dracula.safetensors` | `Mavis Dracula` | character LoRA |
| [Max Caulfield](https://huggingface.co/ThalisAI/solstice-max-caulfield-lora) | `max-caulfield.safetensors` | `Max Caulfield` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Chloe Price](https://huggingface.co/ThalisAI/solstice-chloe-price-lora) | `chloe-price.safetensors` | `Chloe Price` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Judy Alvarez](https://huggingface.co/ThalisAI/solstice-judy-alvarez-lora) | `judy-alvarez.safetensors` | `Judy Alvarez` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Panam Palmer](https://huggingface.co/ThalisAI/solstice-panam-palmer-lora) | `panam-palmer.safetensors` | `Panam Palmer` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Gemma](https://huggingface.co/ThalisAI/solstice-gemma-lora) | `gemma.safetensors` | `Gemma` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [April O'Neil](https://huggingface.co/ThalisAI/solstice-april-oneil-lora) | `april-oneil.safetensors` | `April O'Neil` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Elizabeth](https://huggingface.co/ThalisAI/solstice-elizabeth-lora) | `elizabeth.safetensors` | `Elizabeth` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Judy Hopps](https://huggingface.co/ThalisAI/solstice-judy-hopps-lora) | `judy-hopps.safetensors` | `Judy Hopps` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Minthara](https://huggingface.co/ThalisAI/solstice-minthara-lora) | `minthara.safetensors` | `Minthara` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Princess Zelda](https://huggingface.co/ThalisAI/solstice-princess-zelda-lora) | `princess-zelda.safetensors` | `Princess Zelda` | character LoRA; `game proportions` or `film proportions` after the name picks the build; start at 0.75 |
| [Light slider](https://huggingface.co/ThalisAI/solstice-light-slider) | `light-slider.safetensors` | none (a slider: the strength is the control) | -1: darker, deeper tones; +1: lighter, paler |
| [Warm slider](https://huggingface.co/ThalisAI/solstice-warm-slider) | `warm-slider.safetensors` | none (a slider: the strength is the control) | -1: cooler, toward blue; +1: warmer, toward orange and gold |
| [Scary slider](https://huggingface.co/ThalisAI/solstice-scary-slider) | `scary-slider.safetensors` | none (a slider: the strength is the control) | -1: cute: rounder, softer, friendly faces (-1.5 cute); +1: scary: darker, glowing eyes, fangs (+1.5 scary) |
| [Flatten slider](https://huggingface.co/ThalisAI/solstice-flatten-slider) | `flatten-slider.safetensors` | none (a slider: the strength is the control) | -1: more shading and contrast (the weaker side); +1: flat: one colour per area, fewer colours, same shapes (use 0 to +1 to flatten; -1.25 to +1.25 tested, -1.5 melts shapes). Regular model only tested |
| [Tileset](https://huggingface.co/ThalisAI/solstice-tileset-lora) | `tileset.safetensors` | two material names | 16-tile terrain sets, with **Pixel Art Tileset Sampler** |

**[Browse every LoRA for Solstice 62M on Hugging Face](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)**; each card gives its trigger, strength range and example sheets. They were trained on the Regular model and also work on the Turbo models, where the effect can be stronger: lower the strength if it overshoots. A LoRA fits only the release it was trained on.

## Supported models

All published files below appear in **Pixel Art Model** and download from the pinned revision listed in [NOTICE](NOTICE). Default steps and solver come from each checkpoint, and `steps=0` / `solver=checkpoint` use them.

| Family | Release | Architecture | Variants (default steps, solver) | Weights | Notes |
|---|---|---|---|---|---|
| Solstice | **d62-1224** (1.0, current, menu default) | as d62-1211 | Regular (30, Heun) · Guidance 40-step · Turbo 20/8/4/2-step (Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | Same architecture as d62-1211, trained on a new, cleaner dataset. LoRAs made for d62-1211 load on it, but they were trained on the beta; use the d62-1211 model for exact results |
| Solstice | d62-1211 (beta) | Core looped 3×, decoder looped 2× | Regular (30, Heun) · Guidance 40-step · Turbo 2/5/10/20-step (Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | Use the [LoRAs published for this release](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art) with native weights, e.g. [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora) (see [LoRAs](#loras)) |
| Solstice | l62-1204 (alpha 3) | 4 outer + 8 core DiT blocks, core looped **3×** (weight-tied, loop embedding), 2 pixel blocks; x0 prediction, self-conditioning | Regular (30, Heun) · Guidance 40-step (40, Euler) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | The [Solstice LoRAs](https://huggingface.co/ThalisAI/solstice-62m-pixel-art/blob/main/docs/older-releases.md#l62-1204-previous) target this release. The Tileset, Portrait and Gradients LoRAs now target d62-1211 and keep their l62-1204 versions in an `l62-1204/` folder of their repositories |
| Solstice | r80-1202 (alpha 2) | 4 outer + 12 core DiT blocks, single pass; x0 prediction, self-conditioning | Regular (30, Heun) · Turbo 5/10/20-step (5/10/20, Euler) | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | Has its own six LoRAs, which do not fit l62 models |
| Solstice | s80-1201 (alpha 1, retired upstream) | 2 outer + 20 core DiT blocks; v prediction | Regular (40, Euler) · Guidance 40-step (40, Euler) · Turbo 5/10/20-step (Euler); ONNX: Regular, Turbo 5/10-step | safetensors · ONNX fp32 / bf16 / bf16w / int8_dynamic | |
| Solstice | s80-1201-100k | as s80-1201 | Regular · Guidance 40-step · Turbo 5/10/20-step | safetensors | |
| Nyx | 36m | RGBA hourglass DiT | Regular (30, Heun) | safetensors | ONNX and pickle files are not supported |

### Regular and Turbo models

| Model type | What it is | Steps | Speed and quality |
|---|---|---|---|
| **Regular** | The multi-step diffusion model, with real classifier-free guidance | 30 Heun (d62, l62, r80, Nyx) or 40 Euler (s80) | Best quality and prompt binding; slowest, two model calls per step for CFG |
| **Guidance 40-step** | The Regular model with CFG distilled in: the step between Regular and Turbo | 40 Euler | Close to Regular, one model call per step |
| **Turbo 20-step**, **Turbo 10-step**, **Turbo 8-step**, **Turbo 5-step**, **Turbo 4-step** | Distilled from the Regular model to run in that many Euler steps, guidance built in | 20, 10, 8, 5, 4 | Each step count is its own file. Fewer steps run faster and lose more fine detail. d62-1224 lists Turbo 20, 8 and 4; d62-1211 and older list 20, 10 and 5 |
| **Turbo 2-step** (d62-1211 and d62-1224) | Distilled from the release's smallest Turbo model above it (5-step for d62-1211, 4-step for d62-1224), guidance built in | 2 Euler | Fastest for previews and bulk drafts; less fine detail than the next Turbo model up |

Turbo models are trained for Euler on the uniform grid: leave `solver=checkpoint` and `scheduler=pixel_art_uniform`. They take `guidance` as an input, as Guidance 40-step does, rather than running CFG. LoRAs trained on the Regular model also work on the Turbo models. Tested with the l62-1204 ghost, monochrome and verdigris LoRAs on Turbo 20-, 10- and 5-step, the effect is as strong as on Regular or stronger, so lower the strength if it overshoots.

**Turbo models are the lower-step students** distilled from the Regular model, their teacher. The technical sections use teacher and student. Workflows, the API and file names keep `teacher` and `student-N-step`: the picker's model type is saved in the `student` input as `teacher`, `guidance-40-step` or `student-N-step` (Nyx: `base`), and the files keep their release paths (`pytorch/d62-1224/student-2-step.safetensors`).

Solstice uses the `google/t5gemma-2b-2b-ul2` text encoder or a Solstice Prism (below); Nyx uses `google/siglip-base-patch16-224`. [catalog.json](pixelart/catalog.json) lists every exact path with its default steps and solver.

### Text encoders

| Loader `encoder` | For | Weights | Size | GPU memory (encoder only) | Notes |
|---|---|---|---|---|---|
| `Solstice (HF cache)` or a T5Gemma folder | Solstice | [google/t5gemma-2b-2b-ul2](https://huggingface.co/google/t5gemma-2b-2b-ul2) encoder | 11.2 GB download (fp32, encoder and decoder) | 4.87 GB bf16, 2.44 GB with `weight_dtype` fp8 | the encoder Solstice was trained with; gated on the Hub |
| `Solstice T5Gemma-2b fp8` | Solstice | [ThalisAI/solstice-t5gemma-2b-encoder-fp8](https://huggingface.co/ThalisAI/solstice-t5gemma-2b-encoder-fp8) | 2.62 GB | 2.44 GB | T5Gemma-2b's encoder, pre-quantised to fp8; ungated, downloads with `allow_download` |
| `Solstice Prism 140M` | Solstice | [ThalisAI/solstice-prism-140m-t5gemma2b](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b) | about 638 MB fp32, 320 MB bf16 | 0.60 GB fp32, 0.30 GB bf16 | distilled from T5Gemma-2b; the closer of the two Prism sizes (sprite overlap 0.908) |
| `Solstice Prism 140M fp8` | Solstice | [ThalisAI/solstice-prism-140m-t5gemma2b-fp8](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b-fp8) | 162 MB | 0.15 GB | Prism 140M pre-quantised to fp8 |
| `Solstice Prism 60M` | Solstice | [ThalisAI/solstice-prism-60m-t5gemma2b](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b) | about 290 MB fp32, 146 MB bf16 | 0.27 GB fp32, 0.14 GB bf16 | the smallest; for CPUs and small GPUs (sprite overlap 0.894) |
| `Solstice Prism 60M fp8` | Solstice | [ThalisAI/solstice-prism-60m-t5gemma2b-fp8](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b-fp8) | 74 MB | 0.07 GB | Prism 60M pre-quantised to fp8 |
| `Nyx (HF cache)` or a SigLIP folder | Nyx | [google/siglip-base-patch16-224](https://huggingface.co/google/siglip-base-patch16-224) text tower | 813 MB download (fp32 `model.safetensors`, text and vision towers) | 0.23 GB fp16 (0.44 GB fp32 on the CPU) | 110M-parameter text tower; only the text tower is loaded |

GPU memory is the encoder's own allocation, measured with the Solstice CLI on an RTX PRO 5000 Blackwell (the Prism rows on an RTX A6000, with the version 3 weights); the example workflows' VRAM figures include the image model. The `fp8` entries are `model_fp8.safetensors` files with the same per-row fp8 scheme as `weight_dtype` fp8, and load as they are on CUDA or the CPU. Their sprites stay close to each encoder's fp32 sprites (silhouette overlap 96.9% for T5Gemma-2b, 96.8% and 97.5% for Prism 60M and 140M, against 98.4% for T5Gemma-2b in bf16); see [docs/nodes.md#text-encoder-loader](docs/nodes.md#text-encoder-loader).

Prism is a drop-in stand-in for T5Gemma-2b: same Gemma tokenizer and `pixel art, 32px, <caption>` template, the same `[1, 64, 2304]` token states, attention mask and masked-mean pool, and the same all-zero unconditional (empty) prompt, so the rest of the graph is unchanged. Sprites drawn with it usually match T5Gemma's in subject and layout but can differ in details and palette; use T5Gemma where it fits. Prism downloads come from pinned revisions (see [NOTICE](NOTICE)) and fetch only the safetensors weights, config, tokenizer and license files: no ONNX files, and no remote code, since this pack carries its own implementation of the Prism forward pass. Any other folder under `models/text_encoders` whose `config.json` has `"model_type": "solstice_prism"` is listed by its path. Prism weights are Gemma Model Derivatives under the [Gemma Terms of Use](https://ai.google.dev/gemma/terms), which the download places beside them; the pack's own Prism code (`pixelart/prism.py`) is Apache-2.0 like the rest of the pack.

See [NOTICE](NOTICE) for pinned sources and licenses. To check local weights, run `python -m scripts.check_matrix /path/to/solstice-62m-pixel-art cpu` (or `cuda`); each exact file gets a two-step real forward smoke test with synthetic conditioning, not an image-quality score.

## Verification

Offline CPU validation before d62-1211: all 19 Solstice native files and all 36 CPU-compatible ONNX files produced finite 32×32 tensors. Twelve BF16-compute files require CUDA; CUDA execution was not verified here. The loader leaves them visible and reports the limitation before inference. The l62-1204 teacher, guidance model and 20-step student reproduced upstream `generate.py` trajectories exactly. The Solstice, ONNX, Nyx, LoRA, both tileset, all three region grid, the outpaint and the prompt blend example graphs saved RGBA images ([log](verification/comfy-cpu.txt)), both text encoders matched upstream exactly, both Solstice Prism sizes matched their repos' own `AutoModel` output exactly on the CPU (fp32), and LoRA checks covered six published Solstice styles and a synthetic adapter for native Nyx.

All 27 example workflows of 0.3.0 (d62-1211; Nyx 36M for the Nyx example), the 26 in this pack and the Lospec example that has since moved to [Pixel Art Lospec Palettes](https://github.com/thalismind/comfyui-pixel-art-lospec), ran through ComfyUI's HTTP API at the pinned revision on one NVIDIA RTX PRO 5000 Blackwell on 2026-12-15 and saved their images ([log](verification/comfy-e2e-20261215.txt)); each canvas JSON also loaded in the ComfyUI frontend, and its converted prompt gave the same images, pixel for pixel. The example images match these runs up to a few pixels' colour drift between GPUs and torch builds; the Edit with the Gradients LoRA, Doodle to sprite and NPC crowd images were redrawn from this run. In the same day's first run, of the 25 examples before Expression sheet and NPC crowd, the Solstice examples other than ONNX also ran on the Turbo 20-step and 5-step students (the tileset examples want the Regular model: on Turbo the cobblestones come out mushy). An earlier run of the first 18 examples on an NVIDIA RTX A6000 is in [verification/comfy-cuda-d62.txt](verification/comfy-cuda-d62.txt), and the Solstice, ONNX and Nyx examples have a rendered PNG in [verification](verification/). In an earlier check, `scripts/game_jam_kit.py` run in one process wrote the same atlas and manifest as the game-jam kit workflow, byte for byte.

## More nodes

- **Text encoder loader** (`encoder`, `allow_download`, `weight_dtype`, `fp8`): [docs/nodes.md#text-encoder-loader](docs/nodes.md#text-encoder-loader)
- **Sampler options** (`steps`, `solver`, `scheduler`, `guidance`, `cuda_graph`, `core_loops`, previews, outputs, caching): [docs/nodes.md#sampler-options](docs/nodes.md#sampler-options)
- **Flare** (faster sampling for d62-1211 Turbo and Guidance models on NVIDIA Blackwell and newer cards, with the optional `solstice_flare` package; what it covers, `if_unsupported`, the allocator flag): [docs/nodes.md#flare-faster-sampling-on-blackwell-cards](docs/nodes.md#flare-faster-sampling-on-blackwell-cards)
- **Formats and LoRA files:** [docs/nodes.md#formats](docs/nodes.md#formats)
- **Guides** (Structure Guide, Symmetry Guide, Autoguidance), **Item Set Sampler**, **Reranker**, **Edit `flowedit`**, **Recolour** and **Atlas / Atlas Split**: [docs/nodes.md#guides](docs/nodes.md#guides)
- **Experimental sprite cleanup** (grid and outline-aware downsampling, border repair, chroma key, silhouette masks): [docs/nodes.md#experimental-sprite-cleanup](docs/nodes.md#experimental-sprite-cleanup)
- **Equipment** (Item Mask, Inpaint, Item Extract, Paper Doll: settings and limits): [docs/nodes.md#equipment-item-mask-inpaint-item-extract-paper-doll](docs/nodes.md#equipment-item-mask-inpaint-item-extract-paper-doll)
- **9-Patch Border** and **Border Preset** (a 9-slice border inside the canvas or around it, tiled or stretched with nearest sampling): [docs/nodes.md#9-patch-border](docs/nodes.md#9-patch-border)
- **Idle Animation** (modes, masks, strengths, blink and accent prompts) and **Save GIF**: [docs/nodes.md#idle-animation](docs/nodes.md#idle-animation)
- **Turnaround** (views, `<view>` prompts, reference window, mirror, rerolls, your own front sprite): [docs/nodes.md#turnaround](docs/nodes.md#turnaround)
- **Expression Sheet** (expressions, `<expression>` prompts, the word table, face mask, methods, rerolls, your own sprite): [docs/nodes.md#expression-sheet](docs/nodes.md#expression-sheet)
- **Walk Cycle** (side, front and back walks, hops, shear or redraw legs, stride, repair): [docs/nodes.md#walk-cycle](docs/nodes.md#walk-cycle)
- **Enemy tiers** (tier presets and custom hues, what is protected, grey sprites, effects, refine): [docs/nodes.md#enemy-tiers](docs/nodes.md#enemy-tiers)
- **Game-jam kit** (Game Jam Theme, Idle Set, Asset Pack Add and Export, the manifest format): [docs/nodes.md#game-jam-kit](docs/nodes.md#game-jam-kit)
- **NPC Crowd** (theme presets and lines, attribute lists, clean and near-duplicate checks, palette and skin ramp, the manifest, `npcs:` in the game-jam kit): [docs/nodes.md#npc-crowd](docs/nodes.md#npc-crowd)
- **Head Loader** and **Head Sampler** (64×64 sprites with the experimental 64 px head: head files and versions, LoRAs under the head, the cascade, anchoring, colour clean-up, upscaling your own 32 px sprites): [docs/nodes.md#heads-64-px-sprites](docs/nodes.md#heads-64-px-sprites)
- **Sprite Composite** (placement, resizing, the protect modes and the cohesion pass with Inpaint): [docs/nodes.md#sprite-composite](docs/nodes.md#sprite-composite)
- **16 px Head Sampler** (experimental native 16×16 sprites with the 16 px head: the built-in download, sampling, the colour merge, what it draws well): [docs/nodes.md#16-px-head-experimental](docs/nodes.md#16-px-head-experimental)

## Tests and CI

[GitHub Actions](.github/workflows/test.yml) and [Forgejo Actions](.forgejo/workflows/test.yml) run the weight-free CPU suite on pushes and pull requests against a pinned ComfyUI checkout. Before the tests, a scan of the files the Comfy registry receives (`git ls-files` minus `.comfyignore`) fails on network, process, environment, pickle and `torch.load` calls outside an allowlist ([.github/scripts/scan_allowlist.txt](.github/scripts/scan_allowlist.txt), empty). A tag push publishes to the Comfy registry and creates the GitHub release page ([publish.yml](.github/workflows/publish.yml)); the manual [GitHub release](.github/workflows/github-release.yml) workflow backfills or updates the page for an existing tag. From an environment with the plugin and ComfyUI dependencies installed:

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -v
```

The suite checks node sockets and example graphs, the Solstice Prism conditioning contract, menu and pinned downloads (with a tiny random Prism), solver guidance and self-conditioning, LoRA isolation, mask polarity, repair connectivity, preview pixels and the release inventory. To also check real Prism weights against each repo's own modelling code, set `PIXEL_ART_PRISM_60M` and `PIXEL_ART_PRISM_140M` to full clones of the two Hub repos; without them those two tests report as skipped. The 64 px head's cascade is checked offline against pixels drawn by the head repository's own `cascade64.py` code on a tiny random model (`tests/data/head64_tiny.npz`, from `scripts/head64_fixture.py`); set `SOLSTICE_REPO` to a Solstice 62M clone with the d62-1211 weights and `HEAD64_REPO` to a clone of the [head repository](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) to compare the nodes with the real model and head, pixel for pixel on the CPU (`HEAD64_PROMPT=1` also runs `cascade64.py` itself with a prompt and T5Gemma-2b). The 16 px head is checked the same way against its repository's own `head16.py` and `sample16.py` on a tiny random model (`tests/data/head16_tiny.npz`, from `scripts/head16_fixture.py`); set `SOLSTICE_REPO` and `HEAD16_REPO` (a clone of the [16 px head repository](https://huggingface.co/ThalisAI/solstice-62m-head16-experimental)) to compare the node with the real model and head, pixel for pixel on the CPU. The heavyweight `scripts/check_matrix.py`, `scripts/check_reference.py` and `scripts/check_adapters.py` checks are separate: they need locally installed release files and are not silently skipped as CI passes.
