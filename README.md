<img src="images/logo.png" alt="Solstice logo: a gold pixel-art sun" width="128" align="right">

# Pixel Art Nodes for ComfyUI

[![Get the Solstice 62M model on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Solstice%2062M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-62m-pixel-art)
[![Get the Solstice Prism 60M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%2060M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-60m-t5gemma2b)
[![Get the Solstice Prism 140M text encoder on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Prism%20140M-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-prism-140m-t5gemma2b)
[![Get the Solstice Tileset LoRA on Hugging Face](https://img.shields.io/badge/Hugging%20Face-Tileset%20LoRA-FFD21E?logo=huggingface)](https://huggingface.co/ThalisAI/solstice-tileset-lora)
[![Browse all LoRAs for Solstice 62M on Hugging Face](https://img.shields.io/badge/Hugging%20Face-All%20LoRAs-FFD21E?logo=huggingface)](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)
[![Try the Solstice WebGPU demo on Hugging Face Spaces](https://img.shields.io/badge/Spaces-Try%20WebGPU%20demo-579ACA?logo=huggingface)](https://huggingface.co/spaces/ThalisAI/solstice-62m-webgpu)
[![Join the Thalis AI Discord](https://img.shields.io/badge/Discord-Join%20Thalis%20AI-5865F2?logo=discord&logoColor=white)](https://discord.gg/jnnJCNwfhY)

Generate native 32×32 transparent pixel-art sprites in ComfyUI with [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) or [Nyx Image 36M](https://huggingface.co/Bhoidy/nyx-image-36m). No VAE or KSampler is needed. The pack downloads the models for you, loads LoRAs, draws 16-tile terrain sets and includes sprite cleanup nodes.

Solstice runs in 0.6 to 2.2 GB of GPU memory with the Solstice Prism 60M text encoder (the example workflows' measured peaks), and its LoRAs can be trained on a 4 GB card ([4 GB cards](https://huggingface.co/ThalisAI/solstice-62m-pixel-art#4-gb-cards)).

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

Every example is in ComfyUI's Templates browser (Templates, then Extensions, then comfyui-pixel-art-nodes), or drag an example PNG onto the canvas to load its workflow. The images are the verified outputs, enlarged with nearest-neighbour sampling.

The Solstice examples use Solstice 62M 1.0 (d62-1224) with the ungated Solstice Prism 60M text encoder, so they need no Hugging Face login.

| Solstice, Prism 60M | Solstice, T5Gemma-2b fp8 | Solstice ONNX int8, Prism 60M | Nyx |
|:---:|:---:|:---:|:---:|
| [![Solstice 1.0 Turbo 20-step with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](example_workflows/prism.png)](example_workflows/prism.png) | [![Solstice 1.0 Turbo 20-step with the T5Gemma-2b fp8 text encoder (ungated): golden crown sprite with embedded workflow](example_workflows/solstice.png)](example_workflows/solstice.png) | [![Solstice 1.0 ONNX int8 with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](example_workflows/onnx.png)](example_workflows/onnx.png) | [![Nyx native: golden crown sprite with embedded workflow](example_workflows/nyx.png)](example_workflows/nyx.png)  |
| **VRAM: 1 GB** | **VRAM: 4 GB** | **VRAM: 1 GB** | **VRAM: 1 GB** |

| LoRA | LoRA strength: none, 0.5, 1.0 | Tileset, sheet mode | Tileset, compose mode |
|:---:|:---:|:---:|:---:|
| [![Solstice Turbo 20-step with the Spectral LoRA: a spectral apple sprite with embedded workflow](example_workflows/lora.png)](example_workflows/lora.png) | [![Gold LoRA strength: one red mushroom drawn with no LoRA, then with the Gold LoRA at strength 0.5 and 1.0, with embedded workflow](example_workflows/lora-gold.png)](example_workflows/lora-gold.png) | [![Tileset sheet mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](example_workflows/tileset.png)](example_workflows/tileset.png) | [![Tileset compose mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](example_workflows/tileset-compose.png)](example_workflows/tileset-compose.png) |

- **Solstice + Prism 60M, Solstice + T5Gemma-2b fp8, ONNX, Nyx:** one golden crown with each text encoder, the ONNX weights and the Nyx model, with the workflow's measured peak VRAM. Details: [example_workflows/README.md#basic-sprites](example_workflows/README.md#basic-sprites)
- **LoRA:** the d62-1224 Turbo 20-step model with the [Spectral LoRA](https://huggingface.co/ThalisAI/solstice-spectral-lora) (trigger `spectral style`). Details: [example_workflows/README.md#lora](example_workflows/README.md#lora)
- **LoRA strength:** one prompt and seed drawn three times: without a LoRA, and with the [Gold LoRA](https://huggingface.co/ThalisAI/solstice-gold-lora) (trigger `solid gold`) at strength 0.5 and 1.0. Details: [example_workflows/README.md#lora-strength](example_workflows/README.md#lora-strength)
- **Tileset:** the **Pixel Art Tileset Sampler** draws 16 terrain tiles from two material names, with the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora), in sheet, compose or plain mode. Details: [example_workflows/README.md#tileset](example_workflows/README.md#tileset)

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

| Recolour: source, then four seeds |
|:---:|
| [![Recolour: a green dragon and four red versions of it with the same outline and shading; below, a hand-drawn white and red rocket and four purple versions, with embedded workflow](example_workflows/recolour.png)](example_workflows/recolour.png) |

- **Recolour:** **Pixel Art Shading Guide** keeps a finished sprite's outline and shading while a prompt gives it a new colour, for a sprite drawn in the workflow or your own PNG. Details: [example_workflows/README.md#recolour](example_workflows/README.md#recolour)

| Retexture: source, then four seeds |
|:---:|
| [![Retexture: a green dragon and four versions of it made of pale blue ice; below, a hand-drawn white and red rocket and four gold versions, two of them with a red nose, with embedded workflow](example_workflows/retexture.png)](example_workflows/retexture.png) |

- **Retexture:** **Pixel Art Structure Guide** keeps a finished sprite's shape and dark outline while a prompt fills it with another material, such as ice or gold. Misses are more common than with Recolour, so it draws four seeds. Details: [example_workflows/README.md#retexture](example_workflows/README.md#retexture)

| ControlNet: source, edge map, then four seeds |
|:---:|
| [![ControlNet: a wooden sailing ship with white sails, its edge map in red, green and yellow, and four versions of the same ship made of pink flowers, with embedded workflow](example_workflows/controlnet.png)](example_workflows/controlnet.png) |

- **ControlNet:** **Pixel Art ControlNet** draws a new sprite after the edges, depth, parts, scribble or pose of a finished one, with the [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) files. Details: [example_workflows/README.md#controlnet](example_workflows/README.md#controlnet)

| ControlNet inpaint: source, area to redraw, then four seeds |
|:---:|
| [![ControlNet inpaint: a knight in silver armour, the same knight with the top erased in magenta, and four versions wearing a golden crown, with embedded workflow](example_workflows/controlnet-inpaint.png)](example_workflows/controlnet-inpaint.png) |

- **ControlNet inpaint:** the same nodes erase an area and draw something new there. Every other pixel stays as it was. Details: [example_workflows/README.md#controlnet-inpaint](example_workflows/README.md#controlnet-inpaint)

| ControlNet outline: your drawing, its map, then four seeds; below, with the Isometric LoRA |
|:---:|
| [![ControlNet outline: a black line drawing of a cube, its edge map in green and yellow, and four grey stone crates of the same shape, then the same with the Isometric LoRA, with embedded workflow](example_workflows/controlnet-outline.png)](example_workflows/controlnet-outline.png) |

- **ControlNet outline:** draw a plain outline, and the prompt chooses the material. One outline gives a matching set of objects at the same angle and size. Details: [example_workflows/README.md#controlnet-outline](example_workflows/README.md#controlnet-outline)

| ControlNet rough art: your drawing, then four seeds |
|:---:|
| [![ControlNet rough art: a flat blue shield shape with a yellow cross, and four finished blue shields with a golden cross, with embedded workflow](example_workflows/controlnet-rough.png)](example_workflows/controlnet-rough.png) |

- **ControlNet rough art:** draw the rough shape in flat colours, name the colours in the prompt, and the same nodes draw a finished sprite with that layout. Details: [example_workflows/README.md#controlnet-rough-art](example_workflows/README.md#controlnet-rough-art)

| Two ControlNets: a 3D render, its edge map, then four seeds |
|:---:|
| [![ControlNet, two at once: a small 3D render of a house with a red roof, its edge map in green and yellow, and four pixel-art houses with the same shape and angle, with embedded workflow](example_workflows/controlnet-two.png)](example_workflows/controlnet-two.png) |

- **Two ControlNets at once:** the edge net keeps the shape of a small 3D render, and the rough net puts its colours in the right places. Details: [example_workflows/README.md#controlnet-two-at-once](example_workflows/README.md#controlnet-two-at-once)

| Idle animation: frames | Idle animation: GIF |
|:---:|:---:|
| [![Pixel Art Idle Animation: a black cat sitting, four frames: the base twice, the upper body 1 px lower, then the same with its eyes closed, with embedded workflow](example_workflows/idle-animation.png)](example_workflows/idle-animation.png) | ![Pixel Art Idle Animation: the black cat loop as an animated GIF at 6 fps](example_workflows/idle-animation.gif) |

- **Idle animation:** **Pixel Art Idle Animation** turns one sprite into a 4-frame idle loop (breathing and a blink, a bob, a flickering flame, a bubbling potion or a swaying plant) that keeps the sprite's pixels and colours, and **Pixel Art Save GIF** writes it as a transparent GIF. Details: [example_workflows/README.md#idle-animation](example_workflows/README.md#idle-animation)

| Walk cycle: frames | Walk cycle: GIF |
|:---:|:---:|
| [![Pixel Art Walk Cycle: a small grey robot walking to the right, four frames: legs apart, legs together with the body 1 px up, legs apart with the other leg in front, legs together, with embedded workflow](example_workflows/walk-cycle.png)](example_workflows/walk-cycle.png) | ![Pixel Art Walk Cycle: the robot's walk as an animated GIF at 8 fps](example_workflows/walk-cycle.gif) |

- **Walk cycle:** **Pixel Art Walk Cycle** turns one sprite (or a prompt) into a 4, 6 or 8 frame walk: side view strides with a body bob, the front and back views' step, or a slime's hop. Everything above the hips keeps its pixels; only the legs are redrawn lightly. Details: [example_workflows/README.md#walk-cycle](example_workflows/README.md#walk-cycle)

| Doodle to sprite: grid, sprite |
|:---:|
| [![Doodle to sprite: a marker doodle of a red mushroom on the 32x32 grid, then the sprite drawn from it with the Doodle LoRA, with embedded workflow](example_workflows/doodle-to-sprite.png)](example_workflows/doodle-to-sprite.png) |

- **Doodle to sprite:** **Pixel Art Image To Sprite Grid** puts a doodle or a cut-out picture on the 32×32 grid, and **Pixel Art Edit** (`sdedit`, strength 0.85) redraws it as a clean sprite with the [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) at 0.6, keeping its shape, pose and colours. Details: [example_workflows/README.md#doodle-to-sprite](example_workflows/README.md#doodle-to-sprite)

| Turnaround: front, left, right, back, three-quarter |
|:---:|
| [![Pixel Art Turnaround: an astronaut in a white space suit with a gold visor and a red backpack, drawn from the front, both sides, the back (the whole red backpack) and three-quarter, with embedded workflow](example_workflows/turnaround.png)](example_workflows/turnaround.png) |

- **Turnaround:** **Pixel Art Turnaround** draws one character in front, side, back and three-quarter views from the same seed, with reference attention to the front sprite late in sampling so every view keeps its colours and details; the left side is the mirrored right side. PyTorch only. Details: [example_workflows/README.md#turnaround](example_workflows/README.md#turnaround)

| Expression sheet: neutral, happy, sad, angry, surprised, scared, laughing, sleepy |
|:---:|
| [![Pixel Art Expression Sheet: a red-haired woman's portrait in eight expressions, neutral, happy, sad, angry with furrowed brows, surprised, scared, laughing with closed eyes and sleepy, hair and dress identical in every cell, with embedded workflow](example_workflows/expression-sheet.png)](example_workflows/expression-sheet.png) |

- **Expression sheet:** **Pixel Art Expression Sheet** draws one character in eight facial expressions with the [Portrait LoRA](https://huggingface.co/ThalisAI/solstice-portrait-lora): each expression is drawn from the same seed with reference attention to the neutral sprite and pasted inside a face mask the model finds, so the hair, outfit and colours stay pixel for pixel. Details: [example_workflows/README.md#expression-sheet](example_workflows/README.md#expression-sheet)

| Enemy tiers: green, blue, red, purple, gold, with flames |
|:---:|
| [![Pixel Art Enemy Tiers: a green slime in green, blue, red, purple and gold tiers, each with flames around it, with embedded workflow](example_workflows/enemy-tiers.png)](example_workflows/enemy-tiers.png) |

- **Enemy tiers:** **Pixel Art Enemy Tiers** recolours one monster into colour tiers (green / blue / red / purple / gold, or normal / elite / boss) by turning its main hue in OKLab: the shape, outline, eyes and accents stay exactly as drawn. An effect (aura, flames, frost, poison, shadow) can be drawn around it, and with a model the ring around the body is redrawn so the effect looks drawn rather than stamped. Details: [example_workflows/README.md#enemy-tiers](example_workflows/README.md#enemy-tiers)

| Game-jam kit: one theme, one asset pack |
|:---:|
| [![Game-jam kit: a haunted forest set, a ranger in four views, a torch, four enemies, ten items, the enemies as purple tier 2 and gold tier 3, a panel and a frame 9-patch, and a row of grass and dirt tiles, with embedded workflow](example_workflows/game-jam-kit.png)](example_workflows/game-jam-kit.png) |

- **Game-jam kit:** **Pixel Art Game Jam Theme** turns a short theme into every prompt of a coherent set: a hero turnaround and idle loop, 3-4 enemies with idle loops and Enemy Tiers loops, 8-12 items with inventory slots, a torch loop, a terrain tileset and UI 9-patches. **Pixel Art Asset Pack Export** writes them as one atlas PNG and a manifest JSON; [scripts/game_jam_kit.py](scripts/game_jam_kit.py) runs the same graph headless from a theme file, and a small [playable demo](example_workflows/game-jam-kit/demo/) (static HTML and JS) loads two generated sets. Details: [example_workflows/README.md#game-jam-kit](example_workflows/README.md#game-jam-kit)

| 64 px head: 32 px sprite, 64 px sprite |
|:---:|
| [![Pixel Art Head Sampler: a red potion bottle with a cork, the 32x32 sprite and the 64x64 sprite the 64 px head redrew from it, with embedded workflow](example_workflows/head64.png)](example_workflows/head64.png) |

- **64 px head:** **Pixel Art Head Loader** attaches the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) to the d62-1224 Regular model, and **Pixel Art Head Sampler** draws the 32 px sprite and redraws it at 64×64 with the same design and smoother outlines, or upscales your own 32 px sprites. LoRAs work under the head. The head adds little new detail inside the shapes. The older head for d62-1211 still loads through `hub_revision`. Details: [example_workflows/README.md#64-px-head](example_workflows/README.md#64-px-head)

| Sprite on a background: sprite, background, composite, cohesive |
|:---:|
| [![Pixel Art Sprite Composite: a red fox sprite, a snowy hill with pine trees drawn with the Snowy Landscape LoRA, the fox pasted on the hill, then the same scene after a light img2img pass that redrew the snow and trees around the unchanged fox, with embedded workflow](example_workflows/sprite-composite.png)](example_workflows/sprite-composite.png) |

- **Sprite on a background:** **Pixel Art Sprite Composite** pastes a sprite on a background pixel for pixel (centred, standing on the bottom row or where it was drawn, with offsets and a whole-number scale), and **Pixel Art Inpaint** at strength 0.35 redraws the scene lightly so the two look like one picture: the whole tile, everything but the sprite (the sprite stays pixel for pixel) or only a ring around its edge. The background here comes from the [Snowy Landscape LoRA](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora); any picture works. Details: [example_workflows/README.md#sprite-on-a-background](example_workflows/README.md#sprite-on-a-background)

| 16 px head: 32 px sprite from the same noise, 16 px sprite |
|:---:|
| [![Pixel Art 16 px Head Sampler: a red potion bottle with a cork, the base model's 32x32 sprite from the same starting noise and the native 16x16 sprite the 16 px head drew, with embedded workflow](example_workflows/head16.png)](example_workflows/head16.png) |

- **16 px head:** the same **Pixel Art Head Loader** attaches the [16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16), and **Pixel Art 16 px Head Sampler** draws native 16×16 sprites from the prompt, with binary transparency, a 1 px outline and a colour merge. LoRAs work under the head. The menu has two built-in 16 px heads for the 1.0 (d62-1224) Regular model, in the same repository: `Solstice 62M 16 px head (Hugging Face)`, the downscale head, trained on 32 px sprites reduced to 16 px, and `Solstice 62M 16 px Atlas head (Hugging Face)`, trained on sprites drawn at 16 px. For the d62-1211 beta model, pick the first and set the loader's `hub_revision` to `798d65dda7c91942fca9f3c4ce670f232af85faf` (the beta head, now in the repository's `d62-1211/` folder); the loader checks that the head and the model are the same release. Details: [example_workflows/README.md#16-px-head](example_workflows/README.md#16-px-head)

| 48 px sprites: 32 px sprite, direct, hires fix, partial first pass |
|:---:|
| [![Pixel Art 48 px Sampler: a knight in silver armour with a red cape, a sword and a blue shield as a 32x32 sprite, a new 48x48 one from direct with a straight sword and a taller stance, and 48x48 ones from hires fix and partial first pass that keep the 32x32 pose, with embedded workflow](example_workflows/sprite-48px.png)](example_workflows/sprite-48px.png) |

- **48 px sprites:** **Pixel Art 48 px Sampler** draws 48×48 or 64×64 sprites (`size`) with the normal 32 px Solstice model, with nothing extra to download. It has three methods: `direct` draws a new sprite on the larger canvas, `hires fix` enlarges a finished 32×32 sprite (drawn here or your own PNG) and redraws its detail, and `partial first pass` does nearly the same with fewer model calls. At 64×64, use one of the last two on the Regular model. LoRAs and batches work. Details: [example_workflows/README.md#48-px-sprites](example_workflows/README.md#48-px-sprites)

| Upscale: 32 px sprite, MMPX 64 px, thin lines 96 px, xBR 128 px |
|:---:|
| [![Pixel Art Upscale: a green frog sitting, the 32x32 sprite, then 64x64 with MMPX (smoother diagonals), 96x96 with thin lines (a 1 pixel outline) and 128x128 with xBR (smooth, blended edges), with embedded workflow](example_workflows/upscale.png)](example_workflows/upscale.png) |

- **Upscale:** **Pixel Art Upscale** enlarges finished pixel art without a model, with one of six methods: nearest, Scale2x, Scale3x, MMPX, xBR, or Scale2x / Scale3x with the outline thinned back to 1 px. It works on sprites drawn in the workflow and on your own PNGs. Details: [example_workflows/README.md#upscale](example_workflows/README.md#upscale)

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

LoRAs for Solstice 62M 1.0 (d62-1224) each live in their own repository, with the d62-1211 beta file in its `d62-1211/` folder. Download a LoRA's `.safetensors` file into `ComfyUI/models/loras/`, add **Pixel Art LoRA** right after **Pixel Art Model**, and put the trigger at the start of the prompt. Each card gives the trigger, the strength range and example sheets. Some favourites:

- **Materials and effects:** [Gold](https://huggingface.co/ThalisAI/solstice-gold-lora) · [Ice](https://huggingface.co/ThalisAI/solstice-ice-lora) · [Rarity](https://huggingface.co/ThalisAI/solstice-rarity-lora) · [Tarot](https://huggingface.co/ThalisAI/solstice-tarot-lora) · [Spectral](https://huggingface.co/ThalisAI/solstice-spectral-lora) · [Cyberpunk](https://huggingface.co/ThalisAI/solstice-cyberpunk-lora) · [Watercolour](https://huggingface.co/ThalisAI/solstice-watercolour-lora) · [Van Gogh](https://huggingface.co/ThalisAI/solstice-van-gogh-lora) · [Stained Glass](https://huggingface.co/ThalisAI/solstice-stained-glass-lora) · [Neon Sign](https://huggingface.co/ThalisAI/solstice-neon-sign-lora) · [Alien Vines](https://huggingface.co/ThalisAI/solstice-alien-vines-lora) · [Gradients](https://huggingface.co/ThalisAI/solstice-gradients-lora)
- **Lines, colour and frames:** [Outline](https://huggingface.co/ThalisAI/solstice-outline-lora) · [Black and White](https://huggingface.co/ThalisAI/solstice-black-and-white-lora) · [White Outline](https://huggingface.co/ThalisAI/solstice-white-outline-lora) · [Silhouette](https://huggingface.co/ThalisAI/solstice-silhouette-lora) · [Film](https://huggingface.co/ThalisAI/solstice-film-lora) · [Flat Shade](https://huggingface.co/ThalisAI/solstice-flat-shade-lora) · [Console Era](https://huggingface.co/ThalisAI/solstice-console-era-lora) · [Square Frame](https://huggingface.co/ThalisAI/solstice-square-frame-lora)
- **Scenes:** [Snowy Landscape](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora) · [Desert](https://huggingface.co/ThalisAI/solstice-desert-landscape-lora) · [Coral Reef](https://huggingface.co/ThalisAI/solstice-coral-reef-lora) · [Jungle](https://huggingface.co/ThalisAI/solstice-jungle-lora) · [Autumn Forest](https://huggingface.co/ThalisAI/solstice-autumn-forest-lora) · [Night Sky](https://huggingface.co/ThalisAI/solstice-night-sky-lora) · [Outer Space](https://huggingface.co/ThalisAI/solstice-outer-space-lora) · [City Background](https://huggingface.co/ThalisAI/solstice-city-lora)
- **Subjects:** [Celestial Body](https://huggingface.co/ThalisAI/solstice-celestial-body-lora) · [Sci-Fi Vehicles](https://huggingface.co/ThalisAI/solstice-scifi-vehicles-lora) · [Military Vehicles](https://huggingface.co/ThalisAI/solstice-military-vehicles-lora) · [Mech](https://huggingface.co/ThalisAI/solstice-mech-lora)
- **Posters and prints:** [Art Nouveau](https://huggingface.co/ThalisAI/solstice-art-nouveau-lora) · [Art Deco Travel](https://huggingface.co/ThalisAI/solstice-art-deco-poster-lora) · [Constructivist](https://huggingface.co/ThalisAI/solstice-constructivist-poster-lora) · [Crime Poster](https://huggingface.co/ThalisAI/solstice-crime-poster-lora) · [National Park](https://huggingface.co/ThalisAI/solstice-national-park-poster-lora) · [Psychedelic](https://huggingface.co/ThalisAI/solstice-psychedelic-poster-lora) · [Retro Space](https://huggingface.co/ThalisAI/solstice-retro-space-poster-lora) · [Woodblock Print](https://huggingface.co/ThalisAI/solstice-woodblock-print-lora) · [Postage Stamp](https://huggingface.co/ThalisAI/solstice-postage-stamp-lora)
- **Holidays and accessories:** [Witch Hat](https://huggingface.co/ThalisAI/solstice-witch-hat-lora) · [Carved Pumpkin](https://huggingface.co/ThalisAI/solstice-carved-pumpkin-lora) · [Spiderweb](https://huggingface.co/ThalisAI/solstice-spiderweb-lora) · [Sugar Skull](https://huggingface.co/ThalisAI/solstice-sugar-skull-lora) · [Easter Egg](https://huggingface.co/ThalisAI/solstice-easter-egg-lora) · [Summer Beach](https://huggingface.co/ThalisAI/solstice-summer-beach-lora) · [Birthday Party](https://huggingface.co/ThalisAI/solstice-birthday-party-lora) · [Lunar New Year](https://huggingface.co/ThalisAI/solstice-lunar-new-year-lora) · [Candy Cane](https://huggingface.co/ThalisAI/solstice-candy-cane-lora) · [Ugly Sweater](https://huggingface.co/ThalisAI/solstice-ugly-sweater-lora) · [Snow Globe](https://huggingface.co/ThalisAI/solstice-snow-globe-lora) · [Gift Wrapped](https://huggingface.co/ThalisAI/solstice-gift-wrapped-lora) · [Festive Lights](https://huggingface.co/ThalisAI/solstice-festive-lights-lora)
- **Sliders:** [Light](https://huggingface.co/ThalisAI/solstice-light-slider) · [Warm](https://huggingface.co/ThalisAI/solstice-warm-slider) · [Flatten](https://huggingface.co/ThalisAI/solstice-flatten-slider) · [Wear and Tear](https://huggingface.co/ThalisAI/solstice-wear-tear-slider) · [Scary](https://huggingface.co/ThalisAI/solstice-scary-slider) · [Grime](https://huggingface.co/ThalisAI/solstice-grime-slider)
- **Tools:** [Doodle](https://huggingface.co/ThalisAI/solstice-doodle-lora) (doodle to sprite, with image-to-image) · [Portrait](https://huggingface.co/ThalisAI/solstice-portrait-lora) · [Tileset](https://huggingface.co/ThalisAI/solstice-tileset-lora) (with **Pixel Art Tileset Sampler**)

Sliders have no trigger: the strength is the control, and 0 is the base model.

**[Browse every LoRA for Solstice 62M on Hugging Face](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art)**, including the character LoRAs. They were trained on the Regular model and also work on the Turbo models, where the effect can be stronger: lower the strength if it overshoots. A LoRA fits only the release it was trained on.

## Supported models

**Pixel Art Model** lists every file below, and downloads them from the pinned revision listed in [NOTICE](NOTICE): the fp32 safetensors as `safetensors`, the bf16 and fp8 copies as `safetensors bf16` and `safetensors fp8` (d62-1224: both; d62-1211: bf16), and the ONNX precisions. Default steps and solver come from each checkpoint, and `steps=0` / `solver=checkpoint` use them; the bf16 and fp8 files have the same defaults as the fp32 file.

| Family | Release | Variants (default steps, solver) | Weights | Notes |
|---|---|---|---|---|
| Solstice | **d62-1224** (1.0, current, menu default) | Regular (30, Heun)<br>Guidance (40, Euler)<br>Turbo 20/8/4/2-step (Euler) | safetensors fp32 / bf16 / fp8<br>ONNX fp32 / bf16 / bf16w / int8 | Same architecture as d62-1211, trained on a new, cleaner dataset |
| Solstice | d62-1211 (beta) | Regular (30, Heun)<br>Guidance (40, Euler)<br>Turbo 20/10/5/2-step (Euler) | safetensors fp32 / bf16<br>ONNX fp32 / bf16 / bf16w / int8 | Looped core (3×) and decoder (2×) |
| Solstice | l62-1204 (alpha 3) | Regular (30, Heun)<br>Guidance (40, Euler)<br>Turbo 20/10/5-step (Euler) | safetensors fp32<br>ONNX fp32 / bf16 / bf16w / int8 | |
| Solstice | r80-1202 (alpha 2) | Regular (30, Heun)<br>Turbo 20/10/5-step (Euler) | safetensors fp32<br>ONNX fp32 / bf16 / bf16w / int8 | |
| Solstice | s80-1201 (alpha 1, retired upstream) | Regular (40, Euler)<br>Guidance (40, Euler)<br>Turbo 20/10/5-step (Euler) | safetensors fp32<br>ONNX fp32 / bf16 / bf16w / int8 | ONNX: Regular and Turbo 5/10-step only |
| Solstice | s80-1201-100k | Regular<br>Guidance<br>Turbo 20/10/5-step | safetensors fp32 | |
| Nyx | 36m | Regular (30, Heun) | safetensors | ONNX and pickle files are not supported |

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
- **Regular, 9 or 11 steps:** try the [BNS solver and fitted scheduler](docs/nodes.md#bns-and-fitted-timesteps) separately or together in Pixel Art Sampler.
- **Flare** (faster sampling for d62-1211 Turbo and Guidance models on NVIDIA Blackwell and newer cards, with the optional `solstice_flare` package; what it covers, `if_unsupported`, the allocator flag): [docs/nodes.md#flare-faster-sampling-on-blackwell-cards](docs/nodes.md#flare-faster-sampling-on-blackwell-cards)
- **Formats and LoRA files:** [docs/nodes.md#formats](docs/nodes.md#formats)
- **Guides** (Structure Guide, Shading Guide, Symmetry Guide, Autoguidance), **Item Set Sampler**, **Reranker**, **Edit `flowedit`**, **Recolour** and **Atlas / Atlas Split**: [docs/nodes.md#guides](docs/nodes.md#guides)
- **ControlNet** and **ControlNet Map** (the files and their strengths, inpaint, rough art, how it works, drawing your own maps, what it works with, sources): [docs/nodes.md#controlnet](docs/nodes.md#controlnet)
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
- **48 px Sampler** (48×48 and 64×64 sprites from the 32 px model: the three methods, `switch_level`, your own sprites, how it works, what was tested, sources): [docs/nodes.md#48-px-sprites](docs/nodes.md#48-px-sprites)
- **Upscale** (the six methods and their sizes, matching similar colours, transparency, sources): [docs/nodes.md#upscale](docs/nodes.md#upscale)
- **16 px Head Sampler** (native 16×16 sprites with the 16 px head: the built-in download, sampling, the colour merge, limits): [docs/nodes.md#16-px-head](docs/nodes.md#16-px-head)

## Tests and CI

[GitHub Actions](.github/workflows/test.yml) and [Forgejo Actions](.forgejo/workflows/test.yml) run the weight-free CPU suite on pushes and pull requests against a pinned ComfyUI checkout. Before the tests, a scan of the files the Comfy registry receives (`git ls-files` minus `.comfyignore`) fails on network, process, environment, pickle and `torch.load` calls outside an allowlist ([.github/scripts/scan_allowlist.txt](.github/scripts/scan_allowlist.txt), empty). A tag push publishes to the Comfy registry and creates the GitHub release page ([publish.yml](.github/workflows/publish.yml)); the manual [GitHub release](.github/workflows/github-release.yml) workflow backfills or updates the page for an existing tag. From an environment with the plugin and ComfyUI dependencies installed:

```sh
HF_HUB_OFFLINE=1 PYTHONPATH=/path/to/ComfyUI python -m unittest discover -s tests -v
```

The suite checks node sockets and example graphs, the Solstice Prism conditioning contract, menu and pinned downloads (with a tiny random Prism), solver guidance and self-conditioning, LoRA isolation, mask polarity, repair connectivity, preview pixels and the release inventory. To also check real Prism weights against each repo's own modelling code, set `PIXEL_ART_PRISM_60M` and `PIXEL_ART_PRISM_140M` to full clones of the two Hub repos; without them those two tests report as skipped. The 64 px head's cascade is checked offline against pixels drawn by the head repository's own `cascade64.py` code on a tiny random model (`tests/data/head64_tiny.npz`, from `scripts/head64_fixture.py`); set `SOLSTICE_REPO` to a Solstice 62M clone with the d62-1224 weights and `HEAD64_REPO` to a clone of the [head repository](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) to compare the nodes with the real model and head, pixel for pixel on the CPU (`HEAD64_PROMPT=1` also runs `cascade64.py` itself with a prompt and T5Gemma-2b). The 16 px head is checked the same way against its repository's own `head16.py` and `sample16.py` on a tiny random model (`tests/data/head16_tiny.npz`, from `scripts/head16_fixture.py`); set `SOLSTICE_REPO` and `HEAD16_REPO` (a clone of the [16 px head repository](https://huggingface.co/ThalisAI/solstice-62m-head16)) to compare the node with the real model and head, pixel for pixel on the CPU. The ControlNet maps and a tiny random net are checked against the Solstice repository's own `research/controlnet` code (`tests/data/controlnet_tiny.npz`, from `scripts/controlnet_fixture.py`), and `scripts/check_controlnet.py` compares whole sprites with its `draw_controlnet.py` for all five released nets ([log](verification/controlnet.txt)). The heavyweight `scripts/check_matrix.py`, `scripts/check_reference.py` and `scripts/check_adapters.py` checks are separate: they need locally installed release files and are not silently skipped as CI passes.
