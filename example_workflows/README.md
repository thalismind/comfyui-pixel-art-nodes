# Example workflows

Download an example PNG and drag it onto the ComfyUI canvas to load its workflow. These are the verified outputs enlarged with nearest-neighbor sampling (sprites 8×; tilesets 3×, the seamless sheet on the left and the 16 tiles, 0 to 15, on the right; larger canvases and frame strips 4×); each PNG embeds its canvas graph and API prompt.

The Solstice examples use **d62-1224** (Solstice 62M 1.0) and the Solstice Prism 60M text encoder, which is ungated and downloads on first use, so they need no Hugging Face login. Most use the Turbo 20-step model; Outpaint and the 16 px and 64 px heads use the Regular model. A LoRA works only with the release it was trained on: if you switch a workflow's release, switch its LoRAs too.

The short list is in the [README](../README.md#example-workflows); loader and sampler options are in [docs/nodes.md](../docs/nodes.md).

## Basic sprites

| Solstice, Prism 60M | Solstice, T5Gemma-2b fp8 | Solstice ONNX int8, Prism 60M | Nyx |
|:---:|:---:|:---:|:---:|
| [![Solstice 1.0 Turbo 20-step with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](prism.png)](prism.png) | [![Solstice 1.0 Turbo 20-step with the T5Gemma-2b fp8 text encoder (ungated): golden crown sprite with embedded workflow](solstice.png)](solstice.png) | [![Solstice 1.0 ONNX int8 with the Solstice Prism 60M text encoder: golden crown sprite with embedded workflow](onnx.png)](onnx.png) | [![Nyx native: golden crown sprite with embedded workflow](nyx.png)](nyx.png) |
| **VRAM: 1 GB** | **VRAM: 4 GB** | **VRAM: 1 GB** | **VRAM: 1 GB** |

### VRAM

VRAM is each workflow's measured peak GPU memory as shipped: the ComfyUI process's peak in nvidia-smi (batch 1, CUDA context included), rounded up to the next GB (ComfyUI 0.47.0, the revision CI tests, with PyTorch 2.10 on an RTX A6000, 2026-12-27). The Prism 60M examples peak at 0.6 to 2.2 GB, most near 1 GB. T5Gemma-2b fp8 takes about 2.4 GB of GPU memory, so the basic sprite with it needs 4 GB; the full T5Gemma-2b (`Solstice (HF cache)`; gated: accept its terms on Hugging Face and log in first) takes about 4.9 GB in bf16 or 2.4 GB with `weight_dtype` fp8, and the four examples that use it peak at 5.5 to 5.7 GB (6 GB rounded up). Prism 140M in place of the 60M needs 2 GB.

## LoRA

| LoRA |
| :---: |
| [![Solstice Regular with the Spectral LoRA: a spectral apple sprite with embedded workflow](lora.png)](lora.png) |

- **LoRA:** the d62-1224 Turbo 20-step model with the Spectral LoRA (trigger `spectral style`). Save `spectral.safetensors` from [Solstice Spectral LoRA](https://huggingface.co/ThalisAI/solstice-spectral-lora) into `ComfyUI/models/loras/`.

### LoRA strength

| LoRA strength: none, 0.5, 1.0 |
| :---: |
| [![Gold LoRA strength: one red mushroom drawn with no LoRA, then with the Gold LoRA at strength 0.5 and 1.0, with embedded workflow](lora-gold.png)](lora-gold.png) |

- **LoRA strength:** the d62-1224 Turbo 20-step model draws "solid gold, red mushroom with white spots and a pale stem, front view" three times from seed 2: with no LoRA, and through two **Pixel Art LoRA** nodes holding the [Gold LoRA](https://huggingface.co/ThalisAI/solstice-gold-lora) at strength 0.5 and 1.0. Save `gold.safetensors` from that repository as `ComfyUI/models/loras/gold.safetensors`.
- Without the LoRA the trigger words alone leave the cap red. At 0.5 the mushroom is gold and keeps its spots as bright flecks; at 1.0 it is smooth solid gold. How far 0.5 goes depends on the subject and the seed.
- Each LoRA node branches from the same **Pixel Art Model**, so the three samplers share the model and the prompt and differ only in strength. Other LoRAs for this release are listed on [Hugging Face](https://huggingface.co/models?other=base_model:adapter:ThalisAI/solstice-62m-pixel-art).

## Tileset

| Tileset, sheet mode | Tileset, compose mode |
| :---: | :---: |
| [![Tileset sheet mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](tileset.png)](tileset.png) | [![Tileset compose mode: grey cobblestones on green moss, the wrap-around sheet and its 16 Wang tiles, with embedded workflow](tileset-compose.png)](tileset-compose.png) |

- **Tileset:** the **Pixel Art Tileset Sampler** draws 16 terrain tiles from two material names. The examples use "grey cobblestones" (the upper material) on "green moss", seed 2; plain materials with clear texture read best at 32 px (moss, dirt, cobblestones, sand, water, snow, rock). Put `tileset.safetensors` from the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) in `ComfyUI/models/loras/`. Tiles 0 to 15 save as files 1 to 16, numbered as on its model card; the second Save Image writes the sheet.
  - **sheet** (default) samples the tiles together on one seamless sheet, with overlapping windows averaged as in MultiDiffusion ([Bar-Tal et al. 2023](https://arxiv.org/abs/2302.08113)); `seam_px` makes matching edges identical.
  - **compose** makes tile0 and tile15 wrap and rebuilds the other tiles from their pixels.
  - **plain** draws each tile as the LoRA does. compose and plain take the `pixel_art` solvers and `pixel_art_uniform` only.
  - Every mode gives the same tiles as the release's `generate.py --tileset` for the same seed.
  - The tileset examples (and the game-jam kit's terrain) use the d62-1224 Turbo 20-step model. If a material comes out soft, try the Regular model.

## Region grid

| Region grid, jungle trees | Region grid, seasons village | Region grid, tall figure |
| :---: | :---: | :---: |
| [![Region Grid Sampler: a 64x64 clump of jungle trees, crown cells over trunk cells, with embedded workflow](jungle-trees.png)](jungle-trees.png) | [![Region Grid Sampler: a 64x64 village of stone cottages, flowers top left, green bushes top right, orange leaves bottom left, snow bottom right, with embedded workflow](seasons-village.png)](seasons-village.png) | [![Region Grid Sampler: a 32x64 knight in steel plate armour, head and torso cell over a legs cell, with embedded workflow](knight-tall.png)](knight-tall.png) |

- **Pixel Art Region Grid Sampler** draws a canvas of `columns` x `rows` 32×32 cells, each with its own prompt, as one connected piece. Each cell prompt is the global `prompt` followed by one line of `cell_prompts` (reading order), so write the whole subject once and only the change per cell. Every step also runs seam windows that straddle the cell borders, in the way of MultiDiffusion ([Bar-Tal et al. 2023](https://arxiv.org/abs/2302.08113)):
  - **`seams`:** `blend` (default) gives each seam window the mean of the cell prompts it covers; `global` the global prompt (muddier cells); `none` draws separate sprites.
  - **`seam_weight`** (default 0.3) weighs the seam windows against the cell windows; lower keeps each cell closer to its own prompt, and the borders are still joined.
  - Each window still asks for the whole subject, so a single object on a 2x2 grid repeats: a tree becomes a clump of trunks, a cottage a cluster of houses. That suits scenes like the jungle and the village above. Outputs: the canvas, its transparency mask and the cells as a batch.
- **Seasons village:** "small stone cottage with a red roof" on a 2x2 grid with one season per cell. Each window draws a whole cottage, so a single object becomes a cluster of houses: here a village whose corners are spring, summer, autumn and winter.
- **Jungle trees:** a 2x2 grid with crown prompts in the top cells and trunk prompts in the bottom cells (`seams=blend`, `seam_weight` 0.3) gives one dense clump of trees with a shared canopy. Cell prompts are joined to the global prompt with a space, so the global prompt here ends with a comma ("one large tree," + "leafy green tree crown, dense foliage"). Each trunk cell draws its own trunk, which suits a forest clump; a single 64 px tree needs another approach. The image was rendered on a CUDA GPU; ComfyUI draws a seed's noise differently on CPU and on CUDA, so the same workflow on the CPU gives a different clump.
- **Tall figure:** a 1x2 grid (32x64) with an empty global prompt: the top cell is the caption plus "head, shoulders and torso of a knight in steel plate armour", the bottom cell only "armoured legs and steel boots". A bottom prompt that repeats the caption draws a second, smaller figure; on Solstice 62M 1.0 the bare body-part prompt gave one tall knight on 3 of 4 seeds with the Regular model and 1 of 4 with Turbo 20-step, while a woman and a wizard mostly failed ([tests](https://github.com/thalismind/solstice-62m/tree/main/research/regional-prompting)).

## Outpaint

| Outpaint |
| :---: |
| [![Outpaint: a 32x32 stone cottage extended to 96x32 with a green tree on each side, with embedded workflow](outpaint-cottage.png)](outpaint-cottage.png) |

- **Pixel Art Outpaint** puts a sprite (RGBA from the Sampler, or Load Image's IMAGE and MASK) on a larger canvas and draws the new area around it, leaving the sprite's pixels unchanged. Pad each side by a multiple of 16 pixels; plan 32 pixels of new canvas for each new object, since narrower strips get parts of objects.
- Every step runs the model on 32×32 windows of the whole canvas, averaged with a taper as in the Region Grid Sampler, and puts the known pixels back on their noise path. Windows over new pixels take the prompt of their side (`left_prompt`, ...), so name only what goes there ("green tree"); the global `prompt` describes the whole scene and is used where a side prompt is empty. Without side prompts the new area tends to repeat the sprite.
- The example draws the cottage with the Pixel Art Sampler and extends it in the same workflow; the cottage stays unchanged and a tree grows on each side. To extend a figure downward, use a bare body-part prompt for the new side ("armoured legs and steel boots") and only 16 pixels of new canvas.

## Prompt blend

| Prompt blend |
| :---: |
| [![Prompt Blend: eight frames of one tree from summer leaves through orange autumn leaves to bare snowy branches, with embedded workflow](seasons-gradient.png)](seasons-gradient.png) |

- **Pixel Art Prompt Blend** interpolates two Pixel Art Text Encode outputs (tokens and pooled vector) over `frames`, optionally through a `middle` prompt at the halfway frame. **Pixel Art Sampler** draws one sprite per frame, all from the seed's noise, so the layout stays while the prompt changes; Save Image writes the frames as files 1 to `frames`. Native safetensors only.
- The example goes summer, autumn, winter: a middle season makes the change smoother than a straight summer-to-winter blend, where snow appears from the second frame.

## Palette

| Palette: none, PICO-8, Game Boy, from a reference image |
| :---: |
| [![Pixel Art Palette: one treasure chest drawn four times from the same seed, with no palette, the PICO-8 palette, the Game Boy palette and the colours of a reference image, with embedded workflow](palette.png)](palette.png) |

- **Pixel Art Palette** makes a palette from a preset (PICO-8, NES, Game Boy, Endesga 32), a `#rrggbb` list, or a reference image (Load Image's IMAGE and MASK), and plugs into the optional `palette` input of Pixel Art Sampler, Region Grid Sampler and Outpaint. Its `swatch` output goes to Preview Image; `hex` lists the colours.
- **Palette lock** (`guide+snap`, the default): the sampler's estimate is pulled toward each pixel's nearest palette colour from t = `t_max` (default 0.5) on, with a weight that rises from 0 to `strength` at the end (`schedule` ramp), and every opaque pixel of the result is snapped to the palette. The sprite is drawn in the palette rather than quantised afterwards: flat fills and fewer stray pixels, with the drawing and the prompt's colours kept. Earlier starts (0.75, 1) or `schedule` flat from 0.5 recolour the subject (a red dragon turns brown in PICO-8) or redraw it. `guide` pulls without the snap, `snap` only snaps the result (with optional `dither`: [ordered dithering](https://en.wikipedia.org/wiki/Ordered_dithering) with a 4×4 Bayer matrix), and `scheme` leans the sprite's hues toward the palette's 2-4 colours (lightness and shading kept, no exact colours; `strength` 0.6, `t_max` 0.6).
- **Matching:** `match` colour measures nearest colour in [OKLab](https://bottosson.github.io/posts/oklab/) with the colour axes counted twice (keeps reds red; `distance` rgb is plain RGB); tone spreads each sprite's light-to-dark range over the palette's and matches on lightness alone, which suits Game Boy greens and two-colour sets; `auto` (default) picks tone for two-colour and single-hue palettes. `sprite_colors` 6 keeps only the six entries each sprite uses most (cleaner sprites from big palettes such as NES or Endesga 32); `outline` 0.2 turns opaque pixels darker than that OKLab lightness black, for palettes without black.
- **From a reference image:** `max_colors` (default 8), `method` (`most_common`, `median_cut`, `k_means`, `octree`), `bits` per channel before counting (default 5, so near-identical shades merge), `merge` (join picked colours closer than this), `min_share`, `keep_darkest` (keep the outline colour), `ignore_background` and `sort`. `fit_to_image` cuts a preset or list down to the `max_colors` entries the reference image uses most. The example's reference is [palette-reference.png](palette-reference.png): copy it to `ComfyUI/input/`.
- **Pixel Art Palette Snap** quantizes any IMAGE to a palette after the fact.
- **Lospec palettes by name** (`sweetie-16`): install [Pixel Art Lospec Palettes](https://github.com/thalismind/comfyui-pixel-art-lospec), a separate pack because it fetches palettes from lospec.com. Its **Pixel Art Lospec Palette** node gives the palette's `hex` (connect it to Pixel Art Palette's `custom_hex` with `source=custom`), a swatch and the author credit. Workflows saved with that node keep working once the pack is installed. Without it, paste the palette's `#rrggbb` list into `custom_hex`.

## Edit

| Edit: before, after | Edit with the Gradients LoRA: before, after |
| :---: | :---: |
| [![Pixel Art Edit: a knight in blue armour, then the same knight with a red cape, with embedded workflow](edit.png)](edit.png) | [![Pixel Art Edit with the Gradients LoRA: a steel sword, then the same sword with a blade that runs from red to yellow and a red grip, with embedded workflow](edit-gradients.png)](edit-gradients.png) |

- **Pixel Art Edit** redraws an existing 32×32 sprite (a Sampler output, or Load Image's IMAGE and MASK) with a new prompt. `rf_inversion` (default, [Rout et al. 2024](https://arxiv.org/abs/2410.10792)) runs the sprite back to noise with its own prompt (`source_conditioning`, optional) and samples it again with the new one, pulled toward the original for the first `eta_steps` steps (eta 0.9 for 3 of 30 on the Regular model; 1-3 steps on Turbo 10-step, 1 on Turbo 5-step; on Turbo 2-step use `flowedit`). What the prompt does not change stays almost pixel for pixel. `sdedit` ([Meng et al. 2021](https://arxiv.org/abs/2108.01073)) noises the sprite to `strength` and samples from there. Prompt the whole new sprite, not only the change; the optional `palette` input works as on the samplers.
- **Edit:** the Sampler draws "knight in blue steel plate armour with a visored helmet, holding a sword"; Edit redraws it with "..., wearing a long red cape": the same knight, now with a cape.
- **Edit with the Gradients LoRA:** a plain steel sword, edited on a branch of the model with the [Gradients LoRA](https://huggingface.co/ThalisAI/solstice-gradients-lora) at 0.8 and "banded gradient, sword with a red to yellow gradient blade, side view": the sword keeps its outline and gets a red to yellow blade (the grip changes colour too). This example uses the d62-1224 Turbo 20-step model, seed 5. Save `gradients.safetensors` from that repo in `ComfyUI/models/loras/`.

## Shape first

| Shape first: top 4 of 32 |
| :---: |
| [![Shape first: four round wooden shields with iron rims, front view, the best 4 of 32 drawn into a circle silhouette with symmetry and reranked, with embedded workflow](shape-first.png)](shape-first.png) |

- **Pixel Art Structure Guide** (`shape` circle, strength 1, `t_end` 0.3) pulls the sampler's estimate into a round silhouette while the composition forms, and **Pixel Art Symmetry Guide** (strength 1 on t 0.5 to 1) makes it mirror-symmetric; both chain into the Sampler's `guides` input. The Sampler draws `batch_size` 32 sprites with d62-1224 Turbo 8-step, sprite i from seed 2000 + i, and **Pixel Art Reranker** (`metric` structure, with the same guides connected so silhouette match and mirror symmetry count too) keeps the best 4; its `ranked` output previews all 32 best first and `report` lists every score. "round wooden shield with an iron rim, front view" comes out as round plank shields with iron rims, front on. The `shield` preset is a pointed heater-shield outline and turns the same prompt into heater shields; pick the preset that matches the shape in the prompt.
- The image was rendered on a CUDA GPU; ComfyUI draws a seed's noise differently on CPU and on CUDA, so the same workflow on the CPU gives other shields. 32 Turbo 8-step sprites take under a second on a GPU.
- Swap the preset for your own silhouette (`shape` mask: a MASK with 1 on the sprite, or Load Image's MASK of a shape PNG with `invert_mask` on) or a closed outline drawing (`outline (filled)`). Leave the Symmetry Guide out, or use 0.5, for characters holding something.

## Recolour

| Recolour: source, then four seeds |
| :---: |
| [![Recolour: a green dragon and four red versions of it with the same outline and shading; below, a hand-drawn white and red rocket and four purple versions, with embedded workflow](recolour.png)](recolour.png) |

- **Pixel Art Shading Guide** keeps a finished sprite's outline and its light and dark while the prompt gives the new colour. The guide goes into the Sampler's `guides` input.
- **Top row:** the d62-1224 Turbo 20-step model draws "green dragon with spread wings, side view" (seed 42), and the guide redraws it as "red dragon with spread wings, side view". **Bottom row:** Load Image opens your own PNG, here a hand-drawn rocket saved at 8×, redrawn as "purple rocket, front view". Copy [recolour-retexture-input.png](recolour-retexture-input.png) to `ComfyUI/input/`, or pick your own picture. It needs a transparent background.
- **Prompt:** `<new colour> <subject>, <view>`. Put the colour first and leave the old one out.
- Each sampler draws 4 seeds (`batch_size` 4, seeds 1 to 4). They differ in small things: here one rocket keeps its orange flame. Keep the one you like or change `seed`.
- In 0.7.0 and older, lower `strength` to 0.1-0.3 for white, pink or yellow versions of a near-black sprite. Newer versions don't need it. All settings and limits: [docs/nodes.md#recolour-a-sprite-with-a-prompt](../docs/nodes.md#recolour-a-sprite-with-a-prompt).

## Retexture

| Retexture: source, then four seeds |
| :---: |
| [![Retexture: a green dragon and four versions of it made of pale blue ice; below, a hand-drawn white and red rocket and four gold versions, two of them with a red nose, with embedded workflow](retexture.png)](retexture.png) |

- **Pixel Art Structure Guide** with the sprite on its `source` input keeps the shape and the dark outline, and the prompt fills it with another material. `exact` is on; leave it on.
- **Top row:** the same dragon, redrawn as "dragon with spread wings made of ice, side view". **Bottom row:** the same rocket PNG as "rocket made of solid gold, front view".
- **Prompt:** `<subject> made of <material>, <view>`. Always name the subject.
- Everything inside the outline is redrawn: the rocket loses its window, and two of the four keep a red nose. Expect to pick from a few seeds. Autumn leaves, and thin weapons and tools, often miss. All settings and limits: [docs/nodes.md#retexture-a-sprite](../docs/nodes.md#retexture-a-sprite).

## ControlNet

| ControlNet: source, edge map, then four seeds |
| :---: |
| [![ControlNet: a wooden sailing ship with white sails, its edge map in red, green and yellow, and four versions of the same ship made of pink flowers, with embedded workflow](controlnet.png)](controlnet.png) |

- **Before you run it:** save `edge.safetensors` from [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet/`.
- The d62-1224 Turbo 20-step model draws "wooden sailing ship with white sails, side view" (seed 42). **Pixel Art ControlNet Map** finds its edges, and **Pixel Art ControlNet** makes the model follow them while it draws "sailing ship made of pink flowers, side view" four times (seeds 1 to 4).
- **Your own sprite:** use Load Image with a transparent PNG, and connect IMAGE to `source` and MASK to `source_mask`.
- **Other maps** (depth, segmentation, scribble, pose): change `kind`, `control_net` and `strength` together. Strengths, maps you draw yourself and limits: [docs/nodes.md#controlnet](../docs/nodes.md#controlnet).

## ControlNet inpaint

| ControlNet inpaint: source, area to redraw, then four seeds |
| :---: |
| [![ControlNet inpaint: a knight in silver armour, the same knight with the top erased in magenta, and four versions wearing a golden crown, with embedded workflow](controlnet-inpaint.png)](controlnet-inpaint.png) |

- **Before you run it:** save `inpaint.safetensors` from [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet/`.
- The d62-1224 Turbo 20-step model draws "knight in silver armour, front view" (seed 42). **Pixel Art ControlNet Map** erases the top 13 rows, and the model fills them as "knight in silver armour wearing a golden crown, front view" four times (seeds 1 to 4). In all four the crown sits on a helmet without its visor, and the rest of the knight is the same.
- **The area:** `width` and `height` of **Area to redraw** set the box, and `x` and `y` of **Place the area** move it. It must hold the old part completely, with room for the new one. For another shape, connect Pixel Art Item Mask or a painted 32×32 mask to `edit_mask`.
- **Your own sprite:** use Load Image with a transparent PNG, and connect IMAGE to `source` and MASK to `source_mask`. Prompt the whole new sprite.
- Settings and limits: [docs/nodes.md#inpaint](../docs/nodes.md#inpaint).

## ControlNet outline

| ControlNet outline: your drawing, its map, then four seeds; below, with the Isometric LoRA |
| :---: |
| [![ControlNet outline: a black line drawing of a cube, its edge map in green and yellow, and four grey stone crates of the same shape, then the same with the Isometric LoRA, with embedded workflow](controlnet-outline.png)](controlnet-outline.png) |

- **Before you run it:** save `edge.safetensors` from [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet/`, save `isometric.safetensors` from the [Isometric LoRA](https://huggingface.co/ThalisAI/solstice-isometric-lora) into `ComfyUI/models/loras/`, and copy [controlnet-outline-input.png](controlnet-outline-input.png) to `ComfyUI/input/`. To run without the LoRA, select the lower row and press Ctrl+M.
- Load Image opens the drawing, black lines on white, saved at 8×. **Pixel Art ControlNet Map** has `line_drawing` on, so it fills what the lines close off. The d62-1224 Turbo 20-step model then draws "grey stone crate" four times (seeds 42 to 45) with the edge net at 0.6. The lower row adds the LoRA at 0.5 and its trigger, "isomtrx, grey stone crate", at the same seeds.
- **Make a set:** keep the outline and change the prompt, such as "block of light blue ice" or "wooden crate with metal corners".
- **Your own outline:** a 32×32 canvas with a black 1-pixel pen, on white or transparent. Close the outline. **Keep `line_drawing` on:** with it off, lines on a transparent background give hollow sprites, without an error.
- Settings and limits: [docs/nodes.md#line-drawings](../docs/nodes.md#line-drawings). More outlines to try, and the same with `generate.py`: [One outline, a matching set](https://github.com/thalismind/solstice-62m/blob/main/docs/techniques.md#one-outline-a-matching-set).

## ControlNet rough art

| ControlNet rough art: your drawing, then four seeds |
| :---: |
| [![ControlNet rough art: a flat blue shield shape with a yellow cross, and four finished blue shields with a golden cross, with embedded workflow](controlnet-rough.png)](controlnet-rough.png) |

- **Before you run it:** save `rough.safetensors` from [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet/`, and copy [controlnet-rough-input.png](controlnet-rough-input.png) to `ComfyUI/input/`.
- Load Image opens the drawing, a flat blue shield with a yellow cross, saved at 8×. **Pixel Art ControlNet Map** reads it as 32×32 pixels, and the d62-1224 Turbo 20-step model draws "blue shield with a gold cross, front view" four times (seeds 1 to 4). All four keep the place and size of the shield and its cross. The flat top edge became a curved one.
- **Your own drawing:** 32×32 pixels with a transparent background, in a few flat colours, without an outline or shading. Name the colours in the prompt.
- **To keep your exact colours,** try [Doodle To Sprite](#doodle-to-sprite), which needs no ControlNet file. In our test it kept the colours better, but its sprites looked finished less often.
- Settings, test results and how it works: [docs/nodes.md#rough-art](../docs/nodes.md#rough-art).

## ControlNet two at once

| Two ControlNets: a 3D render, its edge map, then four seeds |
| :---: |
| [![ControlNet, two at once: a small 3D render of a house with a red roof, its edge map in green and yellow, and four pixel-art houses with the same shape and angle, with embedded workflow](controlnet-two.png)](controlnet-two.png) |

- **Before you run it:** save `edge.safetensors` and `rough.safetensors` from [Solstice 62M ControlNet](https://huggingface.co/ThalisAI/solstice-62m-controlnet) into `ComfyUI/models/controlnet/`, and copy [controlnet-two-input.png](controlnet-two-input.png) to `ComfyUI/input/`.
- Load Image opens a 32×32 render of a simple 3D house, saved at 8×. Two **Pixel Art ControlNet Map** nodes read it, one as edges and one as rough art. Two **Pixel Art ControlNet** nodes in a row add both nets to the d62-1224 Turbo 20-step model, edge at 0.6 and rough at 1.2.
- **Name only the parts that this view shows,** and the view.
- Which pairs help and which don't: [docs/nodes.md#two-controlnets-at-once](../docs/nodes.md#two-controlnets-at-once).

## Idle animation

| Idle animation: frames | Idle animation: GIF |
| :---: | :---: |
| [![Pixel Art Idle Animation: a black cat sitting, four frames: the base twice, the upper body 1 px lower, then the same with its eyes closed, with embedded workflow](idle-animation.png)](idle-animation.png) | ![Pixel Art Idle Animation: the black cat loop as an animated GIF at 6 fps](idle-animation.gif) |

- **Pixel Art Idle Animation** makes a 2-4 frame idle loop from one 32×32 sprite and keeps the sprite as it is: a 1 px motion drawn the way pixel artists do it, plus a model redraw limited to the part that should move, with every frame snapped to the sprite's own colours. Give it the prompt the sprite was drawn with; `auto` picks the mode from the prompt's words. Outputs: `frames` (a batch for Save Animated WEBP, Pixel Art Save GIF or Pixel Art Atlas), `transparency`, `sheet` (the frames left to right) and the `mode` used.
- **Example:** the d62-1224 Turbo 20-step model draws "black cat with yellow eyes, sitting, front view, facing the viewer" (seed 42); `auto` picks `body`: the base twice, the upper body 1 px lower, then the same with the eyes closed by FlowEdit toward "black cat with closed eyes, ...". **Pixel Art Save GIF** writes the loop at 6 fps, 8×, with transparency; Save Image writes the sheet.
- Other subjects: torches, candles and campfires (`flame`), potions and bottles (`liquid`), ghosts and fairies (`float`), plants (`sway`). Modes, inputs and limits: [docs/nodes.md#idle-animation](../docs/nodes.md#idle-animation).

## Walk cycle

| Walk cycle: frames | Walk cycle: GIF |
| :---: | :---: |
| [![Pixel Art Walk Cycle: a small grey robot walking to the right, four frames: legs apart, legs together with the body 1 px up, legs apart with the other leg in front, legs together, with embedded workflow](walk-cycle.png)](walk-cycle.png) | ![Pixel Art Walk Cycle: the robot's walk as an animated GIF at 8 fps](walk-cycle.gif) |

- **Pixel Art Walk Cycle** makes a 4, 6 or 8 frame walk from one 32×32 sprite, or from its prompt and seed when no image is connected (as here). Side view: the legs are sheared into a stride for the contact poses and closed for the passing poses with the body 1 px up, and the second half of the cycle puts the other leg in front; front and back views: one foot raised, then the other; slimes hop. Only the leg pixels are then redrawn lightly (from t 0.35, with attention to the sprite), so everything above the hips stays exactly, and every frame keeps the sprite's colours. Outputs: `frames`, `transparency`, `sheet` and `info` (the view, kind and method used).
- **Example:** the d62-1224 Turbo 20-step model draws "small grey robot with glowing blue eyes and metal legs, walking, side view, facing right" (seed 42), already mid-stride, so the node closes the legs for the passing poses. **Pixel Art Save GIF** writes the loop at 8 fps, 8×; Save Image writes the sheet.
- Cats, dogs and horses move both leg pairs (`kind` quadruped); `method` redraw draws the legs 12 times and picks the strides (livelier, changes more between frames). Inputs and limits: [docs/nodes.md#walk-cycle](../docs/nodes.md#walk-cycle).

## Doodle to sprite

| Doodle to sprite: grid, sprite |
| :---: |
| [![Doodle to sprite: a marker doodle of a red mushroom on the 32x32 grid, then the sprite drawn from it with the Doodle LoRA, with embedded workflow](doodle-to-sprite.png)](doodle-to-sprite.png) |

- **Chain:** Load Image → **Connected Corner Chroma Key** (all corners, tolerance 30: removes the white paper, keeps the white spots inside the drawing) → **Pixel Art Image To Sprite Grid** → **Pixel Art Edit** with `mode` `sdedit` and `strength` 0.85, on a model with the [Doodle LoRA](https://huggingface.co/ThalisAI/solstice-doodle-lora) at 0.6. The prompt names the subject ("red mushroom with white spots"). Save `doodle.safetensors` from that repo in `ComfyUI/models/loras/` and copy [doodle-to-sprite-input.png](doodle-to-sprite-input.png) to `ComfyUI/input/`.
- **Pixel Art Image To Sprite Grid** crops the cut-out to its visible part, shrinks it with a box filter so its long side spans `cells` (default 28) of the 32 pixels, centres it, and makes the alpha binary (a cell is opaque when more than `alpha_cut` of it is covered). A picture up to 32×32 passes through pixel for pixel. Use Load Image's mask (transparent PNGs) or a keying node first: an opaque picture becomes a filled rectangle.
- **Settings:** Turbo 20-step, strength 0.85, seed 3. Lower strengths keep more of the drawing and its sketchiness; higher ones redraw more of it. The LoRA matters most for rough pen and crayon drawings; clean flat-colour doodles already work without it (remove the LoRA node). On the Regular model use strength 0.7: at the same strength Turbo keeps more of the drawing (Turbo 0.85 is close to Regular 0.7). Uncoloured line art stays pale at 0.7; for it use `generate.py --strength 0.85 --reference-image ... --reference-until 0.2` from the [Solstice 62M](https://huggingface.co/ThalisAI/solstice-62m-pixel-art) repo.
- **The example image** is this workflow's output through ComfyUI on a CUDA GPU. The CPU can draw a different mushroom from the same grid (the earlier example image, computed with the pack's code on the CPU, did).

## Equipment swap

| Knight, axe swap, helmet alone, bareheaded, paper doll |
| :---: |
| [![Equipment swap: a knight with a sword; the same knight with a battle axe; his helmet alone; the knight bareheaded; the helmet layered back on, with embedded workflow](equipment-swap.png)](equipment-swap.png) |

- The Sampler draws "knight in steel plate armour with a visored helmet, holding a sword" (seed 43).
- **Swap:** **Pixel Art Item Mask** compares the sprite's caption with "..., holding a battle axe" and marks where the two disagree (the blade), plus the empty pixels within 3 of it (`room`); **Pixel Art Inpaint** redraws only those pixels with the axe caption. Every other pixel is the original's.
- **Extraction:** a second Item Mask with "...with a golden visored helmet..." (a recolour query finds the item; `room` 0) marks the helmet; **Pixel Art Item Extract** cuts it out, centres it and completes it with "steel knight helmet with a visor" in the helmet's own colours. The mask took the top of the shoulder plates too, so the helmet comes out wide.
- **Paper doll:** Inpaint with "..., bare head with short brown hair, ..." on the helmet mask gives the bareheaded knight, and **Pixel Art Paper Doll** layers the extracted helmet (`layer` output, `front`) back on. Hats and helmets remove cleanly; held weapons usually come back on removal (the hand implies them).
- Recolours: Item Mask `colour` set to the old colour, then Inpaint at `strength` 0.85 with `keep_silhouette`.
- **Limits:** recolours and weapon swaps are reliable; headgear swaps and additions are weak; held weapons cannot be removed; thin items (staff, whip) extract poorly; worn clothing is never removed (the character stays clothed).

## Turnaround

| Turnaround: front, left, right, back, three-quarter |
| :---: |
| [![Pixel Art Turnaround: an astronaut in a white space suit with a gold visor and a red backpack, drawn from the front, both sides, the back (the whole red backpack) and three-quarter, with embedded workflow](turnaround.png)](turnaround.png) |

- **Pixel Art Turnaround** draws the front first, then every other view from the same seed with only the prompt's `<view>` words changed, with reference attention to the front sprite for t ≤ 0.6: the pose comes from the prompt, the colours and details from the front. The left side is the right side mirrored. Outputs: `views` (a batch), `transparency`, `sheet` (left to right: front, left, right, back, three-quarter) and `labels`.
- **Example:** the d62-1224 Turbo 20-step model, "astronaut in a white space suit with a gold visor and a red backpack, standing, full body, <view>", seed 1, all five views. The back shows the whole red backpack; the side views lean toward three-quarter, as the model draws them for this seed. Save Image writes the sheet and the five views.
- If one view comes out wrong for a seed, reroll just that view (`reroll` `back: 1`). Connect your own 32×32 sprite to `front` to turn an existing sprite. Inputs and limits: [docs/nodes.md#turnaround](../docs/nodes.md#turnaround). PyTorch only: no ONNX.

## Expression sheet

| Expression sheet: neutral, happy, sad, angry, surprised, scared, laughing, sleepy |
| :---: |
| [![Pixel Art Expression Sheet: a red-haired woman's portrait in eight expressions, neutral, happy, sad, angry with furrowed brows, surprised, scared, laughing with closed eyes and sleepy, hair and dress identical in every cell, with embedded workflow](expression-sheet.png)](expression-sheet.png) |

- **Pixel Art Expression Sheet** draws the neutral sprite, finds its face with DiffEdit (the model's predictions under the neutral prompt and each expression prompt differ at the eyes, brows and mouth), draws every expression from the same seed with reference attention to the neutral sprite, pastes each inside the face mask and snaps it to the neutral sprite's colours. Outputs: `frames` (a batch), `transparency`, `sheet` (left to right in the `expressions` order), `face_mask` and `prompts`.
- **Example:** the d62-1224 Turbo 20-step model with the [Portrait LoRA](https://huggingface.co/ThalisAI/solstice-portrait-lora) at 1.0 (save `portrait.safetensors` from that repository into `ComfyUI/models/loras/`), "portrait, adult woman, pale skin, long red hair, green dress, <expression>, front view, facing the viewer", seed 7, the eight default expressions with the default face-part words. Sad gets raised brows and a downturned mouth, angry furrowed brows, laughing and sleepy closed eyes; the hair and the dress are the same pixels in every cell. Save Image writes the sheet and the eight frames.
- Connect your own 32×32 sprite to `image` and give its caption with `<expression>`; edit the word table for other expressions (`winking: winking, one eye closed`); `reroll` `sad: 1` redraws one cell. On full-body sprites only neutral, angry, surprised and eyes closed read. Inputs and limits: [docs/nodes.md#expression-sheet](../docs/nodes.md#expression-sheet). PyTorch only: no ONNX.

## Enemy tiers

| Enemy tiers: green, blue, red, purple, gold, with flames |
| :---: |
| [![Pixel Art Enemy Tiers: a green slime in green, blue, red, purple and gold tiers, each with flames around it, with embedded workflow](enemy-tiers.png)](enemy-tiers.png) |

- **Pixel Art Enemy Tiers** makes the classic RPG palette tiers of one monster: the sprite's main hue is turned to each tier's hue in OKLab (lightness steps kept, so the shading ramp survives), dark outline pixels, eyes and accents of other hues are kept, and the shape never changes. Then an optional effect is drawn on the empty pixels around it; with `model`, `clip` and the sprite's `prompt` connected, `refine` 0.5 redraws only a 4 px ring around the body with the effect in the prompt, starting from the drawn effect. Outputs: `tiers` (a batch), `transparency`, `sheet`, `labels` and `recoloured` (1 on the turned pixels).
- **Example:** the d62-1224 Turbo 20-step model, "green slime", seed 42; tiers green, blue, red, purple and gold with `flames` and `refine` 0.5. Save Image writes the sheet (8×, no labels) and the five tiers.
- Without a model the node is pure image processing (no GPU): set `effect` to `none` for plain tiers, or leave `model` unconnected for the procedural effect. Inputs and limits: [docs/nodes.md#enemy-tiers](../docs/nodes.md#enemy-tiers).

## Game-jam kit

| Game-jam kit: hero views and blink, torch, enemies; items; tier 2 and 3 enemies (Enemy Tiers), panel and frame 9-patches; terrain |
| :---: |
| [![Game-jam kit: a haunted forest set, a ranger in four views, a torch, a ghost, goblin, mushroom monster and bat, ten items, the enemies as purple tier 2 and gold tier 3, a panel and a frame 9-patch, and a row of grass and dirt tiles, with embedded workflow](game-jam-kit.png)](game-jam-kit.png) |

| Playable demo, desert ruins theme with the Endesga 32 palette lock |
| :---: |
| [![Game-jam kit demo: a desert explorer on sand and sandstone tiles, mummies, a scorpion and a cobra, pickups, wall torches, a 9-patch HUD panel and an inventory bar](game-jam-kit/demo/screenshot.png)](game-jam-kit/demo/) |

- **One theme in, one asset pack out.** **Pixel Art Game Jam Theme** reads a short theme (theme name, seed, hero, 3-4 enemies, 8-12 items, two terrain materials, a torch, a UI colour) and feeds every prompt in the graph, so a new theme is one text box. From it the workflow draws:
  - the **hero** with **Pixel Art Turnaround** (front, left, right, back) and its idle loop (**Pixel Art Idle Animation**, front view);
  - the **enemies** as one **Item Set Sampler** batch from the same seed (`share_blocks` off), their idle loops with **Pixel Art Idle Set** (one Idle Animation per sprite: blinks, bobs, flickers), and **tiers 2 and 3** from **Pixel Art Enemy Tiers** (`purple` and `gold`, the elite and boss of its normal / elite / boss set) on the base sprites, each then idle-animated with its own Idle Set, so every loop keeps one set of colours (the tier node measures each image's main hue, so applying it per frame made colours flicker between frames);
  - the **items** as one Item Set (`share_blocks` core at 0.5: one drawing style across different objects), and an **inventory slot** for each (**Pixel Art 9-Patch Border**, `expand`, the panel preset in the theme's colour);
  - a **torch** and its flame loop; the **terrain** with the **Tileset Sampler** and the [Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) (16 corner Wang tiles); a **panel** and a **frame** 9-patch (**Pixel Art Border Preset**, panel and bevel, in the theme's colour).
- **Pixel Art Asset Pack Add** collects each part with its kind (sprites, views, animation, tileset, ninepatch), group, names, frames per loop and 9-patch insets; **Pixel Art Asset Pack Export** packs every frame into one `atlas.png` (mixed sizes, 1 px transparent padding) and writes `manifest.json` (each asset's frames with x, y, w, h and labels, fps, tile corner materials, 9-patch insets) and `manifest.js` (the same, for pages opened from disk) to `ComfyUI/output/game-jam/<theme>/`. Save Image and Save GIF write previews of the parts beside them.
- **Example:** the haunted forest theme ([themes/haunted-forest.txt](game-jam-kit/themes/haunted-forest.txt), seed 7) on the d62-1224 Turbo 20-step model. Put `tileset.safetensors` from the [Solstice Tileset LoRA](https://huggingface.co/ThalisAI/solstice-tileset-lora) in `ComfyUI/models/loras/`. The image shows the set from its atlas: the hero's views and blink frame, the torch and the four enemies; the ten items; the tier 2 and tier 3 enemies, the panel and the frame; a row of joined terrain tiles.
- **Palette lock:** with `palette: PICO-8` (or NES, Game Boy, Endesga 32) in a theme file, [scripts/game_jam_kit.py](../scripts/game_jam_kit.py) adds **Pixel Art Palette** (`guide+snap`, `sprite_colors` 6, `outline` 0.2) to the samplers and **Palette Snap** after the turnaround and the tiles. In ComfyUI, connect a Pixel Art Palette node to the samplers' `palette` inputs yourself; the theme node does not read `palette`.
- **Headless:** `python scripts/game_jam_kit.py run theme.txt --out kits/my-theme --checkpoint teacher.safetensors --lora-dir <folder with tileset.safetensors>` runs the same graph in one process (the pack and a ComfyUI checkout on `PYTHONPATH`, no server) and adds a 4× `contact.png` of the atlas; `--server http://127.0.0.1:8188` queues it on your ComfyUI instead. For the example theme on one CUDA GPU, the two gave the same atlas and manifest, byte for byte (checked with the earlier Recolour tiers; the Enemy Tiers graph was run in one process).
- **Demo:** [game-jam-kit/demo/](game-jam-kit/demo/) is a small game with no build step and no external files: open `index.html` (from disk or any static server). The hero walks with the arrow keys or WASD (turnaround views while walking, the idle loop while standing), enemies patrol with their idle loops (tiers 2 and 3 among them), torches flicker, pickups fill the counter and the inventory bar of item slots, and the HUD is the 9-patch panel and frame sliced at runtime. The map is drawn from the 16 tiles by the material at each tile corner. `T` switches between the haunted forest and the desert ruins sets (the second made with the Endesga 32 palette lock), `R` makes a new map, `P` walks by itself.
- **Limits:** the side views can come out smaller than the front (Turnaround does not hold size between views; reroll a view in the node if it matters); Enemy Tiers turns the main hue to a fixed tier colour, so an enemy already close to a tier's colour (the purple mushroom in purple, a yellow cobra in gold) barely changes in that tier, and a dark enemy (the black bat) changes little in any tier; change `TIERS` in the script or the tier nodes' `tiers` widget for such a set; the turnaround, idle loops and tileset are PyTorch only (no ONNX).

## NPC crowd

| NPC crowd: 48 market-town NPCs picked from 96 |
| :---: |
| [![Pixel Art NPC Crowd: 48 different market-town NPCs in one drawing style, bakers, guards, farmers, scholars, nobles and more, of every build, age and skin tone, each holding a prop, with embedded workflow](npc-crowd.png)](npc-crowd.png) |

- **Pixel Art NPC Crowd** draws a crowd of townsfolk from one theme. Each NPC's prompt comes from an attribute grammar: the profession, outfit piece and prop from the theme, and gender, age (adult, middle-aged, elderly), build, skin tone, hair, beard, garment and colour and accessory each shuffled on its own, so no look belongs to a profession and every NPC is a clothed adult. It draws `count` × `oversample` (48 × 2) NPCs, one seed each, drops the unclean (cut off by the canvas, stray pixels, legless busts) and near-duplicates (SigLIP image distance, or silhouette + colour overlap), and keeps the `count` most different. Outputs: `sprites`, `transparency`, `prompts`, `names` (`baker_01`, `town_guard_02`...), a JSON `manifest` of every NPC's attributes, seed and prompt (and the rejected, with reasons) and the `rejected` sprites.
- **Example:** the `market town` preset, seed 1000, on the d62-1224 Turbo 20-step model: 96 drawn, 48 kept. Save Image writes the crowd and the rejected sprites; **Pixel Art Asset Pack Add** (group `npcs`, the crowd's `names`) and **Asset Pack Export** write `atlas.png` and `manifest.json` to `ComfyUI/output/npc-crowd/market-town/`. The image is this workflow's output through ComfyUI on a CUDA GPU; which 48 of the 96 are kept can change with small differences between GPUs.
- **Themes:** `market town` (24 professions), `harbour town`, `castle`, `desert caravan`, or your own lines: `baker: white apron | a loaf of bread; a rolling pin`. Every attribute list is a widget (comma separated). With a **Pixel Art Palette** the crowd is palette-locked (Endesga 32 keeps skin tones); for a palette reduced from an image, turn on `skin_ramp` to add the skin colours it lacks, so light skin does not turn yellow. In the game-jam kit, `npcs: 24` in the theme adds a crowd as the pack's `npcs` group ([scripts/game_jam_kit.py](../scripts/game_jam_kit.py)). Inputs and limits: [docs/nodes.md#npc-crowd](../docs/nodes.md#npc-crowd).

## 64 px head

| 64 px head: the 32 px sprite, the 64 px sprite |
| :---: |
| [![Pixel Art Head Sampler: a red potion bottle with a cork, the 32x32 sprite from Solstice 62M and the 64x64 sprite the 64 px head redrew from it, the same design with smoother outlines, with embedded workflow](head64.png)](head64.png) |

- **Pixel Art Head Loader** attaches the experimental [64 px head](https://huggingface.co/ThalisAI/solstice-62m-head64-experimental) to the d62-1224 Regular model (model in, model out, like Pixel Art LoRA), downloading `head64.safetensors` into `ComfyUI/models/solstice_heads/` on first use. **Pixel Art Head Sampler** draws the 32 px sprite, then the head redraws it at 64×64 from the same seed, keeping the 32 px design, and cleans up its colours (near-duplicates merged, lone pixels removed). Outputs: `rgba` (64×64), `transparency` and `sprite_32`; the two Save Image nodes write both.
- **Example:** "red potion bottle with a cork, front view", seed 11, 30 Heun steps for each stage, guidance 4 (32 px) and 3 (64 px), anchored until t = 0.25, `palette_snap` `merge` (the default), with the experimental-3 head (revision `a6c7ad3`) and Solstice Prism 60M. The image shows the 32 px sprite at 8× and the 64 px sprite at 4×. It was rendered on the CPU with the node's code outside a ComfyUI server, and its 64 px sprite is the same, pixel for pixel, as the head repository's `cascade64.py --text-encoder prism-60m --prompt "red potion bottle with a cork, front view" --seed 11`.
- Connect your own 32×32 sprites to `image` to upscale them instead (describe them in the prompt). Add a **Pixel Art LoRA** before or after the Head Loader for a style: both stages draw with it. `palette_snap` `palette` keeps to the 32 px sprite's own colours, which is flatter; `none` the raw colours. Inputs and limits: [docs/nodes.md#heads-64-px-sprites](../docs/nodes.md#heads-64-px-sprites).

## Sprite on a background

| Sprite on a background: the sprite, the background, the raw composite, the cohesive result |
| :---: |
| [![Pixel Art Sprite Composite: a red fox sprite, a snowy hill with pine trees drawn with the Snowy Landscape LoRA, the fox pasted on the hill, then the same scene after a light img2img pass that redrew the snow and trees around the unchanged fox, with embedded workflow](sprite-composite.png)](sprite-composite.png) |

- **Chain:** the Sampler draws the sprite, "red fox sitting, side view" (seed 7), on the Turbo 20-step model. A second Sampler draws the background, "snowy landscape, snow-covered pine trees on a white hill under a pale blue sky" (seed 107), with the [Snowy Landscape LoRA](https://huggingface.co/ThalisAI/solstice-snowy-landscape-lora) at 0.75, which fills the whole tile. **Pixel Art Sprite Composite** pastes the fox on it with `anchor` `bottom` (feet on the bottom row). **Pixel Art Inpaint** is the cohesion pass: `image` = `composite`, `edit_mask` = `redraw_mask`, `strength` 0.35, `resample` 2, `keep_silhouette` on (the tile stays opaque), prompt "snowy landscape, red fox sitting in the snow, side view", on the LoRA model so the scene keeps its style. Save Image writes the cohesive result and the raw composite. Save `snowy-landscape.safetensors` from the LoRA's repo in `ComfyUI/models/loras/`.
- **Your own images:** connect Load Image to `sprite` (a transparent PNG, or its `mask` to `sprite_mask`) or to `background`, in place of a Sampler. A background of another size is resized to `width` × `height` (32 × 32 here): `nearest` for pixel art, `area` for photos and painted pictures.
- **`protect`:** `keep sprite` (here) redraws only the background around the sprite, which stays pixel for pixel. `none` redraws the whole tile lightly, the sprite too: the most blended, but the sprite's details change and thin parts such as a sword can disappear. `edge ring` changes only `ring_outside` pixels around the sprite (2); `ring_inside` 1 also lets the outline change, but a 1-2 pixel thin part lies wholly in the ring. Strengths of 0.25-0.35 keep the scene; 0.5 starts to redraw it.
- **Palette:** connect a **Pixel Art Palette** (`snap` mode) to Inpaint's `palette` to snap the redrawn pixels, for example to the composite's own colours (`source` `reference image`, the composite as `image`).
- **The example image** is this workflow's output through ComfyUI on a CUDA GPU. Inputs and limits: [docs/nodes.md#sprite-composite](../docs/nodes.md#sprite-composite).

## 16 px head

| 16 px head: the base model's 32 px sprite from the same noise, the 16 px sprite |
| :---: |
| [![Pixel Art 16 px Head Sampler: a red potion bottle with a cork, the 32x32 sprite the base model draws from the same starting noise and the native 16x16 sprite the 16 px head drew, with embedded workflow](head16.png)](head16.png) |

- **Pixel Art Head Loader** with `head` set to `Solstice 62M 16 px head (Hugging Face)` attaches the [16 px head](https://huggingface.co/ThalisAI/solstice-62m-head16) to the d62-1224 Regular model, downloading it into `ComfyUI/models/solstice_heads/` on first use. For the other 16 px head, set `head` to `Solstice 62M 16 px Atlas head (Hugging Face)`. **Pixel Art 16 px Head Sampler** draws a native 16×16 sprite from the prompt and merges near-duplicate colours. Outputs: `rgba` (16×16), `transparency` and `sprite_32`, the base model's 32 px sprite from the same starting noise for comparison; the two Save Image nodes write both.
- **Example:** "red potion bottle with a cork, front view", seed 11, 30 Heun steps, guidance 4, `colour_merge` on, with the 1.0 head (revision `c14cfc0`). The image shows the 32 px sprite at 8× and the 16 px sprite at 16×. The 16 px sprite is a related sprite, not a reduction of the 32 px one: the head draws its own design from the same noise, and some come out mirrored. Inputs and limits: [docs/nodes.md#16-px-head](../docs/nodes.md#16-px-head).

## 48 px sprites

| 48 px sprites: the 32 px sprite, direct, hires fix, partial first pass |
| :---: |
| [![Pixel Art 48 px Sampler: a knight in silver armour with a red cape, a sword and a blue shield as a 32x32 sprite, a new 48x48 one from direct with a straight sword and a taller stance, and 48x48 ones from hires fix and partial first pass that keep the 32x32 pose, with embedded workflow](sprite-48px.png)](sprite-48px.png) |

- **Chain:** the Sampler draws "knight in silver armour with a red cape, holding a sword and a round blue shield, standing, front view" (seed 42) at 32×32 on the Turbo 20-step model, and three **Pixel Art 48 px Sampler** nodes draw it at 48×48 from the same prompt and seed, one per method. The hires fix node takes the Sampler's sprite on its `image` input. The image shows all four at the same size, 12× and 8× nearest.
- **What to look for:** `direct` draws a different knight: taller, with a straight sword, a gold crossguard and a wider cape. `hires fix` and `partial first pass` keep the 32×32 knight's stance, tilted sword and shield, with a finer outline, a fuller red collar and smaller shading steps.
- **64×64:** set `size` to 64 on the hires fix or partial first pass node, and choose the Regular model in Pixel Art Model for the fewest faults.
- **Your own sprites:** set `method` to `hires fix`, connect Load Image to `image` and its `MASK` to `mask`, and describe the sprite in the prompt.
- More subjects, settings, how it works and sources: [docs/nodes.md#48-px-sprites](../docs/nodes.md#48-px-sprites). The example image is this workflow's output through ComfyUI on the CPU.

## Upscale

| Upscale: the 32 px sprite, MMPX at 64 px, thin lines at 96 px, xBR at 128 px |
| :---: |
| [![Pixel Art Upscale: a green frog sitting, the 32x32 sprite, then 64x64 with MMPX (smoother diagonals), 96x96 with thin lines (a 1 pixel outline) and 128x128 with xBR (smooth, blended edges), with embedded workflow](upscale.png)](upscale.png) |

- **Chain:** the Sampler draws "green frog sitting, front view" (seed 42) on the Turbo 20-step model, and three **Pixel Art Upscale** nodes enlarge that sprite: `MMPX` at 2 (64×64), `thin lines` at 3 (96×96) and `xBR` at 4 (128×128). The image shows all four at the same size, 12×, 6×, 4× and 3× nearest.
- **What to look for:** MMPX fills the stair-steps of the slanted outline. Thin lines draws the outline 1 pixel wide, so the frog's own colours take up the rest; the two solid black patches at the shoulders stay. xBR blends the edges, and the 1 pixel nostrils fade.
- **Your own images:** connect Load Image to `image` and its `MASK` to `mask`. The picture must be at its real size, one pixel per pixel: shrink an enlarged copy first.
- Every method side by side, all sizes and limits: [docs/nodes.md#upscale](../docs/nodes.md#upscale). The example image is this workflow's output through ComfyUI on the CPU.

## Canvas and API JSON

Canvas JSON alternatives: [Solstice](solstice.json), [Solstice with Prism 60M](prism.json), [Solstice ONNX](onnx.json), [Nyx](nyx.json), [LoRA](lora.json), [LoRA strength](lora-gold.json), [tileset](tileset.json), [tileset, compose mode](tileset-compose.json), [jungle trees](jungle-trees.json), [seasons village](seasons-village.json), [tall figure](knight-tall.json), [palette](palette.json), [edit](edit.json), [edit with the Gradients LoRA](edit-gradients.json), [outpaint](outpaint-cottage.json), [prompt blend](seasons-gradient.json), [shape first](shape-first.json), [idle animation](idle-animation.json), [doodle to sprite](doodle-to-sprite.json), [equipment swap](equipment-swap.json), [turnaround](turnaround.json), [enemy tiers](enemy-tiers.json), [game-jam kit](game-jam-kit.json), [walk cycle](walk-cycle.json), [expression sheet](expression-sheet.json), [NPC crowd](npc-crowd.json), [64 px head](head64.json), [sprite on a background](sprite-composite.json), [16 px head](head16.json), [48 px sprites](sprite-48px.json), [upscale](upscale.json).

Each example also has a ComfyUI **API-format prompt** in [api/](api/) (`example_workflows/api/<name>.api.json`): submit the JSON as the `prompt` field of a `/prompt` request to your own ComfyUI instance. The Solstice, ONNX and Nyx examples have a rendered PNG in [verification](../verification/).
