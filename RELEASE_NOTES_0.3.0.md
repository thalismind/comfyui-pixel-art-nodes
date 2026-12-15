# Pixel Art Nodes 0.3.0

Animation, equipment, expression, crowd and asset-pack nodes for Solstice 62M, and a stronger palette lock.

## Highlights

- **Animate a sprite**: Pixel Art Idle Animation (breathing, floating, flames, bubbling liquids, swaying plants, blinks), Pixel Art Walk Cycle (4, 6 or 8 frames, side, front and back views, slime hops) and Pixel Art Save GIF.
- **Better Turbo blinks**: on Guidance and Turbo models the Idle Animation blink runs at guidance 8 and closes eyes it left open (Turbo 2-step stays weak; use 5-step or more, or the Regular model).
- **Turnaround**: front, left, right, back and three-quarter views of one character that keep its colours and details.
- **Equipment swap**: Item Mask, Inpaint, Item Extract and Paper Doll nodes for recolours and weapon swaps on a sprite.
- **Doodle to sprite**: Image To Sprite Grid puts a drawing or cut-out photo on the sprite grid for Edit in `sdedit` mode (with the new Doodle LoRA).
- **Enemy tiers**: one monster in green, blue, red, purple and gold tiers, with optional aura, flame, frost and poison effects.
- **Game-jam kit**: one theme in, a coherent asset pack out (hero turnaround, enemies and tiers, items, terrain tiles, UI 9-patches) as an atlas PNG with a manifest, via nodes (Game Jam Theme, Idle Set, Asset Pack Add and Export) or `scripts/game_jam_kit.py`. Also 9-Patch Border and Border Preset nodes.
- **Expression sheet**: Pixel Art Expression Sheet draws one character in eight facial expressions (or your own list) with the hair, outfit and colours kept pixel for pixel; best on portraits with the Portrait LoRA.
- **NPC crowd**: Pixel Art NPC Crowd turns a theme into a crowd of distinct clothed adult townsfolk, with names and a JSON manifest, dropping cut-off sprites and near-duplicates; `npcs: N` adds a crowd to the game-jam kit.
- **Palette lock options**: Endesga 32 preset, ramp or flat schedule, colour or tone matching, sprite colour limits, outline, dithering and a `scheme` mode.
- **fp8 text encoders** (T5Gemma-2b and Prism 60M/140M) for smaller downloads and less GPU memory.
- New example workflows for each of the above, all in the Templates browser. Turbo settings for Edit, equipment, Idle Animation and Turnaround are documented.

## Upgrade notes

- Pixel Art Palette now starts at `t_max` 0.5 with a ramped pull (it was 0.3 at full strength). Saved workflows keep their own `t_max` but get the new ramp, so they have a weaker pull than before. For the old pull, set `schedule` to `flat` and `t_max` to 0.3.
- Pixel Art Edit with the Gradients LoRA in the example now uses d62-1211 at strength 0.8.
- fp8 `weight_dtype` scales are now rounded to bf16 before quantising, so the stored scale dequantises exactly.
- Workflows saved with 0.1.x now load correctly: 0.2.0 added the samplers' `shift` input, which shifted the saved widget values of older workflows (ComfyUI rejected them). The pack now inserts the default `shift` when such a workflow loads, and the example workflows that were saved without it are fixed.
- While the version is 0.x, minor releases may change node inputs and outputs. New inputs have defaults.

Full list: see [CHANGELOG.md](CHANGELOG.md).
