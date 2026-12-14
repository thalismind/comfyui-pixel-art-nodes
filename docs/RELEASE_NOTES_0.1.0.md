# Pixel Art Nodes 0.1.0

First tagged release of the ComfyUI nodes for the Solstice 32 px pixel-art sprite model (Nyx Image 36M is also supported). No VAE or KSampler is needed, and the pack downloads the models on first use.

## Highlights

- **Sampler and loaders:** native 32x32 RGBA sprites from Solstice (safetensors or ONNX) and Nyx, with Regular, Guidance and Turbo 5/10/20-step models, T5Gemma-2b or the small Prism 60M and 140M text encoders, and stackable LoRAs.
- **Tileset Sampler:** 16 seamless Wang tiles from two material names, in sheet, compose and plain modes.
- **Region Grid Sampler and Outpaint:** one prompt per 32 px cell with joined seams, and sprites extended onto larger canvases with a prompt per side.
- **Prompt Blend:** eight frames from one seed's noise while the prompt changes.
- **Pixel Art Edit:** RF-Inversion and SDEdit edits of an existing sprite with a new prompt; examples: knight with a red cape, sword with a Gradients LoRA blade.
- **Palettes:** presets, hex lists, reference images and Lospec palettes, used to guide and snap the sampler, region grid and outpaint.
- **Cleanup nodes:** grid and outline-aware downsampling, border repair, chroma key and silhouette masks.

## Examples

Tileset examples redrawn (cobblestones on grass) and shown with all 16 tiles.

## Install

Install **Pixel Art Nodes** from ComfyUI Manager or the Comfy registry (publisher `thalisai`), or `comfy node install comfyui-pixel-art-nodes`. By hand: clone into `ComfyUI/custom_nodes/comfyui-pixel-art-nodes`, run `python -m pip install -r requirements.txt` with ComfyUI's Python, add one ONNX Runtime if you use ONNX, and restart ComfyUI. Drag any PNG in [example_workflows](../example_workflows) onto the canvas to load its workflow.

## Notes

- Versions are 0.x: node inputs may change between minor releases.
- Weights are not bundled. See NOTICE for pinned sources and licenses.
- Tested on CPU against a pinned ComfyUI revision in CI; CUDA-only ONNX bf16 files were not verified here.

Full list of changes: [CHANGELOG](../CHANGELOG.md).
