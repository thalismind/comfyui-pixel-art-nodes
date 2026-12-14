# Pixel Art Nodes 0.2.0

Adds Solstice 62M d62-1211, which new model nodes now use by default (Turbo 20-step), and sampler guides, a reranker and sprite-set nodes. Every example workflow is updated to d62-1211 and redrawn.

## Highlights

- **Solstice 62M d62-1211:** six Safetensors checkpoints and 24 ONNX exports, including Turbo 2-step. New model nodes default to d62-1211 Turbo 20-step. Existing workflows keep the release they were saved with.
- **Sampler guides:** the **Structure Guide** pulls a sprite into a silhouette (a mask, an outline drawing or a preset shape). The **Symmetry Guide** makes front views mirror-symmetric. **Autoguidance** (Regular model only) guides with a weaker version of the same model. Guides chain into the new `guides` input of Pixel Art Sampler and Item Set Sampler.
- **Pixel Art Reranker:** scores a batch of sprites by structure metrics, the model's own denoising loss and SigLIP image-text match, then keeps the best few.
- **Item Set Sampler:** one sprite per prompt line from one seed, so a set (iron, gold and wooden swords) keeps one design.
- **Pixel Art Edit `flowedit` mode:** edits by the difference between the old and new prompts, with no inversion. Works on the Regular and Turbo models.
- **Recolour, Atlas and Atlas Split:** OKLab hue rotation of one colour cluster, and sprite sheets with frame JSON that cut back exactly.
- **Sampler inputs:** `shift` (rectified-flow timestep shift, default 1) and `batch_size` (sprite i is drawn from seed + i).

## Examples

- All 17 example workflows use d62-1211 and its LoRAs, and were redrawn on CUDA.
- Edit with the Gradients LoRA stays on l62-1204, because the Gradients LoRA has no d62-1211 version yet.
- The tileset examples now draw grey cobblestones on green moss.
- New example: shape first. Structure and Symmetry guides steer 32 Turbo 10-step sprites, and the Reranker keeps the best 4.

## Install

Install **Pixel Art Nodes** from ComfyUI Manager or the Comfy registry (publisher `thalisai`), or run `comfy node install comfyui-pixel-art-nodes`.

To install by hand:

1. Clone the pack into `ComfyUI/custom_nodes/comfyui-pixel-art-nodes`.
2. Run `python -m pip install -r requirements.txt` with ComfyUI's Python.
3. If you use ONNX, add one ONNX Runtime, version 1.18 or newer.
4. Restart ComfyUI.

The examples are in ComfyUI's Templates browser. You can also drag any PNG in [example_workflows](../example_workflows) onto the canvas to load its workflow.

## Notes

- **ONNX Runtime:** version 1.18 or newer is required. The ONNX exports use ONNX IR version 10, which older runtimes refuse to load.
- **Pinned sources:** Solstice 62M (same weights, cleaned file metadata) and Solstice Prism v2 (both sizes) are now pinned.
- **Updating Prism:** a Prism folder that is already complete is not downloaded again. Delete it to get v2.
- **LoRAs:** a LoRA works only with the release it was trained on. If you switch a workflow's release, switch its LoRAs too.
- **Versions:** while the version is 0.x, node inputs may change between minor releases.
- **Weights:** weights are not bundled. See NOTICE for pinned sources and licenses.
- **Testing:**
  - CI runs the CPU test suite against a pinned ComfyUI revision.
  - All 17 example workflows ran on an NVIDIA RTX A6000 through ComfyUI's HTTP API. See [verification/comfy-cuda-d62.txt](../verification/comfy-cuda-d62.txt).

Full list of changes: [CHANGELOG](../CHANGELOG.md).
