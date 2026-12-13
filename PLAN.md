# Pixel art nodes: delivery plan

This is the original delivery plan. For the current inventory, see [Supported models](README.md#supported-models).

Goal: prompt → native transparent 32×32 sprite in ComfyUI with the selected generator and its own encoder. No VAE, SD CLIP, or implicit checkpoint substitution.

## Solstice acceptance matrix

Inventory: ThalisAI/solstice-62m-pixel-art @ `51e7acef316fea3adbbb3bfd9c19fcb29537534d`. Each listed ONNX variant exists in **fp32, bf16, bf16w, int8_dynamic**. Each artifact gets its own result on a compatible provider. Flag incompatible CPU selections in the UI; do not work around framework kernel limits.

| Release | Native safetensors | ONNX variants (each ×4) |
|---|---|---|
| s80-1201 | teacher, guidance-40, student-5/10/20 | teacher, student-5/10 |
| s80-1201-100k | teacher, guidance-40, student-5/10/20 | none published |
| r80-1202 | teacher, student-20 | teacher, student-5/10/20 |

Total: 12 native + 28 ONNX. Recognize r80 5/10-step students even though they have no native counterpart. Keep release-relative paths so identically named files do not collide.

## Tasks and checkpoints

1. Package and catalog: register nodes offline; pin generator source, provenance and release inventory.
2. Encode prompts: validate Solstice T5Gemma and Nyx SigLIP independently against upstream, including empty conditioning and prompt templates.
3. Native Solstice: reconstruct architecture from checkpoint metadata; distinguish teacher interval CFG from distilled guidance; honor solver, steps and self-conditioning.
4. ONNX Solstice: inspect graph inputs and execution-provider support; run every matrix entry and report actionable per-provider errors. Never silently load another precision.
5. Native Nyx: load Bhoidy/nyx-image-36m @ `3ac6af2a911f9d23525751a6bcc8689742690a0e`; verify seeded Heun, interval CFG and alpha threshold against reference.
6. LoRAs: non-mutating branches, stackable strength controls, strict linear target/shape checks. Verify native Solstice and Nyx separately; reject adapters on baked ONNX graphs rather than ignoring them.
7. Comfy nodes: connect loader → conditioning / optional LoRA → sampler → Save Image; verify seed, interruption, progress, nearest-neighbor previews, RGBA and mask polarity.
8. Deliver examples, install instructions and a per-artifact test report. End-to-end smoke both families and ONNX in ComfyUI. Distinguish verified runtime/provider combinations from unavailable ones.

Dependency order: catalog first; encoder and three generator backends can be built independently. LoRA depends on native loading; workflow verification follows node integration. No shared-service restart needed for development.
