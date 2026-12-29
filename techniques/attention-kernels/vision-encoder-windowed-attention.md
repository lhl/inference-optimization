---
id: vision-encoder-windowed-attention
name: Windowed attention for hybrid vision encoders
category: attention-kernels
secondary_categories:
  - model-specific
  - prefill-batching
summary: >-
  For vision encoders where most layers attend within local windows, compute each window
  instead of masking a full patch-by-patch score matrix, and score global layers in blocks of
  queries. On gfx1151 Muse Glimmer, 37 of 50 layers use windows of at most 1,024 patches; a
  2000x2000 image needs 1.1 GB of scores instead of 17 GB and no 1 GB mask, and 1000x700
  encode fell 7.3 -> 6.4 s.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - windowed attention
  - blockwise global attention
  - FP32 reference
  - no full score matrix
models:
  - Muse Glimmer 1.5 30B (image encoder, gfx1151)
model_features:
  - 50-layer ViT, 37 local-window layers of at most 1,024 patches and 13 global layers
  - 1,536 hidden width, 16 heads, head_dim 96
  - 8960 intermediate width
  - 16,384 patches in the 2000x2000 image test
bottleneck: memory capacity
related:
  - metal4-nax-single-cb-bf16-vit-vision-encoder
  - native-vision-tower-mrope
  - vision-encoder-fp16-matrix-unit-encode
  - vision-tower-host-streaming
  - hybrid-custom-attention-dispatch
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Muse Glimmer 1.5 image encoder: 37 of 50 ViT layers attend only within local
      windows of at most 1,024 patches; the other 13 are global. Compute each window instead
      of masking all patches, and score global layers in blocks of 1,024 queries. A 2000x2000
      image needs 1.1 GB of scores instead of 17 GB and no 1 GB mask; 1000x700 encode 6.4 s
      versus 7.3 s before, 2000x2000 39 s. Relative error to an FP32 CPU reference was
      5.3e-05 on the Muse Glimmer 1.5 projector at 448x448.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's Muse Glimmer image-encoder work. It exploits the ViT's
    mixed local-window and global layers instead of materializing a full attention matrix.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_vision.py
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/vision/muse_glimmer_vision.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/commit/be54045dfd
---

## What it does

Muse Glimmer's image encoder is a 50-layer ViT with 1,536 hidden width, 16 heads and
head_dim 96. Thirty-seven layers attend only within local windows of at most 1,024 patches;
thirteen are global. Treating every layer as full attention means allocating a score matrix
over all patches: at 2000x2000 that is about 17 GB, plus a 1 GB mask, even though most layers
never use most of it.

This technique computes local layers window by window and global layers in blocks of 1,024
queries. Once a query block is full, the score workspace grows linearly with patch count.
Unlike [fused two-pass attention](<../model-specific/vision-encoder-fp16-matrix-unit-encode.md>),
this approach still stores scores for a block.

## How it works

- **Pack windows contiguously.** Build a patch permutation, its inverse and cumulative
  window lengths. Preserve each patch's original spatial coordinates. Each local layer
  scores and normalizes just the range between adjacent offsets, including partial edge
  windows. This only preserves semantics when the model already uses local attention.
- **Blocked global layers.** For each of the 13 global layers, multiply up to 1,024 queries
  by all keys. The runtime allocates a device buffer shaped `[heads, min(n, 1024), n]`
  for `n` patches. It applies softmax there, multiplies by the values, then reuses the
  buffer for the next query block.
- **No full mask.** Local windows need no patch-by-patch mask, and global blocks use their
  own block bounds; the 1 GB mask is eliminated.
- **Bound the queue.** Synchronize the stream at layer boundaries. A cancellation no
  longer has to wait for all subsequent layers already submitted to the GPU.
- **FP32 reference check.** The implementation was checked against an FP32 CPU reference at
  448x448; relative error was 5.3e-05.

## Why it fits the hardware and the model

At 2000x2000 the full score matrix alone takes about 17 GB. The model itself only needs local
attention in most layers, so computing windows is both smaller and faster. Blocking global
layers limits peak workspace without changing their receptive field.

The [encoder comparison](https://github.com/shisa-ai/hipEngine/commit/be54045dfd) counts
score storage, not total device memory. For `n` patches, `h` heads and query block size `b`,
the FP32 workspace is `4 h min(n,b) n` bytes, versus `4 h n²` bytes for all queries.

## Results

Measured on a Radeon 8060S (`gfx1151`) with Muse Glimmer 1.5.

| Measurement | Before | After |
|---|---:|---:|
| 2000x2000 score storage | 17 GB + 1 GB mask | 1.1 GB, no mask |
| 1000x700 image encode | 7.3 s | 6.4 s |
| 2000x2000 image encode | — | 39 s |
| Relative error to FP32 CPU reference (448x448) | 5.3e-05 | 5.3e-05 |

## Tradeoffs and pitfalls

- **Window sizes are model-specific.** The 37 local layers use windows of at most 1,024
  patches; a different ViT with different window geometry needs its own dispatch.
- **Global work remains quadratic.** Each query still sees every key. Smaller blocks
  reduce workspace but require more launches. Check both latency and reference error.
- **Layer-by-layer waits cost some overlap.** Waiting per layer keeps cancellation and
  watchdog behavior healthy but gives up cross-layer launch overlap. Do not remove the waits
  without checking cancellation and stall behavior.
- **Separate memory and time.** The 2000x2000 test reports a workspace reduction and
  an absolute encode time, not a measured speedup at that size.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/muse_glimmer_vision.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/vision/muse_glimmer_vision.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/commit/be54045dfd>)

## Related techniques

- [Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention](<../model-specific/metal4-nax-single-cb-bf16-vit-vision-encoder.md>)
- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<../model-specific/native-vision-tower-mrope.md>)
- [FP16 matrix-unit vision encoder with fused two-pass attention](<../model-specific/vision-encoder-fp16-matrix-unit-encode.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)

<!-- END GENERATED REFERENCES -->
