---
id: vision-encoder-fp16-matrix-unit-encode
name: FP16 matrix-unit vision encoder with fused two-pass attention
category: model-specific
secondary_categories:
  - attention-kernels
  - gemm-gemv
summary: >-
  Run vision-tower dense projections on FP16 matrix units and fuse attention without storing
  scores: a sampled sweep sets each query's softmax origin, the full sweep applies it, and a
  group repeats when a peak exceeds FP16 headroom. On gfx1151 this cut NemoChonk Flash image
  encode from 3.05 -> 0.78 s at 560x448 and 12.0 -> 2.66 s at 896x896, with median rows 0.2%
  from FP32 and individual outliers up to 64%.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - fused attention without stored scores
  - sampled softmax-origin sweep
  - group repeat on FP16 headroom
  - 65-80 and 113-128 channel heads
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - NemoChonk Nano 95B-A7B (gfx1151, range check)
  - NemoChonk Flash 422B-A24B ternary GGUF (gfx1151)
model_features:
  - vision tower dense projections and attention
  - image inputs at 560x448 and 896x896
  - 128-channel heads
bottleneck: compute
related:
  - native-vision-tower-mrope
  - metal4-nax-single-cb-bf16-vit-vision-encoder
  - vision-tower-host-streaming
  - vision-encoder-windowed-attention
  - hy4-single-plane-int8-activation-panel
projects:
  - project: hipengine
    status: default
    date: 2026-12-29
    result: >-
      gfx1151 NemoChonk Flash 422B vision tower: FP16 matrix-unit dense projections and fused
      attention. Image encode 560x448 3.05 -> 0.78 s, 896x896 12.0 -> 2.66 s; dense products
      alone 1.07 / 5.2 s. Splitting BF16 activations took 1.66 s at 560x448. Median row
      differs 0.2% from FP32 (outliers up to 64%); changing pixels by 0.01% moves the FP32 encoder's outlier rows
      as much. Attention error equals FP16 operand rounding.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's gfx1151 vision-tower work for Hy4.1 and NemoChonk
    Flash. The FP16 matrix-unit dense path, fused attention with a sampled softmax origin
    and group-repeat rule were developed in hipEngine.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-vision-wmma-WHfhfl1ofg5y.md
    - https://github.com/shisa-ai/hipEngine/commit/548022531b
    - https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae
---

## What it does

Vision towers are dense transformer encoders over image patches. They have no autoregressive
loop, so prefill efficiency is the whole encode cost: dense projections dominate, and
attention over patch tokens is the second cost. Running those projections on scalar or
vector FP32 units leaves the FP16 matrix units idle.

This technique runs vision-tower dense projections on FP16 matrix units and fuses attention
without storing the score matrix. Attention uses a sampled sweep to set each query's softmax
origin, a full sweep to apply it, and repeats a group when a peak exceeds FP16 headroom. On
gfx1151 it cut NemoChonk Flash image encode by roughly 4x at both tested resolutions.

## How it works

- **FP16 matrix-unit dense projections.** The kernel takes stored BF16 weights and FP32
  activations as FP16 operands for WMMA with FP32 accumulation.
- **Fused attention, two passes.** The kernel does not materialize the patch-by-patch score
  matrix. A sampled sweep computes a softmax origin for each query, and the full sweep uses
  that origin to accumulate the normalized result. This keeps the score tile in registers.
- **Check the estimate.** The [kernel](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip)
  samples every eighth block of 32 keys. If any valid query's actual peak exceeds its
  sampled origin by more than 8, the whole workgroup discards the result and repeats the
  full sweep using the measured peaks. This is a conservative threshold, not a clamp.
- **Channel-head variants.** The kernel has variants for 65-80 and 113-128 channel heads,
  covering the vision towers used by the supported models.
- **Error check.** The attention error equals the error from rounding the operands to FP16;
  the fused two-pass form does not add a measurable error beyond that.

## Why it fits the hardware and the model

gfx1151 has fast FP16 WMMA but comparatively little benefit from FP32 vector math on dense
vision projections. The vision tower has a fixed, large batch of patch tokens, so its dense
products map cleanly onto matrix-unit tiles. Attention is over a few thousand patches; a
stored score matrix would be large and bandwidth-heavy, while the fused kernel keeps tiles
in registers.

Score and value products accumulate in FP32. It is the **unnormalized exponential**
passed to the value product as an FP16 operand that risks overflow when the sampled
maximum is too low. The retry avoids rescaling the output accumulator after each key
block, at the cost of extra work for groups with missed peaks.

## Results

The [tower comparison](https://github.com/shisa-ai/hipEngine/commit/548022531b) alternated old and new
NemoChonk Flash encoders on a Radeon 8060S (`gfx1151`, balanced power profile). It excludes text generation.

| Measurement | Before | After |
|---|---:|---:|
| Image encode, 560x448 | 3.05 s | 0.78 s |
| Image encode, 896x896 | 12.0 s | 2.66 s |
| Dense optimization only, before fusing attention, 560x448 / 896x896 | — | 1.07 / 5.2 s |
| Split BF16 activations, 560x448 | — | 1.66 s |

Median row difference from FP32 was 0.2%, but some rows differed by up to **64%**.
Changing pixels by 0.01% moved those same rows by comparable amounts in FP32. That
sensitivity does not establish downstream accuracy. Hy4.1 vision tower bring-up on the same path passed manual image checks.

## Tradeoffs and pitfalls

- **Check the feed-forward path separately.** In a [seven-image Nano test](https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae),
  gated activations reached 69,172 on one photo, above the FP16 maximum of 65,504.
  Retrying attention cannot repair a non-finite projection. Dividing the gated input by
  64 before conversion and multiplying the product by 64 restored finite features
  (median row difference 0.17% from FP32 on that image). Recheck the range on new inputs.
- **Splitting BF16 activations was slower.** A 560x448 split-activation variant took 1.66 s
  against 0.78 s for the FP16 path.
- **Error is not zero.** Median row difference is 0.2% from FP32 and outlier rows move with
  tiny pixel changes even in FP32. Validate image quality on the target model rather than
  expecting bit-exact vision features.
- **No score matrix reuse.** If a consumer needs the full attention matrix, this kernel
  cannot provide it without recomputation.
- **Vision tower geometry is fixed.** The channel-head variants cover the supported towers;
  a new tower with a different head width needs its own kernel variant.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/vision/hy4_vision.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-29-nemochonk-vision-wmma-WHfhfl1ofg5y.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/548022531b>), [Citation 8](<https://github.com/shisa-ai/hipEngine/commit/1cb27b12ae>)

## Related techniques

- [Native vision tower with bit-exact preprocessing and 3-D M-RoPE positions](<./native-vision-tower-mrope.md>)
- [Single-CB Metal 4.1 NAX 50-layer BF16 ViT vision encoder with 128x128 dynamic_extent GEMMs and single-call head_dim=96 FlashAttention](<./metal4-nax-single-cb-bf16-vit-vision-encoder.md>)
- [Vision tower weights in pinned host RAM, streamed to the GPU block by block](<../offload-memory/vision-tower-host-streaming.md>)
- [Windowed attention for hybrid vision encoders](<../attention-kernels/vision-encoder-windowed-attention.md>)
- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<../quant-weights/hy4-single-plane-int8-activation-panel.md>)

<!-- END GENERATED REFERENCES -->
