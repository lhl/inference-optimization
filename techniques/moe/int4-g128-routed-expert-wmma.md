---
id: int4-g128-routed-expert-wmma
name: INT4 group-128 routed experts on FP16 matrix units with once-per-chunk row staging
category: moe
secondary_categories:
  - quant-weights
  - gemm-gemv
  - prefill-batching
summary: >-
  Run native symmetric INT4 group-128 routed experts on FP16 matrix units: stage each token
  row once per chunk, use 16-row expert tiles and one power-of-two activation scale per 256
  values, and let gate/up write the packed down-projection input. On gfx1151 Hy4.1, 4,096
  uniform tokens take 18.6 + 9.0 ms for gate/up + down; sharing unpacked panels through LDS
  was slower.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - INT4 group-128 weights with BF16 scales and no zero point
  - 16-row expert tiles
  - one power-of-two activation scale per 256 values
  - shared-memory row staging
models:
  - Hy4.1 Flash INT4 (gfx1151)
model_features:
  - native symmetric INT4 group-128 routed experts (gate, up, down)
  - FP8/Q8_0 dense projections
  - latent KV cache
  - decode and prompt row counts
bottleneck: compute
related:
  - mxfp4-sorted-moe-tile64
  - gfx1151-moe-tile64-live-row-gating
  - gptq-hadamard-int4-g128-experts
  - int8-mma-small-batch-verify-gemm
  - hy4-single-plane-int8-activation-panel
  - w8a16-rowtile-trunk-and-lm-head
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Hy4.1 INT4 experts: read the checkpoint's native symmetric INT4 group-128
      weights without requantization. Gate/up and down read BF16 scales, use FP16 WMMA
      with FP32 accumulation, stage each token row once per chunk, and
      run 16-row expert tiles. A 4,096-token uniform gate/up + down pair takes 18.6 + 9.0 ms;
      the panel comparison used synthetic packed replay.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      Row staging variants: up to 1,024 rows, gate/up picks rows from the staged copy; larger
      chunks gather rows into expert order first. Decode quantizes a 32-input group to int8
      once and optionally fuses gate/up SwiGLU. Sharing 128 unpacked columns through LDS was
      rejected: 5-wave and 8-wave panels were slower than the 18.6 + 9.0 ms shipped kernel.
      At 2,048 tokens, loading the weights a step ahead slowed gate/up from 12.2 to
      15.3 ms. Grouping units of the same expert by output columns instead helped down.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's Hy4.1 Flash INT4 support on gfx1151. The checkpoint uses
    native symmetric INT4 group-128 experts; hipEngine added the FP16 matrix-unit kernel,
    row staging and power-of-two activation scaling for it.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-rows-m3iR7WN7XE1v.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md
---

## What it does

Hy4.1's routed experts are stored as symmetric INT4 weights in groups of 128, with BF16
group scales and no zero point. The routed experts alone occupy 76.6 GB. On a large unified-memory
system, keeping them packed makes room for the rest of the model. During prefill, a token
can visit multiple experts, so packing its activation again for each route wastes work.

This technique runs the native group-128 INT4 format directly. It stages each token row once
per chunk, runs 16-row expert tiles on FP16 WMMA with FP32 accumulation, and scales
activations with one power-of-two factor per 256 values. Gate and up write their result in the
packed layout the down projection consumes, and decode quantizes a 32-input group to int8 once
when the workload benefits.

## How it works

- **Match activations to the nibbles.** The [packed matrix](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip)
  stores `q + 8`, even weights in the low nibble and odd weights in the high nibble.
  This fixed bias is not a learned zero point. Arrange each 32-value input as evens
  then odds so one 16-byte load serves both halves. Prefill folds offset removal and
  the group scale into an FP16 fused multiply-add.
- **Once-per-chunk row staging.** A staging kernel writes packed rows and scales to device
  buffers that subsequent kernels can read. These buffers outlive a workgroup, unlike LDS. Up to 1,024 rows, gate/up selects
  rows from the staged copy; larger chunks gather rows into expert order first.
- **16-row expert tiles.** The matrix-unit tile covers 16 rows so routed token-expert pairs
  share weight loads. Gate/up and down use the same tile geometry; the shipped 4,096-token
  uniform case takes 18.6 + 9.0 ms.
- **Power-of-two activation scale.** Stage each 256-value block with its own scale to
  keep magnitudes below 512 in FP16. This spans two 128-weight scale groups.
- **Packed gate/up output.** Gate/up writes the down-projection input in the packed layout,
  avoiding a separate repack pass between the two expert matrices.
- **Decode path.** At small row counts, decode quantizes a 32-input group to int8 once and
  uses the int8 dot-product path; a fused gate/up variant can apply SwiGLU directly.

## Why it fits the hardware and the model

The [Hy4.1 model card](https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md)
reports 88 GiB for the model before request allocations. Budget separately for context and
staging buffers. The INT4 storage format does not imply that the matrix product uses INT4 operands.

gfx1151's FP16 WMMA tile and wave32 execution favor 16-row tiles and row reuse across experts.
Staging token rows once per chunk removes redundant gathers, while a power-of-two scale keeps
the activation conversion cheap. Sharing unpacked weight panels through LDS slowed all three tested
variants. Timings alone cannot distinguish synchronization cost from reduced occupancy
or insufficient reuse.

## Results

On a Radeon 8060S (`gfx1151`), the [panel comparison](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md)
replayed packed inputs with uniform routing and took the median of seven runs. Keeping
both operands in cache yielded 18.6 + 8.9 ms, close to the shipped kernel. The no-weight-load
probe spilled 96 registers in gate/up, so it did not cleanly isolate load cost.

| Measurement | Result |
|---|---:|
| 4,096 uniform tokens, gate/up + down | 18.6 + 9.0 ms |
| Shared 128-column LDS panels, 5 waves | 24.9 + 13.2 ms (rejected) |
| Shared 128-column LDS panels, 6 waves | 26.1 + 13.7 ms (rejected) |
| Shared 128-column LDS panels, 8 waves | 31.1 + 16.7 ms (rejected) |

The staging crossover was measured separately. With random routes, picking from staged
rows instead of copying per route changed one layer's staging plus expert products from
11.63 to 11.44 ms at 1,024 tokens but from 29.41 to 30.46 ms at 4,096. This is why the
larger chunks gather packed FP16 rows before the product.

## Tradeoffs and pitfalls

- **No requantization, but format-specific.** The kernel assumes symmetric INT4 group-128 with
  BF16 scales and no zero point. An asymmetric or differently grouped checkpoint needs a
  different decoder.
- **Order work for reuse.** In a separate [2,048-token replay](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md),
  loading weights ahead barely changed down (6.81 to 6.80 ms). Scheduling row groups
  of an expert on the same output columns together instead took 5.51 ms.
- **Row staging has a threshold.** Up to 1,024 rows, selecting from the staged copy is cheap;
  larger chunks gather into expert order first. Re-measure after changing the chunk size.
- **Test activation precision separately.** Reading INT4 unchanged does not guarantee
  identical logits after scaling and casting the activations. Compare the staged and
  gathered paths on the same routing decisions before changing the crossover.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-load-ahead-Xexz6EGcXFmo.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/int4_g128_expert.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-expert-rows-m3iR7WN7XE1v.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-expert-panel-HEmz0v.md>)

## Related techniques

- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<./mxfp4-sorted-moe-tile64.md>)
- [LDS-staged 64-row selected-MoE prefill with live 16-row group gating, unroll-1 VGPR cut, and next-K prefetch](<./gfx1151-moe-tile64-live-row-gating.md>)
- [GPTQ + Hadamard-128 INT4 g128 experts (Marlin-style W4A16)](<../quant-weights/gptq-hadamard-int4-g128-experts.md>)
- [INT8 mma.sync tensor-core kernels for 2-8 token verify/short batches](<../gemm-gemv/int8-mma-small-batch-verify-gemm.md>)
- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<../quant-weights/hy4-single-plane-int8-activation-panel.md>)
- [Per-channel W8A16 dense trunk and LM head with bitwise rowtile verification](<../quant-weights/w8a16-rowtile-trunk-and-lm-head.md>)

<!-- END GENERATED REFERENCES -->
