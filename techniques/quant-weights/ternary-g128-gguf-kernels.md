---
id: ternary-g128-gguf-kernels
name: Balanced-ternary group-128 GGUF decode and matrix-unit prefill
category: quant-weights
secondary_categories:
  - gemm-gemv
  - moe
  - prefill-batching
summary: >-
  Decode balanced-ternary group-128 GGUF weights with per-lane group ownership, unsigned
  dot products and a sum correction, sharing a wave across 4 or 8 output rows for expert formats.
  Prefill runs int8 matrix-unit tiles from the same format and switches to BF16 panel
  expansion from 1,024 rows. On gfx1151 expert decode reached 182-205 GB/s and dense prefill
  35.6 TFLOP/s in an ablation harness with zero scratch.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - 128-weight groups with a grid-coded or FP16 weight scale
  - unsigned int8 dot products with activation sum correction
  - BF16 WMMA with FP32 accumulation
  - int8 matrix units with int32 partial sums
  - shared-memory panels and output-row grouping
models:
  - NemoChonk Flash 422B-A24B ternary GGUF (T3_2, U9_2, U27_1; gfx1151)
model_features:
  - packed balanced-ternary weights rotated by signs and a normalized Hadamard transform per 512 or 1024 values
  - 128-value group scale
  - routed expert formats T3_2 and U9_2, dense U27_1
  - 512 experts per block, top-10 routed
  - Q6_K embedding and output head
  - FP8 KV cache and sparse-attention indexer
bottleneck: memory bandwidth
related:
  - per-expert-scalar-quant-tiers
  - low-bit-format-survey-batch1-gemv
  - hadamard-128-expert-rotation
  - ggml-iq-codebook-expert-kernels
  - t16-output-tile-gguf-replacement-layout
  - mxfp4-sorted-moe-tile64
  - gfx1151-dense-prefill-wmma-schedules
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 NemoChonk Flash 422B shapes, random weights, ternary decode: a lane owns one
      128-weight group and a wave shares 4 or 8 rows for expert formats. T3_2 expert up
      131 -> 205 GB/s and down 186 -> 204 GB/s; U9_2 expert up 155 -> 182 GB/s; U27_1 dense
      keeps one row per wave because 4/8-row sharing was slower (228 -> 224, 211 -> 184-202
      GB/s). Dense decode step with 2/4/6/8 requests fell 97.3/119.3/144.3/167.4 ->
      74.1/95.5/123.5/162.6 ms by unpacking each weight once for the row batch; four output
      rows per wave for 7-8 requests took the 8-request step from 162.6 to 149.9 ms.
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 ternary prefill: load each 128-weight group once and split it into 32-value
      chunks in registers; 4,096 rows dense 31 -> 33 TFLOP/s, expert up 17.5 -> 19.3, expert
      down 22.9 -> 27.1 TFLOP/s; 256 tokens expert up 2.6 -> 5.5 TFLOP/s. Constant loop indices
      when storing results kept float accumulators in registers: U27_1 30720x5632 at 4,096
      rows 17.0 -> 35.6 TFLOP/s in the ablation harness and scratch 272 -> 0 bytes. Unpacking to BF16 panels and
      running the BF16 panel product wins from 1,024 rows: 512 rows int8 5.2 ms vs BF16
      5.8 ms, 1,024 rows 10.4 vs 9.3 ms, 4,096 rows 41.4 vs 30.8 ms. Expert tile128 raised
      up 17.5 -> 27.6 and down 24.0 -> 32.7 TFLOP/s under the same background load, and took
      two expert blocks 177 -> 143 ms without load; tile256 was 5% slower and per-tile-size
      split kernels 3% slower on real routes.
lineage:
  origin: >-
    hipEngine tuned NemoChonk Flash ternary GGUF products for gfx1151. The
    format is TernaryNet's packed balanced-ternary GGUF; hipEngine adds the group-128 decode
    kernel, multi-row wave sharing, int8 matrix-unit prompt path and BF16 panel threshold.
  credit:
    - shisa-ai/hipEngine contributors
    - TernaryNet (GGUF format and llama.cpp trit unpacking at ce0c72e)
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/ternary_g128.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-decode-rows-per-wave-cGZV8G2i7FXw.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-panel-scratch-9Q8W88e8EXgh.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile128-IPpyCGlrj0ne.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-per-wave-yXBY0wynD2BU.md
    - https://github.com/shisa-ai/hipEngine/commit/64f8221443
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-group-loads-lptHKl0w0ZC0.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-JUXxxEDI1eAR.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-shared-experts-gBz39c4t6aGc.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile256-K0rNeA99YWkw.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-split-kernels-2hHxhpbW0lr4.md
---

## What it does

A balanced ternary digit (trit) represents `-1`, `0` or `+1`. These GGUF formats combine
one, two or three trits per weight. That gives 3, 9 or 27 levels, respectively. A common
compute layout lets the engine use different precisions for experts and dense projections
without keeping an expanded model resident.

This technique runs the packed format directly. Decode gives each lane one 128-weight group,
uses unsigned integer dot products plus an activation sum correction, and shares a wave
across 4 or 8 output weight rows for one activation in the grouped expert kernel. Prefill reads each group once, splits it into
32-value chunks in registers, and runs int8 matrix-unit tiles; above a row threshold it
expands to BF16 panels for a wider matrix-unit product. The Q6_K output head also has a
T16 copy, described in [t16-output-tile-gguf-replacement-layout](<./t16-output-tile-gguf-replacement-layout.md>).

## How it works

- **Separate weight and activation scales.** In the [format definitions](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/ternary_g128.hip),
  `T3_2` and `U9_2` store a grid index per 128 weights; `U27_1` stores an FP16 scale.
  Rotate the input with the corresponding signed Hadamard transform, quantize to int8
  with an FP32 scale per 128 activations and save an integer sum per 32.
- **Correct the offset once.** The unpacker returns nonnegative codes with offsets
  `z = 1, 4, 13` respectively. Compute `dot(code, x) - z * sum(x)` before rescaling.
  This recovers the signed dot of the quantized operands, not the original FP32 product.
  Expert formats `T3_2` and `U9_2` share one wave across 4 or 8 output rows; dense
  `U27_1` keeps one row per wave because row sharing lost more than it saved.
- **Multi-request dense decode.** For 2-8 active requests, dense projections unpack each
  weight once for the whole row batch instead of sending each row through the 128-row prompt
  kernel. Four output rows per wave help at 7-8 requests; one row per wave remains best below
  that. Eight activation rows outgrew the first-level cache; sharing output rows
  amortizes each activation load.
- **Matrix-unit prefill.** The prompt kernel reads each group once, splits it into 32-value
  chunks in registers, and accumulates int8 products in int32 before scaling each
  group's sum into the FP32 accumulator. Constant loop
  indices when storing results keep the float accumulators in registers: the dense
  30,720 x 5,632 case reaches 35.6 TFLOP/s with zero scratch instead of 17.0 TFLOP/s with
  272 bytes of scratch, both in the ablation harness.
- **BF16 panel threshold.** Below 1,024 rows the int8 path is faster; from 1,024 rows,
  unpacking the matrix to BF16 panels and running the BF16 panel product wins (4,096 rows:
  30.8 ms vs 41.4 ms). The expansion is per launch and does not replace the packed weights.
- **Routed expert tiles.** Routed prefill groups token-expert pairs into sorted tiles of up
  to 128 rows; tiles of up to 64 or 32 rows cover 256 or 512 output columns per group. This
  raised expert up 17.5 -> 27.6 and down 24.0 -> 32.7 TFLOP/s, both under the same background
  load. Without load, two expert blocks fell from 177 to 143 ms. A 256-row tile and one kernel
  per tile size were slower on real routes.

## Why it fits the hardware and the model

Decode on gfx1151 is bandwidth- and launch-bound: routed experts dominate bytes read per
token, and a format that saves bits only helps if the decode kernel keeps vector units busy
while streaming those bytes. [Grouping output rows](https://github.com/shisa-ai/hipEngine/commit/64f8221443)
keeps more lanes busy when one row has too few groups to fill a wave. This differs from
multi-request decode, which reuses weights across activations. The kernel credits
TernaryNet/llama.cpp (`ce0c72e`) for the trit unpacking.

The group is large enough to keep scale overhead small while remaining aligned with the
32-value chunks the matrix units consume. The `T3_2`/`U9_2` expert formats and `U27_1`
dense format differ enough that row-sharing and tile choices are selected per format.

## Results

Measured on a Radeon 8060S (`gfx1151`) with NemoChonk Flash 422B shapes or the
TernaryNet GGUF, as noted. The decode bandwidth and
prefill kernel rows used random weights.

| Measurement | Before | After |
|---|---:|---:|
| T3_2 expert up / down decode bandwidth | 131 / 186 GB/s | 205 / 204 GB/s |
| U9_2 expert up decode bandwidth | 155 GB/s | 182 GB/s |
| Dense decode step, 2/4/6/8 requests | 97.3/119.3/144.3/167.4 ms | 74.1/95.5/123.5/162.6 ms |
| Dense decode step, 8 requests with 4-row waves | 162.6 ms | 149.9 ms |
| Dense U27_1 30,720 x 5,632 prefill at 4,096 rows (ablation harness) | 17.0 TFLOP/s, 272 B scratch | 35.6 TFLOP/s, 0 B scratch |
| T3_2 expert up / down prefill, 4,096 tokens (tile128, same background load) | 17.5 / 24.0 TFLOP/s | 27.6 / 32.7 TFLOP/s |
| Two expert blocks (tile128, no load) | 177 ms | 143 ms |
| 4,096-row U27_1 int8 vs BF16 panel | 41.4 ms int8 | 30.8 ms BF16 |

The [real GGUF model card](https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md)
reports 439.7 / 522.8 / 627.6 tok/s prefill at 512 / 1,024 / 4,096 tokens and 16.1 tok/s
decode after 512 tokens at `f38178a37`. Its 15.4 tok/s decode after 4,096 tokens came
from a different revision (`a40b4ce4c`). These are end-to-end measurements.

## Tradeoffs and pitfalls

- **Row sharing is format-specific.** 4/8-row wave sharing helps `T3_2` and `U9_2` experts
  but slowed single-request dense `U27_1`. Tune multi-request dense decode separately.
- **The BF16 panel threshold is row-dependent.** Below 1,024 rows the int8 path wins; above
  it, expanding to BF16 panels is faster. Re-measure after changing row tiling or the
  matrix-unit schedule.
- **Tiles above 128 rows did not pay.** A 256-row tile was about 5% slower on real routes,
  and splitting one kernel per tile size was about 3% slower because most real routes fall in
  97-128-row tiles.
- **Repeated experts need not justify grouping.** At eight requests, 24% of expert
  uses repeated. Computing up to eight uses per job took 76.8 ms per step versus
  66.6 ms for separate jobs, despite bit-identical results. The dense batching win did
  not transfer to experts.
- **Test arithmetic as well as storage.** The packed weights stay unchanged, but int8
  activation quantization and BF16 panel expansion introduce different rounding points.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/ternary_g128.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-decode-rows-per-wave-cGZV8G2i7FXw.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-panel-scratch-9Q8W88e8EXgh.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-bf16-expand-PEsaIrPXrkI9.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile128-IPpyCGlrj0ne.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-per-wave-yXBY0wynD2BU.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/64f8221443>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-group-loads-lptHKl0w0ZC0.md>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-dense-rows-JUXxxEDI1eAR.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-shared-experts-gBz39c4t6aGc.md>), [Citation 14](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-tile256-K0rNeA99YWkw.md>), [Citation 15](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-ternary-expert-split-kernels-2hHxhpbW0lr4.md>)

## Related techniques

- [Per-expert scalar quant tiers (ternary PTQ1_0, Q2_0, Q3_K)](<./per-expert-scalar-quant-tiers.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<./hadamard-128-expert-rotation.md>)
- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<../moe/mxfp4-sorted-moe-tile64.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)

<!-- END GENERATED REFERENCES -->
