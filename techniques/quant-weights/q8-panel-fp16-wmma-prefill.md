---
id: q8-panel-fp16-wmma-prefill
name: Q8_0 panels unpacked to FP16 WMMA with local-memory panels and few-row tails
category: quant-weights
secondary_categories:
  - gemm-gemv
  - prefill-batching
summary: >-
  Store Q8_0 weights in 16-column panels, convert codes into FP16 mantissas by byte permutes
  and multiply packed FP16 activations with one power-of-two row scale on FP16 WMMA. Local
  memory panels and 128x128 workgroup tiles serve dense prefill; a one-wave kernel
  handles prompt tails. On gfx1151 Hy4.1 prefill rose 949 -> 1,009 tok/s at 4,096
  tokens and 1/9/128-token tails fell 120/182/424 -> 95/158/393 ms.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - FP16 WMMA with FP32 accumulation
  - 16-column Q8_0 panels
  - local-memory panels
  - 128x128 dense workgroup tiles
  - one-wave few-row kernel
models:
  - Hy4.1 Flash INT4 (gfx1151)
model_features:
  - Q8_0 dense projections
  - one power-of-two activation scale per row
  - prefill from 32 rows
  - router FP32 converted to FP16 above 32 rows
bottleneck: compute
related:
  - hy4-single-plane-int8-activation-panel
  - gfx1151-dense-prefill-wmma-schedules
  - fused-dequant-tiled-prefill-gemm
  - t16-output-tile-gguf-replacement-layout
  - small-m-w4a16-cta-stage-schedules
  - taller-tiles-amortize-activation-reads
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Hy4.1 dense Q8_0 prefill: 16-column panels unpacked to FP16 WMMA with one
      power-of-two scale per row and head, and local-memory panels. Dense
      occupancy cases 512x3072x16384, 512x16384x3072 and 4096x3072x1536 fell from 1.59 / 1.41
      / 1.75 ms to 1.24 / 1.24 / 0.96 ms; whole 4,096-token prefill 949 -> 1,009 tok/s.
      Router FP16 weight copy above 32 rows, product alone without the copy: 4,096 rows
      0.82 -> 0.44 ms, 1,024 0.41 -> 0.16 ms, 512 0.40 -> 0.15 ms. Whole prompts:
      512 tokens 803 -> 819, 4,096 1,160 -> 1,166, 16,384 1,119 -> 1,126 tok/s.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      Few-row tail kernel: 3072x16384 at 1/128/512 rows 0.66/1.33/1.31 -> 0.31/0.48/2.03 ms;
      16384x3072 at 32/64 rows 0.42/0.41 -> 0.37/0.60 ms. Keep the few-row kernel for up to
      32 rows or 24 tiles with panel weights. Restored prompt results for 1/9/128 new tokens 120/182/424 ->
      95/158/393 ms (median of five after 2,048 tokens). Joined projections (prompt length, tok/s): 513 655 -> 685,
      520 597 -> 690, 700 577 -> 774, 1,025 815 -> 832, 2,049 905 -> 913, 4,105 910 -> 941,
      4,600 899 -> 951; 512/4,096 unchanged.
lineage:
  origin: >-
    Measured in hipEngine on Hy4.1, gfx1151. The Q8_0 16-column
    panel layout, FP16 mantissa unpacking, local-memory panel staging, tile selection and
    few-row tail kernel were developed for Hy4.1's Q8_0 dense projections.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-dense-occupancy-I4hsU4uxukIt.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-few-rows-ZjZQKxCIsMQV.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-joined-tails-kgjgBwlE2Sp5.md
    - https://github.com/shisa-ai/hipEngine/commit/3ee6424620
---

## What it does

Hy4.1's dense projections are Q8_0: each group of 32 weights has an FP16 scale and 32 signed
int8 values. For prefill, the matrix units want FP16 operands, and reading the int8 codes
one row at a time wastes the panel locality that decode already exploits.

This technique stores Q8_0 weights in 16-column panels, unpacks codes into FP16 mantissas by
byte permutes, and multiplies packed FP16 activations with one power-of-two row scale on
FP16 WMMA. A dense workgroup covers 128 rows by 128 columns. A separate one-wave
kernel handles small products that would leave most of a dense tile empty.

## How it works

- **16-column Q8_0 panels.** The panel layout keeps 16 output columns contiguous for each
  K block, with their FP16 scales. The [unpacker](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip)
  flips the sign bit of each signed code `q`, giving a byte `b = q + 128`. A byte
  permute pairs `b` with high byte `0x64`, forming the exact FP16 value `1024 + b`.
  Subtract 1152 to recover `q`, then apply the block scale.
- **Packed FP16 activations.** Stage each row of each head with a power-of-two scale
  chosen to keep the largest magnitude below 512. Store the scale separately for use
  when writing the product.
- **Dense tile.** The 128x128 workgroup stages unpacked weights in local memory and
  reads activations directly into registers. The 16-column storage panel is smaller
  than the output tile. The occupancy experiment combined late code conversion,
  tile ordering and a 144-register limit (ten waves per SIMD). It did not isolate the cap.
- **Router conversion.** Above 32 rows, the router's FP32 weights are converted to FP16
  before the dense product; at 32 or fewer rows the kernel reads FP32 weights directly. The 4,096-row router product
  fell from 0.82 to 0.44 ms, [not counting the copy](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md).
  Whole 4,096-token prefill rose only from 1,160 to 1,166 tok/s.
- **Few-row tail kernel.** A wave covers 16 columns and up to 32 rows. Dispatch uses this
  kernel for at most 32 rows or, for panel weights, at most 24 dense tiles across heads.
- **Joined projections.** For the last full piece and tail of the same prompt, read the
  attention projection weights once. Keep scoring separate by piece so resuming from
  a saved prefix uses the same keys and rounds the same way.

## Why it fits the hardware and the model

A 16-column panel gives the WMMA tile contiguous weight fragments. Dense workgroups
reuse unpacked weights across rows in local memory. That reuse falls off for short tails:
with only a few input rows, splitting output columns among more workgroups exposes more
parallel work than issuing a handful of mostly empty dense tiles.

## Results

Measured on a Radeon 8060S (`gfx1151`) with Hy4.1 Flash INT4.

| Measurement | Before | After |
|---|---:|---:|
| Dense 512x3072x16384 / 512x16384x3072 / 4096x3072x1536 | 1.59 / 1.41 / 1.75 ms | 1.24 / 1.24 / 0.96 ms |
| Whole 4,096-token prefill | 949 tok/s | 1,009 tok/s |
| Router product without the FP16 copy, 4,096 / 1,024 / 512 rows | 0.82 / 0.41 / 0.40 ms | 0.44 / 0.16 / 0.15 ms |
| Whole 512 / 4,096 / 16,384 prefill with the router change | 803 / 1,160 / 1,119 tok/s | 819 / 1,166 / 1,126 tok/s |
| 3072x16384 at 1 / 128 / 512 rows | 0.66 / 1.33 / 1.31 ms | 0.31 / 0.48 / 2.03 ms |
| Prompt with 1 / 9 / 128 new tokens | 120 / 182 / 424 ms | 95 / 158 / 393 ms |

[Joined projection throughput](https://github.com/shisa-ai/hipEngine/commit/3ee6424620) in tok/s: 513 tokens 655 -> 685, 520 597 -> 690, 700 577 -> 774, 1,025 815 -> 832,
2,049 905 -> 913, 4,105 910 -> 941, 4,600 899 -> 951. The 512- and 4,096-token cases
were unchanged. A separate prefix-reuse test regressed at one new token (57 -> 126 ms);
nine or more tokens matched the earlier behavior.

A [later tail experiment](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md)
combined a wider set of few-row projections with selective history packing and expert
planning changes. For 1 / 9 / 40 rows after a 2,048-token prefix, latency changed from
91.7 / 157 / 261 to 75.6 / 142 / 257 ms. These are separate baselines.

For comparison, the tuned model card reports 836 / 1,028 / 1,146 / 1,132 tok/s prefill
on repeated text at exactly 512 / 1,024 / 4,096 / 16,384 tokens. Those rates include
attention and expert changes. The card's decode measurements use different prompts.

## Tradeoffs and pitfalls

- **Few-row threshold.** At 512 rows for 3072x16384, the few-row kernel regressed
  from 1.31 to 2.03 ms. Retune the boundary for other shapes.
- **Measure tails separately.** Joining projections improved throughput at 513, 520 and
  700 tokens. The 1/9/128-token latency comparison instead measures the few-row path.
- **Separate storage from arithmetic.** The few-row path converts FP32 router weights
  inside the kernel. Larger products amortize a separate conversion over many tiles.
  Reading FP32 storage directly does not make the matrix product FP32.
- **Panel layout is shared with decode.** Changing the 16-column panel layout affects both
  the WMMA prefill kernel and the integer dot-product decode path in
  [hy4-single-plane-int8-activation-panel](<./hy4-single-plane-int8-activation-panel.md>).

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-short-tails-Y6Y7PT.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_dense_fp16.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-dense-occupancy-I4hsU4uxukIt.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-router-halves-jmOzpyTZ1naX.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-few-rows-ZjZQKxCIsMQV.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-joined-tails-kgjgBwlE2Sp5.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/3ee6424620>)

## Related techniques

- [Hy4 single-plane int8 activation quantization and shared 16-column Q8 panel layout for WMMA prefill and decode](<./hy4-single-plane-int8-activation-panel.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)
- [Tiled prefill GEMM that decodes quantized weights into shared-memory tiles](<../gemm-gemv/fused-dequant-tiled-prefill-gemm.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [Small-M W4A16 schedules: CTAs per SM, stage counts, stream-K off (Humming)](<../gemm-gemv/small-m-w4a16-cta-stage-schedules.md>)
- [Taller weight tiles / multi-tile waves to amortize activation reads in grouped expert GEMM](<../gemm-gemv/taller-tiles-amortize-activation-reads.md>)

<!-- END GENERATED REFERENCES -->
