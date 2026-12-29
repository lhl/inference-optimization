---
id: one-pass-prefill-attention-selected-history
name: One-pass FP16 prefill attention with local-memory queries and selected history
category: attention-kernels
secondary_categories:
  - prefill-batching
  - model-specific
summary: >-
  Run scores, sink softmax and values in one pass over FP16 tiles with FP32 accumulation and
  no stored score matrix. Queries stream through local memory; selected-history rows are
  ranked by FP16 products and softmax is reduced across lanes. On gfx1151 Hy4.1, 512-row
  sliding/shared attention fell 2.03/2.60 -> 1.50/2.25 ms, 4,096-token prefill rose
  1,018 -> 1,050 tok/s, and selected-history attention fell 3.73 -> 2.69 ms.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - FP16 WMMA with FP32 accumulation
  - local memory query staging
  - 192-register budget
  - lane-split softmax
  - no stored score matrix
  - 512-row attention pieces
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - Hy4 family (gfx1151)
model_features:
  - sliding-window, shared-history and per-token selected-history attention
  - latent key/value width 512 and key width 576
  - 4-token history groups
  - 511 selected history groups past 2,048 positions
  - sparse global attention from 6,144 positions
bottleneck: compute
related:
  - hy4-positive-group-sparse-history
  - sparse-attention-tensor-core-prefill
  - gfx1151-wmma-flash-prefill-16q2kv-d256
  - fixed-fragment-index-scratch-free-attention
  - hybrid-custom-attention-dispatch
  - attention-prologue-load-hoisting
  - gfx11-wmma-qsa-sparse-dense-prefill
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1151 Hy4.1 one-pass prefill attention: scores, sink softmax and values in one pass
      over FP16 tiles with FP32 accumulation, no score matrix, queries streamed through local
      memory, 16 waves x 32 ranks in 192 registers, selected-history rows ranked by FP16
      products, and softmax reduced across lanes. 512-row sliding/shared history 2.03/2.60 ->
      1.50/2.25 ms; whole 4,096-token prefill 1,018 -> 1,050 tok/s. Window 1.50 -> 1.23 ->
      1.10 ms; whole 4,096 1,085 -> 1,102 tok/s, 16,384 1,055 -> 1,079 tok/s. Selected-history
      streaming 3.73 -> 2.92 -> 2.69 ms; whole 4,096 1,049 -> 1,069 tok/s, 16,384 1,034
      tok/s (no baseline reported). Four tiles with interleaved rows was about 5% faster
      (2.74 -> 2.61 ms) but rejected as too small a gain; 10-12-wave variants were slower.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      gfx1151 Hy4.1 sparse global attention from 6,144 positions: 4,105-token prefill
      405.8 -> 407.5 tok/s and 16,393-token prefill 318.6 -> 360.9 tok/s; 193,297-token cold
      prompt ran at 276 tok/s. Starting sparse attention at 2,048 positions slowed short
      prompts and was rejected. Half-lane variants produced NaN and were rejected.
lineage:
  origin: >-
    hipEngine adapted online softmax to Hy4.1 prefill on gfx1151. Its implementation notes
    cite textiles PR 22 and Quat3rnion/hy41-flash as design references. The one-pass
    score/softmax/value kernel, local-memory query staging and selected-history ranking are
    hipEngine changes for the model's sliding, shared and selected-history attention.
  credit:
    - textiles PR 22 and Quat3rnion/hy41-flash (design references)
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-half-lanes-DFTKkhR0Pd7q.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-16-waves-b105bpaizpdR.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-queries-NsiZs4.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-window-attention-HgzbW5.md
    - https://github.com/shisa-ai/hipEngine/commit/46f6b36690
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/hy4_attention.py
---

## What it does

Hy4's prefill attention has several overlapping key sets: a sliding window, shared history,
and a selected-history set of 511 groups past 2,048 positions. Materializing scores between a score kernel and a value
kernel adds memory traffic. Like FlashAttention, the [fused path](https://github.com/shisa-ai/hipEngine/commit/46f6b36690)
uses online softmax. Hy4 also needs to include the attention sink in normalization and
restrict each query to the history it can see.

This kernel runs scores, sink softmax and values in one pass over FP16 tiles with FP32
accumulation and no stored score matrix. Queries are streamed through local memory in
512-row pieces, selected-history rows are ranked by FP16 products, and softmax is reduced
across lanes. Sliding, shared and selected-history paths use different key sets.

## How it works

- **Start with the sink.** Initialize the running maximum to the head's sink logit,
  the denominator to one and the weighted value sum to zero. Rescale both sums when
  a new key raises the maximum. The sink contributes mass but no value vector.
- **Shared keys: split queries.** In the [shared-history kernel](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip),
  one workgroup handles 64 queries of one head. Sixteen waves each score 16 keys per
  round, exchange probabilities in local memory and accumulate 32 output channels each.
  Staging queries in local memory leaves more registers for those accumulators.
- **Fixed window: fit one round.** For sliding attention, the later 32-query layout
  gives each of nine waves four key tiles. Fitting the whole window in one round
  avoids the three rounds needed by the original 64-query layout.
- **Different keys per token: split heads.** A separate indexer ranks completed groups
  with FP16 products. The selected-history workgroup covers **one token and 32 heads**
  with eight waves. The heads share 511 groups plus the visible part of the current
  group. Stream query fragments through space reused for probabilities instead of
  keeping a separate 36 KiB query copy.
- **Lane-split softmax.** Softmax normalization is reduced across lanes, avoiding a serial
  per-row pass and keeping all lanes active.
- **Separate dispatch decision.** The 6,144-position threshold belongs to the
  [compact score/value path](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/hy4_attention.py),
  not the fused kernel's selection budget. Starting that path at 2,048 hurt short prompts.

## Why it fits the hardware and the model

gfx1151's FP16 WMMA throughput is high enough that prefill attention becomes a mix of matrix
work and memory movement. Removing the score matrix and streaming queries from local memory
keeps the matrix units fed without burning bandwidth on intermediate scores. The 192-register
budget is tight enough that query staging and accumulator placement matter; the chosen
16-wave x 32-rank layout fits without spilling.

Hy4's 512-row pieces align with the model's 4-token history groups and its 512-wide latent
KV. The selected-history path is sparse in groups of 4 tokens, so ranking rows and streaming
the selected set avoids paying for a dense mask over the full context.

## Results

Measured on a Radeon 8060S (`gfx1151`) with Hy4.1 Flash INT4.

| Measurement | Before | After |
|---|---:|---:|
| 512-row sliding / shared attention | 2.03 / 2.60 ms | 1.50 / 2.25 ms |
| Whole 4,096-token prefill | 1,018 tok/s | 1,050 tok/s |
| Window attention (successive variants) | 1.50 ms | 1.23 -> 1.10 ms |
| Whole 4,096 / 16,384 prefill with window changes | 1,085 / 1,055 tok/s | 1,102 / 1,079 tok/s |
| Selected-history attention | 3.73 ms | 2.92 -> 2.69 ms |
| Whole 4,096-token prefill with selected-history changes | 1,049 tok/s | 1,069 tok/s |
| Whole 16,384-token prefill with selected-history changes | not reported | 1,034 tok/s |
| 4,105 / 16,393-token prefill with sparse global start | 405.8 / 318.6 tok/s | 407.5 / 360.9 tok/s |

The selected-history comparison used 512 queries at 16K depth with groups selected by
real text. Streaming alone took 2.92 ms. Changing softmax alone regressed to 4.25 ms;
combining the two took 2.69 ms. The whole-prompt results also include other stages.

## Tradeoffs and pitfalls

- **Register pressure is the constraint.** The local-memory query layout and 192-register
  budget are coupled. Larger query pieces or extra live accumulators spill and lose more than
  the reduced launch count saves.
- **All lanes must supply operands.** Loading FP16 WMMA inputs only in the lower 16
  lanes produced NaNs. The instruction reads all 32 lanes, even when fragments look
  redundant.
- **Selected-history variants interact.** In a [later kernel-only test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md),
  the shipped kernel took 2.74 ms. Four key tiles per wave took 3.05 ms and interleaved
  history rows 2.76 ms, but both together took 2.61 ms. hipEngine rejected the combination
  because it saved 5% of a stage that is 6% of the prompt. In the
  earlier streaming test, limits of 10 and 12 waves were slower (3.97 and 4.76 ms) and
  spilled registers. Measure combinations directly.
- **Check masked data as well as scores.** Zero out unused value rows when scratch
  may be uninitialized. A zero probability multiplied by a NaN still produces a NaN.
- **No score matrix means no cheap re-read.** If a later stage needs the full attention
  matrix, this kernel cannot supply it without recomputing scores.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-half-lanes-DFTKkhR0Pd7q.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-four-tiles-VJFiM7.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/attention/hy4_fused.hip>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-HY4.1-FLASH.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-attention-16-waves-b105bpaizpdR.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-selected-queries-NsiZs4.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-sparse-prefill-XDp6QIV4pWLv.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-window-attention-HgzbW5.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/commit/46f6b36690>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/hy4_attention.py>)

## Related techniques

- [Hy4 sparse history with top-511 four-token groups and a live tail](<./hy4-positive-group-sparse-history.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [gfx11 WMMA causal flash prefill for 16Q/2KV/D256 with two-wave D256 split and LDS QK partial exchange](<./gfx1151-wmma-flash-prefill-16q2kv-d256.md>)
- [Static WMMA fragment indexing to avoid per-thread scratch](<./fixed-fragment-index-scratch-free-attention.md>)
- [Hybrid dispatch: custom attention kernel only where it wins, FA3 elsewhere](<./hybrid-custom-attention-dispatch.md>)
- [One-pass attention prologue: issue every sequence-independent load at kernel entry](<./attention-prologue-load-hoisting.md>)
- [gfx11 WMMA QSA sparse/dense prefill attention with block-union sparse packing](<./gfx11-wmma-qsa-sparse-dense-prefill.md>)

<!-- END GENERATED REFERENCES -->
