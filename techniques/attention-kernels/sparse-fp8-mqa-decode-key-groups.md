---
id: sparse-fp8-mqa-decode-key-groups
name: Paged FP8 sparse MQA decode with 1,024-key index groups
category: attention-kernels
secondary_categories:
  - kv-cache
  - low-level-gpu
summary: >-
  Score sparse-index keys in groups of 1,024 instead of one workgroup per row, resolve paged
  cache rows once, load four FP8 codes per load and split keys across lanes in the value sum.
  On gfx1151 NemoChonk Flash, per-layer index scoring at 4,096 tokens fell 0.63 -> 0.10 ms and
  attention 0.90 -> 0.14 ms; real decode after 4,096 tokens rose 12.40 -> 15.42 tok/s.
hardware:
  - Radeon Pro W7900 (gfx1100, dense decode comparison)
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - FP8 E4M3 paged KV cache with one UE8M0 scale per 128-wide block
  - 1,024-key index groups
  - lane-split value reduction
  - paged KVLiveSpans tables
models:
  - NemoChonk Nano 95B-A7B (dense decode comparison)
  - NemoChonk Flash 422B-A24B ternary GGUF (gfx1151)
model_features:
  - Flash has 32 query heads and 8 index heads; Nano has 16 and 4
  - one KV head, head_dim 256; index head_dim 128, top-k 2,048
  - FP8 E4M3 KV and indexer storage
  - dense attention below the sparse threshold
bottleneck: memory bandwidth
related:
  - fp8-mqa-wmma-paged-prefill
  - ordered-sparse-decode-three-pass-v2
  - sparse-indexer-tensor-core-scoring
  - sparse-indexer-topk-selection
  - paged-kv-page-table-ring-lookahead
  - fp8-e4m3-kv-cache
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 T-NemoChonk-Flash-422B GGUF, sparse MQA decode over FP8 paged KV: score index
      keys in groups of 1,024 instead of one workgroup per row, resolve cache rows once, read
      four codes per load, and split keys over lanes in the value sum. Per layer at 4,096
      tokens: index scores 0.63 -> 0.10 ms, attention 0.90 -> 0.14 ms (random 5-block model).
      Real model decode after 4,096 tokens 12.40 -> 15.42 tok/s; after 1 token 16.17 -> 16.18
      tok/s. Float64 reference parity passed.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      W7900 NemoChonk Nano dense FP8 decode reused the sparse kernel body with 32-byte
      loads. Two rows at 160/2,048 keys: 48/461 -> 18/82 us. First and second sixths of
      a 6,000-token answer: median MTP cycle 14.87/18.19 -> 13.44/14.45 ms.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's NemoChonk gfx1151 sparse MQA decode work. It groups
    indexer keys for the checkpoint's FP8 sparse attention path while preserving the paged
    KV contract and strict flash/scalar fallbacks.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-nemochonk-sparse-decode-TYAwoUoVAHAJ.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-dense-attention-1aDntVzzC1pQ.md
    - https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f
---

## What it does

NemoChonk Flash's sparse MQA layer uses 32 query heads, one KV head and a 256-dim head over an FP8
E4M3 paged KV cache. The indexer scores candidate keys with eight heads and selects the top 2,048.
The 16-query-head and four-index-head groups used in prefill are subdivisions of those totals.
The attention kernel gathers the selected keys. A decode kernel that gives one workgroup
one query row resolves the same cache rows repeatedly and leaves most lanes idle in the value
sum.

This kernel scores index keys in groups of 1,024, resolves each paged cache row once, reads
four FP8 codes per load, and splits keys across lanes for the value sum. It keeps the paged
KV layout. The index scorer and the attention consumer are separate kernels.

## How it works

- **Partition the candidate scan.** Assign workgroups to `(query, key range)` pairs,
  each scoring up to 1,024 visible keys. They write disjoint score ranges for the
  same query. Run top-k over the combined candidates, not independently per range.
- **Resolve cache rows once.** Paged KV rows are looked up once per selected row and reused
  for the score and value passes, removing repeated page-table lookups.
- **Four FP8 codes per load.** The FP8 E4M3 block layout is read four codes at a time, with
  a power-of-two scale per 128 values. Check the result against a reference after
  changing the reduction order.
- **Lane-split value sum.** Selected-key value accumulation distributes keys across lanes and
  reduces partial sums, so all lanes contribute instead of one lane walking the list.
- **Dense fallback.** Below the sparse threshold the layer still uses dense FP8 attention.
  The dense path later reused the attention body without the index scan. This differs
  from the [matrix-unit prefill path](<./fp8-mqa-wmma-paged-prefill.md>).

## Why it fits the hardware and the model

For one decoded token, a single index workgroup has to scan more keys as context grows.
[Splitting the scan](https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f) lets independent workgroups
score different ranges for that same token. On gfx1151 the wave32 machine needs enough independent keys in
flight to hide FP8 loads and page-table latency. Grouping 1,024 keys and splitting the value
sum across lanes supplies that work without changing the cache format or selection set.

FP8 roughly halves the BF16 payload before scale metadata; keeping decode in FP8 avoids materializing a
dequantized copy. The indexer scans candidates, while sparse attention reads only selected rows.
The combined measurement does not isolate the benefit of fewer page lookups.

## Results

Measured on a Radeon 8060S (`gfx1151`) with a random five-block model for per-layer timings
and the real TernaryNet GGUF for decode throughput.

| Measurement | Before | After |
|---|---:|---:|
| Index scores per layer at 4,096 tokens | 0.63 ms | 0.10 ms |
| Attention per layer at 4,096 tokens | 0.90 ms | 0.14 ms |
| Real decode after 4,096 tokens | 12.40 tok/s | 15.42 tok/s |
| Real decode after 1 token | 16.17 tok/s | 16.18 tok/s |

The operator gate passed against a float64 reference. After one token there is little
candidate history to split, and the decode rate barely changed. Measure this path after
long prompts as well as on a short decode benchmark.

**Separate dense test on W7900.** On NemoChonk Nano, reusing the sparse attention
body without the index scan and loading 32 bytes at a time cut two-row attention from
48 to 18 µs at 160 keys and from 461 to 82 µs at 2,048 keys. The 18-prompt MTP battery
(129 outputs) moved from 8.40–8.52 to 8.16 ms/token. The changed sums also changed
generated tokens.

## Tradeoffs and pitfalls

- **The 1,024-key group is a decode shape.** Prefill uses the WMMA four-wave kernel in
  [fp8-mqa-wmma-paged-prefill](<./fp8-mqa-wmma-paged-prefill.md>); do not force the decode grouping onto prefill.
- **Keep the paged contract.** The kernel relies on the FP8 E4M3 per-128 UE8M0 scale and
  paged KVLiveSpans tables. Changing either requires rerunning parity against strict flash.
- **Dense and sparse paths differ.** The dense path below the threshold was later optimized
  separately; measure both sides of the threshold.
- **Parity is not bit identity.** The W7900 dense comparison changed reduction order
  and generated tokens. It passed the float64 operator test; teacher-forced ΔNLL was
  +0.00032 over 3,267 tokens relative to the previous kernel.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK-FLASH.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-nemochonk-sparse-decode-TYAwoUoVAHAJ.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-dense-attention-1aDntVzzC1pQ.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/ac02dbee5f>)

## Related techniques

- [Paged FP8 MQA prefill with four WMMA waves per query and shared dense tiles](<./fp8-mqa-wmma-paged-prefill.md>)
- [Three-pass ordered sparse decode: warp-tree scores, associative max-scan coefficients, staged-tile values](<./ordered-sparse-decode-three-pass-v2.md>)
- [Sparse-attention indexer scoring on tensor cores](<./sparse-indexer-tensor-core-scoring.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Page-table rings with lookahead for page-size-1 paged KV](<./paged-kv-page-table-ring-lookahead.md>)
- [FP8 E4M3 KV cache with per-head, per-tensor or block scaling](<../kv-cache/fp8-e4m3-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
