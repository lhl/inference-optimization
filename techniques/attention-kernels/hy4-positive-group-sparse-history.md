---
id: hy4-positive-group-sparse-history
name: Hy4 sparse history with top-511 four-token groups and a live tail
category: attention-kernels
secondary_categories:
  - low-level-gpu
  - model-specific
summary: "Score completed four-token groups with a weighted sum of positive query-key dot products.
  Keep the 511 highest-scoring groups plus the live tail. The original prefill masks excluded
  tokens; the fused path consumes the selected groups directly."
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - wave32
  - shared-memory bitonic sort
  - shared keep bitmap
  - templated group-count sort (N=512/1024/2048/4096)
  - compact gather
  - FP32 attention kernels with FP16 WMMA prefill operands
models:
  - Hy4.1 Flash INT4 (gfx1151)
  - Nace Hy4 Flash (Q4_K_M, gfx1151)
  - Hy4 family with 4-token compressor groups and 16 index heads / 128-dim keys
model_features:
  - grouped/compressed KV history; each completed group represents 4 tokens
  - 16 index query heads, 128-dim index keys
  - original bitonic sort up to 16,384 positions; Hy4.1 radix selection beyond that
  - top-511 groups = 2044 tokens plus live tail; selected token count is bounded independently of context length
  - queries attend to selected history plus local/recent tail
bottleneck: compute
related:
  - one-pass-prefill-attention-selected-history
  - sparse-attention-tensor-core-prefill
  - latent-sparse-attention-clustered-buckets
  - qwen-sparse-attention-qsa
  - sparse-indexer-topk-selection
  - interior-tile-mask-elision
  - sort-free-small-k-topk-multiblock-softmax
  - two-token-per-cta-longest-tiles-first-prefill-gqa
projects:
  - project: hipengine
    status: default
    date: 2026-12-14
    result: >-
      gfx1151 Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no speculation, context
      2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast: prefill 26.69 -> 199.47
      tok/s, decode 165.87 -> 69.53 ms/token (6.03 -> 14.38 tok/s); first 30/33 greedy outputs
      matched the reference, differing at output 31; selection/mask/gather tested at boundaries,
      ties and positions 8702 and 16383, with live checks at 2047-2049, reset, repeated public
      generation and all 12 sparse layers; kept as production feature, but end-to-end delta is
      confounded with faster projections and device-side session work and is not isolated to
      sparse history
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      gfx1151 Hy4.1 selected-history index and selection: rank with FP16 products and a radix
      threshold, use a sampled lower bound beyond 4,096 groups, 1,024-group spans, and 128
      tokens at a time beyond 65,536. A 512-token piece per layer at 16K/122K fell
      0.86/5.36 -> 0.44/2.80 ms. Packing history once per chunk (2 MiB + 64 B/position scratch)
      moved 4,096/32,768/131,072 prefill 1,013 -> 1,021 / 962 -> 965 / 856 -> 879 tok/s.
      Direct selected rows from position 6,144 lifted 16,393-token prefill 318.6 -> 360.9 tok/s.
lineage:
  origin: >-
    Original to hipEngine's gfx1151 Hy4 device session. The sparse-history kernels rank completed
    four-token compressor groups, keep a fixed top-511 group budget plus the live tail, mask
    prefill scores with a shared keep bitmap and gather compact decode keys; the mechanism is
    specific to Hy4's 4-token grouped history and 16-head 128-dim keys.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-scoring-KN6KxHtKQk3Z.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_glue.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-index-I8tTtqECUpTB.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-selection-cvIy8SkyLHPF.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-per-chunk-xqKHGyMwpTBa.md
---

## What it does

Hy4's history is organized into 4-token compressor groups. Instead of letting every query attend
to the full compressed history, this technique scores completed groups, keeps a deterministic
top-511 group budget plus the live ungrouped tail, and makes prefill and decode consume the same
selected set. It targets a model-specific sparse-history bottleneck: naive full-history scoring,
sorting or irregular gather grows with context, while the model needs a bounded, deterministic set
of history keys per query.

For a query at position `pos`, only groups fully completed before the query are candidates; the
current or partial group is not scored. The selected token count is bounded by the 511-group budget
plus the live tail and is independent of context length. The scoring work still grows
with the history. The original bitonic implementation covers 4,096 groups; this is
not a limit of the selection rule.

## How it works

1. **Score completed groups only.** For each completed group `g`, compute a group score from all
   16 heads: `score(g) = sum_h max(dot(q_h, k_g), 0) * w_h`, where `k_g` is the group key and `w_h`
   is a per-query, per-head weight (indexed by token and head). The positive-part ReLU prevents negative head alignments from canceling a
   positive match across heads. The score kernel bounds the group count by the number of groups
   completed before each row's query, so later rows in the same prefill chunk do not leak their
   already-written pooled keys into an earlier row's selection.
2. **Select top groups with a stable tiebreak.** Sort completed groups by descending score; ties
   break by ascending group position (older first). The implementation uses a shared-memory
   bitonic sort templated on the group-count power of two (`N = 512, 1024, 2048, 4096`), supporting
   histories up to 16,384 positions. Keep the top 511 groups (2,044 tokens) plus the live tail;
   the selected set is deterministic and bounded.
3. **Mask prefill, gather decode.** In prefill, compute the group-score matrix and build a shared
   keep bitmap, then mask scores for non-kept completed groups before the sink softmax. In decode,
   gather the selected compact keys (top-511 groups x 4 tokens plus the live tail) into the
   attention sequence; the gather count depends on position within the current 4-token group. The
   attention kernel then operates on the compact key set.

Reusable ideas: score completed compressor blocks rather than individual tokens (4x fewer
candidates); use a positive-part weighted multi-head score with a deterministic
descending-score/ascending-position tiebreak; keep a fixed top-K group budget plus a live tail;
share one keep bitmap between prefill masking and decode gather; template the sort on group count
to avoid dynamic-size shared-memory sort overhead.

## Why it fits the hardware and the model

- **4-token compression cuts the candidate count.** Grouping history into completed 4-token blocks
  means the scorer ranks groups, not tokens, reducing candidates by 4x and making a shared-memory
  sort of at most 4,096 entries practical on gfx1151.
- **The positive-part multi-head score is cheap and stable.** Computing the group score from 16
  heads with a positive-part dot and per-query, per-head weight fits the 16-head/128-dim key geometry, while
  the ascending-position tiebreak gives deterministic selections at equal scores.
- **Prefill and decode share one selection contract.** A shared keep bitmap for prefill masking
  and compact gather for decode keeps the selected history identical across both paths and avoids
  gathering unselected keys during decode.
- **Bound the value pass, not the index scan.** Keeping 511 groups plus the live tail caps
  the number of selected values. The original bitonic sort needed a host fallback beyond
  16,384 positions. The later Hy4.1 indexer handles longer histories on the GPU.

## Results

The later Hy4.1 indexer selects by threshold instead of sorting all groups. It reads
one score row once through 4,096 groups. For longer histories, a sample supplies a
lower bound for another pass; ties can force a full threshold search. This preserves
the same group IDs, including tied cases. For 512 queries in one layer, scoring plus
selection took 0.86 → 0.44 ms at 16,384 positions and 5.36 → 2.80 ms at 122,880.
The [one-pass consumer](<./one-pass-prefill-attention-selected-history.md>) uses those
groups in position order rather than score order.

Measured on gfx1151 (Radeon 8060S), Nace Hy4 Flash Q4_K_M, greedy, FP32 cache, concurrency 1, no
speculation, context 2304, depths 2048, 33 outputs, 3 repeats, execution-profile fast, same prompt
IDs and one warmup per path:

| Path | Prefill (tok/s) | Decode (ms/token) | Decode (tok/s) |
| --- | ---: | ---: | ---: |
| Host session | 26.69 | 165.87 | 6.03 |
| Device session with sparse history | 199.47 | 69.53 | 14.38 |

The first 30 of 33 greedy outputs agreed with the reference; the paths differed at output 31.

Component validation covered selection, mask and gather at boundaries, tied scores, and positions
8,702 and 16,383; live checks covered finite logits and teacher tokens at 2,047-2,049, reset,
repeated public generation and all 12 sparse layers. The component checks passed and re-ran clean.

Production status: kept as a production feature. The end-to-end multipliers above measure the
whole session change, including faster projections and device-side session work, so they are not
isolated to sparse history; selection, mask and gather were verified independently.

## Tradeoffs and pitfalls

- **The end-to-end speedup is confounded.** The host-to-device session change also includes faster
  projections and device-side session work, so do not attribute the full prefill/decode gain to
  sparse history alone. Keep component-level selection/mask/gather verification separate from the
  session-level result.
- **Greedy agreement is not complete.** The paths matched the first 30 of 33 greedy outputs and
  differed at output 31. This is not a bit-exact claim and does not replace a full model-quality or
  retrieval gate.
- **Bound the selection workspace.** In Hy4.1, beyond 65,536 tokens the indexer scores
  and selects 128 queries at a time in one reusable buffer. At 122,880 tokens, smaller
  pieces of 64 and 32 queries took 2.89 and 3.54 ms per 512 queries versus 2.55 ms for 128.
- **Sliding-history capacity matters.** Reserve enough sliding history for the first query before
  writing an entire prompt chunk; a window-sized ring can otherwise overwrite keys before that
  query reads them.
- **Keep the deterministic ordering.** Score only completed groups, break ties by earlier group
  position, and keep the 511-group budget plus live tail; changing any of these changes the
  selected set and can alter outputs.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-scoring-KN6KxHtKQk3Z.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1151/hy4_glue.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-index-I8tTtqECUpTB.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-hy41-history-selection-cvIy8SkyLHPF.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-hy41-history-per-chunk-xqKHGyMwpTBa.md>)

## Related techniques

- [One-pass FP16 prefill attention with local-memory queries and selected history](<./one-pass-prefill-attention-selected-history.md>)
- [Tensor-core prefill attention over indexer-selected sparse KV rows](<./sparse-attention-tensor-core-prefill.md>)
- [Latent Sparse Attention with clustered buckets in a learned index space](<./latent-sparse-attention-clustered-buckets.md>)
- [Qwen Sparse Attention (QSA): pooled-key indexer plus split-KV attention over selected cells](<../model-specific/qwen-sparse-attention-qsa.md>)
- [GPU top-k selection for the sparse-attention indexer](<./sparse-indexer-topk-selection.md>)
- [Interior-tile classification and bounds-form masking](<./interior-tile-mask-elision.md>)
- [Sort-free small-k top-k/top-p sampler with multi-block vocabulary softmax](<../sampling/sort-free-small-k-topk-multiblock-softmax.md>)
- [2-token-per-CTA GQA=16 prefill attention with longest-tiles-first CTA scheduling](<./two-token-per-cta-longest-tiles-first-prefill-gqa.md>)

<!-- END GENERATED REFERENCES -->
