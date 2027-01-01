---
id: relu2-sparse-column-major-w2-prefetch-trap
name: Skip zero ReLU² columns in expert down projections
category: moe
secondary_categories:
  - gemm-gemv
  - low-level-gpu
  - methodology
summary: >-
  List nonzero hidden activations and fetch only their columns of the down projection.
  Pack each fetch into full cache lines and issue several at once. Similar sparsity
  gave opposite results on a Radeon Pro W7900 and an Apple M5 Ultra.
hardware:
  - Apple M5 Ultra
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - sequential LPDDR5X / L2 hardware prefetcher
  - Metal 4.1 compute pipelines
  - 128-byte coalesced cacheline streaming
model_features:
  - non-gated clamped ReLU² MoE FFN
  - 84.2%-89.3% exact zero hidden activations
  - MXFP4 routed experts
models:
  - Mistral-5-Nano-95B-A7B
  - NemoChonk Nano 95B-A7B
bottleneck: memory bandwidth
projects:
  - project: m5x
    status: rejected
    date: 2026-12-17
    result: "Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1), Mistral-5-Nano-95B Q8_0+MXFP4: measured exact ReLU² zero sparsity 84.2%-89.3% in routed MoE, 54.7%-82.0% in dense FFNs, 44.5%-66.5% in shared experts; both 32-elem and zero-amplification 256-elem inline-scale (144B/112B) column-major w2_T kernels passed Gate 1 (max_diff=0.209) and Gate 2 (96/96 exact) but regressed M=4 ffn+moe from 10.24 -> 17.09 ms (+67% slower); cleanly reverted"
  - project: hipengine
    status: default
    date: 2027-01-01
    result: >-
      W7900 NemoChonk Nano with 14% nonzero activations: four-row down projection
      101 to 32 µs. Four chat prompts with MTP, median of three, 168.1 to 185.5 tok/s.
lineage:
  origin: "Tested directly in m5x on Mistral 5 Nano (clamped squared-ReLU MoE) as an Apple Silicon implementation of activation-sparse column-major down-projection (cf. DejaVu / PowerInfer / TurboSparse)."
  credit:
    - m5x contributors
    - shisa-ai/hipEngine contributors (tiled MXFP4 columns)
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip
    - https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md
  confidence: high
related:
  - metal-template-cnt-zero-spill-dedup
  - apple-m5-ultra-metal-bandwidth-occupancy-cliff
  - unique-expert-dedup-token-grouping
---

## What it does

If hidden activation `h[j]` is exactly zero, column `j` of the down projection
contributes nothing to any output. Store the weights by column so the kernel can
skip that column without fetching its neighbors. The saving depends on how many
cache lines the remaining columns touch and how well the kernel overlaps their loads.

## How it works

**Transposed weights on Apple M5 Ultra.** For Mistral 5 Nano, clamped ReLU² left
84.2%–89.3% of routed activations at zero. `m5x` transposed the down projection at
load time and packed an E8M0 scale per 32 output values. A second version put
256 values beside their eight scales to avoid fetching scales separately. Both
passed the project's correctness checks but lost to dense sequential reads.

**Tiled MXFP4 columns on W7900.** [hipEngine](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip) keeps the original scale groups and
reorders the codes. Each column spans 256 output rows per tile, or 128 bytes of
four-bit codes. The CPU, GPU and transfer path use the same layout.

1. Use wave ballots and population counts to compact nonzero indices. Ignore the
   sign bit when testing for zero. For two rows routed to the same expert, take
   the union of their indices and retain each row's own activation values.
2. Issue loads for 16 columns before consuming them. Reuse each decoded weight
   for both rows. Preserve the original reduction chains and apply the scale at
   the original group boundary, even when skipping entire groups.
3. Measure the union size for the rows sharing a load. More rows amortize decoding
   but can leave too few zero columns to skip.

## Results

`Mistral-5-Nano-95B-A7B` (`Q8_0` dense + `MXFP4` MoE, `M=4` speculative verify) on Apple M5 Ultra (80-core GPU, 512 GiB unified memory, Metal 4.1):

| Variant | Gate 1 `max_diff` | Gate 2 Parity | `M=4` `ffn+moe` Latency | Outcome |
|---|---:|---|---:|---|
| Dense row-major `w2` (before zero-spill overhaul) | 0.23 | 96/96 exact | 10.24 ms | Baseline |
| Sparse column-major `w2_T` (32-elem & 256-elem inline-scale) | 0.209 | 96/96 exact | **17.09 ms (+66.9% slower)** | **Rejected & reverted** |
| Dense row-major `w2` + `template<CNT>` zero-spill (`cnt=1..6`) | 0.23 | 96/96 exact | **7.49 ms (-26.9% faster)** | **Shipped default** |

On [W7900](https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md), the **down projection alone** fell from 101 to 32 µs at four rows.
On four chat prompts with 96 outputs each, median throughput over three runs rose
from 118.9 to 124.2 tok/s without drafts and 168.1 to 185.5 with MTP. Output tokens
matched. The strict prompt kernel slowed by 5%.

## Tradeoffs and pitfalls

- On W7900, 128-row tiles were up to 45% slower than 256-row tiles. Each selected
  column used only half a cache line. All 768 rows together tied 256 for decode.
- The M5 Ultra result covers the full feed-forward and MoE stage. Irregular accesses
  may defeat sequential prefetch, but these tests did not isolate that cause. Compare
  with a tuned dense kernel on the same device and measure the same stage.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/hipengine/kernels/hip_gfx1151/nemochonk.hip>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/7e6c42a9fd9bdd06bb83cb50adef441d53033137/benchmarks/experiments/2027-01-01-nemochonk-sparse-second-matrix-a9eEcZFgwx1z.md>)

## Related techniques

- [Compile-time template<CNT> (1..6) specialization to eliminate Metal thread-local accumulator spills](<../low-level-gpu/metal-template-cnt-zero-spill-dedup.md>)
- [Apple M5 Ultra Metal memory bandwidth ceiling and 18-simdgroup/core occupancy cliff](<../low-level-gpu/apple-m5-ultra-metal-bandwidth-occupancy-cliff.md>)
- [Unique-expert dedup: group tokens by expert, load each expert once](<./unique-expert-dedup-token-grouping.md>)

<!-- END GENERATED REFERENCES -->
