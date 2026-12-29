---
id: shared-expert-slot-pool-across-spilled-banks
name: Shared expert slot pool across spilled MoE banks
category: offload-memory
secondary_categories:
  - moe
  - serving-system
summary: >-
  Replace per-bank expert caches with one device slot pool shared by every spilled bank,
  spill twice the shortfall, and read pooled experts from VRAM for prompts over 64 tokens.
  On gfx1100 NemoChonk Nano, nine spilled banks x 123 slots became 14 banks sharing 3,672
  slots; MTP 10.575 -> 9.113 ms/token, AR 13.287 -> 12.212, median first token 355 -> 138 ms,
  and a 2,048-token prompt first token fell 2,199 -> 1,288 ms.
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - pinned host expert arena
  - device slot pool
  - routed expert cache
  - PCIe 4.0 x8
  - gfx1100 VRAM
models:
  - NemoChonk Nano 95B-A7B (W7900)
model_features:
  - 512 routed experts, top-10
  - MXFP4 expert banks
  - MTP head
  - spilled banks in pinned host RAM
bottleneck: VRAM capacity
related:
  - tiered-expert-placement-vram-ram-nvme
  - adaptive-gpu-expert-cache
  - multi-precision-expert-pool-manifest
  - overlapped-expert-cache-swap-timing
  - mxfp4-sorted-moe-tile64
  - route-tail-skip-missed-experts
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1100 NemoChonk Nano 95B-A7B on W7900: one device slot pool shared by every spilled
      bank, with a spill target of twice the shortfall, replaces per-bank caches. Nine spilled
      banks x 123 slots became 14 spilled banks sharing 3,672 slots. An 18-prompt battery:
      MTP 10.575 -> 9.113 ms/token, AR 13.287 -> 12.212 ms/token, median first token 355 ->
      138 ms; faster in 18/18 prompts in both modes. First token at 65/512/2,048/4,096
      tokens against ef80f7403f (includes an earlier change) 688/1,262/2,199/4,361 -> 221/630/1,288/2,516 ms.
      Pool invariants passed for 20/256/300/1,000 slots; 36/36 battery and 4/4 prefill digests
      were unchanged.
lineage:
  origin: >-
    Measured in shisa-ai/hipEngine's NemoChonk gfx1100 residency work. It replaces per-bank
    expert caches with a shared device slot pool so spilled banks can use VRAM slots freed
    by other banks.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_residency.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-shared-pool-14G2qXBnbbKQ.md
    - https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1
---

## What it does

When a large MoE model spills some routed expert banks from VRAM to pinned host memory, a
per-bank cache divides the available device slots among banks. If one bank is hot while
another is cold, the cold bank's slots sit idle and the hot bank keeps paying PCIe reads.
The result is worse than the total slot count suggests.

This technique replaces per-bank expert caches with one device slot pool shared by every
spilled bank. Each bank keeps its own mapping into the shared pool, the pool spills to twice
the shortfall, and the runtime reads pooled experts from VRAM for prompts over 64 tokens.
On NemoChonk Nano this turned nine spilled banks with 123 slots each into 14 spilled banks
sharing 3,672 slots.

## How it works

- **One pool, per-bank views.** The pool owns all device slots for spilled experts. A GPU kernel maps bank and expert IDs to slots and chooses victims
  by recency across banks. Ordering lookup, eviction and copies on the same stream keeps
  consumers from reading a slot while it is being replaced. The pool invariants are checked at 20, 256, 300 and 1,000 slots.
- **Spill target of twice the shortfall.** The pool sizes its spill target at twice the
  measured shortfall, subject to host capacity. This leaves room for roughly half the
  spilled experts on device. It is a sizing heuristic, not a guarantee against thrashing.
- **Separate promotion from lookup.** Small routed batches can promote experts and
  rewrite expert IDs to slot IDs. The [sorted path](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_residency.py)
  instead splits chunks into pool hits and host reads without promoting the whole prompt.
  It falls back to the original bank off stream zero. Never publish remapped IDs without
  ordering the corresponding copies before the reader.
- **MTP and AR modes.** Both the MTP path and the autoregressive path use the same pool;
  the 18-prompt battery was faster in both modes.
- **Resident-bank accounting.** Banks that fit entirely in VRAM stay mapped directly; only
  spilled banks participate in the pool. Changing the unread packed footprint changes how
  many banks spill, which is why the pool and footprint reductions interact.

## Why it fits the hardware and the model

NemoChonk Nano has 512 routed experts per block and top-10 routing. On a 48 GB W7900, the
MXFP4 experts are close enough to the VRAM limit that a few banks must spill, and the hot
set changes with the prompt. A fixed per-bank split cannot follow that working set; a shared
pool lets any bank use any free slot.

PCIe 4.0 x8 makes host-to-device expert reads expensive, so the pool must avoid thrashing.
The host sets the budget, but the GPU manages slot replacement. Counting bytes served
from each location helps distinguish better reuse from merely changing the spill budget.

## Results

Measured on a Radeon Pro W7900 (`gfx1100`, 48 GB) with NemoChonk Nano 95B-A7B.
The 18-prompt comparison used greedy decoding, 129 outputs, an 8,192-token context,
no prefix reuse and one repeat. It changed spill depth and slot count as well as sharing.

| Measurement | Before | After |
|---|---:|---:|
| Spilled banks and slots | 9 banks x 123 slots | 14 banks sharing 3,672 slots |
| MTP decode | 10.575 ms/token | 9.113 ms/token |
| AR decode | 13.287 ms/token | 12.212 ms/token |
| Median first token (18-prompt battery) | 355 ms | 138 ms |
| First token at 65 / 512 / 2,048 / 4,096 tokens | 688 / 1,262 / 2,199 / 4,361 ms | 221 / 630 / 1,288 / 2,516 ms |

The 18-prompt battery was faster in all 18 prompts in both MTP and AR modes. Pool invariants
passed for 20/256/300/1,000 slots, and 36/36 battery outputs plus 4/4 prefill digests matched
the previous commit. The [experiment report](https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1)
includes an earlier change in its long-prompt comparison. Do not attribute the full first-token
improvement to pooling alone.

## Tradeoffs and pitfalls

- **Pool sizing needs a spill target.** Spilling only the shortfall can leave little room for slots. Twice
  the shortfall was the measured setting. Re-tune when the resident footprint or expert
  working set changes.
- **Dispatch is not a measured crossover.** The tested implementation used sorted
  dispatch above 64 tokens. The first-token comparison starts at 65; it does not show
  that bypassing the pool wins for shorter prompts.
- **Shared pool changes eviction behavior.** A hot bank can evict a cold bank's slots, which
  is the point, but it means per-bank residency is no longer predictable. Keep the invariant
  tests and digests when changing the policy.
- **Only spilled banks participate.** Reducing the unread packed footprint can move banks
  from spilled to resident, changing the slot count and the benefit; see
  [tiered-expert-placement-vram-ram-nvme](<./tiered-expert-placement-vram-ram-nvme.md>) for the placement side.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/runtime/nemochonk_residency.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/model-cards/MODEL-NEMOCHONK.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-shared-pool-14G2qXBnbbKQ.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/commit/6713a5d3e1>)

## Related techniques

- [Tiered MoE expert placement across VRAM, host RAM and NVMe](<./tiered-expert-placement-vram-ram-nvme.md>)
- [Adaptive GPU expert cache over a RAM copy of all experts](<../moe/adaptive-gpu-expert-cache.md>)
- [Multi-precision expert pool with a per-deployment manifest](<../quant-calibration/multi-precision-expert-pool-manifest.md>)
- [Overlapping expert-cache swaps with the decode step](<../moe/overlapped-expert-cache-swap-timing.md>)
- [Sorted MXFP4 MoE prefill with 64-row WMMA expert chunks](<../moe/mxfp4-sorted-moe-tile64.md>)
- [Route tail skip for missed low-rank experts](<../moe/route-tail-skip-missed-experts.md>)

<!-- END GENERATED REFERENCES -->
