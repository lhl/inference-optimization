---
id: shared-verify-rows-across-requests
name: Allocating one draft check across several requests
category: speculative
secondary_categories:
  - serving-system
summary: >-
  Reserve one target row per active request before running any drafter. Spend the remaining
  rows on the most likely draft prefixes across requests, accounting for the time a wider
  check adds to everyone else's step.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - captured graphs per row count
model_features:
  - DFlash2 and MTP drafters
  - per-request recurrent state
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.8-Flash-Next UD-Q4_K_XL
  - Qwen3.8-27B Q4_K_M
  - NemoChonk Nano MXFP4
bottleneck: memory bandwidth
related:
  - cost-model-per-step-draft-length
  - confidence-early-stop-drafting
  - speculation-on-off-governor
  - verify-on-multitoken-decode-kernels
  - width-aware-adaptive-mtp-policy
  - deferred-recurrent-state-writes
  - hybrid-lookup-plus-model-drafter
  - drafter-choice-and-draft-depth
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      W7900, Qwen4-35B, 16 requests at fixed depth two filling a 16-row check: reserving
      target rows eliminated 1,197 unused draft calls per provider. Median time fell from
      9.261 to 6.794 s with DFlash2 and 8.687 to 6.664 s with MTP.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Radeon 8060S, Qwen4-35B with DFlash2, eight requests over HTTP: with wider kernels
      and a 64-row budget, code reached 197–200 tok/s versus 169 without drafts. Prose
      reached 160 versus 168 without drafts.
  - project: hipengine
    status: opt-in
    date: 2026-12-30
    result: >-
      Radeon 8060S, Qwen3.8-27B: across three workloads the geometric mean of DFlash2
      throughput relative to MTP was 1.08 at one request and 0.89 at eight. MTP remained
      the default.
lineage:
  origin: hipEngine extends per-request draft cost models to a shared target pass.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-dflash2-blocks-together-0ppSNSPMR7fx.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/speculative/draft_policy.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen4_exp_request_drafts.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/speculative/dflash2_shared.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen35_gguf_dflash2.py
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/reference/DRAFTING.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-shared-checks-Vwd8se6YjsAq.md
    - https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-nemochonk-one-shared-check-uz7RxMBoSZA7.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-who-drafts-beside-others-959R2cuYA9OQ.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-requests-draft-in-shared-cycles-Y6T0irYlWCB6.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-check-of-several-requests-YxLReCVYCHXg.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-27b-dflash2-against-mtp-1-to-8-requests-5zPfphSkPmKk.md
---

## What it does

When requests share a target pass, a draft for one request can delay all the others.
Choose who should draft **before** paying for proposals. Once the scores are available,
choose how many to verify. These decisions have different costs.

## How it works

1. **Reserve the roots.** Each request taking a target step needs a row for its last token.
   Three requests leave five draft rows in an eight-row check. Giving each three drafts
   would force a second pass. If the roots fill the pass, skip drafting even at fixed depth.
2. **Price the delay.** Rank requests by expected log speed gain per unit of draft and
   verification cost. Among successively longer prefixes of this ranking, choose the best
   group that beats plain decode. Qwen4 charges the delay to requests waiting for prefill too.
   Its [0.1 margin](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/speculative/draft_policy.py)
   applies to mean log speedup. Individual requests can lose, and the search skips subsets
   that are not prefixes.
3. **Allocate the checks.** Rank each proposed token by the probability that the whole
   prefix through it is correct. Merge the rankings across requests, preserving chain order.
   Pick the prefix length with the most expected emitted tokens per total cycle time. Include
   the draft cost already paid, even for proposals you drop.
4. **Commit per request.** Keep each request's root and accepted prefix. Discard its rejected
   suffix independently. A stateful drafter that sat out must catch up before it proposes again.

## Results

On the [16-row W7900 verifier](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md),
16 Qwen4 requests filled 75 passes. Reserving roots eliminated 1,197 unused DFlash2 calls
and cut median time from 9.261 to 6.794 s. This compares schedulers, not drafting against
plain decoding.

With [wider kernels](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-shared-checks-Vwd8se6YjsAq.md),
Qwen4 can check up to 64 rows. At eight requests on gfx1151, drafting beat plain decoding
on code (197–200 versus 169 tok/s) but lost on prose (160 versus 168). Even for code,
first-token latency rose from 0.4 to 0.9 s.

## Tradeoffs and pitfalls

- **Measure the cost curve at dispatch boundaries.** In the eight-request test, growing
  from 16 to 32 rows cost 61 → 518 ms before the kernel changes and 56 → 84 ms after.
  Qwen4 discounts extra rows beyond 28 and favors multiples of eight above 16 to reuse graphs.
  Qwen3.8-27B DFlash2 instead uses a measured table and admits four active requests at a time.
- **Batch the drafter's independent work too.** [Qwen4 DFlash2](https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-dflash2-blocks-together-0ppSNSPMR7fx.md)
  shares normalization, projections and feed-forward layers but keeps attention, rotation,
  convolution and selection per request. Eight blocks took 12.2 instead of 42.2 ms, yet
  eight-request code throughput did not improve. Only 91 of 96 complete drafts matched.
- **Check the selected widths.** Different reductions can swap near-tied tokens. Compare
  against single-step logits and test empty, partial and full acceptance in the same pass.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-dflash2-blocks-together-0ppSNSPMR7fx.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/speculative/draft_policy.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen4_exp_request_drafts.py>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/speculative/dflash2_shared.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/hipengine/generation/qwen35_gguf_dflash2.py>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/docs/reference/DRAFTING.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-qwen4-wide-shared-checks-Vwd8se6YjsAq.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/a56464c748203afee20c6ee888fe02a77b9c7b75/benchmarks/experiments/2026-12-30-nemochonk-one-shared-check-uz7RxMBoSZA7.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-who-drafts-beside-others-959R2cuYA9OQ.md>), [Citation 10](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-requests-draft-in-shared-cycles-Y6T0irYlWCB6.md>), [Citation 11](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-check-of-several-requests-YxLReCVYCHXg.md>), [Citation 12](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md>), [Citation 13](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-27b-dflash2-against-mtp-1-to-8-requests-5zPfphSkPmKk.md>)

## Related techniques

- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Speculative verify through multi-token decode kernels with a cost gate](<./verify-on-multitoken-decode-kernels.md>)
- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<./width-aware-adaptive-mtp-policy.md>)
- [Defer recurrent state writes with a ring of rank-one updates](<../linear-attention-ssm/deferred-recurrent-state-writes.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Choosing a drafter and depth by workload and concurrency](<./drafter-choice-and-draft-depth.md>)

<!-- END GENERATED REFERENCES -->
