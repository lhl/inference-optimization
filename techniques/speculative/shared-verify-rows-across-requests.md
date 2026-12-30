---
id: shared-verify-rows-across-requests
name: Allocating one draft check across several requests
category: speculative
secondary_categories:
  - serving-system
summary: >-
  Check the drafts of all active requests in one target pass. Give its limited rows to the
  drafts most likely to be accepted, and run a request's drafter only when the expected gain
  outweighs the time it adds for the others.
hardware:
  - Radeon 8060S (gfx1151)
  - Radeon Pro W7900 (gfx1100)
hardware_features:
  - unified memory (gfx1151)
  - captured graphs per row count
model_features:
  - DFlash2 and MTP drafters
  - MoE targets with per-request recurrent state
  - 16-row target pass
models:
  - Qwen4-35B-A3B UD-Q4_K_XL
  - Qwen3.8-Flash-Next UD-Q4_K_XL
  - Qwen3.8-27B Q4_K_M
bottleneck: memory bandwidth
related:
  - cost-model-per-step-draft-length
  - confidence-early-stop-drafting
  - speculation-on-off-governor
  - verify-rows-in-weight-bound-regime
  - width-aware-adaptive-mtp-policy
  - verify-window-by-batch-size
  - hybrid-lookup-plus-model-drafter
  - drafter-choice-and-draft-depth
projects:
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      Radeon 8060S, Qwen4-35B with DFlash2, 160 new tokens per request: at four requests code
      ran at 132 tok/s against 104 without drafts and edits at 136 against 92. Prose was slower,
      97 against 101. At eight requests the three rates were 129/126/125 against 133/118/131.
  - project: hipengine
    status: default
    date: 2026-12-30
    result: >-
      W7900, Qwen4-35B, 16 requests at fixed depth two: reserving each request's row before
      drafting removed 1,197 unused draft calls per provider. Median time fell from 9.261 to
      6.794 s with DFlash2 and 8.687 to 6.664 s with MTP. Not compared with plain decoding.
  - project: hipengine
    status: opt-in
    date: 2026-12-30
    result: >-
      Radeon 8060S, Qwen3.8-27B: DFlash2 with a shared check averaged 1.08, 1.06, 1.03 and 0.89
      times the MTP head's speed at 1, 2, 4 and 8 requests. MTP remained the default.
lineage:
  origin: >-
    Built in hipEngine for Qwen4 serving after earlier versions let requests draft in turns or
    paused each one separately. Choosing draft lengths from acceptance estimates and a cost
    curve is prior art; see cost-model-per-step-draft-length.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/speculative/draft_policy.py
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/generation/qwen4_exp_request_drafts.py
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/reference/DRAFTING.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-who-drafts-beside-others-959R2cuYA9OQ.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-requests-draft-in-shared-cycles-Y6T0irYlWCB6.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-check-of-several-requests-YxLReCVYCHXg.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-27b-dflash2-against-mtp-1-to-8-requests-5zPfphSkPmKk.md
---

## What it does

When several requests draft, checking each one separately reads the target's weights once
per request. A shared pass reads them once for all, but it has a limited number of rows,
and every added row slows every request.

The scheduler makes two decisions per cycle. It decides which requests should run their
drafter, then which of the proposed tokens to check. A request that does not draft still
advances by one token in the same pass.

## How it works

1. **Reserve one row per request.** Each request needs a row for its last accepted token.
   If these rows fill the pass, skip all drafting.
2. **Choose who drafts.** Estimate each request's extra accepted tokens and added time from
   its recent drafts. [`worth_drafting`](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/speculative/draft_policy.py) picks the
   set that maximizes the product of all request speeds, and requires a gain of about 10%
   per request. Maximizing total tokens instead would let easy text slow down the others.
   Requests still waiting for prefill count too.
3. **Choose which drafts to check.** For each draft, take the probability that it and all
   drafts before it are correct. Sort these across requests. Add rows in that order and keep
   the count with the most expected tokens per unit of time.
4. **Check and commit.** The [Qwen4 check](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-check-of-several-requests-YxLReCVYCHXg.md)
   takes several consecutive tokens per request, up to 16 rows. Recurrent layers compute from
   each request's saved state without changing it. A second step commits only the accepted
   tokens.

The cost model uses fixed ratios from a benchmark, not live timings, so the schedule does
not change with timing noise.

## Results

[Qwen4-35B with DFlash2](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-who-drafts-beside-others-959R2cuYA9OQ.md) on a
Radeon 8060S, with different prompts, 160 new tokens per request and prefill included.
Drafting rates are medians of three runs; the plain rates come from two.

| Text | Drafting, 1 / 2 / 4 / 8 requests (tok/s) | Plain, 1 / 2 / 4 / 8 requests (tok/s) |
|---|---:|---:|
| Prose | 77 / 72 / 97 / 125 | 49 / 68 / 101 / 131 |
| Code | 109 / 128 / 132 / 129 | 49 / 70 / 104 / 133 |
| Edit | 118 / 135 / 136 / 126 | 47 / 63 / 92 / 118 |

On prompts not used for tuning, prose ran at 54 / 74 / 94 tok/s with one, two and four
requests, against 49 / 69 / 102 without drafts. Code ran at 90 / 107 / 123 against
49 / 68 / 102.

Flash-Next with its MTP head gained at one and two requests on all three kinds of text. At
four, code rose from 50 to 62 tok/s and edits from 34 to 43, but prose fell from 50 to 46.

On the [W7900](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md), 16 requests filled 75 passes
completely. The old scheduler still ran 1,197 drafts on those passes and checked none of
them. Reserving the request rows first removed all 1,197.

For [Qwen3.8-27B](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-27b-dflash2-against-mtp-1-to-8-requests-5zPfphSkPmKk.md),
DFlash2 with a shared check was fastest on code edits with up to four requests. The MTP
head was faster with four or more short questions and with two or more long prompts.

## Tradeoffs and pitfalls

- **Drafting still loses in some batches.** Plain decoding was 3–8% faster for prose at four
  requests, and for prose, code and mixed text at eight. Drafts are generated one request at
  a time; at four requests that took 18 of 84 ms per cycle in an earlier version.
- **Decide for the group.** Pausing each request on its own record cut code at four requests
  to 100 tok/s and edits to 92, because the requests never resumed drafting together.
- **Tune the margin on several kinds of text.** At four requests, margins of 0, 0.05 and 0.2
  gave 92, 94 and 97 tok/s on prose and 132, 132 and 126 on code. hipEngine uses 0.1.
- **Text can change at near ties.** Different row counts can select different kernels. In one
  case five rows reversed the top two tokens while two, three and four rows agreed. Over 24
  texts, mean ΔNLL against single-token steps was between −0.0058 and −0.0041 nats/token.
- **Use new prompts and simultaneous starts.** An earlier 27B comparison used partly cached
  prompts and staggered starts. hipEngine corrected it; the 27B figures above come from the
  corrected run.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/speculative/draft_policy.py>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/generation/qwen4_exp_request_drafts.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/reference/DRAFTING.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-who-drafts-beside-others-959R2cuYA9OQ.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-requests-draft-in-shared-cycles-Y6T0irYlWCB6.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-check-of-several-requests-YxLReCVYCHXg.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-qwen4-full-check-MAXsFF8YTtC0.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-30-27b-dflash2-against-mtp-1-to-8-requests-5zPfphSkPmKk.md>)

## Related techniques

- [Per-step draft/verify length from acceptance estimate and profiled cost curve](<./cost-model-per-step-draft-length.md>)
- [Confidence-based early stop of drafting](<./confidence-early-stop-drafting.md>)
- [Measured speculation governor (on/off by cost and acceptance)](<./speculation-on-off-governor.md>)
- [Spend spare weight-bound step capacity on verify rows](<./verify-rows-in-weight-bound-regime.md>)
- [Width-aware adaptive MTP depth policy with batch synchronization and sticky AR fallback](<./width-aware-adaptive-mtp-policy.md>)
- [Verify block width chosen by running batch size](<./verify-window-by-batch-size.md>)
- [Combining context-lookup drafts with a model drafter](<./hybrid-lookup-plus-model-drafter.md>)
- [Drafter choice before draft width - a heavier drafter, MTP and per-type caps all lose](<./drafter-choice-and-draft-depth.md>)

<!-- END GENERATED REFERENCES -->
