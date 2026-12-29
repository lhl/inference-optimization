---
id: incremental-output-decode
name: Incrementally decode streamed output instead of re-decoding the whole answer
category: serving-system
secondary_categories:
  - speculative
  - methodology
summary: >-
  Keep the detokenized answer state and decode only newly committed tokens as a stream
  advances, instead of re-running the tokenizer decoder over the entire answer for every
  emitted token. On gfx1100 Qwen4, plain decode fell 16.067 -> 14.048 ms/token and the last
  quarter 16.619 -> 13.195 ms; NemoChonk fell 9.281 -> 8.798 ms/token and GPU idle between
  cycles dropped from 379/1,918 to 246/393 us with sampler planning also moved out of the loop.
hardware:
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - host-side detokenization
  - streaming response
  - speculative verify blocks
models:
  - Qwen4-35B-A3B (UD-Q4_K_XL, gfx1100)
  - NemoChonk Nano 95B-A7B (gfx1100)
model_features:
  - incremental tokenizer decode
  - sampler planning once per request
  - streaming output
  - MTP verification
bottleneck: latency
related:
  - lazy-prompt-decode
  - incremental-tool-call-streaming
  - chat-prompt-token-cache
  - segment-aware-chat-template-tokenization
  - speculative-state-in-prefix-cache
projects:
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      gfx1100 Qwen4-35B-A3B UD-Q4_K_XL on W7900, one prompt and 3,000 greedy outputs, old
      and new paths in one process with old first: plain decode 16.067 -> 14.048 ms/token,
      last quarter 16.619 -> 13.195 ms/token; MTP Q8 14.167 -> 13.288 ms/token, last quarter
      15.021 -> 13.085 ms/token. Token IDs and text were identical.
  - project: hipengine
    status: default
    date: 2026-12-26
    result: >-
      W7900 NemoChonk Nano 95B-A7B, incremental text plus once-per-request sampler
      planning, one prompt with 6,000 greedy outputs at MTP depth 1: 9.281 -> 8.798 ms/token; GPU idle
      between cycles for the first/last sixth 379/1,918 -> 246/393 us.
lineage:
  origin: >-
    hipEngine measured incremental detokenization in Generation-2 serving. The change keeps
    detokenization state across emitted tokens instead of re-decoding the full answer on
    every stream update.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-qwen4-incremental-decode-NjMGUlcai3Gj.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-incremental-decode-zcpjGO4fVPdP.md
    - https://github.com/shisa-ai/hipEngine/commit/96226e6bd4
    - https://github.com/shisa-ai/hipEngine/commit/52a7d569fb
---

## What it does

A streaming server emits tokens one at a time. A straightforward implementation stores the
full token list and calls the tokenizer's decoder on the entire answer whenever a new token
commits. That is convenient and correct, but the decode cost grows with answer length, and on
a fast GPU the host-side re-decode can dominate the gap between model steps.

This technique keeps the detokenized answer state and decodes only the newly committed
tokens as the stream advances. The goal is to match whole-answer decoding without
rescanning the answer on every update.

## How it works

- **Keep bytes, not just text.** Convert each committed token to bytes and pass them
  through a persistent UTF-8 decoder. A token may contribute no complete character yet.
  At special tokens and end of output, handle incomplete sequences exactly as the full
  decoder does. Decoding each token independently can insert replacement characters.
- **Committed-token boundary.** Speculative verification can commit several tokens at once;
  feed the accepted token IDs in order and leave rejected drafts out of decoder state.
- **Check against whole-answer decoding.** Compare concatenated pieces after flushing
  against the tokenizer's decode of the same IDs. Both hipEngine experiments exercised
  300 random sequences with split and invalid UTF-8 and special tokens or chat markers.
  The [tool-call streaming entry](<./incremental-tool-call-streaming.md>) describes a
  byte-fallback pipeline where the entire run must be buffered.

## Why it fits the hardware and the model

On a W7900 running Qwen4, decode is fast enough that host overhead is visible as GPU idle
time between cycles. Re-decoding every prefix of an n-token answer visits a total of
`n(n+1)/2` token positions. Processing each token once removes that quadratic work, but
other host costs can still grow. On NemoChonk Nano the idle gap
between cycles fell from 379 us early and 1,918 us late to 246 and 393 us, which is why the
last sixth of a long answer improved more than the first.

Measure the tokenizer separately from the GPU. On the Qwen4 synthetic test, decoding
the full answer once took 2.7 ms at 4,000 tokens and 10.7 ms at 16,000. A benchmark
that stops after a few dozen tokens can miss this cost.

## Results

Both W7900 comparisons used one greedy run per variant with an 8,192-token context
and prefix reuse off. The [Qwen4 comparison](https://github.com/shisa-ai/hipEngine/commit/96226e6bd4)
ran the old path first in the same process (one prompt, 3,000 output tokens). The separate
[NemoChonk MTP run](https://github.com/shisa-ai/hipEngine/commit/52a7d569fb) generated 6,000 tokens and
also moved sampler planning out of the loop. Its timing includes both changes.

| Model / mode | Before | After |
|---|---:|---:|
| Qwen4 UD-Q4_K_XL plain decode | 16.067 ms/token | 14.048 ms/token |
| Qwen4 plain decode, last quarter | 16.619 ms/token | 13.195 ms/token |
| Qwen4 MTP Q8 decode | 14.167 ms/token | 13.288 ms/token |
| Qwen4 MTP Q8, last quarter | 15.021 ms/token | 13.085 ms/token |
| NemoChonk Nano decode | 9.281 ms/token | 8.798 ms/token |
| NemoChonk GPU idle, first/last sixth | 379 / 1,918 us | 246 / 393 us |

Token IDs and text matched exactly in both comparisons.

## Tradeoffs and pitfalls

- **State must match the tokenizer's decoder.** Incremental decoding is only safe when the
  tokenizer's decode state is deterministic and can consume committed blocks; a decoder that
  rewrites earlier text (for example, byte-fallback cleanup across a boundary) needs its own
  state handling.
- **Do not decode uncommitted drafts.** Speculative drafts may be rejected; feed only
  committed tokens to the incremental decoder.
- **The gain is host-side.** A workload with very short answers or slow decode will see less
  benefit; measure long streamed answers where the old cost grew with length.
- **No output change.** This is a pure serving optimization; keep the token/text equality
  check when changing the commit path.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/server/api.py>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-qwen4-incremental-decode-NjMGUlcai3Gj.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-26-nemochonk-incremental-decode-zcpjGO4fVPdP.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/commit/96226e6bd4>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/52a7d569fb>)

## Related techniques

- [Lazy decode of the prompt text for text-only chat requests](<./lazy-prompt-decode.md>)
- [Incremental streaming of tool-call arguments with a UTF-8-safe streaming detokenizer](<./incremental-tool-call-streaming.md>)
- [Per-piece token-id LRU cache for chat prompt encoding](<./chat-prompt-token-cache.md>)
- [Exact chat-template port with segment-aware tokenization (control-token anti-injection)](<./segment-aware-chat-template-tokenization.md>)
- [Saving drafter/MTP state in prefix-cache entries and keeping positions exact after speculative stops](<../kv-cache/speculative-state-in-prefix-cache.md>)

<!-- END GENERATED REFERENCES -->
