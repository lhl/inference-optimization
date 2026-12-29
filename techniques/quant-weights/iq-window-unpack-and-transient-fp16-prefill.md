---
id: iq-window-unpack-and-transient-fp16-prefill
name: IQ codebook window unpack from whole words and transient-FP16 dense prefill
category: quant-weights
secondary_categories:
  - gemm-gemv
  - moe
summary: >-
  Share one decoder that unpacks eight values of IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K or Q6_K
  blocks from whole words across decode, verify and routed prefill; unpack each dense
  K-quant matrix once to transient FP16 for WMMA prefill and route IQ experts by tile map.
  On gfx1100 Qwen4 UD-IQ3_XXS, 4,096-token prefill rose 265 -> 4,775 tok/s, a 98-token
  prompt fell 640 -> 98 ms, and plain decode rose 89 -> 106 tok/s.
hardware:
  - RX 7900 XTX (gfx1100, 24 GB)
  - Radeon Pro W7900 (gfx1100, 48 GB)
hardware_features:
  - WMMA
  - eight-value IQ windows read from whole words
  - transient FP16 dense unpack
  - tile-map IQ expert WMMA
  - shared block decoders across decode, verify and prefill
models:
  - Qwen4-35B-A3B (UD-IQ3_XXS, UD-IQ4_XS; gfx1100)
  - Qwen3.8-27B UD-Q4_K_M (5-6 row verification)
model_features:
  - IQ4_XS, IQ3_S, IQ3_XXS, Q4_K, Q5_K and Q6_K blocks
  - dense and routed expert projections
  - 1-8 row decode and verify
  - 262,144-token context with INT8 KV cache
bottleneck: memory bandwidth
related:
  - ggml-iq-codebook-expert-kernels
  - low-bit-format-survey-batch1-gemv
  - gguf-native-block-decoders
  - t16-output-tile-gguf-replacement-layout
  - gfx1151-dense-prefill-wmma-schedules
  - int8-per-token-head-kv-cache
projects:
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      gfx1100 Qwen4-35B-A3B UD-IQ3_XXS: 4,096-token prefill 265 -> 4,775 tok/s, 98-token
      prompt 640 -> 98 ms, plain decode 89 -> 106 tok/s; DFlash2 (conversation/structured/prose)
      108/176/103 -> 147/227/128 tok/s. UD-IQ4_XS: prefill 160 -> 4,484 tok/s, 98-token
      prompt 827 -> 97 ms, plain decode 60-69 -> 92 tok/s, DFlash2 69/101/65 -> 107/158/97
      tok/s. Q6_K 2048x8192 at 1,024 rows 60 -> 0.72 ms. Earlier W7900 UD-IQ3_XXS gate ΔNLL +0.0003 nats/token,
      retrieval 16/16.
  - project: hipengine
    status: default
    date: 2026-12-27
    result: >-
      RX 7900 XTX Qwen4 UD-IQ3_XXS: two columns per tile cut plain decode from 9.5 to
      8.8 ms/token at 1,024 prompt tokens. Separately, on Qwen3.8-27B UD-Q4_K_M, sharing
      dense IQ unpack across 5-6 verify rows cut one 129-token greedy request from 4.05
      to 2.59 s. A prior W7900 release regression (47.1 -> 35.7 tok/s) prompted that fix.
lineage:
  origin: >-
    For Qwen4 on gfx1100, hipEngine added the shared
    whole-word IQ window decoder, transient FP16 dense unpack, tile-map IQ expert WMMA and
    missing IQ3_S expert kernels for the GGUF quantizations.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_iq_window.h
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_iq_expert_decode.hip
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-iq-window-kernels-jVdwiwqzW7S8.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-iq-verify-six-rows-tolEJpPqPshb.md
    - https://github.com/shisa-ai/hipEngine/commit/9625b94747
    - https://github.com/shisa-ai/hipEngine/commit/5bed89defa
    - https://github.com/shisa-ai/hipEngine/blob/v0.13.0/README.md
---

## What it does

Qwen4-35B-A3B GGUF checkpoints are commonly distributed as UD-IQ3_XXS or UD-IQ4_XS. IQ
formats pack codebook indices in bit windows that do not align with single bytes, and Qwen4
mixes dense projections with routed experts. Before this work, IQ prefill fell back to
rows=1 decode for dense matrices, so long prompts ran hundreds of tiny kernels, and some
IQ3_S expert shapes had no fast kernel at all.

This technique shares one decoder that unpacks eight IQ values at a time from whole words
across decode, verify and routed prefill. Dense K-quant matrices are unpacked once into a
transient FP16 buffer for WMMA prefill, while IQ experts are dispatched through a tile map
to WMMA kernels. The result turns Qwen4 IQ prefill from a decode-bound path into a
matrix-unit path.

## How it works

- **Whole-word IQ windows.** IQ4_XS, IQ3_S and IQ3_XXS codebook indices are read as
  eight-value windows from whole words, then decoded through the shared codebook lookup. One
  decoder serves rows=1 decode, multi-row verify and routed prefill. Sharing unpack logic
  does not force identical subsequent casts or reductions.
- **Transient FP16 dense prefill.** Dense K-quant matrices (Q4_K, Q5_K, Q6_K) are unpacked
  once to FP16 for a WMMA prefill launch. The FP16 copy is transient, not a resident weight
  copy; it avoids the per-row decode fallback without doubling the model footprint.
- **Tile-map IQ expert WMMA.** Routed IQ experts use a tile map that groups token-expert
  pairs into WMMA tiles. For [single-token decode](https://github.com/shisa-ai/hipEngine/commit/5bed89defa),
  two columns per tile exposed more parallel work than four or eight.
- **Missing IQ3_S expert kernels.** The expert kernels cover the IQ3_S shapes present in
  UD-IQ3_XXS checkpoints, which previously lacked an IQ3_S route.
- **Check every verifier width.** On Qwen3.8, two extra proposals made a confident
  draft verify six rows. The fast dense kernel only handled two to four, so this case
  fell back to separate rows. Extending shared unpack to five and six restored batching.

## Why it fits the hardware and the model

gfx1100 has WMMA but no native IQ decode instruction, so the win comes from decoding each
block once into a matrix-unit-friendly layout rather than decoding it once per row. The
whole-word window decoder is shared across row counts, keeping the codebook arithmetic
consistent between decode and prefill. The transient FP16 dense unpack costs memory bandwidth
once per launch, but on a 4,096-token prompt that is far cheaper than running rows=1 decode
for every token.

On a 24 GB card, the transient FP16 buffer still counts toward peak memory. Size it for
one active matrix, not the sum of every projection in the model.

## Results

### Operator measurement

For a dense Q6_K matrix of shape 2048x8192 at 1,024 rows, time fell from 60 to 0.72 ms.
This measures the K-quant path, not IQ codebook decoding.

### End-to-end measurements

The [RX 7900 XTX experiment](https://github.com/shisa-ai/hipEngine/commit/9625b94747) changed both
dense and routed execution for Qwen4-35B-A3B. The greedy decode harness used 8,192
context, 256 outputs, two measured runs and no prefix cache. It bypassed flat scratch
and pool reserves on the 24 GB card. The IQ3 baseline already included the one-row IQ3_S expert kernels.
These gains do not isolate the decoder.

| Workload | Before | After |
|---|---:|---:|
| UD-IQ3_XXS 4,096-token prefill | 265 tok/s | 4,775 tok/s |
| UD-IQ3_XXS 98-token prompt | 640 ms | 98 ms |
| UD-IQ3_XXS plain decode | 89 tok/s | 106 tok/s |
| UD-IQ3_XXS DFlash2 conversation / structured / prose | 108 / 176 / 103 tok/s | 147 / 227 / 128 tok/s |
| UD-IQ4_XS 4,096-token prefill | 160 tok/s | 4,484 tok/s |
| UD-IQ4_XS 98-token prompt | 827 ms | 97 ms |
| UD-IQ4_XS plain decode | 60-69 tok/s | 92 tok/s |
| UD-IQ4_XS DFlash2 conversation / structured / prose | 69 / 101 / 65 tok/s | 107 / 158 / 97 tok/s |

### Quality and deployment

The W7900 UD-IQ3_XXS gate measured mean ΔNLL +0.0003 nats/token and 16/16 retrieval
in both arms. This run predates the dense one-row and few-row kernels.

Separately, the [W7900 v0.13.0 release](https://github.com/shisa-ai/hipEngine/blob/v0.13.0/README.md) measured
Qwen4 UD-IQ3_XXS at 3,426.9 tok/s prefill / 110.8 decode and 3,184.0 / 143.5 with MTP;
UD-Q4_K_XL measured 4,147.4 / 103.0 and 3,761.5 / 143.4 with MTP (512 inputs / 128 decode
steps). The release table alone does not identify the KV precision or drafter for every run.

## Tradeoffs and pitfalls

- **Transient FP16 is per launch.** It avoids a resident duplicate, but a very small prompt
  may not amortize the unpack. Use the few-row IQ kernel for small row counts.
- **Do not conflate the workloads.** The separate Qwen3.8 verification test took 4.05 s
  with the fallback, 2.59 s with the wider kernel and 2.78 s without the extra proposals.
  Every fixture row matched the one-row kernel bit for bit. gfx1151 compiled but was not timed.
- **Quality depends on the GGUF.** The kernel does not change the IQ codebooks or scales.
  The measured ΔNLL is for the UD-IQ3_XXS checkpoint against its reference.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_iq_window.h>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/kernels/hip_gfx1100/quant/gguf_iq_expert_decode.hip>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/docs/KERNELS.md>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-qwen4-iq-window-kernels-jVdwiwqzW7S8.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-27-iq-verify-six-rows-tolEJpPqPshb.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/commit/9625b94747>), [Citation 8](<https://github.com/shisa-ai/hipEngine/commit/5bed89defa>), [Citation 9](<https://github.com/shisa-ai/hipEngine/blob/v0.13.0/README.md>)

## Related techniques

- [ggml IQ1_S/IQ2 lattice codebook expert formats and decode kernels](<./ggml-iq-codebook-expert-kernels.md>)
- [Survey of 1.5-2.5 bpw weight formats for batch-1 MoE GEMV](<./low-bit-format-survey-batch1-gemv.md>)
- [Native GGUF block-format serving with per-format decoders](<../serving-system/gguf-native-block-decoders.md>)
- [T16 output-column tile-major GGUF replacement layout for decode GEMV and WMMA prefill](<./t16-output-tile-gguf-replacement-layout.md>)
- [gfx1151 dense prefill WMMA schedules: 128/256-row Q5_K/Q6_K tiles and 256x64 NemoChonk tiles](<../gemm-gemv/gfx1151-dense-prefill-wmma-schedules.md>)
- [INT8 KV cache with one scale per (position, head), chosen over NVFP4 by teacher KL](<../kv-cache/int8-per-token-head-kv-cache.md>)

<!-- END GENERATED REFERENCES -->
