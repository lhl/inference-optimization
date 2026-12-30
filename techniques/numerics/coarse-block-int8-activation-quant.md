---
id: coarse-block-int8-activation-quant
name: Int8 decode activations with one scale per 256 values
category: numerics
secondary_categories:
  - quant-weights
  - moe
summary: Quantize decode activations for the GPU and CPU expert kernels to symmetric int8 with one
  FP32 scale per 256 values (amax/127), coarser than the reference's FP8 one scale per 32, so the
  integer dot products need one rescale per 256-wide weight super-block; the decode-path KL (0.369)
  matched prefill (0.373).
hardware:
  - Radeon Pro W7900 (gfx1100)
  - RTX 3090 (sm_86)
  - i7-12700K AVX-VNNI
hardware_features:
  - mma.sync m16n8k32 s8.s8.s32 tensor cores
  - vpdpbusd (AVX-VNNI / AVX-512 VNNI)
model_features:
  - MoE 384 routed experts top-6
  - expert width 2304
  - hidden 5120
models:
  - Muse-Glimmer-1.5-30B UD-Q4_K_XL
  - DeepSeek-V4.1-Flash-1017
bottleneck: memory bandwidth
related:
  - dp4a-int8-expert-kernels
  - vnni-int8-dot-runtime-isa-dispatch
  - hadamard-128-expert-rotation
  - emulate-reference-precision-without-native-format
  - teacher-logit-kl-quality-gate
  - lossless-uniform-q4k-compact-layout
  - token-tree-verification
  - producer-epilogue-activation-quant
projects:
  - project: dsx
    status: default
    date: 2026-10-21
    result: "8x1024-token KL vs FP8 reference: decode path 0.369, prefill path 0.373 (2-bit expert
      build); no measurable cost from the coarser scale"
  - project: hipengine
    status: opt-in
    date: 2026-12-30
    result: >-
      W7900 Glimmer 1.5 draft verification: INT8 groups of 256 with shared sums cut a 16-row
      round from 102.20 to 53.46 ms. Loss changed by +0.00132 nats/token against exact
      verification with 16/16 retrieval, but only 6 of 12 early outputs matched plain greedy
      decoding.
lineage:
  origin: Q8-style per-block int8 activation quantization comes from llama.cpp's q8_1/q8_K activation
    formats (general knowledge); the 256-value block matching k-quant super-blocks and the finding
    that it costs nothing against DeepSeek's per-32 FP8 reference are dsx's own (engine-floor audit,
    2026-10-21).
  credit:
    - the project team
    - Claude (dsx sessions and the engine-floor audit sub-agent)
    - ggml / llama.cpp (block-quantized activations)
  confidence: medium
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-int8-tIe1moLDlWn4.md
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_uniform.h
    - https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md
    - https://github.com/kazuho/citri-museglimmer15-rx7900xtx
---

## What it does

dsx runs DeepSeek V4.1's routed experts from GGUF-style quantized weights (Q8_0, Q2/Q3_K, IQ2/IQ1 codebooks) on the
RTX 3090 and on the CPU. Both kernel families compute integer dot products, so the activation vector has to be
quantized to int8 first. dsx uses one FP32 scale per 256 activation values. DeepSeek's reference quantizes every
FP8/FP4 linear layer's input to E4M3 with one power-of-two scale per 32 values. The coarser block is cheaper (fewer
scales to load and fewer float rescales in the inner loop) and lines up with the 256-wide super-blocks of the weight
formats. dsx's audit found it costs nothing measurable.

## How it works

**GPU (`quant_act` in `expert_fast.cuh`).** One 256-thread block per 256-value chunk of one token's activation
vector (grid `(k/256, nvec)`):

1. Optionally rotate each 128-wide half by an orthonormal Sylvester Hadamard (in shared memory, scaled by
   1/sqrt(128)) when the experts were stored rotated (`rot != 0`).
2. Block-wide `amax` via warp max and an 8-entry shared reduction.
3. `d = amax / 127`, `q = __float2int_rn(v / d)` (round to nearest even), stored in a permuted byte order so a
   lane's 16-byte load is exactly an operand fragment of the int8 `mma.sync.m16n8k32.s32.s8.s8.s32` (`mma32`).
4. Also store `s`, the sum of the int8 values per 64 (as `short`). Formats with a per-block minimum or offset
   (k-quants) need `sum(q)` to apply `-m * sum(x)` without touching every element again.
5. Write `d` once per 256 values (`XQ.d` is `[v][k/256]`).

The weight kernels (`tile_q8` and the codebook tiles) accumulate int32 products per 32-wide sub-block, convert with
the weight sub-block scale, and multiply by the activation scale (`dx0`, `dx1`) once per 256-value x-block.

**CPU (`QActRaw::quantize_block` in `cpu/qdot.rs`).** Same scheme, 256 values per block: `d = amax / 127`,
`q = round_ties_even(x / d)`, plus per-16 sums of `q` (`s16`) for the offset terms. Runtime ISA dispatch selects
AVX-VNNI, AVX-512 VNNI, AVX2 or scalar versions; a unit test (`quantize_simd_matches_scalar`) keeps them equal. The
dot products use `vpdpbusd`.

## Why it fits the hardware and the model

Decode is bandwidth-bound on expert weights, so the activation format only matters for its overhead inside the dot
loop. One scale per 256 means one float multiply per 256 MACs on the activation side, and it matches the 256-value
super-block of Q2_K/Q3_K/IQ2 weights, so the inner loop needs no extra scale fetches. Int8 with a symmetric scale
keeps about 7 bits of relative precision for the largest values in the block; DeepSeek V4.1's expert inputs come
after an RMSNorm and SwiGLU clamp, so blocks rarely contain extreme outliers that would crush the small values.
When outliers are a problem, the optional Hadamard rotation spreads them before quantizing.

## Results

The engine-floor audit (2026-10-21) scored dsx's 2-bit build (its own quant v4b, 148 GB; `FINDINGS.md:14`, not the
Unsloth UD-IQ1_M experts that one harvest record named) on the 8x1024-token KL eval against the FP8 reference's
top-256 log-probs. The decode path, which uses these int8 activations, scored KL 0.369; the prefill path, which uses
f16 activations into the expert GEMMs, scored 0.373. The audit concluded the coarser scale "costs nothing
measurable". The same audit put the overall engine floor at about 0.05 KL (from the AMD build's 0.049), so the
0.37 is mostly the 2-bit expert weights, not activation rounding.

### INT8 verification on a W7900

hipEngine uses the same 256-value groups to check up to 16 draft rows on Glimmer 1.5. For
Q4_K matrices with one scale and minimum per block, it stores [INT8 codes, one sum and one
scale](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_uniform.h) per group. The integer matrix unit computes
`sum(q * x)`, then the kernel applies `scale * sum(q * x) - minimum * sum(x)`. All output
columns reuse the same sum.

| Test | Exact verifier | INT8 verifier |
|---|---:|---:|
| [Time per round, 15 drafts](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-int8-tIe1moLDlWn4.md) | 102.20 ms | 53.46 ms |
| Decode, four 512-token prompts, each at its own depth | 72.07 tok/s | 93.95 tok/s |
| Outputs matching plain greedy decoding | 12 of 12 | 6 of 12 |

The first integrated version used a chain of drafts and [lost on ten held-out prompts](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md#single-layout-verifier),
taking 67.850 s against 64.012 s. Later versions made it faster by replacing the chain with a
[draft tree](<../speculative/token-tree-verification.md>) and using a
[compact weight layout](<../quant-weights/lossless-uniform-q4k-compact-layout.md>). At the
latest revision, [42 requests took 43.796 s with INT8 and 91.028 s with exact verification](https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md#recheck-the-merged-glimmer-baseline).

The compact version scored +0.00132 nats/token against exact verification over 10,335 gold
tokens and answered all 16 retrieval questions. It is still opt-in because it can change the
text.

[Citri](https://github.com/kazuho/citri-museglimmer15-rx7900xtx) uses one scale per token
instead of one per 256 values. On 39 requests of equal length it was slightly faster, at 41.887 s and
145.19 tok/s against 42.356 s and 141.38 for hipEngine. The engines generated different text.

## Tradeoffs and pitfalls

- The comparison is decode vs prefill paths, not a controlled A/B of 256 vs 32 on the same path; it shows the
  effect is below the eval's resolution at 2-bit weights. With near-lossless weights the activation scale could
  start to matter, and it should be re-measured there.
- It does not reproduce the reference's own FP8 rounding of expert inputs; the audit listed that missing FP8
  activation quantization as a separate, possibly 0.01-0.03 KL, difference. See
  [emulate-reference-precision-without-native-format](emulate-reference-precision-without-native-format.md).
- The int8 bytes are stored permuted for the MMA fragment layout; any new weight kernel must use the same
  permutation (`weight 16s + 4q + i -> byte 16q + 4s + i of its chunk`).
- `amax = 0` blocks get `d = 0` and an inverse of 0, which yields all-zero codes; keep that guard.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/benchmarks/experiments/2026-12-29-glimmer-int8-tIe1moLDlWn4.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/hipengine/kernels/hip_gfx1100/quant/gguf_q4_k_uniform.h>), [Citation 3](<https://github.com/shisa-ai/hipEngine/blob/c64280589a02d7fbc02dfd9216a64dc42e8f5ad8/docs/campaigns/GFX1100-GLIMMER-CITRI.md>)
- [kazuho/citri-museglimmer15-rx7900xtx](<https://github.com/kazuho/citri-museglimmer15-rx7900xtx>)

## Related techniques

- [dp4a INT8 expert GEMV kernels with staged q8 activations](<../moe/dp4a-int8-expert-kernels.md>)
- [VNNI int8-dot CPU expert kernels with runtime ISA dispatch and per-format activation layout](<../cpu-kernels/vnni-int8-dot-runtime-isa-dispatch.md>)
- [128-block Hadamard rotation of routed experts with online activation rotation](<../quant-weights/hadamard-128-expert-rotation.md>)
- [Emulating the reference model's FP8/bf16 rounding on GPUs that lack the format](<./emulate-reference-precision-without-native-format.md>)
- [Teacher-logit KL / top-1 / PPL quality gate against stored top-k teacher log-probs](<../methodology/teacher-logit-kl-quality-gate.md>)
- [Lossless compact Q4_K layout for matrices with uniform block factors](<../quant-weights/lossless-uniform-q4k-compact-layout.md>)
- [Token-tree verification over drafter top-k (DDTree)](<../speculative/token-tree-verification.md>)
- [Producer kernels emit the next GEMV's quantized activations](<../launch-fusion/producer-epilogue-activation-quant.md>)

<!-- END GENERATED REFERENCES -->
