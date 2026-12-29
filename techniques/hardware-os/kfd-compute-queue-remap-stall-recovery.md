---
id: kfd-compute-queue-remap-stall-recovery
name: Recover a stuck KFD compute queue by remapping the process's queues
category: hardware-os
secondary_categories:
  - serving-system
  - methodology
summary: >-
  When a blocking HIP call does not return, a watchdog thread remaps the process's KFD compute
  queues via AMDKFD_IOC_SET_CU_MASK with an all-ones mask. The original call stays outstanding.
  On gfx1151 this freed 83 of 83 reproduced stalls on the first attempt and kept a 600 s
  server run at 1,585 requests with one rescue. It cannot free a kernel that
  deadlocks waiting for its own unstarted workgroups, which caused a later two-server hang.
hardware:
  - Radeon 8060S (gfx1151, Strix Halo RDNA3.5 APU)
hardware_features:
  - AMD Kernel Fusion Driver (KFD) user compute queues
  - AMDKFD_IOC_SET_CU_MASK ioctl
  - HIP blocking calls
  - ROCr
  - GPU_MAX_HW_QUEUES, GFXOFF and clock gating
models:
  - model-free Q4 WMMA prefill reproducer (gfx1151)
model_features:
  - blocking HIP calls that can hang
  - single-process compute queues
  - server request loop
bottleneck: other
related:
  - gfx1151-long-prefill-queue-stall-containment
  - cooperative-finalize-grid-barrier
  - flight-recorder-intermittent-gpu-stall-localization
  - rocm-host-memory-reclaim-and-queue-pitfalls
  - gfx1151-unified-memory-gtt-setup-and-roof
  - environment-anchored-gpu-telemetry
  - gfx1100-rocr-scratch-reserve-threshold
projects:
  - project: hipengine
    status: default
    date: 2026-12-24
    result: >-
      gfx1151 KFD stall recovery: a watchdog thread remaps the process's compute queues with
      AMDKFD_IOC_SET_CU_MASK while the original HIP call waits. It freed 83 of 83 reproduced
      stalls on the first attempt; a 600 s server run did 1,585 requests with one rescue.
      Forced on mostly healthy work, 2 of about 900 remaps left the queue stopped and needed another
      remap; 30 fresh processes x 10 s confirmed the guard. Enabled by default on gfx1151
      unless the process has a user CU mask. No elevated privilege required.
  - project: hipengine
    status: rejected
    date: 2026-12-24
    result: >-
      gfx1151 prevention tests: capping the clock at 2,000 MHz reduced the observed
      stall frequency but did not eliminate it (3 stalls in 2,367 bursts vs 20 in
      3,836 uncapped). Turning off all graphics clock gating gave 0 stalls in 723 bursts vs
      10 in 582 at stock, but stalled once in 2 earlier 10 s runs and needs root. Shifting
      code by four bytes did not generalize to other kernels.
lineage:
  origin: >-
    Tested in shisa-ai/hipEngine's gfx1151 stall campaign. The queue-remap rescue is a
    runtime recovery mechanism, not a kernel change; the prevention arms were measured and
    rejected.
  credit:
    - shisa-ai/hipEngine contributors
  confidence: high
  source_urls:
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-cap-eqct08ht3UrV.md
    - https://github.com/shisa-ai/hipEngine
    - https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/gpu_stall.py
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md
    - https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-SERVING-STALL.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-queue-remap-IzGPpG8ItO9E.md
    - https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md
    - https://github.com/shisa-ai/hipEngine/commit/a400b31e52
    - https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46
---

## What it does

On gfx1151 a blocking HIP call can stop returning even though the process is otherwise
healthy. Code alignment, a clock cap and clock gating affected the observed stall rate, but
no tested kernel schedule or power setting eliminated stalls. Unlike [long-prefill containment](<./gfx1151-long-prefill-queue-stall-containment.md>),
this approach acts only after a wait exceeds a deadline.

This technique runs a watchdog thread that, when a blocking HIP call exceeds its deadline,
remaps the process's KFD compute queues using `AMDKFD_IOC_SET_CU_MASK` with an all-ones mask.
It never resubmits the HIP operation. On the tested workload the first remap freed every reproduced stall; a
long server run needed only one rescue.

## How it works

- **Watchdog deadline.** The call site arms a watchdog before a blocking HIP call. If the
  call returns in time, the watchdog disarms. If it does not, the watchdog remaps the
  process's compute queues.
- **Queue remap.** `AMDKFD_IOC_SET_CU_MASK` sets all mask bits for each affected compute
  queue. The resulting remap can restart the queue without tearing down the process.
- **Repeat the remap only.** While the same call remains blocked, the watchdog attempts
  another remap after each timeout interval (default two seconds). A remap can leave
  even a healthy queue stopped.
- **Preserve compute-unit partitions.** The [guard](https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/gpu_stall.py)
  filters the process's compute queues by gfx1151 device ID. It disables recovery when
  `HSA_CU_MASK` or `ROC_GLOBAL_CU_MASK` is set: writing all ones would override the user's
  partition. The ioctl requires no elevated privilege on the process's own queues.
- **Telemetry.** A timeout alone cannot distinguish a hang from slow prefill. Record
  completion progress independently; see [flight-recorder-intermittent-gpu-stall-localization](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>).

## Why it fits the hardware and the model

A model-free Q4 WMMA prefill workload reproduced the stall on gfx1151. That rules out
a particular checkpoint as a prerequisite but does not establish the cause. Tests varied
clock caps, clock gating, GFXOFF, prefetch, hardware queue count, per-launch drains and
keepalives. Turning off all graphics clock gating had the strongest effect, but none
eliminated stalls. The event counts alone do not establish why rates differed.
A successful remap lets the process continue without reloading the model.

## Results

Measured on a Radeon 8060S (`gfx1151`) with the model-free stall reproducer and a serving
loop.

| Measurement | Result |
|---|---:|
| Reproduced stalls freed on first remap | 83 / 83 |
| Server run | 1,585 requests in 600 s, one rescue |
| Forced remaps on mostly healthy work | 2 of about 900 left the queue stopped, needed another remap |
| Fresh-process confirmation | 30 processes x 10 s |

**Settings tried as prevention.** Two interleaved 20 s runs each, counting stalls freed by
the rescue ([debugging notes](https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-SERVING-STALL.md)):

| Setting | Stalls / bursts |
|---|---:|
| Stock | 10 / 582 |
| All graphics clock gating off (`profile_peak`, needs root) | 0 / 723 |
| Second queue launching one tiny workgroup every 1 ms | 4 / 669 |
| Instruction prefetch off | 16 / 531 |
| Waiting for the GPU after every launch | 14 / 536 |
| `GPU_MAX_HW_QUEUES=1` | 18 / 506 |
| GFXOFF disabled | 19 / 506 |

[Clock gating off](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md)
was the only clear effect in this set (one-sided p = 0.0003). It still stalled once in two
earlier 10 s runs, so hipEngine rejected it as a fix. In a separate interleaved test, a
2,000 MHz clock cap gave 3 stalls in 2,367 bursts against 20 in 3,836 uncapped
(one-sided p = 0.0083).

**Limit of recovery: a different hang.** In a [later two-server hang](https://github.com/shisa-ai/hipEngine/commit/a400b31e52),
both servers stopped for 16 minutes. The guard issued 121 remaps in the first 240 s without
effect; ending one process freed the other. The [cause was a hipEngine kernel](https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46),
not the queue stall above. A fused Qwen4 decode kernel spun until every workgroup of its
launch had started. The launch had 320 workgroups of four waves, which needs all 1,280 wave
slots on the GPU. The other process held a few slots, so the last workgroup never started. A capture showed 1,276 slots held by this
kernel and no packets retired from its queue in 12 s. A remap restores the same waiting
waves, so it cannot help.

The pair hung in 3 of 3 rounds before the fix. Restoring the three separate launches gave the
same bits, and 7 of 7 later rounds passed without a remap. Plain decode was 1-4% slower;
decode with drafts was unchanged. See
[cooperative-finalize-grid-barrier](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
for when this kind of barrier is safe.

The [code-position test](https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md)
found 31 stalls in 2,372 bursts at offset 0 modulo 32 bytes, versus eight in 4,917 at
the other seven offsets. A four-byte shift saw none in 1,416 bursts, but other kernels
still stalled. Treat alignment as a diagnostic variable, not a fix.

## Tradeoffs and pitfalls

- **Do not replay the operation.** A timed-out call can still complete. Resubmitting it
  can apply an update twice.
- **Measure successful returns.** A remap count measures attempts, not completed work.
  Keep an independent no-progress alarm in case repeated attempts fail.
- **Tell a deadlocked kernel from a stalled queue.** Suspect a kernel waiting on unstarted
  workgroups when remaps count up without effect, one process holds all compute units while
  the other has none, and GPU power is unusually low for its clock speed. In a wave capture, one queue holds
  nearly every slot and its waves are at a few addresses in one kernel. The fix belongs in
  that kernel, not in the watchdog.
- **Do not mistake a lower rate for a fix.** Clock gating off had no stalls in the main
  comparison but stalled in an earlier run. The clock cap also only lowered the rate.
- **gfx1151-specific.** The guard is active only on gfx1151. Other devices should not issue
  the ioctl without a reproduced stall.

<!-- BEGIN GENERATED REFERENCES -->

## References

- [shisa-ai/hipEngine](<https://github.com/shisa-ai/hipengine>) — [Citation 1](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-code-position-3Enc8IbBH8tK.md>), [Citation 2](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-cap-eqct08ht3UrV.md>), [Citation 3](<https://github.com/shisa-ai/hipEngine>), [Citation 4](<https://github.com/shisa-ai/hipEngine/blob/main/hipengine/core/gpu_stall.py>), [Citation 5](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-STALL.md>), [Citation 6](<https://github.com/shisa-ai/hipEngine/blob/main/docs/reference/DEBUG-GFX1151-SERVING-STALL.md>), [Citation 7](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-queue-remap-IzGPpG8ItO9E.md>), [Citation 8](<https://github.com/shisa-ai/hipEngine/blob/1d9ede1d1688505f7a795867b92bd2e5b7245718/benchmarks/experiments/2026-12-24-stall-clock-gating-off-qjsP4GLOE72E.md>), [Citation 9](<https://github.com/shisa-ai/hipEngine/commit/a400b31e52>), [Citation 10](<https://github.com/shisa-ai/hipEngine/commit/3cd1d3f46>)

## Related techniques

- [gfx1151 long-prefill no-progress hazard: queue policy, containment paths and row constraints](<./gfx1151-long-prefill-queue-stall-containment.md>)
- [Cooperative finalize / spin merge across a co-resident grid](<../attention-kernels/cooperative-finalize-grid-barrier.md>)
- [Same-stream fence-marker flight recorder and elimination matrix for intermittent GPU stalls](<../methodology/flight-recorder-intermittent-gpu-stall-localization.md>)
- [ROCm host-memory and queue pitfalls for offload engines on consumer Radeons](<./rocm-host-memory-reclaim-and-queue-pitfalls.md>)
- [Strix Halo GPU memory capacity and bandwidth limits](<./gfx1151-unified-memory-gtt-setup-and-roof.md>)
- [GPU telemetry from the active ROCm installation](<./environment-anchored-gpu-telemetry.md>)
- [Lower HSA_SCRATCH_SINGLE_LIMIT on homogeneous gfx1100 to 16 MiB to release ROCr's per-process scratch reserve](<./gfx1100-rocr-scratch-reserve-threshold.md>)

<!-- END GENERATED REFERENCES -->
