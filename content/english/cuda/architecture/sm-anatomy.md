---
title: "Anatomy of a Streaming Multiprocessor"
weight: 1
status: placeholder
---

<!--
PLACEHOLDER. Delete this comment block and the "status: placeholder" line when you start.
Section shape (Algorithmica style):
  1. Claim: the one point this section makes.
  2. Hardware reason: why it is true on the GPU.
  3. Minimal code: the smallest kernel that shows it (code/ folder).
  4. Measurement: table or plot; state GPU, clocks, CUDA version.
  5. What the profiler shows: the Nsight metric that proves it.
  6. Exercise (optional).
Callouts: **Tip:** hidden trick, **Arch note:** Hopper/Blackwell/consumer difference, **Trap:** common wrong belief.
-->

### Four sub-partitions: scheduler, dispatch, register file slice

<!-- TODO -->

### Execution units: FP32/INT32, FP64, SFU, LD/ST, tensor cores

<!-- TODO -->

### Uniform datapath and uniform registers (UR in SASS)

<!-- TODO -->

### Per-SM limits: threads, blocks, registers, shared memory

<!-- TODO -->
