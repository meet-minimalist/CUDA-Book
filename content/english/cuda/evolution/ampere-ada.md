---
title: "Ampere and Ada: TF32, BF16 and Asynchronous Copies"
weight: 4
status: placeholder
---

<!--
PLACEHOLDER. Delete this comment block and the "status: placeholder" line when you start.
Section shape (see STYLE_GUIDE.md):
  1. The problem: what limits performance or what goes wrong.
  2. First principles with a toy example (small round numbers), then the general rule.
  3. The formula as display math, derived step by step; define every symbol.
  4. Naive code in a numbered listing (listing shortcode).
  5. Count the cost: bytes moved and operations done by the naive code.
  6. Better code, walked through by line number; trace one concrete thread.
  7. A figure where a picture is clearer (fig shortcode, images in static/img/<chapter>/).
  8. Measure it: GPU, clocks, CUDA version, sizes.
  9. What the profiler shows: the Nsight metric, before and after.
 10. Practice problem with a worked solution (problem and solution shortcodes).
Callouts: TIP (hidden trick), NOTE (Arch note), WARNING (Trap) alerts.
Markup examples for all of these: STYLE_GUIDE.md, section 4.
-->

### TF32 and BF16 tensor cores, 2:4 structured sparsity

<!-- TODO -->

### cp.async: the first asynchronous global → shared copy

<!-- TODO -->

### MIG, large L2, L2 residency controls

<!-- TODO -->

### Ada: FP8 on consumer GPUs, very large L2

<!-- TODO -->
