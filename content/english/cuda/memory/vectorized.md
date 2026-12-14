---
title: "Vectorized Loads and Alignment"
weight: 2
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

### 64/128-bit loads; 256-bit loads on sm_100+ [verify]

<!-- TODO -->

### Alignment requirements and how to guarantee them

<!-- TODO -->

### Checking SASS for vector loads

<!-- TODO -->
