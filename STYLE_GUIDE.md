# Writing Style Guide

The book follows the teaching style of the draft chapter *Hardware-Aware Performance Optimizations*
(*Systems for Machine Learning*, Vutukuru and Rathi). Its strength is that it explains each idea
from first principles, works small numeric examples, and walks through real code line by line.
We keep that style and add what an intermediate or advanced reader also needs:
measurements on real GPUs and the profiler evidence behind each claim.

## 1. Voice

- Write continuous prose, as in a textbook. Use "we" for the author and the reader together ("we now look at…").
- Explain *why* each step is needed, not only *what* it does. Example: do not only say "add a second
  `__syncthreads()`"; explain the race that happens without it.
- Define each new term in *italics* the first time it appears, in a sentence that says what it means.
- Use lists only for real lists (options, steps, checklists). Explanations go in paragraphs.
- Do not use filler such as "it is important to note that". Say the point directly.
- The reader is an engineer who already knows basic CUDA. Do not teach `threadIdx`. Do teach the
  reasoning behind the hardware.

## 2. Chapter shape

Each chapter has these parts:

1. **Chapter introduction** (`_index.md`)
   - Link back to the previous chapter in one or two sentences.
   - State the two or three *questions* this chapter answers. Example: "Where should the
     computation run? Where should the data live? How does the data move between them?"
   - A short roadmap: "We begin with…, then…, and finally…".
   - The generated table of contents follows.
2. **Sections** (one file each), in the shape below.
3. **Practice problems**, placed at the end of the section they test (not all at the end of the chapter).
4. **Summary** (the last section, `summary.md`)
   - One paragraph for each main idea of the chapter, in the order the chapter taught them.
   - A last paragraph that leads into the next chapter.
   - **References**: author–year list for every paper, blog or doc cited in the chapter.

## 3. Section shape

Use the parts that fit the topic. Most sections need all of them.

1. **The problem.** Start with what limits performance or what goes wrong. One short paragraph.
2. **First principles with a toy example.** Use small, round numbers that the reader can compute in
   their head (a GPU that does 1000 operations per second and moves 100 bytes per second). Then give
   the general rule.
3. **The formula.** Write the model as display math, then derive the conclusion step by step.
   Every symbol is defined in the text.
4. **The naive code.** A numbered listing of the simplest correct kernel.
5. **Count the cost.** Count bytes moved and operations done by the naive code (for example, how many
   times each weight is read from HBM). This shows exactly why it is slow.
6. **The better code.** A numbered listing of the improved kernel.
7. **Walk through the code.** Refer to line numbers ("lines 11–41 loop over the tiles").
   Then **trace one concrete thread**: pick, for example, thread (1, 1) of block (1, 1) with
   N = 12, and compute its actual index values and the elements it loads.
8. **A figure** where a picture is clearer than words: memory layouts, tiles, bank mappings, timelines.
9. **Measure it** (our addition). A table with the naive and improved versions on a real GPU.
   State the GPU, clocks, CUDA version and problem size.
10. **What the profiler shows** (our addition). The Nsight Compute or Nsight Systems metric that
    proves the explanation, with its before and after values.
11. **Practice problem** with a worked solution.

## 4. Markup reference

### Math

Inline `$T_\text{total} = \max(T_\text{compute}, T_\text{memory})$`, display `$$ ... $$`.
Math is rendered at build time with KaTeX.

### Code listings

Numbered automatically as *Listing chapter.section.n*. Line numbers are always shown, so the text
can refer to them.

```
{{< listing title="Naive 2D convolution" lang="cuda" hl="13-14" >}}
__global__ void conv2d_naive(const float* in, const float* w, float* out, int H, int W, int K) {
    ...
}
{{< /listing >}}
```

- `lang`: `cuda` (default), `cpp`, `python`, `bash`, `nasm`, …
- `hl`: lines to highlight. `start`: first line number, for a listing that continues an earlier one.
- Keep listings short and complete. Put long code in the `code/` folder and show only the key part.

### Figures

Numbered automatically as *Figure chapter.section.n*. Put image files in `static/img/<chapter>/`.
Prefer SVG.

```
{{< fig src="img/memory/bank-conflicts.svg" caption="Shared memory banks without and with padding" width="80%" >}}
```

### Practice problems

Numbered automatically as *Practice Problem chapter.section.n*. The solution is hidden until the
reader opens it. Use the `{{% %}}` form so the Markdown inside is rendered.

```
{{% problem title="When does a convolution become compute-bound?" %}}
Setup of the problem...

1. First question...
2. Second question...

{{% solution %}}
1. Worked answer, with the derivation...
2. ...
{{% /solution %}}
{{% /problem %}}
```

Good problems ask the reader to compute something (FLOPs, bytes, arithmetic intensity, bank
indices, occupancy), place a kernel on a roofline and pick the right optimization, or predict the
effect of a change before measuring it.

### Callouts

```
> [!TIP]
> A trick that is not in the manual.

> [!NOTE]
> **Arch note:** how this differs on Hopper, Blackwell or consumer GPUs.

> [!WARNING]
> **Trap:** a common wrong belief.
```

### Cross-references and citations

- Link to other sections with root-relative links: `[the roofline](/cuda/benchmarking/roofline/)`.
  The build prints a warning for a link to a page that does not exist.
- Refer to numbered elements by number: "as Listing 7.3.2 shows".
- Cite in author–year form, `[Dao et al., 2022]`, and add the full entry to the chapter's References.

## 5. Checklist before a section is done

- [ ] The first paragraph states the problem.
- [ ] Every new term is defined. Every symbol in a formula is defined.
- [ ] At least one worked numeric example.
- [ ] Code is walked through by line number, with one concrete thread traced.
- [ ] Measurements state the GPU, clocks, CUDA version and sizes.
- [ ] The profiler metric that proves the claim is shown.
- [ ] One practice problem with a full solution.
- [ ] `status: placeholder` and the placeholder comment are removed.
- [ ] `hugo server` shows no `WARN` lines for this page.
