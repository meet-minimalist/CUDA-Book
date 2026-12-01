# CUDA-Book
Repo contains content for a CUDA Book that I am planning to write.

**Working title:** CUDA for Performance Engineers — for intermediate to advanced engineers.
The structure follows the [Algorithmica HPC book](https://en.algorithmica.org/hpc/) (Hugo, Markdown with YAML frontmatter).

## Layout

| Path | What it is |
|---|---|
| `BLUEPRINT.md` | The book plan: parts, chapters and the reason for each one |
| `outline/*.md` | **Source of truth for the structure**: chapters, sections, subtopics (one file per part) |
| `content/english/cuda/` | The book text. One folder per chapter (`_index.md` = chapter intro), one `.md` file per section |
| `scripts/scaffold.py` | Creates missing chapter/section files from the outline |
| `scripts/preview.py` | Builds a local HTML preview with a writing-progress table (no Hugo needed) |

## Workflow

1. Pick a section file, for example `content/english/cuda/porting/parity-harness.md`.
2. Delete the `PLACEHOLDER` comment and the `status: placeholder` line, then write under the subtopic headings.
3. Build and open the preview:

   ```
   python scripts/preview.py
   python -m http.server 8765 --directory preview
   ```

   Then open http://localhost:8765. The front page shows how many sections in each chapter have text.

## Changing the structure

Edit the files in `outline/`, then run `python scripts/scaffold.py`.

- New chapters and sections get new placeholder files.
- Existing files are **never overwritten**. Only the generated table-of-contents block (between the `TOC:BEGIN` and `TOC:END` markers) in each `_index.md` is refreshed.
- If you rename or remove a section in the outline, the script lists the old file. Move or delete it yourself.

Outline format:

```
@ Part I — The Machine                    part
# evolution | Fifteen Years of GPU ...    chapter: slug | title
> One-line chapter summary.               chapter summary (optional)
## fermi-kepler | Fermi and Kepler        section: slug | title
- subtopic                                becomes a ### heading in the section file
% comment
```

## Writing conventions

- Each section makes one point: claim → hardware reason → minimal code → measurement (state GPU, clocks, CUDA version) → what the profiler shows → exercise.
- Callouts: **Tip:** (hidden tricks), **Arch note:** (Hopper / Blackwell / consumer differences), **Trap:** (common wrong beliefs).
- Links between sections are root-relative, as in Algorithmica: `[occupancy](/cuda/execution/occupancy/)`.
- Math uses `$...$`.
- Items marked **[verify]** change fast. Check them against current docs before you write that section.
