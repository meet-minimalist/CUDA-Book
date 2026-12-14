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
| `hugo.yaml`, `layouts/` | Hugo site config and small template overrides (page title, link base path, math) |
| `themes/hugo-book/` | Vendored [Hugo Book](https://github.com/alex-shpak/hugo-book) theme v0.16.0 (MIT) |
| `scripts/preview.py` | Optional: quick HTML preview with a writing-progress table, without Hugo |

## Website

The book is published with [Hugo](https://gohugo.io) to GitHub Pages:
https://meet-minimalist.github.io/CUDA-Book/

Each push to `main` runs `.github/workflows/pages.yml`, which builds the site and deploys it.
One-time setup on GitHub: **Settings → Pages → Build and deployment → Source: GitHub Actions**.

## Workflow

1. Pick a section file, for example `content/english/cuda/porting/parity-harness.md`.
2. Delete the `PLACEHOLDER` comment and the `status: placeholder` line, then write under the subtopic headings.
3. Run the site locally (needs Hugo extended 0.158 or newer, e.g. `winget install Hugo.Hugo.Extended`):

   ```
   hugo server
   ```

   Then open http://localhost:1313/CUDA-Book/. The page reloads when you save a file.
   Links to missing pages are printed as `WARN` lines.
4. For a writing-progress table (sections started per chapter), run `python scripts/preview.py`
   and open `preview/index.html`.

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

See **[STYLE_GUIDE.md](STYLE_GUIDE.md)**: the voice, the chapter and section shape, and the markup for
numbered code listings, figures, practice problems with hidden solutions, and callouts.

In short:

- Textbook prose from first principles: the problem → a toy example with small numbers → the formula →
  naive code and its cost → better code walked through by line number, with one thread traced →
  measurement → profiler evidence → a practice problem with a worked solution.
- Every chapter ends with a **Summary** section (recap, bridge to the next chapter, references).
  The scaffold script adds it automatically.
- Links between sections are root-relative: `[occupancy](/cuda/execution/occupancy/)`.
- Math uses `$...$` and `$$...$$`.
- Items marked **[verify]** change fast. Check them against current docs before you write that section.
- `scripts/preview.py` does not understand the shortcodes. Use `hugo server` to see them.
