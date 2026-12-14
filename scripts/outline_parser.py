"""Parse the book outline (outline/*.md) into a list of parts/chapters/sections.

Outline format (one file per part, read in file-name order):

    @ Part I — The Machine                 part heading
    # evolution | Fifteen Years of GPU ... chapter: slug | title
    > One-line chapter summary.            optional chapter summary
    ## fermi-kepler | Fermi and Kepler     section: slug | title
    - subtopic text                        subtopic of the last section

Lines starting with '%' are comments. Blank lines are ignored.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

SLUG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")


@dataclass
class Section:
    slug: str
    title: str
    subtopics: list[str] = field(default_factory=list)


@dataclass
class Chapter:
    slug: str
    title: str
    part: str
    summary: str = ""
    sections: list[Section] = field(default_factory=list)
    number: int = 0  # 0 for appendix


@dataclass
class Book:
    parts: list[str] = field(default_factory=list)
    chapters: list[Chapter] = field(default_factory=list)


def _split(line: str, src: str) -> tuple[str, str]:
    if "|" not in line:
        raise ValueError(f"{src}: expected 'slug | Title', got: {line!r}")
    slug, title = (x.strip() for x in line.split("|", 1))
    if not SLUG_RE.match(slug):
        raise ValueError(f"{src}: bad slug {slug!r} (use a-z, 0-9, -)")
    return slug, title


def parse_outline(outline_dir: Path) -> Book:
    book = Book()
    part = ""
    chapter: Chapter | None = None
    section: Section | None = None
    files = sorted(outline_dir.glob("*.md"))
    if not files:
        raise SystemExit(f"no outline files in {outline_dir}")
    for f in files:
        for n, raw in enumerate(f.read_text(encoding="utf-8").splitlines(), 1):
            line = raw.strip()
            src = f"{f.name}:{n}"
            if not line or line.startswith("%"):
                continue
            if line.startswith("@ "):
                part = line[2:].strip()
                book.parts.append(part)
            elif line.startswith("## "):
                if chapter is None:
                    raise ValueError(f"{src}: section before any chapter")
                section = Section(*_split(line[3:], src))
                chapter.sections.append(section)
            elif line.startswith("# "):
                chapter = Chapter(*_split(line[2:], src), part=part)
                book.chapters.append(chapter)
                section = None
            elif line.startswith("> "):
                if chapter is None:
                    raise ValueError(f"{src}: summary before any chapter")
                chapter.summary = (chapter.summary + " " + line[2:].strip()).strip()
            elif line.startswith("- "):
                if section is None:
                    raise ValueError(f"{src}: subtopic before any section")
                section.subtopics.append(line[2:].strip())
            else:
                raise ValueError(f"{src}: cannot parse line: {raw!r}")

    # numbering, automatic summary sections and duplicate checks
    seen: set[str] = set()
    num = 0
    for ch in book.chapters:
        if ch.slug in seen:
            raise ValueError(f"duplicate chapter slug {ch.slug!r}")
        seen.add(ch.slug)
        if ch.slug != "appendix":
            num += 1
            ch.number = num
            # STYLE_GUIDE.md: every chapter ends with a summary and its references
            if not any(s.slug == "summary" for s in ch.sections):
                ch.sections.append(Section("summary", "Summary", [
                    "Recap of the chapter",
                    "Bridge to the next chapter",
                    "References",
                ]))
        secs: set[str] = set()
        for s in ch.sections:
            if s.slug in secs:
                raise ValueError(f"duplicate section slug {ch.slug}/{s.slug}")
            secs.add(s.slug)
    return book
