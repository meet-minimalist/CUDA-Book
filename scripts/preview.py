"""Build a static HTML preview of the book without Hugo (Python standard library only).

Reads the order from outline/*.md and the text from content/english/cuda/.
Writes preview/index.html (table of contents + writing progress) and one page per
chapter and section. Open preview/index.html in a browser.

The Markdown support is small on purpose (headings, paragraphs, lists, code fences,
tables, links, images, emphasis, inline code, $math$ via KaTeX). For the real site,
use Hugo with the Algorithmica theme.

Usage:  python scripts/preview.py
"""
from __future__ import annotations

import html
import re
from pathlib import Path

from outline_parser import Book, Chapter, parse_outline

ROOT = Path(__file__).resolve().parent.parent
BOOK_SLUG = "cuda"
BOOK_DIR = ROOT / "content" / "english" / BOOK_SLUG
OUT = ROOT / "preview"

CSS = """
:root{--fg:#1d1d1f;--muted:#6b6b70;--bg:#fff;--side:#f6f6f8;--line:#e4e4e8;--accent:#3b5bdb;--todo:#fff7e0;--todo-line:#e8c55a}
@media (prefers-color-scheme:dark){:root{--fg:#e6e6ea;--muted:#9a9aa2;--bg:#16161a;--side:#1d1d22;--line:#2c2c33;--accent:#8ea2ff;--todo:#2d2716;--todo-line:#8a7432}}
*{box-sizing:border-box}body{margin:0;font:16px/1.6 Georgia,'Times New Roman',serif;color:var(--fg);background:var(--bg)}
a{color:var(--accent);text-decoration:none}a:hover{text-decoration:underline}
nav{position:fixed;top:0;left:0;bottom:0;width:300px;overflow-y:auto;background:var(--side);border-right:1px solid var(--line);padding:16px 14px;font:13px/1.45 system-ui,sans-serif}
nav .book{font-weight:700;font-size:15px;display:block;margin-bottom:10px;color:var(--fg)}
nav .part{margin:14px 0 4px;color:var(--muted);text-transform:uppercase;font-size:11px;letter-spacing:.04em}
nav ul{list-style:none;margin:0;padding:0}nav li{margin:1px 0}nav ul ul{padding-left:12px;display:none}
nav li.open>ul{display:block}nav a{color:var(--fg);display:block;padding:1px 4px;border-radius:4px}
nav a.cur{background:var(--accent);color:#fff}nav .ph{opacity:.55}
main{margin-left:300px;max-width:820px;padding:32px 48px 80px}
h1{font-size:2em;margin:.2em 0 .6em;line-height:1.2}h2,h3,h4{line-height:1.3;margin:1.6em 0 .5em}
pre{background:var(--side);border:1px solid var(--line);padding:12px;overflow-x:auto;font:13px/1.45 ui-monospace,Consolas,monospace}
code{font:0.88em ui-monospace,Consolas,monospace;background:var(--side);padding:1px 4px;border-radius:3px}pre code{background:none;padding:0}
table{border-collapse:collapse;margin:1em 0}td,th{border:1px solid var(--line);padding:4px 10px}
.todo{background:var(--todo);border-left:3px solid var(--todo-line);padding:6px 12px;margin:.6em 0;font:13px/1.5 system-ui,sans-serif;color:var(--muted);white-space:pre-wrap}
.guide{display:none}.meta{color:var(--muted);font:13px system-ui,sans-serif;margin-bottom:1.5em}
.pager{display:flex;justify-content:space-between;margin-top:3em;padding-top:1em;border-top:1px solid var(--line);font:14px system-ui,sans-serif}
.bar{height:6px;background:var(--line);border-radius:3px;overflow:hidden;width:220px;display:inline-block;vertical-align:middle}.bar>i{display:block;height:100%;background:var(--accent)}
.prog td{font:13px system-ui,sans-serif}
"""

KATEX = """<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>
<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/contrib/auto-render.min.js"
 onload="renderMathInElement(document.querySelector('main'),{delimiters:[{left:'$$',right:'$$',display:true},{left:'$',right:'$',display:false}],ignoredTags:['pre','code']})"></script>"""


# ---------------------------------------------------------------- markdown

def split_frontmatter(text: str) -> tuple[dict, str]:
    meta: dict = {}
    if text.startswith("---"):
        end = text.find("\n---", 3)
        if end != -1:
            for line in text[3:end].splitlines():
                if ":" in line and not line.lstrip().startswith("#"):
                    k, v = line.split(":", 1)
                    meta[k.strip()] = v.strip().strip('"')
            text = text[end + 4:]
    return meta, text


def page_file(chapter: str, section: str | None = None) -> str:
    return f"{chapter}.html" if section is None else f"{chapter}--{section}.html"


def resolve_link(url: str, cur_chapter: str | None) -> str:
    if re.match(r"^[a-z]+:", url) or url.startswith("#"):
        return url
    anchor = ""
    if "#" in url:
        url, anchor = url.split("#", 1)
        anchor = "#" + anchor
    parts = [p for p in url.split("/") if p]
    if url.startswith(f"/{BOOK_SLUG}"):
        parts = parts[1:]
    elif url.startswith("../") and cur_chapter:
        parts = [cur_chapter] + [p for p in parts if p != ".."]
    elif not url.startswith("/") and cur_chapter:
        parts = [cur_chapter] + parts
    else:
        return url + anchor
    if not parts:
        return "index.html" + anchor
    if len(parts) == 1:
        return page_file(parts[0]) + anchor
    return page_file(parts[0], parts[1]) + anchor


def inline(s: str, cur: str | None) -> str:
    codes: list[str] = []

    def keep_code(m):
        codes.append("<code>" + html.escape(m.group(1)) + "</code>")
        return f"\x00{len(codes) - 1}\x00"

    s = re.sub(r"`([^`]+)`", keep_code, s)
    s = html.escape(s, quote=False)
    s = re.sub(r"!\[([^\]]*)\]\(([^)\s]+)\)", lambda m: f'<img alt="{m.group(1)}" src="{m.group(2)}">', s)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", lambda m: f'<a href="{resolve_link(m.group(2), cur)}">{m.group(1)}</a>', s)
    s = re.sub(r"\*\*(.+?)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![\w*])\*(?!\s)(.+?)(?<!\s)\*(?![\w*])", r"<em>\1</em>", s)
    return re.sub(r"\x00(\d+)\x00", lambda m: codes[int(m.group(1))], s)


def render_md(text: str, cur: str | None) -> str:
    out: list[str] = []
    lines = text.splitlines()
    i = 0
    para: list[str] = []

    def flush():
        if para:
            out.append("<p>" + inline(" ".join(para), cur) + "</p>")
            para.clear()

    while i < len(lines):
        line = lines[i]
        st = line.strip()
        if st.startswith("<!--"):
            flush()
            buf = [st]
            while "-->" not in buf[-1] and i + 1 < len(lines):
                i += 1
                buf.append(lines[i].rstrip())
            body = "\n".join(buf)
            body = body[body.find("<!--") + 4: body.rfind("-->")].strip()
            cls = "guide" if body.startswith("PLACEHOLDER") else "todo"
            out.append(f'<div class="{cls}">{html.escape(body)}</div>')
        elif st.startswith("```"):
            flush()
            lang = st[3:].strip()
            buf = []
            i += 1
            while i < len(lines) and not lines[i].strip().startswith("```"):
                buf.append(lines[i])
                i += 1
            out.append(f'<pre><code class="lang-{html.escape(lang)}">' + html.escape("\n".join(buf)) + "</code></pre>")
        elif m := re.match(r"^(#{1,6})\s+(.*)$", st):
            flush()
            lvl = len(m.group(1))
            out.append(f"<h{lvl}>{inline(m.group(2), cur)}</h{lvl}>")
        elif re.match(r"^\s*([-*]|\d+\.)\s+", line):
            flush()
            ordered = bool(re.match(r"^\s*\d+\.", line))
            tag = "ol" if ordered else "ul"
            stack: list[tuple[int, str]] = []
            while i < len(lines) and (m := re.match(r"^(\s*)([-*]|\d+\.)\s+(.*)$", lines[i])):
                ind = len(m.group(1))
                t = "ol" if m.group(2)[0].isdigit() else "ul"
                if not stack or ind > stack[-1][0]:
                    out.append(f"<{t}>")
                    stack.append((ind, t))
                else:
                    while len(stack) > 1 and ind < stack[-1][0]:
                        out.append(f"</{stack.pop()[1]}>")
                out.append("<li>" + inline(m.group(3), cur) + "</li>")
                i += 1
            while stack:
                out.append(f"</{stack.pop()[1]}>")
            del tag
            continue
        elif st.startswith("|") and i + 1 < len(lines) and re.match(r"^\|?[\s:|-]+\|?$", lines[i + 1].strip()):
            flush()
            cells = lambda r: [c.strip() for c in r.strip().strip("|").split("|")]
            out.append("<table><tr>" + "".join(f"<th>{inline(c, cur)}</th>" for c in cells(st)) + "</tr>")
            i += 2
            while i < len(lines) and lines[i].strip().startswith("|"):
                out.append("<tr>" + "".join(f"<td>{inline(c, cur)}</td>" for c in cells(lines[i])) + "</tr>")
                i += 1
            out.append("</table>")
            continue
        elif st.startswith("> "):
            flush()
            out.append("<blockquote>" + inline(st[2:], cur) + "</blockquote>")
        elif not st:
            flush()
        else:
            para.append(st)
        i += 1
    flush()
    return "\n".join(out)


def words_written(body: str) -> int:
    body = re.sub(r"<!--.*?-->", "", body, flags=re.S)
    body = re.sub(r"^#{1,6} .*$", "", body, flags=re.M)
    return len(re.findall(r"\w+", body))


# ---------------------------------------------------------------- site

def nav_html(book: Book, cur_ch: str | None, cur_sec: str | None, written: dict) -> str:
    out = ['<nav><a class="book" href="index.html">CUDA for Performance Engineers</a>']
    part = None
    for ch in book.chapters:
        if ch.part != part:
            if part is not None:
                out.append("</ul>")
            part = ch.part
            out.append(f'<div class="part">{html.escape(part)}</div><ul>')
        is_open = " open" if ch.slug == cur_ch else ""
        cls = "cur" if (ch.slug == cur_ch and cur_sec is None) else ""
        label = f"{ch.number}. {ch.title}" if ch.number else ch.title
        out.append(f'<li class="{is_open}"><a class="{cls}" href="{page_file(ch.slug)}">{html.escape(label)}</a><ul>')
        for i, s in enumerate(ch.sections, 1):
            c = []
            if ch.slug == cur_ch and s.slug == cur_sec:
                c.append("cur")
            if written.get((ch.slug, s.slug), 0) == 0:
                c.append("ph")
            num = f"{ch.number}.{i}" if ch.number else chr(64 + i)
            out.append(f'<li><a class="{" ".join(c)}" href="{page_file(ch.slug, s.slug)}">{num} {html.escape(s.title)}</a></li>')
        out.append("</ul></li>")
    out.append("</ul></nav>")
    return "\n".join(out)


def page(title: str, nav: str, body: str) -> str:
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{html.escape(title)}</title><style>{CSS}</style>{KATEX}</head>
<body>{nav}<main>{body}</main></body></html>"""


def read(path: Path) -> tuple[dict, str]:
    if not path.exists():
        return {}, "<!-- TODO: file missing. Run scripts/scaffold.py -->"
    return split_frontmatter(path.read_text(encoding="utf-8"))


def main() -> None:
    book = parse_outline(ROOT / "outline")
    OUT.mkdir(exist_ok=True)
    for old in OUT.glob("*.html"):
        old.unlink()

    written: dict = {}
    for ch in book.chapters:
        for s in ch.sections:
            written[(ch.slug, s.slug)] = words_written(read(BOOK_DIR / ch.slug / f"{s.slug}.md")[1])

    order = [(ch, None) for ch in book.chapters]
    order = []
    for ch in book.chapters:
        order.append((ch, None))
        order += [(ch, s) for s in ch.sections]

    def label(item) -> str:
        ch, s = item
        if s is None:
            return f"{ch.number}. {ch.title}" if ch.number else ch.title
        return s.title

    for k, (ch, s) in enumerate(order):
        cur_sec = s.slug if s else None
        if s is None:
            meta, body = read(BOOK_DIR / ch.slug / "_index.md")
            h1 = label((ch, None))
            sub = html.escape(ch.part)
        else:
            meta, body = read(BOOK_DIR / ch.slug / f"{s.slug}.md")
            i = ch.sections.index(s) + 1
            num = f"{ch.number}.{i}" if ch.number else chr(64 + i)
            h1 = f"{num}. {s.title}"
            w = written[(ch.slug, s.slug)]
            sub = f'<a href="{page_file(ch.slug)}">{html.escape(label((ch, None)))}</a> · {w} words written'
        prev_l = f'<a href="{page_file(order[k-1][0].slug, order[k-1][1].slug if order[k-1][1] else None)}">← {html.escape(label(order[k-1]))}</a>' if k > 0 else "<span></span>"
        next_l = f'<a href="{page_file(order[k+1][0].slug, order[k+1][1].slug if order[k+1][1] else None)}">{html.escape(label(order[k+1]))} →</a>' if k + 1 < len(order) else "<span></span>"
        content = f'<h1>{html.escape(h1)}</h1><div class="meta">{sub}</div>{render_md(body, ch.slug)}<div class="pager">{prev_l}{next_l}</div>'
        (OUT / page_file(ch.slug, cur_sec)).write_text(
            page(h1, nav_html(book, ch.slug, cur_sec, written), content), encoding="utf-8")

    # index: preface + progress table
    _, pre = read(BOOK_DIR / "_index.md")
    pre = re.sub(r"<!-- TOC:BEGIN.*?<!-- TOC:END -->", "", pre, flags=re.S)
    total = len(written)
    started = sum(1 for v in written.values() if v > 0)
    rows = []
    for ch in book.chapters:
        n = len(ch.sections)
        st = sum(1 for s in ch.sections if written[(ch.slug, s.slug)] > 0)
        w = sum(written[(ch.slug, s.slug)] for s in ch.sections)
        pct = int(100 * st / n) if n else 0
        label_c = f"{ch.number}. {ch.title}" if ch.number else ch.title
        rows.append(f'<tr><td><a href="{page_file(ch.slug)}">{html.escape(label_c)}</a></td><td>{st}/{n}</td>'
                    f'<td><span class="bar"><i style="width:{pct}%"></i></span></td><td>{w}</td></tr>')
    body = (f"<h1>CUDA for Performance Engineers</h1>{render_md(pre, None)}"
            f"<h2>Writing progress</h2><p class='meta'>{started} of {total} sections started</p>"
            f"<table class='prog'><tr><th>Chapter</th><th>Sections started</th><th></th><th>Words</th></tr>{''.join(rows)}</table>")
    (OUT / "index.html").write_text(page("CUDA for Performance Engineers", nav_html(book, None, None, written), body), encoding="utf-8")
    print(f"preview: {len(order) + 1} pages -> {OUT / 'index.html'}")


if __name__ == "__main__":
    main()
