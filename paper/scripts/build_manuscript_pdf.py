"""Typeset paper/manuscript_final.md as an A4 PDF (layout only; text unchanged).

The PDF is built from the Markdown source with no change to its wording, numbers or
order, except for these presentation steps:
  * the italic status line under the title is replaced by the author block given on
    the command line (``--author``, repeatable, in author order), and its other words
    are kept beneath it;
  * the "Status of this document" box is moved from before the Abstract to the end of
    the contents pages;
  * a table of contents is added; ``---`` separators are dropped;
  * heading numbers get a trailing dot ("1.1" -> "1.1."), captions are set as
    "Table N | ..." and "Figure N | ...", and a few symbols are typeset
    (d_ff -> d with subscript ff, etc.);
  * the two displayed formulas get equation numbers (1) and (2);
  * bracketed placeholders for the authors are highlighted.

Design: single column, A4, Palatino, centred title and author block, centred
"Abstract", numbered bold section headings, rules above and below tables, captions
of the form "Figure N | ...", page numbers centred at the foot. No logo or branding
of any organisation is used.

Requirements (not part of the project environment; install them in a separate
virtual environment):  markdown-it-py, pymupdf.  Rendering uses a Chromium-based
browser in headless mode (Microsoft Edge or Google Chrome).

Usage:
  python paper/scripts/build_manuscript_pdf.py --author "First Author" [--author "Second Author" ...] \
      [--md paper/manuscript_final.md] [--out paper/manuscript_final.pdf] [--browser PATH]

The script reads the Markdown and the figures; it writes only the output PDF and a
temporary build directory, which it deletes.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from markdown_it import MarkdownIt
import pymupdf

ROOT = Path(__file__).resolve().parents[2]
BROWSERS = [
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    "/usr/bin/google-chrome", "/usr/bin/chromium", "/usr/bin/chromium-browser",
]
FONT_FILES = [r"C:\Windows\Fonts\pala.ttf"]

CSS = r"""
@page { size: A4; margin: 24mm 25mm 24mm 25mm; }
html { font-size: 10.6pt; }
body { font-family: "Palatino Linotype", "Book Antiqua", Palatino, "URW Palladio L", serif;
       color: #111; line-height: 1.38; margin: 0; text-align: justify; hyphens: auto;
       -webkit-font-smoothing: antialiased; font-kerning: normal; }
a { color: inherit; text-decoration: none; }
p { margin: 0 0 0.55em 0; orphans: 3; widows: 3; }
strong { font-weight: bold; }
code { font-family: Consolas, "DejaVu Sans Mono", monospace; font-size: 0.86em;
       overflow-wrap: break-word; }
pre { font-family: Consolas, monospace; font-size: 7.5pt; line-height: 1.35;
      background: #f4f5f7; border-left: 2px solid #9aa4b8; padding: 6px 9px;
      white-space: pre-wrap; overflow-wrap: break-word; text-align: left;
      break-inside: avoid; margin: 0.4em 0 0.8em 0; }
pre code { font-size: inherit; }
ul, ol { margin: 0.15em 0 0.6em 0; padding-left: 1.35em; }
li { margin: 0.12em 0; }
li > ul, li > ol { margin: 0.1em 0 0.15em 0; }
li p { margin: 0; }
hr { display: none; }
sub, sup { line-height: 0; font-size: 0.72em; }

/* title block */
h1.title { font-size: 17.5pt; line-height: 1.25; text-align: center; font-weight: bold;
           margin: 14mm 8mm 7mm 8mm; hyphens: none; }
.authors { text-align: center; font-size: 11.5pt; margin: 0 0 1.5mm 0; }
.affil { text-align: center; font-size: 9.6pt; font-style: italic; color: #333; margin: 0 0 9mm 0; }
h2.abstract-h { text-align: center; font-size: 13pt; margin: 0 0 3mm 0; }
.abstract { margin: 0 0 4mm 0; }

/* status box */
blockquote { margin: 3mm 0 0 0; padding: 5px 10px 2px 10px; border: 0.6px solid #8c96a8;
             background: #f7f8fa; font-size: 8.3pt; line-height: 1.27; break-inside: avoid;
             text-align: left; }
blockquote p { margin: 0 0 0.3em 0; }

/* contents */
.toc { break-before: page; break-after: page; }
.toc h2 { font-size: 13pt; margin: 0 0 4mm 0; }
.toc .l2, .toc .l3 { display: flex; align-items: baseline; text-align: left; }
.toc .l2 { font-weight: bold; font-size: 9.8pt; margin: 1.5mm 0 0.3mm 0; }
.toc .l3 { font-size: 9.2pt; margin: 0.15mm 0 0.15mm 6mm; }
.toc .t { flex: 0 1 auto; padding-right: 4px; }
.toc .dots { flex: 1 1 auto; border-bottom: 0.9px dotted #777; margin: 0 4px 3px 4px; min-width: 8mm; }
.toc .pg { flex: 0 0 auto; min-width: 7mm; text-align: right; font-variant-numeric: tabular-nums; }

/* headings */
h2, h3, h4 { text-align: left; hyphens: none; break-after: avoid; page-break-after: avoid; }
h2 { font-size: 12.8pt; margin: 7mm 0 2.6mm 0; }
h3 { font-size: 10.9pt; margin: 5mm 0 2mm 0; }
h4 { font-size: 10.6pt; font-style: italic; margin: 4mm 0 1.6mm 0; }
h2.newpage { break-before: page; margin-top: 0; }
.secnum { margin-right: 0.45em; }

/* tables */
table { border-collapse: collapse; width: 100%; margin: 1.2mm 0 5mm 0; font-size: 8.3pt;
        line-height: 1.28; text-align: left; break-inside: auto;
        border-top: 1.3px solid #000; border-bottom: 1.3px solid #000; }
thead { display: table-header-group; }
thead th { border-bottom: 0.8px solid #000; font-weight: bold; vertical-align: bottom; }
th, td { padding: 2.2px 5px; vertical-align: top; }
tr { break-inside: avoid; }
td code, th code { font-size: 0.93em; }
.caption { font-size: 9.6pt; line-height: 1.32; margin: 3mm 0 1.2mm 0; text-align: justify;
           break-after: avoid; }
.caption .lab { font-weight: normal; }
.caption + ul { font-size: 9.2pt; break-after: avoid; }

/* figures */
figure { margin: 3mm 0 5mm 0; break-inside: avoid; text-align: center; }
figure img { max-width: 100%; max-height: 105mm; }
figcaption { font-size: 9.6pt; text-align: left; margin-top: 2mm; }

/* displayed formulas */
.eq { display: flex; align-items: center; margin: 2.2mm 0 3mm 0; break-inside: avoid; }
.eq .body { flex: 1 1 auto; text-align: center; font-style: italic; letter-spacing: 0.01em; }
.eq .no { flex: 0 0 auto; width: 9mm; text-align: right; }

/* placeholders */
.ph { background: #fff1b8; box-shadow: 0 0 0 1px #e0c25a inset; padding: 0 2px; }

/* references */
.refs ul { list-style: none; padding-left: 1.6em; }
.refs li { text-indent: -1.6em; margin: 0.25em 0; text-align: left; font-size: 9.6pt; }
"""

PLACEHOLDER_KEYS = re.compile(
    r"(author|to be stated|to be written|bracketed|licen[cs]e|contact|deposit|artifact|"
    r"to complete|to confirm|placeholder|TBD)", re.I)


def find_browser(arg: str | None) -> str:
    for cand in ([arg] if arg else []) + BROWSERS:
        if cand and Path(cand).exists():
            return cand
    sys.exit("No Chromium-based browser found; pass --browser")


def typeset_symbols(s: str) -> str:
    """Typeset a few subscripted symbols in HTML text, outside <code>/<pre>."""
    parts = re.split(r"(<code>.*?</code>|<pre>.*?</pre>|<[^>]+>)", s, flags=re.S)
    reps = [
        ("ℝ^{d_ff}", "ℝ<sup><i>d</i><sub>ff</sub></sup>"),
        ("d_ff", "<i>d</i><sub>ff</sub>"),
        ("s_ρ", "<i>s</i><sub>ρ</sub>"), ("s_π", "<i>s</i><sub>π</sub>"),
        ("d_z", "<i>d</i><sub>z</sub>"),
        ("Δ_adapt", "Δ<sub>adapt</sub>"), ("Δ_gain", "Δ<sub>gain</sub>"),
        ("Δ_comp", "Δ<sub>comp</sub>"),
    ]
    out = []
    for p in parts:
        if p.startswith("<"):
            out.append(p)
            continue
        for a, b in reps:
            p = p.replace(a, b)
        # keep numbers in e-notation (3.0e-4) on one line
        p = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?e-\d+)", r'<span style="white-space:nowrap">\1</span>', p)
        out.append(p)
    return "".join(out)


def code_breaks(s: str) -> str:
    """Allow line breaks after '/' and '_' inside inline code (not in <pre>)."""
    def rep(m: re.Match) -> str:
        return "<code>" + re.sub(r"([/_])", r"\1<wbr>", m.group(1)) + "</code>"
    parts = re.split(r"(<pre>.*?</pre>)", s, flags=re.S)
    return "".join(p if p.startswith("<pre>") else re.sub(r"<code>(.*?)</code>", rep, p, flags=re.S)
                   for p in parts)


def highlight_placeholders(s: str) -> str:
    parts = re.split(r"(<code>.*?</code>|<pre>.*?</pre>)", s, flags=re.S)

    def rep(m: re.Match) -> str:
        inner = m.group(0)
        txt = re.sub(r"<[^>]+>", "", inner)
        if PLACEHOLDER_KEYS.search(txt) and not re.match(r"^\[[\d.,\s−\-–]+\]$", txt):
            return f'<span class="ph">{inner}</span>'
        return inner

    out = []
    for p in parts:
        if p.startswith("<code>") or p.startswith("<pre>"):
            out.append(p)
        else:
            out.append(re.sub(r"\[(?:[^\[\]<]|<(?!/?(?:p|li|ul|td|tr)\b)[^>]*>){3,600}?\]", rep, p))
    return "".join(out)


def split_source(md: str):
    lines = md.split("\n")
    assert lines[0].startswith("# "), "first line must be the title"
    title = lines[0][2:].strip()
    i = 1
    while i < len(lines) and not lines[i].strip():
        i += 1
    status_line = lines[i].strip()
    assert status_line.startswith("*") and status_line.endswith("*"), status_line
    rest = lines[i + 1:]
    text = "\n".join(rest)
    m_abs = re.search(r"^## Abstract\s*$", text, flags=re.M)
    m_intro = re.search(r"^## 1\. ", text, flags=re.M)
    pre_abstract = text[: m_abs.start()]
    abstract = text[m_abs.end(): m_intro.start()]
    body = text[m_intro.start():]
    return title, status_line.strip("*").strip(), pre_abstract, abstract, body


def mark_equations(md: str, counter: list[int]) -> str:
    out, lines = [], md.split("\n")
    for k, line in enumerate(lines):
        prev = lines[k - 1] if k else ""
        nxt = lines[k + 1] if k + 1 < len(lines) else ""
        if (prev.strip() == "" and nxt.strip() == "" and re.match(r"^ {2,3}[^ \-*]", line)):
            counter[0] += 1
            out.append(f'<div class="eq"><span class="body">{html.escape(line.strip())}</span>'
                       f'<span class="no">({counter[0]})</span></div>')
        else:
            out.append(line)
    return "\n".join(out)


class Headings:
    def __init__(self):
        self.items: list[tuple[int, str, str]] = []  # (level, id, text)

    def process(self, s: str) -> str:
        def rep(m: re.Match) -> str:
            lvl, inner = int(m.group(1)), m.group(2)
            plain = html.unescape(re.sub(r"<[^>]+>", "", inner)).strip()
            mnum = re.match(r"^(\d+(?:\.\d+)*)\.?\s+(.*)$", inner, flags=re.S)
            cls = ""
            if mnum:
                num, rest = mnum.group(1), mnum.group(2)
                inner = f'<span class="secnum">{num}.</span>{rest}'
                plain = f"{num}. " + html.unescape(re.sub(r"<[^>]+>", "", rest)).strip()
            if lvl == 2 and (plain == "References" or plain.startswith("Appendix A.")):
                cls = ' class="newpage"'
            hid = f"h{len(self.items) + 1}"
            self.items.append((lvl, hid, plain))
            return f'<h{lvl} id="{hid}"{cls}>{inner}</h{lvl}>'
        return re.sub(r"<h([234])>(.*?)</h\1>", rep, s, flags=re.S)


def render_md(md: str, mdi: MarkdownIt) -> str:
    s = mdi.render(md)
    s = re.sub(r"<hr\s*/?>\n?", "", s)
    # table captions: <p><strong>Table N.</strong> rest</p>
    s = re.sub(r"<p><strong>(Table \d+)\.</strong>\s*(.*?)</p>",
               r'<p class="caption"><span class="lab">\1</span> | \2</p>', s, flags=re.S)
    # figures
    def fig(m: re.Match) -> str:
        src, alt = m.group(1), html.unescape(m.group(2))
        mm = re.match(r"^(Figure \d+)\.\s*(.*)$", alt)
        cap = f"{mm.group(1)} | {html.escape(mm.group(2))}" if mm else html.escape(alt)
        path = (ROOT / "paper" / src).resolve()
        if not path.exists():
            sys.exit(f"missing figure: {path}")
        return (f'<figure><img src="{path.as_uri()}" alt="{html.escape(alt)}">'
                f"<figcaption>{cap}</figcaption></figure>")
    s = re.sub(r'<p><img src="([^"]+)" alt="([^"]*)"\s*/?></p>', fig, s)
    return s


def toc_html(items, pages=None, tail: str = "") -> str:
    rows = ['<section class="toc"><h2>Contents</h2>']
    for lvl, hid, text in items:
        if lvl not in (2, 3):
            continue
        pg = pages.get(hid, "") if pages else "00"
        rows.append(f'<div class="l{lvl}"><a class="t" href="#{hid}">{html.escape(text)}</a>'
                    f'<span class="dots"></span><a class="pg" href="#{hid}">{pg}</a></div>')
    rows.append(tail)
    rows.append("</section>")
    return "\n".join(rows)


def build_html(args, toc_pages=None) -> tuple[str, list]:
    md = (ROOT / args.md).read_text(encoding="utf-8")
    title, status, pre_abs, abstract, body = split_source(md)
    # the author names are printed in their own block, so drop them (or "Anonymous authors.") from the status line
    status_kept = re.sub(r"\s*Anonymous authors\.\s*", " ", status).strip()
    for names in (" and ".join(args.author), ", ".join(args.author)):
        if names and status_kept.startswith(names + "."):
            status_kept = status_kept[len(names) + 1:].strip()
    mdi = MarkdownIt("commonmark", {"html": True}).enable("table")
    eq = [0]
    heads = Headings()
    abs_html = render_md(mark_equations(abstract, eq), mdi)
    status_html = render_md(pre_abs, mdi)
    body_html = heads.process(render_md(mark_equations(body, eq), mdi))
    # References section gets its own class
    body_html = re.sub(r'(<h2 id="h\d+" class="newpage">References</h2>)(.*?)(?=<h2 )',
                       lambda m: m.group(1) + '<div class="refs">' + m.group(2) + "</div>",
                       body_html, flags=re.S)
    parts = [abs_html, status_html, body_html]
    parts = [code_breaks(highlight_placeholders(typeset_symbols(p))) for p in parts]
    affil = html.escape(status_kept)
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>{CSS}</style></head><body>
<h1 class="title">{html.escape(title)}</h1>
<div class="authors">{",&ensp;".join(html.escape(a) for a in args.author)}</div>
<div class="affil">{affil}</div>
<h2 class="abstract-h">Abstract</h2>
<div class="abstract">{parts[0]}</div>
{toc_html(heads.items, toc_pages, parts[1])}
{parts[2]}
</body></html>"""
    return doc, heads.items


def print_pdf(browser: str, html_path: Path, pdf_path: Path, profile: Path) -> None:
    cmd = [browser, "--headless=new", "--disable-gpu", "--no-first-run",
           "--no-pdf-header-footer", "--allow-file-access-from-files",
           f"--user-data-dir={profile}", f"--print-to-pdf={pdf_path}",
           html_path.as_uri()]
    subprocess.run(cmd, check=True, capture_output=True, timeout=300)
    if not pdf_path.exists() or pdf_path.stat().st_size == 0:
        sys.exit("browser produced no PDF")


def toc_pages_from(pdf_path: Path, items) -> dict:
    """Read the contents page's internal links in a rendered PDF to find each heading's page."""
    doc = pymupdf.open(pdf_path)
    dest: dict[str, int] = {}
    for pno in range(min(8, doc.page_count)):
        for ln in doc[pno].get_links():
            name, page = ln.get("nameddest"), ln.get("page", -1)
            if name and page is not None and page >= 0:
                dest[name] = page
    doc.close()
    want = [hid for lvl, hid, _ in items if lvl in (2, 3)]
    missing = [h for h in want if h not in dest]
    if missing:
        sys.exit(f"contents links not resolved for {len(missing)} headings, e.g. {missing[:3]}")
    return {hid: str(dest[hid] + 1) for hid in want}


def finish(pdf_in: Path, pdf_out: Path, items, pages: dict, title: str, author: str) -> int:
    doc = pymupdf.open(pdf_in)
    font = next((f for f in FONT_FILES if Path(f).exists()), None)
    for pno in range(1, doc.page_count):
        page = doc[pno]
        r = page.rect
        txt = str(pno + 1)
        kw = {"fontsize": 9.5}
        if font:
            kw.update(fontname="pala", fontfile=font)
        tl = pymupdf.get_text_length(txt, fontsize=9.5) if not font else \
            pymupdf.Font(fontfile=font).text_length(txt, fontsize=9.5)
        page.insert_text(((r.width - tl) / 2, r.height - 12.5 * 72 / 25.4), txt, **kw)
    toc = []
    for lvl, hid, text in items:
        if hid in pages:
            toc.append([lvl - 1, text, int(pages[hid])])
    doc.set_toc(toc)
    doc.set_metadata({"title": title, "author": author,
                      "subject": "MoA-Causal: inference-time intervention analysis of token-adaptive FFN gating",
                      "creator": "paper/scripts/build_manuscript_pdf.py", "producer": "Chromium + PyMuPDF"})
    doc.save(pdf_out, garbage=3, deflate=True)
    n = doc.page_count
    doc.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="paper/manuscript_final.md")
    ap.add_argument("--out", default="paper/manuscript_final.pdf")
    ap.add_argument("--author", action="append", required=True,
                    help="author name; repeat for each author, in order")
    ap.add_argument("--browser")
    ap.add_argument("--keep-html", help="also write the final HTML to this path")
    args = ap.parse_args()
    browser = find_browser(args.browser)
    tmp = Path(tempfile.mkdtemp(prefix="mspdf_"))
    try:
        html1, items = build_html(args)
        (tmp / "pass1.html").write_text(html1, encoding="utf-8")
        print_pdf(browser, tmp / "pass1.html", tmp / "pass1.pdf", tmp / "profile")
        pages = toc_pages_from(tmp / "pass1.pdf", items)
        html2, items2 = build_html(args, pages)
        assert items2 == items
        (tmp / "pass2.html").write_text(html2, encoding="utf-8")
        print_pdf(browser, tmp / "pass2.html", tmp / "pass2.pdf", tmp / "profile")
        pages2 = toc_pages_from(tmp / "pass2.pdf", items)
        if pages2 != pages:
            sys.exit("TOC page numbers changed between passes")
        if args.keep_html:
            Path(args.keep_html).write_text(html2, encoding="utf-8")
        title = re.sub(r"^# ", "", (ROOT / args.md).read_text(encoding="utf-8").split("\n")[0])
        n = finish(tmp / "pass2.pdf", ROOT / args.out, items, pages, title, "; ".join(args.author))
        print(f"wrote {args.out}: {n} pages, {len(pages)} contents entries")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
