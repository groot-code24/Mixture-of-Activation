"""Build paper/MOA_Causal_Research_Brief.pdf from paper/MOA_Causal_Research_Brief.md.

Reuses the typography and rendering helpers of build_manuscript_pdf.py (A4, Palatino, booktabs-style tables,
"Table N |" and "Figure N |" captions) with a compact layout for a short brief: no contents page, page numbers on
every page, the reserved link placeholders highlighted, equation (1) set in MathML, Table 2 grouped
by evidential status, and external links kept clickable.

Usage (from the repository root; needs markdown-it-py, pymupdf and Chrome or Edge):

    python paper/scripts/build_research_brief_pdf.py --author "Mani Pal" --author "Kiran Pandey"

Author names are passed on the command line; this script holds none.
"""
from __future__ import annotations

import argparse
import html
import re
import shutil
import sys
import tempfile
from pathlib import Path

import pymupdf
from markdown_it import MarkdownIt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import build_manuscript_pdf as base  # noqa: E402

ROOT = base.ROOT

BRIEF_CSS = base.CSS + r"""
@page { size: A4; margin: 17mm 19mm 19mm 19mm; }
html { font-size: 9.9pt; }
body { line-height: 1.33; }
p { margin: 0 0 0.45em 0; }
h1.title { font-size: 15.5pt; margin: 0 6mm 4mm 6mm; }
.authors { font-size: 11pt; margin: 0 0 1mm 0; }
.affil { margin: 0 0 4mm 0; }
blockquote { margin: 0 0 3mm 0; font-size: 8.4pt; }
h2 { font-size: 12pt; margin: 4.5mm 0 2mm 0; border-bottom: 0.6px solid #8c96a8; padding-bottom: 1mm; }
table { font-size: 7.9pt; margin: 1mm 0 3.5mm 0; }
th, td { padding: 1.8px 4px; }
.caption { font-size: 8.9pt; margin: 2mm 0 1mm 0; }
figure { margin: 2mm 0 3mm 0; }
figure img { max-height: 70mm; max-width: 100%; }
figcaption { font-size: 8.9pt; margin-top: 1mm; }
.eq { margin: 1.5mm 0 2mm 0; }
ul { margin: 0.1em 0 0.45em 0; }
li { margin: 0.08em 0; }
h1.title { text-wrap: balance; }
.ph { display: inline-block; line-height: 1.12; padding: 0.5px 2px 0 2px; text-indent: 0; }
a.url { color: #1f3f8f; text-decoration: none; border-bottom: 0.5px solid #9aa8cc; overflow-wrap: anywhere; }
blockquote p:last-child { margin-bottom: 0.25em; }
/* Table 2: expected vs observed, grouped by evidential status */
table.t-eo { font-size: 8.05pt; line-height: 1.27; table-layout: fixed; }
table.t-eo th:nth-child(1) { width: 28%; } table.t-eo th:nth-child(2) { width: 21%; }
table.t-eo th:nth-child(3) { width: 27%; } table.t-eo th:nth-child(4) { width: 24%; }
table.t-eo td { padding: 2.3px 5px 2.5px 5px; border-bottom: 0.4px solid #d3d8e2; hyphens: manual; }
table.t-eo td:first-child { padding-left: 2px; }
table.t-eo tr.grp td { background: #eef1f6; font-weight: bold; font-size: 8pt; letter-spacing: 0.01em;
                       padding: 2.4px 5px 2.4px 4px; border-top: 0.6px solid #8c96a8;
                       border-bottom: 0.6px solid #8c96a8; color: #1d2a44; }
table.t-eo tr.grp + tr td { padding-top: 3.2px; }
/* numeric tables: tabular figures */
td, th { font-variant-numeric: tabular-nums; }
/* displayed formula set in MathML */
.eq .body.mml { font-style: normal; }
math { font-family: "Cambria Math", "STIX Two Math", math; font-size: 1.12em; }
"""

RESERVED = re.compile(r"\[(FULL_PAPER_LINK_TO_BE_ADDED|REPOSITORY_LINK_TO_BE_ADDED)\]")

# Equation (1) in MathML; the Markdown keeps the plain-Unicode form, which is what this replaces.
EQ1_TEXT = "FFN(a) = W₃ [ (Σₖ ρₖ(a) φₖ(y)) ⊙ (Σₖ πₖ(a) φₖ(z)) ],"


def _branch(gate: str, arg: str) -> str:
    return ("<mrow><mo>(</mo><munder><mo>&#x2211;</mo><mi>k</mi></munder>"
            f"<msub><mi>{gate}</mi><mi>k</mi></msub><mo stretchy='false'>(</mo><mi>a</mi><mo stretchy='false'>)</mo>"
            f"<mspace width='0.12em'/><msub><mi>&#x3C6;</mi><mi>k</mi></msub><mo stretchy='false'>(</mo><mi>{arg}</mi><mo stretchy='false'>)</mo>"
            "<mo>)</mo></mrow>")


EQ1_MATHML = ("<math display='block'><mrow><mi>FFN</mi><mo stretchy='false'>(</mo><mi>a</mi><mo stretchy='false'>)</mo><mo>=</mo>"
              "<msub><mi>W</mi><mn>3</mn></msub><mspace width='0.1em'/><mrow><mo>[</mo>"
              + _branch("&#x3C1;", "y") + "<mo>&#x2299;</mo>" + _branch("&#x3C0;", "z")
              + "<mo>]</mo></mrow><mo>,</mo></mrow></math>")

GROUP_ROW = re.compile(r"<tr>\s*<td>([^<]+)</td>\s*<td></td>\s*<td></td>\s*<td></td>\s*</tr>")


def refine(body: str) -> str:
    """Brief-specific typography: MathML equation, grouped Table 2, styled links."""
    eq = f'<span class="body">{html.escape(EQ1_TEXT)}</span>'
    assert eq in body, "equation (1) not found"
    body = body.replace(eq, f'<span class="body mml">{EQ1_MATHML}</span>')
    body, n = re.subn(r'(<p class="caption"><span class="lab">Table 2</span>.*?</p>\s*)<table>',
                      r'\1<table class="t-eo">', body, count=1, flags=re.S)
    assert n == 1, "Table 2 not found"
    body = GROUP_ROW.sub(lambda m: f'<tr class="grp"><td colspan="4">{m.group(1)}</td></tr>', body)
    body = re.sub(r'<a href="(https?://[^"]+)">', r'<a class="url" href="\1">', body)
    return body


def nowrap_compounds(t: str) -> str:
    return re.sub(r"(\w+(?:-\w+)+)", r'<span style="white-space: nowrap">\1</span>', t)


def build_html(md_path: Path, authors: list[str]) -> tuple[str, list, str]:
    md = md_path.read_text(encoding="utf-8")
    lines = md.split("\n")
    assert lines[0].startswith("# "), "first line must be the title"
    title = lines[0][2:].strip()
    i = 1
    while not lines[i].strip():
        i += 1
    status = lines[i].strip().strip("*").strip()
    body_md = "\n".join(lines[i + 1:])
    mdi = MarkdownIt("commonmark", {"html": True}).enable("table")
    heads = base.Headings()
    body = heads.process(base.render_md(base.mark_equations(body_md, [0]), mdi))
    body = base.code_breaks(base.typeset_symbols(body))
    body = RESERVED.sub(lambda m: f'<span class="ph">[{m.group(1)}]</span>', body)
    body = refine(body)
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8">
<title>{html.escape(title)}</title><style>{BRIEF_CSS}</style></head><body>
<h1 class="title">{nowrap_compounds(html.escape(title))}</h1>
<div class="authors">{",&ensp;".join(html.escape(a) for a in authors)}</div>
<div class="affil">{html.escape(status)}</div>
{body}
</body></html>"""
    return doc, heads.items, title


def finish(pdf_in: Path, pdf_out: Path, items, title: str, author: str) -> int:
    doc = pymupdf.open(pdf_in)
    font = next((f for f in base.FONT_FILES if Path(f).exists()), None)
    n = doc.page_count
    for pno in range(n):
        page = doc[pno]
        r = page.rect
        txt = f"{pno + 1} / {n}"
        kw = {"fontsize": 9}
        if font:
            kw.update(fontname="pala", fontfile=font)
            tl = pymupdf.Font(fontfile=font).text_length(txt, fontsize=9)
        else:
            tl = pymupdf.get_text_length(txt, fontsize=9)
        page.insert_text(((r.width - tl) / 2, r.height - 10 * 72 / 25.4), txt, **kw)
    # bookmarks: the first page whose text contains each section heading
    toc = []
    texts = [doc[p].get_text() for p in range(n)]
    for lvl, _hid, text in items:
        if lvl != 2:
            continue
        key = re.sub(r"^\d+\.\s*", "", text)[:40]
        pg = next((p + 1 for p in range(n) if key in texts[p].replace("\n", " ")), 1)
        toc.append([1, text, pg])
    doc.set_toc(toc)
    doc.set_metadata({"title": title + " (research brief)", "author": author,
                      "subject": "MoA-Causal research brief",
                      "creator": "paper/scripts/build_research_brief_pdf.py", "producer": "Chromium + PyMuPDF"})
    doc.save(pdf_out, garbage=3, deflate=True)
    doc.close()
    return n


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--md", default="paper/MOA_Causal_Research_Brief.md")
    ap.add_argument("--out", default="paper/MOA_Causal_Research_Brief.pdf")
    ap.add_argument("--author", action="append", required=True,
                    help="author name; repeat for each author, in order")
    ap.add_argument("--browser")
    ap.add_argument("--keep-html")
    args = ap.parse_args()
    browser = base.find_browser(args.browser)
    tmp = Path(tempfile.mkdtemp(prefix="briefpdf_"))
    try:
        doc, items, title = build_html(ROOT / args.md, args.author)
        (tmp / "brief.html").write_text(doc, encoding="utf-8")
        if args.keep_html:
            Path(args.keep_html).write_text(doc, encoding="utf-8")
        base.print_pdf(browser, tmp / "brief.html", tmp / "brief.pdf", tmp / "profile")
        n = finish(tmp / "brief.pdf", ROOT / args.out, items, title, "; ".join(args.author))
        print(f"wrote {args.out}: {n} pages")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
