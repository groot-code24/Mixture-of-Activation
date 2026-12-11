"""Pre-release readiness check for circulating the final paper to outside researchers.

Read-only. It inspects the Markdown paper, the industry brief, the built PDF and the
git repository, and writes a Markdown report of what should change before the paper
is sent out. It changes no project file other than the report it is asked to write.

Checks
  A  authorship and disclosure (author lines, contribution and AI statements, contact)
  B  open placeholders in the paper, the brief and the PDF
  C  access for outside readers (remote, referenced paths tracked or not, cited
     commits, licence/README/CITATION files, untracked result arrays)
  D  privacy (local paths and e-mail addresses in the PDF and tracked files; identity
     in git history, counted but not printed)
  E  PDF quality (fonts embedded, image resolution, contents links, metadata)
  F  scientific consistency (frozen hashes; check_manuscript_final.py rerun into a
     temporary directory; over-claim phrases in the PDF text)

Requirements: pymupdf (for the PDF checks). The claim checks are run with the
project interpreter (``--project-python``), because they need torch.

Usage:
  python paper/scripts/prerelease_readiness.py --pdf paper/manuscript_final.pdf \
      --out paper/prerelease_readiness.md [--authors "A" "B"]
"""
from __future__ import annotations

import argparse
import glob
import hashlib
import re
import subprocess
import tempfile
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
MD = ROOT / "paper/manuscript_final.md"
BRIEF = ROOT / "paper/industry_research_brief.md"
FROZEN = {
    "prereg/analysis_plan.md": ("317bdbd9",),
    "prereg/FROZEN.json": ("b4769be3", "86d112e2"),
    "prereg/deviations.md": ("1533c2f8",),
}
PH_KEYS = re.compile(r"(author|to be stated|to be written|bracketed|licen[cs]e|contact|deposit|"
                     r"to complete|to confirm|placeholder|TBD|PENDING)", re.I)
OVERCLAIM = [
    r"\bMoA (is )?(superior|better) than SwiGLU", r"\boutperforms SwiGLU",
    r"\bimproves? (inference )?(efficiency|throughput)", r"\bproves? (a )?causal",
    r"\bindependently reproduced\b", r"\bpeer[- ]reviewed\b(?! )", r"\bstrongly_supported\b",
]
EMAIL = re.compile(r"[\w.+-]+@[\w-]+\.[\w.]+")
LOCAL_PATH = re.compile(r"(?i)\b[a-z]:[\\/]+users[\\/]+[^\\/\s]+|/home/[^/\s]+|/Users/[^/\s]+")

rows: list[tuple[str, str, str, str]] = []  # (id, level, finding, action)


def add(cid: str, level: str, finding: str, action: str = "") -> None:
    rows.append((cid, level, finding, action))


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True,
                          encoding="utf-8", errors="replace").stdout


def section_of(text: str, pos: int) -> str:
    heads = [m for m in re.finditer(r"^(#{2,4}) (.+)$", text, flags=re.M) if m.start() <= pos]
    return heads[-1].group(2).strip() if heads else "(front matter)"


def placeholders(text: str) -> list[tuple[str, str]]:
    out = []
    for m in re.finditer(r"\[[^\[\]]{3,400}\]", text):
        inner = m.group(0)
        if re.match(r"^\[[\d.,\s−\-–e]+\]$", inner):
            continue
        if PH_KEYS.search(inner):
            out.append((section_of(text, m.start()), re.sub(r"\s+", " ", inner)[:110]))
    return out


def expand(span: str) -> list[str]:
    span = re.sub(r"\{[a-z]\}", "<k>", span)
    m = re.search(r"\{([^{}]+)\}", span)
    if not m:
        return [span]
    return [x for alt in m.group(1).split(",")
            for x in expand(span[: m.start()] + alt.strip() + span[m.end():])]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pdf", default="paper/manuscript_final.pdf")
    ap.add_argument("--out", default="paper/prerelease_readiness.md")
    ap.add_argument("--authors", nargs="*", default=[])
    ap.add_argument("--project-python", default=str(ROOT / ".venv/Scripts/python.exe"))
    args = ap.parse_args()

    md = MD.read_text(encoding="utf-8")
    brief = BRIEF.read_text(encoding="utf-8")
    pdf = pymupdf.open(ROOT / args.pdf)
    pdf_text = re.sub(r"\s+", " ", "".join(p.get_text() for p in pdf))
    meta = pdf.metadata
    tracked = set(git("ls-files").splitlines())
    untracked = set(git("ls-files", "--others", "--exclude-standard").splitlines())

    # ---------------- A. authorship and disclosure ----------------
    pdf_authors = [a.strip() for a in (meta.get("author") or "").split(";") if a.strip()]
    add("A1", "INFO", f"PDF title page and metadata list {len(pdf_authors)} author(s): "
        + ", ".join(pdf_authors) + ".")
    for name, txt in (("manuscript_final.md", md), ("industry_research_brief.md", brief)):
        if "Anonymous authors" in txt:
            add("A2", "SHOULD FIX", f"`paper/{name}` still says \"Anonymous authors\", while the PDF "
                "names the authors. The PDF and its source disagree.",
                "Decide one version for circulation: named (update both .md files) or anonymous "
                "(rebuild the PDF with an anonymous author line).")
    for a in pdf_authors:
        hits = [f for f in tracked if f.endswith((".md", ".csv", ".json", ".yaml", ".py"))
                and (ROOT / f).exists() and a.lower() in (ROOT / f).read_text(
                    encoding="utf-8", errors="ignore").lower()]
        if not hits:
            add("A3", "BLOCKER", f"No tracked project file mentions {a} by name, so {a}'s role "
                "cannot be documented from the project record.",
                f"{a} must state their own contribution and approve the full text before it is "
                "sent; the contribution table (§13) must be written by the authors, not inferred.")
    sec13 = md[md.find("## 13."): md.find("## References")]
    n13 = len(placeholders(sec13))
    add("A4", "BLOCKER" if n13 else "OK", f"§13 (author contributions and AI assistance) has {n13} "
        "open placeholders; its table has one 'Human author(s)' column and no per-author rows.",
        "Write a per-author contribution statement (e.g. CRediT roles) for each named author and "
        "the final AI-assistance sentence; have every author sign off.")
    # a statement that exists only as an open placeholder does not count as present
    md_np = re.sub(r"\[[^\[\]]{3,400}\]", lambda m: "" if PH_KEYS.search(m.group(0)) else m.group(0), md)
    if not re.search(r"(?i)correspond", md_np) and not EMAIL.search(md_np):
        add("A5", "SHOULD FIX", "No corresponding author or contact address appears in the paper.",
            "Add a corresponding-author line (name and an address you choose to publish).")
    if not re.search(r"(?i)competing interests|conflicts? of interest", md_np):
        add("A6", "SHOULD FIX", "No competing-interests statement.", "Add one (\"none\" if none).")
    if not re.search(r"(?i)\bfunding\b", md_np):
        add("A7", "SHOULD FIX", "No funding statement.", "Add one (\"no external funding\" if so).")

    # ---------------- B. placeholders ----------------
    for cid, label, txt in (("B1a", "paper (.md)", md), ("B1b", "brief (.md)", brief)):
        ph = placeholders(txt)
        add(cid, "BLOCKER" if ph else "OK", f"{label}: {len(ph)} open placeholders.",
            "Fill or remove each before circulation." if ph else "")
        for sec, t in ph:
            add(cid + ".", "", f"{sec}: {t}")
    ph_pdf = placeholders(pdf_text)
    add("B2", "BLOCKER" if ph_pdf else "OK", f"PDF text: {len(ph_pdf)} open placeholders "
        "(highlighted in yellow in the PDF).")
    for marker in ("[PENDING]", "TODO", "FIXME"):
        n = md.count(marker)
        if n:
            add("B3", "SHOULD FIX", f"Marker {marker!r} occurs {n} time(s) in the paper.")

    # ---------------- C. access for outside readers ----------------
    remotes = git("remote", "-v").strip()
    add("C1", "BLOCKER" if not remotes else "INFO",
        "The repository has no git remote: nothing the paper cites (code, result files, commits) "
        "is reachable by a reader." if not remotes else f"Remotes: {remotes}",
        "Decide how readers get the code and results (public repository, archive with a DOI, or "
        "an on-request statement) and state it in §11 and the Data/Code availability text.")
    spans = set(re.findall(r"`([^`\s]+)`", md))
    pathlike = sorted(s for s in spans if "/" in s and re.search(r"\.\w{1,5}$|/$|\{", s)
                      and not s.startswith(("http", "--")))
    status = {"tracked": [], "untracked": [], "missing": []}
    for s in pathlike:
        for cand in expand(s):
            pat = re.sub(r"<[^>]+>", "*", cand).rstrip("/")
            rel = []
            for base in ("", "paper/"):
                if "*" in pat:
                    rel += [str(Path(m).relative_to(ROOT)).replace("\\", "/")
                            for m in glob.glob(str(ROOT / (base + pat)))]
                elif (ROOT / (base + pat)).exists():
                    rel.append(base + pat)
                if rel:
                    break
            if not rel:
                status["missing"].append(cand)
            elif any(r in tracked or any(t.startswith(r + "/") for t in tracked) for r in rel):
                status["tracked"].append(cand)
            else:
                status["untracked"].append(cand)
    add("C2", "INFO", f"The paper cites {len(pathlike)} repository paths "
        f"({sum(map(len, status.values()))} after expanding brace lists): "
        f"{len(status['tracked'])} tracked, {len(status['untracked'])} untracked, "
        f"{len(status['missing'])} not found.")
    exp = [x for x in status["untracked"] if x.startswith("data/") or x.endswith((".npy", ".pt"))]
    pend = [x for x in status["untracked"] if x not in exp]
    if pend:
        add("C2a", "SHOULD FIX", "Cited files not yet committed (awaiting the pending commits): "
            + ", ".join(f"`{x}`" for x in pend), "Commit them before circulation.")
    if exp:
        add("C2c", "INFO", "Cited but deliberately not in git (dataset or per-token arrays): "
            + ", ".join(f"`{x}`" for x in exp),
            "Covered by the artifact-deposit decision (C6); the paper already says which files "
            "are not in the repository.")
    if status["missing"]:
        add("C2b", "SHOULD FIX", "Cited but not found on disk: "
            + ", ".join(f"`{x}`" for x in status["missing"]),
            "Correct the path or mark it as a pattern.")
    commits = sorted(set(re.findall(r"`([0-9a-f]{7,12})`", md)))
    bad = [c for c in commits if subprocess.run(["git", "cat-file", "-e", c + "^{commit}"],
                                                cwd=ROOT, capture_output=True).returncode]
    add("C3", "SHOULD FIX" if bad else "OK", f"Commit ids cited in the paper: {len(commits)}; "
        f"not found in this repository: {', '.join(bad) or 'none'}.")
    own = [f for f in ("paper/manuscript_final.md", args.pdf) if f in untracked]
    if own:
        add("C4", "BLOCKER", "The paper itself is not committed: " + ", ".join(f"`{f}`" for f in own)
            + ". The circulated PDF therefore has no commit id a reader could match to the code.",
            "Commit the paper, then rebuild the PDF and print the commit id (or a release tag) on "
            "the title page; circulate only that build.")
    for fname, what in (("LICENSE", "software licence"), ("README.md", "top-level README"),
                        ("CITATION.cff", "citation file")):
        if not (ROOT / fname).exists() and not list(ROOT.glob(fname.split(".")[0] + ".*")):
            add("C5", "SHOULD FIX" if fname != "CITATION.cff" else "NICE TO HAVE",
                f"No `{fname}` at the repository root ({what}).",
                "An author decision (open placeholder); add the file once decided." if fname == "LICENSE"
                else "Add a short README (what the project is, how to verify, where the paper is)."
                if fname == "README.md" else "Add once authors, title and licence are final.")
    big = 0
    nfiles = 0
    for f in untracked:
        if f.startswith("results/") and f.endswith((".npy", ".pt", ".npz")):
            nfiles += 1
            big += (ROOT / f).stat().st_size if (ROOT / f).exists() else 0
    add("C6", "INFO", f"{nfiles} untracked per-token result arrays under `results/` "
        f"({big / 2**20:.0f} MiB) back the reported statistics but are not in the repository.",
        "Artifact deposit is an open author decision; the paper must say what is and is not "
        "available.")

    # ---------------- D. privacy ----------------
    pdf_priv = LOCAL_PATH.findall(pdf_text) + EMAIL.findall(pdf_text) + \
        [v for v in meta.values() if v and LOCAL_PATH.search(str(v))]
    add("D1", "SHOULD FIX" if pdf_priv else "OK", f"Local user paths or e-mail addresses in the "
        f"PDF text or metadata: {len(pdf_priv)}.")
    files_with_paths = []
    for f in sorted(tracked):
        p = ROOT / f
        if p.suffix.lower() in (".md", ".csv", ".json", ".txt", ".yaml", ".yml", ".py", ".log") \
                and p.exists() and p.stat().st_size < 5_000_000:
            if LOCAL_PATH.search(p.read_text(encoding="utf-8", errors="ignore")):
                files_with_paths.append(f)
    add("D2", "SHOULD FIX" if files_with_paths else "OK",
        f"{len(files_with_paths)} tracked text files contain an absolute local home-directory "
        "path (it includes the Windows user name).",
        "Before publishing the repository, replace these with relative paths or a placeholder, "
        "or accept that the account name becomes public.")
    for f in files_with_paths[:40]:
        add("D2.", "", f"`{f}`")
    emails = {e for e in git("log", "--format=%ae%n%ce").split() if e}
    add("D3", "SHOULD FIX" if emails else "OK",
        f"git history records {len(emails)} distinct author/committer e-mail address(es) "
        "(not printed here). Publishing the repository publishes them and the account name.",
        "Decide whether that is acceptable; for double-blind review, share an anonymised copy "
        "instead of the repository.")

    # ---------------- E. PDF quality ----------------
    fonts = {f[3]: f for p in pdf for f in p.get_fonts(full=True)}
    not_emb = [n for n, f in fonts.items() if f[1] in ("n/a", "") ]
    add("E1", "OK" if not not_emb else "SHOULD FIX",
        f"{len(fonts)} fonts used; not embedded: {', '.join(not_emb) or 'none'}.")
    low = []
    for pno, page in enumerate(pdf):
        for img in page.get_images(full=True):
            xref, w = img[0], img[2]
            for r in page.get_image_rects(xref):
                dpi = w / (r.width / 72) if r.width else 0
                if dpi < 150:
                    low.append(f"p{pno + 1}: {dpi:.0f} dpi")
    add("E2", "SHOULD FIX" if low else "OK", f"Figures below 150 dpi as placed: "
        f"{', '.join(low) or 'none'}.")
    toc = pdf.get_toc()
    add("E3", "OK", f"{pdf.page_count} pages; {len(toc)} bookmarks; title metadata "
        f"{'set' if meta.get('title') else 'missing'}.")
    ext_links = sum(1 for p in pdf for ln in p.get_links() if ln.get("kind") == pymupdf.LINK_URI)
    n_refs = len(re.findall(r"^- ", md[md.find("## References"): md.find("## Appendix A")], flags=re.M))
    add("E4", "NICE TO HAVE", f"{n_refs} references; {ext_links} clickable external links in the "
        "PDF. DOIs and arXiv ids are plain text.",
        "Optionally make DOIs/arXiv ids clickable.")
    add("E5", "INFO", f"Length: {pdf.page_count} pages, about {len(re.findall(r'[A-Za-z]+', md)):,} "
        "words. The 4-page industry brief exists for non-specialist readers.",
        "Send the brief with the paper, or a short cover note pointing to §3, §7.1 and §8.")

    # ---------------- F. scientific consistency ----------------
    for f, ok in FROZEN.items():
        h = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()[:8]
        add("F1", "OK" if h in ok else "BLOCKER", f"`{f}` sha256 {h}… "
            f"({'unchanged' if h in ok else 'CHANGED'}).")
    with tempfile.TemporaryDirectory() as td:
        r = subprocess.run([args.project_python, "paper/scripts/check_manuscript_final.py",
                            "--claims", str(Path(td) / "c.csv"), "--out", str(Path(td) / "r.md")],
                           cwd=ROOT, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=900)
        rep = (Path(td) / "c.csv").read_text(encoding="utf-8") if (Path(td) / "c.csv").exists() else ""
    st = re.findall(r",(PASS|FAIL|OPEN|SUPERSEDED)[^,\n]*$", rep, flags=re.M)
    counts = {k: st.count(k) for k in ("PASS", "FAIL", "OPEN", "SUPERSEDED")}
    add("F2", "OK" if r.returncode == 0 and counts["FAIL"] == 0 and st else "BLOCKER",
        f"check_manuscript_final.py rerun (into a temporary directory): {counts} "
        f"(exit {r.returncode}).")
    neg = re.compile(r"(?i)\b(not|no|never|nor|without|cannot|does not|do not)\b")
    hits = []
    for pat in OVERCLAIM:
        for m in re.finditer(pat, pdf_text, flags=re.I):
            ctx = pdf_text[max(0, m.start() - 60): m.start()]
            if not neg.search(ctx):
                hits.append(pdf_text[max(0, m.start() - 40): m.end() + 20])
    add("F3", "SHOULD FIX" if hits else "OK", "Over-claim phrases in the PDF text outside a "
        f"negation: {len(hits)}" + (": " + " | ".join(hits) if hits else "."))

    # ---------------- report ----------------
    order = {"BLOCKER": 0, "SHOULD FIX": 1, "NICE TO HAVE": 2, "INFO": 3, "OK": 4, "": 5}
    summ = {k: sum(1 for r_ in rows if r_[1] == k) for k in ("BLOCKER", "SHOULD FIX", "NICE TO HAVE", "OK")}
    out = ["# Pre-release readiness: final paper", "",
           "Generated by `paper/scripts/prerelease_readiness.py` (read-only). It lists what to change "
           "before the paper goes to outside researchers. It does not judge the science; the claim "
           "checks are rerun from `check_manuscript_final.py`.", "",
           "| Level | Count |", "|---|---|"] + [f"| {k} | {v} |" for k, v in summ.items()] + [""]
    for lvl in ("BLOCKER", "SHOULD FIX", "NICE TO HAVE", "INFO", "OK"):
        sel = [r_ for r_ in rows if r_[1] == lvl]
        if not sel:
            continue
        out += [f"## {lvl}", ""]
        for cid, _, finding, action in sel:
            show = action and lvl != "OK"
            out.append(f"- **{cid}.** {finding}" + (f"  \n  *Action:* {action}" if show else ""))
            for sub in [r_ for r_ in rows if r_[0] == cid + "."]:
                out.append(f"  - {sub[2]}")
        out.append("")
    (ROOT / args.out).write_text("\n".join(out), encoding="utf-8", newline="\n")
    print(f"wrote {args.out}: " + ", ".join(f"{k} {v}" for k, v in summ.items()))


if __name__ == "__main__":
    main()
