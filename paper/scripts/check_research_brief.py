"""Validate paper/MOA_Causal_Research_Brief.md and its PDF; write reports/RESEARCH_BRIEF_VALIDATION.md.

Read-only for every input. Checks:
  A. every number in the brief appears in the final manuscript (paper/manuscript_final.md);
  B. the key numbers are recomputed from the result files, at the precision the brief reports;
  C. required statements (status, verdict, interval scope, deviations, limitations) are present and
     forbidden over-claims are absent outside a negation;
  D. only the reserved full-paper placeholder is open, and the repository link supplied by the authors is the
     configured git remote;
  E. the PDF: 3-5 pages, fonts embedded, page numbers, text identical in content to the Markdown,
     no text outside the page, figures at adequate resolution, the repository link as the only external link;
  F. the frozen preregistration files are unchanged;
  G. every result number in the brief is in the claim-to-source matrix (paper/manuscript_final_claims.csv);
     the few design constants and bibliographic numbers that are not are listed with their reason;
  H. the licence statement matches LICENSE.md and the cited source-paper versions match the manuscript.

Usage (from the repository root; needs pymupdf):
    python paper/scripts/check_research_brief.py
Exit status 1 if any check fails.
"""
from __future__ import annotations

import collections
import csv
import hashlib
import json
import re
import statistics
import subprocess
import sys
from pathlib import Path

import pymupdf

ROOT = Path(__file__).resolve().parents[2]
BRIEF = ROOT / "paper/MOA_Causal_Research_Brief.md"
PDF = ROOT / "paper/MOA_Causal_Research_Brief.pdf"
MS = ROOT / "paper/manuscript_final.md"
OUT = ROOT / "reports/RESEARCH_BRIEF_VALIDATION.md"
R = ROOT / "results"
RESERVED = {"[FULL_PAPER_LINK_TO_BE_ADDED]"}  # the repository link was supplied by the authors on 2026-12-12
REPO_URL = "https://github.com/groot-code24/Mixture-of-Activation"
FORMER_REPO_URL = "https://github.com/groot-code24/Mixture-of-Adaptation"  # renamed by the authors; GitHub redirects
CLAIMS = ROOT / "paper/manuscript_final_claims.csv"

HEADER = (Path(__file__).resolve().parent / "research_brief_validation_header.txt").read_text(encoding="utf-8")
ROWS: list[tuple[str, str, bool, str]] = []  # group, check, ok, detail


def add(group: str, check: str, ok: bool, detail: str = "") -> None:
    ROWS.append((group, check, bool(ok), detail))


def flat(s: str) -> str:
    return " ".join(s.split())


brief = BRIEF.read_text(encoding="utf-8")
ms = MS.read_text(encoding="utf-8")
BF, MF = flat(brief), flat(ms)


def has(s: str) -> bool:
    return flat(s) in BF


# ------------------------------------------------------------------ A. numbers vs manuscript
NUM = re.compile(r"(?<![\w.])[−\-+]?\d+(?:,\d{3})*(?:\.\d+)?(?:e-\d+)?%?")
OWN = {"12 December 2026": "date of this brief", "2026": "year"}
NOURL = re.sub(r"<https?://[^>]+>", "", re.sub(r"`[^`]*`", "", brief))
nums = collections.Counter(m.group(0).lstrip("+") for m in NUM.finditer(NOURL))
missing = []
for n in sorted(nums):
    core = n.replace("−", "-")
    variants = {n, core, core.replace("-", "−"), n.rstrip("%")}
    if not any(v in ms for v in variants):
        missing.append(n)
own_ok = [m for m in missing if m in ("12",)]
missing = [m for m in missing if m not in ("12",)]
add("A", f"{len(nums)} distinct numbers in the brief; each appears in the final manuscript", not missing,
    "not found: " + ", ".join(missing) if missing else
    "'12' (brief date, 12 December 2026) is the brief's own date" if own_ok else "")

# ------------------------------------------------------------------ B. recompute from result files
prim = json.load(open(R / "qa/aggregate_test/primary.json", encoding="utf-8"))["per_seed"]
for s in prim:
    k = s["run"][-1]
    m, lo, hi = f"{s['mean']:.5f}", f"{s['ci_low']:.5f}", f"{s['ci_high']:.5f}"
    add("B", f"PE-A seed {k}: {m} [{lo}, {hi}] (primary.json)",
        has(f"| {k} | {m} | [{lo}, {hi}] |"))
    add("B", f"PE-A seed {k}: raw p = 1/10,001, Holm p = 3/10,001 (primary.json)",
        abs(s["p_signflip"] - 1 / 10001) < 1e-12 and abs(s["p_holm"] - 3 / 10001) < 1e-12
        and has(f"| 1/10,001 | 3/10,001 |"))
    add("B", f"PE-A seed {k}: not TOST-equivalent, exceeds SESOI", not s["tost_equivalent"] and s["exceeds_sesoi"])
means = [s["mean"] for s in prim]
sd = statistics.stdev(means)
hw = [(s["ci_high"] - s["ci_low"]) / 2 for s in prim]
add("B", f"seed SD of PE-A {sd:.3f}; ratio to half-widths {sd / max(hw):.1f}–{sd / min(hw):.1f} ('about ten times')",
    f"{sd:.3f}" == "0.025" and 8 <= sd / max(hw) and sd / min(hw) <= 12 and has("(0.025)"))
add("B", "across-seed range 0.122 to 0.168", has("0.122 to 0.168") and
    f"{min(means):.3f}" == "0.122" and f"{max(means):.3f}" == "0.168")

sec = {(r["run"], r["test"]): r for r in csv.DictReader(open(R / "qa/aggregate_test/secondary.csv", encoding="utf-8"))}
s1 = [float(sec[(f"moa_s{k}", "S1_token_table_dNLL")]["mean"]) for k in (1, 2, 3)]
rat = [float(sec[(f"moa_s{k}", "S1_ratio_tokentable_over_optconst")]["mean"]) for k in (1, 2, 3)]
add("B", f"S1 residual {min(s1):.3f}–{max(s1):.3f} nats; share {min(rat):.0%}–{max(rat):.0%}; recovery "
    f"{1 - max(rat):.0%}–{1 - min(rat):.0%} (secondary.csv)",
    f"{min(s1):.3f}–{max(s1):.3f}" == "0.016–0.017" and round(min(rat) * 100) == 10 and round(max(rat) * 100) == 13
    and round((1 - max(rat)) * 100) == 87 and round((1 - min(rat)) * 100) == 90
    and has("0.016–0.017 nats (10–13% of PE-A)") and has("recovery 87–90%"))
for test, lab in (("S2_gain_minus_comp", "S2"), ("S3_token_matched_shuffle_dNLL_avg5", "S3")):
    v = [f"{float(sec[(f'moa_s{k}', test)]['mean']):.5f}" for k in (1, 2, 3)]
    ph = [float(sec[(f"moa_s{k}", test)]["p_holm"]) for k in (1, 2, 3)]
    add("B", f"{lab}: {', '.join(v)}; Holm p 3/10,001 in each seed (secondary.csv)",
        has(", ".join(v)) and all(abs(p - 3 / 10001) < 1e-12 for p in ph))

summ = {k: {r["condition"]: r for r in csv.DictReader(open(R / f"qa/moa_s{k}/test/summary.csv", encoding="utf-8"))}
        for k in (1, 2, 3)}
ratios = [float(summ[k]["E1d_optimal_const"]["mean"]) / float(summ[k]["E1b_layer_mean"]["mean"]) for k in (1, 2, 3)]
add("B", f"E1b → E1d ratios {min(ratios):.2f}–{max(ratios):.2f} (summary.csv)",
    f"{min(ratios):.2f}–{max(ratios):.2f}" == "0.49–0.56" and has("ratios 0.49–0.56"))

ea = list(csv.DictReader(open(R / "qa/aggregate_test/exploratory_all.csv", encoding="utf-8")))
qs = [float(r["q_bh_global"]) for r in ea if r.get("q_bh_global") not in (None, "", "nan")]
nd = sum(q < 0.05 for q in qs)
add("B", f"exploratory BH family: {nd} of {len(qs)} discoveries (exploratory_all.csv)",
    nd == 551 and len(qs) == 630 and has("551 of 630 discoveries"))

d1s = json.load(open(R / "phase6_stage3/out/d1_summary.json", encoding="utf-8"))
add("B", f"D1 mask: {d1s['excluded_targets']:,} of {d1s['scored_targets']:,} targets "
    f"({d1s['frac_excluded']:.2%}) (d1_summary.json)",
    d1s["excluded_targets"] == 22102 and d1s["scored_targets"] == 321536 and f"{d1s['frac_excluded']:.2%}" == "6.87%"
    and has("22,102 of 321,536, 6.87%"))
d1 = [r for r in csv.DictReader(open(R / "phase6_stage3/out/d1_independent.csv", encoding="utf-8"))
      if r["condition"] == "E1d_optimal_const"]
mx = max(abs(float(r["diff_clean_minus_all"])) for r in d1)
add("B", f"D1: max |PE-A change| {mx:.5f} ≤ 0.0005 and every Δ interval contains 0 (d1_independent.csv)",
    mx <= 0.0005 and all(float(r["diff_ci_low"]) <= 0 <= float(r["diff_ci_high"]) for r in d1)
    and has("at most 0.0005 nats"))

pil = {(r["split"], r["arm"]): r for r in csv.DictReader(open(R / "qb/pilot_losses.csv", encoding="utf-8"))}
want = {"la_s1": "+0.03993", "swiglu_s1": "−0.07221", "gain_s1": "−0.00132", "comp_s1": "+0.00903"}
for arm, txt in want.items():
    d = float(pil[("test", arm)]["diff_vs_moa"])
    add("B", f"Q-B test Δ {arm} = {d:+.5f} (pilot_losses.csv)", f"{d:+.5f}".replace("-", "−") == txt and has(txt))
g = pil[("test", "gain_s1")]
add("B", "Q-B gain_s1 test interval includes 0",
    float(g["ci95_window_low"]) <= 0 <= float(g["ci95_window_high"]) and has("−0.00132 (interval includes 0)"))
add("B", "P1: swiglu below moa on dev and test",
    float(pil[("dev", "swiglu_s1")]["diff_vs_moa"]) < 0 and float(pil[("test", "swiglu_s1")]["diff_vs_moa"]) < 0)

rep = {(r["split"], r["arm"]): r for r in
       csv.DictReader(open(R / "qb_swiglu_rep/rep_losses_devtest.csv", encoding="utf-8"))}
ds = []
for k in (1, 2, 3):
    r = pil[("test", "swiglu_s1")] if k == 1 else rep[("test", f"swiglu_s{k}")]
    d, lo, hi = float(r["diff_vs_moa"]), float(r["ci95_window_low"]), float(r["ci95_window_high"])
    ds.append(d)
    f = lambda x: f"{x:.4f}".replace("-", "−")
    add("B", f"SwiGLU − MoA seed {k}: {f(d)} [{f(lo)}, {f(hi)}], interval excludes 0",
        hi < 0 and has(f"| {f(d)} | [{f(lo)}, {f(hi)}] |"))
mean = sum(ds) / 3
add("B", f"replication mean {mean:.4f}".replace("-", "−"), f"{mean:.4f}" == "-0.0766" and has("(mean −0.0766)"))

pm = json.load(open(R / "runs/moa_s1/manifest.json", encoding="utf-8"))["n_params"]
ps = json.load(open(R / "runs/swiglu_s1/manifest.json", encoding="utf-8"))["n_params"]
add("B", f"parameters: moa {pm:,}; swiglu {pm - ps:,} fewer (run manifests)",
    pm == 3353280 and pm - ps == 9216 and has("3,353,280") and has("9,216 fewer"))
la = float(pil[("test", "la_s1")]["diff_vs_moa"])
add("B", f"seed-1 dependence/benefit ratio 0.16801 / {la:.3f} = {means[0] / la:.1f} ('about four times')",
    3.5 <= means[0] / la <= 4.5 and has("about four times"))

rd = list(csv.DictReader(open(R / "qa/aggregate_test/routing_descriptives.csv", encoding="utf-8")))
r2 = [float(r["r2_token_table"]) for r in rd if r["layer"] == "0"]
add("B", f"layer-0 token-table R² {min(r2):.0%}–{max(r2):.0%} (routing_descriptives.csv)",
    round(min(r2) * 100) == 97 and round(max(r2) * 100) == 98 and has("97–98%"))

# ------------------------------------------------------------------ C. statements
REQUIRED = [
    "Preprint; not submitted and not peer reviewed", "verdict is **Supported**", "Mani Pal", "Kiran Pandey",
    "evaluation-window uncertainty", "**not** variation across training seeds",
    "SwiGLU had lower test NLL than MoA in each of three paired training seeds at this scale",
    "exploratory, post hoc", "Not tested", "not external peer review",
    "have not been re-executed by another party", "not what gating contributes during training",
    "We make no efficiency or throughput claim", "does not show that MoA is worse than SwiGLU in general",
    "D1–D4", "D5", "D6", "D7", "60 articles", "Three MoA seeds",
    "**Disclosures.**", "trained model checkpoints are not public", "no artifact has an archival deposit",
]
for s in REQUIRED:
    add("C", f"required statement present: '{s}'", has(s))
FORBIDDEN = [r"outperform", r"superior", r"\bbeats?\b", r"state[- ]of[- ]the[- ]art", r"breakthrough",
             r"strongly[_ ]supported", r"independently reproduced", r"\bfaster\b", r"\bspeed-?up\b",
             r"peer[- ]reviewed", r"\bproves?\b", r"efficien"]
NEG = re.compile(r"\b(not|no|never|nor|did not|does not|without|neither)\b", re.I)
for pat in FORBIDDEN:
    bad = [m for m in re.finditer(pat, BF, re.I) if not NEG.search(BF[max(0, m.start() - 70): m.start()])
           and not BF[max(0, m.start() - 20): m.start()].rstrip().endswith("Does MoA")]
    add("C", f"no unqualified '{pat}'", not bad,
        "; ".join(BF[max(0, m.start() - 50): m.end() + 20] for m in bad[:3]))
add("C", "confirmatory label used only for PE-A",
    len(re.findall(r"\(Confirmatory\)", brief)) == 1 and "PE-A is confirmatory" in BF)
add("C", "no new references beyond those in the manuscript",
    all(flat(x) in MF and flat(x) in BF for x in ("Li, M., & Janson, L. (2024). Optimal ablation for interpretability. NeurIPS 2024, "
                                "109233–109282.",
                                "Wang, M., Wang, J., Xia, Y., Shen, K., & Zhong, S. (2026). More expressive "
                                "feedforward layers: Part I. Token-adaptive mixing of activations. arXiv:2605.26647")))
add("C", "no DOI, venue, affiliation, funding or contact invented",
    not re.search(r"(?i)doi:|university|institute|funded by|@\w+\.\w+", brief))

# ------------------------------------------------------------------ D. placeholders
ph = set(re.findall(r"\[[A-Z_]{6,}\]", brief))
other = re.findall(r"\[[^\]\d][^\]]*(?:to be|TBD|TODO|author)[^\]]*\]", brief, re.I)
add("D", "only the reserved full-paper placeholder is open (Markdown)", ph == RESERVED and not other,
    f"found {sorted(ph)}; other: {other}")
add("D", "repository placeholder replaced by the supplied link (twice: header box and §5)",
    "[REPOSITORY_LINK_TO_BE_ADDED]" not in brief and brief.count(f"<{REPO_URL}>") == 2)
try:
    origin = subprocess.run(["git", "-C", str(ROOT), "remote", "get-url", "origin"], capture_output=True,
                            text=True, check=True).stdout.strip()
except Exception as exc:  # noqa: BLE001
    origin = f"unavailable ({exc})"
o = origin.removesuffix(".git")
add("D", "repository link equals the configured git remote `origin` (offline check; the former name is accepted "
    "because GitHub redirects it)", o in (REPO_URL, FORMER_REPO_URL),
    origin + ("" if o == REPO_URL else " (former name: update with `git remote set-url origin " + REPO_URL + ".git`)"))

# ------------------------------------------------------------------ E. PDF
doc = pymupdf.open(PDF)
n = doc.page_count
add("E", f"PDF opens; {n} pages (3–5 required)", 3 <= n <= 5)
fonts = {f[3]: f[1] for p in doc for f in p.get_fonts(full=True)}
unemb = [name for p in doc for f in p.get_fonts(full=True) if f[1] in ("n/a", "") for name in [f[3]]]
add("E", f"{len(fonts)} fonts, all embedded", not unemb, ", ".join(unemb))
pt_raw = [p.get_text().replace("\xa0", " ") for p in doc]
nums_ok = all(re.search(rf"(^|\n){i + 1} / {n}\s*$", pt_raw[i].strip() + "\n", re.M) or f"{i + 1} / {n}" in pt_raw[i]
              for i in range(n))
add("E", f"page numbers '1 / {n}' … '{n} / {n}' on every page", nums_ok)
pt = re.sub(r"-\n", "-", " ".join(pt_raw))
src = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", brief)
wa = collections.Counter(re.findall(r"[A-Za-z]{4,}", src))
wb = collections.Counter(re.findall(r"[A-Za-z]{4,}", pt))
short_w = {k: (v, wb[k]) for k, v in wa.items() if wb[k] < v}
na = collections.Counter(re.findall(r"\d[\d,.]*\d|\d", src))
nb = collections.Counter(re.findall(r"\d[\d,.]*\d|\d", pt))
short_n = {k: (v, nb[k]) for k, v in na.items() if nb[k] < v}
add("E", "every word (≥ 4 letters) and number of the Markdown appears in the PDF at least as often",
    not short_w and not short_n, f"words {short_w}; numbers {short_n}" if short_w or short_n else "")
pph = set(re.findall(r"\[[A-Z_]{6,}\]", pt.replace("\n", "")))
add("E", "PDF shows only the reserved full-paper placeholder", pph == RESERVED, str(sorted(pph)))
out_of_page = 0
for p in doc:
    r = p.rect
    for b in p.get_text("blocks"):
        if b[0] < 0 or b[1] < 0 or b[2] > r.width + 0.5 or b[3] > r.height + 0.5:
            out_of_page += 1
add("E", "no text block outside the page area (no clipping)", out_of_page == 0, str(out_of_page))
links = [ln for p in doc for ln in p.get_links()]
uris = [ln.get("uri") for ln in links if ln.get("kind") == pymupdf.LINK_URI]
add("E", f"links: {len(links)}; external links are exactly the repository link ({len(uris)}×, header box and §5)",
    len(uris) == 2 and set(uris) == {REPO_URL} and len(links) == len(uris), str(uris))
low = []
for pno, p in enumerate(doc):
    for img in p.get_images(full=True):
        for rect in p.get_image_rects(img[0]):
            dpi = img[2] / (rect.width / 72)
            if dpi < 150:
                low.append((pno + 1, round(dpi)))
add("E", "figures placed at ≥ 150 dpi", not low, str(low))
meta = doc.metadata
add("E", "PDF metadata lists both authors", meta.get("author") == "Mani Pal; Kiran Pandey", meta.get("author", ""))

# ------------------------------------------------------------------ F. frozen files
for f, pre in (("prereg/analysis_plan.md", "317bdbd9"), ("prereg/FROZEN.json", "b4769be3"),
               ("prereg/deviations.md", "1533c2f8")):
    h = hashlib.sha256((ROOT / f).read_bytes()).hexdigest()
    add("F", f"`{f}` sha256 {h[:8]}… unchanged", h.startswith(pre))

# ------------------------------------------------------------------ G. claim-to-source matrix
mat = CLAIMS.read_text(encoding="utf-8")
NOT_IN_MATRIX = {  # number in the brief -> why it is not a matrix claim (each is in the manuscript, check A)
    "10,000": "bootstrap resamples B and sign flips (design constant, §6)",
    "512": "d_ff (model configuration, §4)",
    "8,192": "vocabulary size (model configuration, §4)",
    "2605.26647": "arXiv identifier of the source paper (reference list)",
    "109233": "first page of Li & Janson (2024) (reference list)",
    "109282": "last page of Li & Janson (2024) (reference list)",
}
result_nums = sorted(n for n in nums if re.search(r"[.%/]|\d{3}", n))
not_in = [n for n in result_nums if not any(v in mat for v in {n, n.replace("−", "-"), n.replace("-", "−"),
                                                                  n.rstrip("%")})]
unexplained = [n for n in not_in if n not in NOT_IN_MATRIX]
add("G", f"{len(result_nums)} result-type numbers (with a decimal point, %, fraction or ≥ 3 digits); "
    f"{len(result_nums) - len(not_in)} found in the claim-to-source matrix", not unexplained,
    "unexplained: " + ", ".join(unexplained) if unexplained else
    "not matrix claims: " + "; ".join(f"{k} = {NOT_IN_MATRIX[k]}" for k in not_in))
with open(CLAIMS, encoding="utf-8") as fh:
    rows = list(csv.DictReader(fh))
bad = [r for r in rows if r["status"].split(" ")[0] not in ("PASS", "OPEN", "SUPERSEDED")]
add("G", f"claim-to-source matrix: {len(rows)} rows, none FAIL", not bad and len(rows) > 300,
    collections.Counter(r["status"] for r in rows).most_common().__str__())

# ------------------------------------------------------------------ H. licence and source paper
lic = (ROOT / "LICENSE.md").read_text(encoding="utf-8")
add("H", "LICENSE.md is the MIT License and excludes the dataset and third-party software",
    lic.startswith("MIT License") and "Not covered: the dataset" in lic and "Not covered: third-party software" in lic)
add("H", "brief states MIT for code and documentation only, and excludes WikiText-103 and dependencies",
    has("The code and documentation are released under the MIT License") and
    has("does not cover the WikiText-103 dataset") and has("third-party dependencies"))
add("H", "brief does not claim rights over the dataset or results data",
    not re.search(r"(?i)(dataset|data|outputs|checkpoints)[^.]{0,40}(released|licensed) under", BF))
add("H", "source-paper versions in the brief match the manuscript (v1 2026-05-26; v3 2026-11-04; built on v1)",
    has("arXiv:2605.26647 (v1 2026-05-26; v3 2026-11-04)") and "arXiv:2605.26647 (v1 2026-05-26; v3 2026-11-04)" in MF
    and has("arXiv v1, which our reimplementation follows") and has("from its v1 text"))
add("H", "venue stated only as the arXiv comment, not as a verified proceedings record",
    has("The arXiv comment states acceptance at NeurIPS 2026; no proceedings record was checked"))

# ------------------------------------------------------------------ report
fails = [r for r in ROWS if not r[2]]
groups = {"A": "Numbers in the brief vs the final manuscript", "B": "Key numbers recomputed from result files",
          "C": "Required statements and forbidden claims", "D": "Placeholders (Markdown)",
          "E": "PDF checks", "F": "Frozen preregistration files", "G": "Claim-to-source matrix",
          "H": "Licence statement and cited source paper"}
body = []
for g, t in groups.items():
    body.append(f"### {g}. {t}\n\n| Check | Result | Detail |\n|---|---|---|")
    for gg, c, ok, d in ROWS:
        if gg == g:
            body.append(f"| {c} | {'PASS' if ok else '**FAIL**'} | {d.replace('|', '/')} |")
    body.append("")
AUTO = "\n".join(body)
summary = f"{len(ROWS)} checks; {len(ROWS) - len(fails)} PASS; {len(fails)} FAIL; PDF {n} pages."
OUT.parent.mkdir(exist_ok=True)
OUT.write_text(HEADER.replace("{SUMMARY}", summary).replace("{PAGES}", str(n)).rstrip() + "\n\n"
               + "## 5. Automated checks\n\nGenerated by `paper/scripts/check_research_brief.py`.\n\n" + AUTO,
               encoding="utf-8", newline="\n")
print(summary)
for f in fails:
    print("FAIL |", f[1], "|", f[3])
sys.exit(1 if fails else 0)
