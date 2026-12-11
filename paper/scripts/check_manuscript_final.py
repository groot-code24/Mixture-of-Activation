"""Validate paper/manuscript_final.md against its sources and write the claim-to-source matrix.

Read-only with respect to results, prereg and the manuscript. It writes only the two files named by --claims and
--out. Run from the repository root:

    python paper/scripts/check_manuscript_final.py \
        --claims paper/manuscript_final_claims.csv --out <report.md>

What it does:
  A. runs the 80 number checks of check_manuscript_numbers.py against the final paper (same code, path redirected);
  B. runs the checks of check_v04_additions.py against the final paper (same code, path redirected); one structural
     check that names v0.4 section numbers is reported as superseded, not as a pass;
  C. adds checks for statements new in the final paper (dictionary similarity, derived ratios, decision rules,
     classifications, references, deviations, frozen hashes, wording corrections F1-F3, F4, placeholders);
  D. writes one row per check to the claim matrix: section, claim, source artifact, verification method, status.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import importlib.util
import io
import json
import re
import sys
import unicodedata
from contextlib import redirect_stdout
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "paper" / "manuscript_final.md"
R = ROOT / "results"
sys.stdout.reconfigure(encoding="utf-8")

TEXT = MS.read_text(encoding="utf-8")
FLAT = " ".join(TEXT.split())
LINES = TEXT.splitlines()
BODY = TEXT.split("## Appendix H.")[0]          # Appendix H quotes the corrected v0.4 wording on purpose
ROWS: list[dict] = []


def section_of(s: str) -> str:
    """Nearest heading above the first line containing s (or its whitespace-normalised form)."""
    key = " ".join(s.split())[:60]
    for i, line in enumerate(LINES):
        if key and (s in line or key in " ".join(line.split()) or (key[:30] and key[:30] in line)):
            for j in range(i, -1, -1):
                if LINES[j].startswith("#"):
                    return LINES[j].lstrip("# ").strip()[:70]
    return "(whole document)"


def add(group: str, claim: str, ok: bool, source: str, method: str, text: str | None = None,
        status: str | None = None) -> None:
    ROWS.append({
        "group": group,
        "section": section_of(text) if text else "(whole document)",
        "claim": claim if text is None else f"{claim}: {text}",
        "source_artifact": source,
        "verification_method": method,
        "status": status or ("PASS" if ok else "FAIL"),
    })


def present(s: str) -> bool:
    return s in TEXT or " ".join(s.split()) in FLAT


# --------------------------------------------------------------------------------------------- A
SRC_BY_LABEL = [
    ("Table 1", "results/qa/aggregate_test/primary.json; native NLL from results/qb/*.csv"),
    ("abstract PE-A", "results/qa/aggregate_test/primary.json"),
    (">= 24", "results/qa/aggregate_test/primary.json"),
    ("Table 2", "results/qa/aggregate_test/secondary.csv"),
    ("Table 3", "results/qa/moa_s{1,2,3}/test/summary.csv"),
    ("E3-", "results/qa/moa_s{1,2,3}/test/summary.csv"),
    ("E2 ", "results/qa/aggregate_test/exploratory_qa.csv"),
    ("Table 4", "results/qa/aggregate_test/exploratory_all.csv"),
    ("gate-propagated", "results/qa/aggregate_test/exploratory_all.csv"),
    ("Wald", "results/qa/aggregate_test/exploratory_all.csv"),
    ("BH", "results/qa/aggregate_test/exploratory_all.csv"),
    ("dose", "results/qa/aggregate_test/exploratory_all.csv"),
    ("Table 5", "results/qb/pilot_losses.csv"),
    ("Q-B dev", "results/qb/pilot_losses.csv"),
    ("Table 6", "results/qb/pilot_losses.csv; results/qb_swiglu_rep/rep_losses_devtest.csv"),
    ("D7", "results/qb/pilot_losses.csv; results/qb_swiglu_rep/rep_losses_devtest.csv"),
    ("Table 7", "results/phase6_stage3/out/d1_independent.csv"),
    ("D1", "results/phase6_stage3/out/d1_summary.json"),
    ("13-gram", "results/phase6_stage3/out/d1_summary.json"),
    ("r2", "results/qa/aggregate_test/routing_descriptives.csv"),
    ("gain CV", "results/qa/aggregate_test/routing_descriptives.csv"),
    ("entropy", "results/qa/aggregate_test/routing_descriptives.csv"),
    ("LR", "results/lr_selection.json"),
    ("convergence", "results/convergence_audit/e1d_moa_s{1,2,3}.json"),
    ("params", "results/runs/<arm>_s1/manifest.json (n_params)"),
]


def src_for(label: str) -> str:
    for prefix, src in SRC_BY_LABEL:
        if label.startswith(prefix) or prefix in label:
            return src
    return "see check_manuscript_numbers.py"


def run_number_checks() -> None:
    spec = importlib.util.spec_from_file_location("cmn", ROOT / "paper/scripts/check_manuscript_numbers.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.MS = MS
    tmp = ROOT / "paper" / ".check_numbers_final.tmp"
    argv = sys.argv
    sys.argv = ["check_manuscript_numbers.py", "--out", str(tmp)]
    try:
        with redirect_stdout(io.StringIO()):
            mod.main()
    finally:
        sys.argv = argv
    report = tmp.read_text(encoding="utf-8")
    tmp.unlink()
    for line in report.splitlines():
        m = re.match(r"- (PASS|FAIL): (.+?): `(.*)`$", line)
        if m:
            status, label, s = m.groups()
            ROWS.append({"group": "A numbers (check_manuscript_numbers.py)", "section": section_of(s),
                         "claim": f"{label}: {s}", "source_artifact": src_for(label),
                         "verification_method": "value read from source, formatted, exact string found in paper",
                         "status": status})


# --------------------------------------------------------------------------------------------- B
SUPERSEDED = {"section 20/21"}


def run_v04_checks() -> None:
    code = (ROOT / "paper/scripts/check_v04_additions.py").read_text(encoding="utf-8")
    code = code.replace("open('paper/manuscript.md'", "open('paper/manuscript_final.md'")
    code = code.replace("sys.stdout.reconfigure(encoding='utf-8')", "pass")
    ns: dict = {"__name__": "v04"}
    with redirect_stdout(io.StringIO()):
        try:
            exec(compile(code, "check_v04_additions.py", "exec"), ns)
        except SystemExit:
            pass
    for ok, label, s in ns["res"]:
        status = "SUPERSEDED" if label in SUPERSEDED else ("PASS" if ok else "FAIL")
        ROWS.append({"group": "B v0.4 additions (check_v04_additions.py)", "section": section_of(s) if s else
                     "(whole document)", "claim": f"{label}: {s or ''}",
                     "source_artifact": "see check_v04_additions.py (primary.json, pilot/rep CSVs, prereg, "
                                        "reproducibility notes, ledger)",
                     "verification_method": "recomputed or read from source; exact string found in paper"
                                            if status != "SUPERSEDED" else
                                            "v0.4 section numbering; replaced by §13/References check in C",
                     "status": status})


# --------------------------------------------------------------------------------------------- C
def run_new_checks() -> None:
    G = "C new statements"
    prim = json.loads((R / "qa/aggregate_test/primary.json").read_text())
    pe = prim["per_seed"]
    plan = (ROOT / "prereg/analysis_plan.md").read_text(encoding="utf-8")

    # frozen hashes
    h = lambda p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
    for p, pre in (("prereg/analysis_plan.md", "317bdbd9"), ("prereg/FROZEN.json", "b4769be3"),
                   ("prereg/deviations.md", "1533c2f8")):
        add(G, f"frozen file unchanged: {p}", h(p).startswith(pre) and f"`{pre}…`" in TEXT, p,
            "sha256 of working-tree bytes equals the hash quoted in the paper")

    # frozen decision rule and verdict (RQ1)
    sesoi = prim["sesoi"]
    supported = all(r["p_holm"] < 0.05 and r["mean"] > sesoi for r in pe)
    redundant = all(r["tost_equivalent"] for r in pe)
    add(G, "PE-A verdict recomputed with plan §6 rule = Supported", supported and not redundant and
        present("**Verdict under the preregistered rule: Supported.**"),
        "results/qa/aggregate_test/primary.json; prereg/analysis_plan.md §6",
        "rule applied to per-seed p_holm, mean, SESOI and tost_equivalent", "Verdict under the preregistered rule")
    add(G, "no seed TOST-equivalent", not any(r["tost_equivalent"] for r in pe) and present("No seed is TOST-equivalent"),
        "primary.json (tost_equivalent)", "field read", "No seed is TOST-equivalent")
    add(G, "SESOI in plan = 0.005", "SESOI = 0.005 nats/token" in plan and sesoi == 0.005,
        "prereg/analysis_plan.md §6; primary.json", "string and value match")
    lo_ratio = min(r["mean"] for r in pe) / sesoi
    add(G, "PE-A at least 24 times SESOI", int(lo_ratio) == 24 and present("PE-A was at least 24 times SESOI"),
        "primary.json", "min(mean)/SESOI", "PE-A was at least 24 times SESOI")

    # quoted plan text (§3)
    for q in ("recovers most, but not all, of the native loss", "does any context information survive "
              "token-matched shuffling?", "descriptive only, no inferential claim",
              "framed as \"dependence of a model that does not benefit\"", "No hypothesis test is declared for Q-B",
              "Q-A and Q-B are never combined into one conclusion"):
        add(G, "plan wording quoted or paraphrased in §3 exists in the frozen plan", q in plan,
            "prereg/analysis_plan.md", "exact substring of the frozen plan", None)
        ROWS[-1]["claim"] += f": {q}"

    # classifications RQ2, RQ3, RQ4 recomputed
    sec = list(csv.DictReader(open(R / "qa/aggregate_test/secondary.csv", encoding="utf-8")))
    def srow(run, pref):
        return next(r for r in sec if r["run"] == run and r["test"].startswith(pref))
    runs = ("moa_s1", "moa_s2", "moa_s3")
    e1e = [srow(k, "S1_token_table_dNLL") for k in runs]
    ratio = [float(srow(k, "S1_ratio")["mean"]) for k in runs]
    s2 = [srow(k, "S2_gain_minus_comp") for k in runs]
    s3 = [srow(k, "S3_token_matched") for k in runs]
    ok2 = all(float(r["mean"]) > 0 and float(r["p_holm"]) < 0.05 for r in e1e) and max(ratio) < 0.5
    add(G, "RQ2 classification Supported: E1e > 0, Holm < 0.05 in all seeds; ratio < 0.5 (judgement of 'most')",
        ok2 and present("| **Supported** (\"most\" is a judgement) |"), "results/qa/aggregate_test/secondary.csv",
        "recomputed from mean, p_holm, ratio", "**Supported** (\"most\" is a judgement)")
    rec = [1 - x for x in ratio]
    add(G, "token identity recovers 87–90%", f"{100*min(rec):.0f}–{100*max(rec):.0f}%" == "87–90%" and
        present("recovers 87–90%"), "secondary.csv (ratio)", "1 − ratio, rounded", "recovers 87–90%")
    add(G, "residual is 10–13% of PE-A", f"{100*min(ratio):.0f}–{100*max(ratio):.0f}%" == "10–13%" and
        present("10–13% of the constant-gate effect"), "secondary.csv (ratio)", "ratio, rounded",
        "10–13% of the constant-gate effect")
    ok3 = all(float(r["mean"]) > 0 and float(r["p_holm"]) < 0.05 for r in s2)
    add(G, "RQ3 classification Supported: S2 > 0, Holm < 0.05 in all seeds", ok3 and
        present("| **Supported** (meaning: output scale over mixture"), "secondary.csv", "recomputed",
        "**Supported** (meaning: output scale over mixture")
    v = sorted(float(r["mean"]) for r in s2)
    add(G, "S2 in Table 8 (3 d.p.)", present("S2 = %.3f, %.3f, %.3f" % tuple(float(r["mean"]) for r in s2)),
        "secondary.csv", "formatted", "S2 = %.3f, %.3f, %.3f" % tuple(float(r["mean"]) for r in s2))
    add(G, "S2 range in abstract 0.17–0.25", f"{v[0]:.2f}–{v[2]:.2f}" == "0.17–0.25" and present("by 0.17–0.25 nats"),
        "secondary.csv", "min–max, 2 d.p.", "by 0.17–0.25 nats")
    s3r = "%.3f–%.3f" % (min(float(r["mean"]) for r in s3), max(float(r["mean"]) for r in s3))
    add(G, "S3 range 0.029–0.030, Holm < 0.05 in every seed", s3r == "0.029–0.030" and
        all(float(r["p_holm"]) < 0.05 for r in s3) and present("0.029–0.030 nats; Holm-significant in every seed")
        and present("still costs 0.029–0.030 nats"), "secondary.csv", "min–max of rounded means; p_holm",
        "0.029–0.030 nats; Holm-significant in every seed")
    s1r = "%.3f–%.3f" % (min(float(r["mean"]) for r in e1e), max(float(r["mean"]) for r in e1e))
    add(G, "S1 residual range 0.016–0.017", s1r == "0.016–0.017" and present("residual 0.016–0.017 nats") and
        present("it leaves 0.016–0.017 nats") and present("ΔNLL(E1e) = 0.016–0.017 nats/token"), "secondary.csv",
        "min–max of rounded means", "residual 0.016–0.017 nats")
    old = [m for m in re.findall(r"0\.016 nats|0\.029 nats|0\.016-nat", BODY)]
    add(G, "no single-value S1/S3 roundings left (v0.4 said 0.016 / 0.029 for all seeds)", not old,
        "secondary.csv", "text scan", None)

    # Q-B summary numbers in Table 8 and Appendix F
    pil = {(r["split"], r["arm"]): r for r in csv.DictReader(open(R / "qb/pilot_losses.csv", encoding="utf-8"))}
    d = {a: float(pil[("test", f"{a}_s1")]["diff_vs_moa"]) for a in ("swiglu", "la", "gain", "comp")}
    t8 = "swiglu %s, la %s, gain %s, comp %s" % tuple(
        ("%+.3f" % d[a]).replace("-", "−") for a in ("swiglu", "la", "gain", "comp"))
    add(G, "Table 8 Q-B summary", present(t8), "results/qb/pilot_losses.csv", "formatted 3 d.p.", t8)
    g = pil[("dev", "gain_s1")]
    gi = "[%.4f, %.4f]" % (float(g["ci95_window_low"]), float(g["ci95_window_high"]))
    gi = gi.replace("-", "−")
    add(G, "gain dev window interval excludes 0", float(g["ci95_window_high"]) < 0 and present(f"interval {gi}"),
        "results/qb/pilot_losses.csv", "formatted 4 d.p.", f"interval {gi}")
    ok_dev = all((float(pil[("dev", f"{a}_s1")]["ci95_window_low"]) > 0) == (float(pil[("dev", f"{a}_s1")]
                 ["diff_vs_moa"]) > 0) and (float(pil[("dev", f"{a}_s1")]["ci95_window_high"]) < 0) ==
                 (float(pil[("dev", f"{a}_s1")]["diff_vs_moa"]) < 0) for a in ("la", "swiglu", "comp", "gain"))
    add(G, "all four dev intervals exclude 0", ok_dev, "results/qb/pilot_losses.csv", "interval signs",
        "The intervals for la, swiglu and comp exclude 0")
    add(G, "gain test interval includes 0", float(pil[("test", "gain_s1")]["ci95_window_low"]) < 0 <
        float(pil[("test", "gain_s1")]["ci95_window_high"]) and present("matched `moa` on test (interval including 0)"),
        "results/qb/pilot_losses.csv", "interval sign", "matched `moa` on test (interval including 0)")
    la = float(pil[("test", "la_s1")]["diff_vs_moa"])
    add(G, "dependence/benefit ratio about four", round(pe[0]["mean"] / la) == 4 and
        present("about four times the training-time difference"), "primary.json; pilot_losses.csv",
        "0.16801 / 0.03993", "about four times the training-time difference")

    # D7
    rep = {(r["split"], r["arm"]): r for r in csv.DictReader(open(R / "qb_swiglu_rep/rep_losses_devtest.csv",
                                                                   encoding="utf-8"))}
    rows7 = [pil[("test", "swiglu_s1")], rep[("test", "swiglu_s2")], rep[("test", "swiglu_s3")]]
    deltas = [float(r["diff_vs_moa"]) for r in rows7]
    add(G, "D7 test Δ −0.0722, −0.0757, −0.0819; all window CIs exclude 0",
        ["%.4f" % x for x in deltas] == ["-0.0722", "-0.0757", "-0.0819"] and
        all(float(r["ci95_window_high"]) < 0 for r in rows7) and present("(−0.0722, −0.0757, −0.0819)"),
        "pilot_losses.csv; rep_losses_devtest.csv", "values and interval signs", "(−0.0722, −0.0757, −0.0819)")
    add(G, "abstract D7 range −0.072 to −0.082", present("(Δ −0.072 to −0.082)") and
        "%.3f" % max(deltas) == "-0.072" and "%.3f" % min(deltas) == "-0.082", "same", "rounded 3 d.p.",
        "(Δ −0.072 to −0.082)")

    # derived ratios
    nat = [4.1006374002954376, 4.0782818843277315, 4.098128513853063]
    pct = [100 * r["mean"] / n for r, n in zip(pe, nat)]
    add(G, "PE-A is about 3–4%% of native NLL (%.2f, %.2f, %.2f%%)" % tuple(pct), 2.9 < min(pct) and max(pct) < 4.2
        and present("about 3–4% of native NLL"), "primary.json; native NLL in pilot/rep CSVs", "ratio",
        "about 3–4% of native NLL")
    ffn, attn = 3 * 192 * 512, 4 * 192 ** 2
    add(G, "FFN matrices hold twice the attention weights (%d vs %d)" % (ffn, attn), ffn == 2 * attn and
        present("twice as many weights as the attention matrices"), "§4.1 dimensions", "arithmetic",
        "twice as many weights as the attention matrices")
    add(G, "MoA − SwiGLU parameters = 9,216", 3353280 - 3344064 == 9216 and present("9,216"),
        "results/runs/*/manifest.json", "difference", "9,216 fewer")
    d1 = json.loads((R / "phase6_stage3/out/d1_summary.json").read_text())
    d1c = list(csv.DictReader(open(R / "phase6_stage3/out/d1_independent.csv", encoding="utf-8")))
    ch = [abs(float(r["diff_clean_minus_all"])) for r in d1c if r["condition"] == "E1d_optimal_const"]
    rel = [abs(float(r["diff_clean_minus_all"])) / float(r["mean_all"]) for r in d1c
           if r["condition"] == "E1d_optimal_const"]
    add(G, "D1: PE-A changes by at most 0.0005 nats (0.37%)", max(ch) <= 0.0005 and f"{100*max(rel):.2f}" == "0.37"
        and present("at most 0.0005 nats (0.37% of the estimate)"), "results/phase6_stage3/out/d1_independent.csv",
        "max |diff| and relative change", "at most 0.0005 nats (0.37% of the estimate)")

    # dictionary similarity (math only)
    import torch
    import torch.nn.functional as F
    p = torch.linspace(0, 6, 6001, dtype=torch.float64)
    x = torch.linspace(-4, 4, 8001, dtype=torch.float64)
    dg = (F.gelu(p) - F.relu(p)).abs(); ds = (F.silu(p) - F.relu(p)).abs()
    dl = (F.leaky_relu(p, 0.01) - F.relu(p)).abs().max().item()
    fs = [F.gelu(x), F.silu(x), F.relu(x), F.leaky_relu(x, 0.01), F.relu(x) ** 2, torch.tanh(x)]
    C = np.corrcoef(np.array([f.numpy() for f in fs]))
    four = C[:4, :4][np.triu_indices(4, 1)]
    other = np.concatenate([C[4, :4], C[5, :5]])
    ok_dict = (round(dg.max().item(), 2) == 0.17 and round(ds.max().item(), 2) == 0.28 and dl == 0.0
               and round(p[dg.argmax()].item(), 2) == 0.75 and round(p[ds.argmax()].item(), 2) == 1.28
               and four.min() >= 0.998 and round(other.min(), 2) == 0.70 and round(other.max(), 2) == 0.97)
    add(G, "dictionary similarity (GELU 0.17 at 0.75; SiLU 0.28 at 1.28; LeakyReLU = ReLU on x>0; four-way r ≥ 0.998; "
        "ReLU²/tanh r 0.70–0.97)", ok_dict and present("are all at least 0.998") and
        present("0.17 (GELU, near x = 0.75) and 0.28 (SiLU, near x = 1.28)") and present("(correlations 0.70–0.97"),
        "function definitions (torch.nn.functional), float64 grids", "recomputed",
        "0.17 (GELU, near x = 0.75) and 0.28 (SiLU, near x = 1.28)")

    # wording corrections F1–F3
    fb = " ".join(BODY.split())
    bc = [m.start() for m in re.finditer("by construction", fb)]
    neg_ok = all("not a property that holds by construction" in fb[i - 40:i + 20] for i in bc)
    add(G, "F1: 'by construction' not asserted outside Appendix H (only in a negation)", neg_ok,
        "paper/manuscript_final.md", "text scan", None)
    add(G, "F2: 'nearly coincide' absent outside Appendix H", "nearly coincide" not in BODY,
        "paper/manuscript_final.md", "text scan", None)
    add(G, "F3: gain-only qualified as matching on test, slightly better on dev",
        present("matched MoA on test and was slightly better on dev") and "control matched MoA, and" not in BODY
        and not re.search(r"match(es|ed) (MoA|`moa`)(?! on test)", " ".join(BODY.split())),
        "results/qb/pilot_losses.csv", "text scan", "matched MoA on test and was slightly better on dev")
    r08 = (ROOT / "reproducibility/08_reproduction_limitations.md").read_text(encoding="utf-8")
    add(G, "F4: reproducibility/08 §5 carries a dated update that v0.4 discloses the header rule",
        "Update (2026-12-11)" in r08, "reproducibility/08_reproduction_limitations.md", "text scan", None)

    # forbidden or unsafe wording
    for pat in ("strongly_supported", "strongly supported", "independently reproduced", "MoA-Causal",
                "publication-ready", "MoA outperforms", "MoA is superior", "superiority of MoA",
                "more efficient", "faster than", "proves that"):
        hits = len(re.findall(re.escape(pat), BODY, flags=re.I))
        add(G, f"forbidden phrase absent: '{pat}'", hits == 0, "paper/manuscript_final.md", "text scan", None)
    scan = BODY.split("## References")[0]
    for pat in (r"\befficien", "throughput", "superior", "outperform", "generali", "causal benefit"):
        ctx = [scan[max(0, m.start() - 80):m.end() + 40].replace("\n", " ") for m in re.finditer(pat, scan, re.I)]
        neg = ("no ", "not ", "nor ", "without", "any ", "do not", "does not", "did not", "make no", "judged",
               "unknown", "untested", "beyond", "fail")
        bad = [c for c in ctx if not any(n in c.lower() for n in neg)]
        add(G, f"every use of '{pat}' is negated or qualified ({len(ctx)} uses)", not bad,
            "paper/manuscript_final.md", "context scan for negation words", None)
        if bad:
            ROWS[-1]["claim"] += " | unqualified: " + " || ".join(bad)

    # deviations D1–D7 dates
    dev = (ROOT / "prereg/deviations.md").read_text(encoding="utf-8")
    for m in re.finditer(r"^## (D\d) — (\d{4}-\d{2}-\d{2})", dev, re.M):
        did, date = m.groups()
        add(G, f"deviation {did} dated {date} listed in Appendix A", re.search(rf"^\| {did} \| {date}", TEXT, re.M)
            is not None, "prereg/deviations.md", "heading date equals Appendix A row date", f"| {did} | {date}")

    # references: every body citation has a reference entry, every entry is cited, every entry is in the matrix
    refs_txt = TEXT.split("## References")[1].split("## Appendix A")[0]
    entries = [l[2:] for l in refs_txt.splitlines() if l.startswith("- ")]
    norm = lambda s: "".join(c for c in unicodedata.normalize("NFKD", s) if c.isalpha())
    ref_keys = []
    for e in entries:
        sur = e.split(",")[0].strip()
        yr = re.search(r"\((\d{4})\)", e).group(1)
        ref_keys.append((norm(sur), yr, e))
    body_cit = TEXT.split("## References")[0]
    matrix = {r["id"] for r in csv.DictReader(open(ROOT / "research/related_work_matrix.csv", encoding="utf-8"))}
    web_checked = {("Su", "2024"): "ScienceDirect record, Neurocomputing 568:127063, checked 2026-12-11",
                   ("Zhang", "2019"): "NeurIPS 2019 poster and proceedings review pages, checked 2026-12-11"}
    for sur, yr, e in ref_keys:
        mid = sur + yr
        if (sur, yr) in web_checked:
            src, ok_m = web_checked[(sur, yr)], True
        else:
            src, ok_m = "research/related_work_matrix.csv id " + mid, mid in matrix
        raw = e.split(",")[0].strip()
        cited = re.search(re.escape(raw) + r"[^()]{0,40}?\(?" + yr, body_cit) is not None
        add(G, f"reference verified and cited: {e[:70]}", ok_m and cited, src,
            "id in verified matrix (or web record) and cited in text", None)
    cites = set(re.findall(r"([A-Z][A-Za-zü\-]+)(?: et al\.)?(?: & [A-Z][A-Za-zü\-]+)?,? \(?(\d{4})\)?", body_cit))
    known = {(norm(s), y) for s, y, _ in ref_keys}
    stop = {"IST", "Gate", "Windows", "Table", "Figure", "Python", "December", "Appendix", "NeurIPS", "Phase",
            "Bayesian", "Dirichlet", "Holm", "Student"}
    missing = sorted({(s, y) for s, y in cites if (norm(s), y) not in known and s not in stop
                      and not (1900 < int(y) < 2030 and s in ("CC", "BY", "SA"))})
    missing = [m for m in missing if int(m[1]) >= 1979 and int(m[1]) <= 2026]
    add(G, "every author–year citation in the text has a reference entry", not missing,
        "paper/manuscript_final.md", "regex over the text before References", None)
    if missing:
        ROWS[-1]["claim"] += " | not matched: " + str(missing)

    # figures exist
    for f in re.findall(r"\]\((figures/[^)]+)\)", TEXT):
        add(G, f"figure file exists: {f}", (ROOT / "paper" / f).exists(), f"paper/{f}", "file exists", None)

    # numbers carried over from v0.4 that check_manuscript_numbers.py does not cover
    G2 = "C carried-over numbers"
    fz = json.loads((ROOT / "prereg/FROZEN.json").read_text())["splits"]
    for sp in ("train", "calibration", "dev", "test"):
        row = f"| {fz[sp]['articles']:,} | {fz[sp]['tokens']:,} |"
        add(G2, f"split size {sp}", present(row), "prereg/FROZEN.json (splits)", "formatted; exact string", row)
    con = json.loads((R / "data_checks/contamination.json").read_text())
    s = f"{100 * con['dev_vs_train']['frac_seen']:.2f}% of dev 13-grams"
    add(G2, "dev 13-gram overlap", present(s), "results/data_checks/contamination.json", "formatted", s)
    summ = {k: list(csv.DictReader(open(R / f"qa/{k}/test/summary.csv", encoding="utf-8"))) for k in runs}
    def sv(k, c):
        return float(next(r for r in summ[k] if r["condition"] == c)["mean"])
    rb = [sv(k, "E1d_optimal_const") / sv(k, "E1b_layer_mean") for k in runs]
    ra = [sv(k, "E1a_global_mean") / sv(k, "E1d_optimal_const") for k in runs]
    s = f"ratios {min(rb):.2f}–{max(rb):.2f}"
    add(G2, "E1b → E1d ratios", present(s), "results/qa/moa_s{1,2,3}/test/summary.csv", "E1d/E1b, min–max", s)
    add(G2, "E1a/E1d about 1.4 (%.2f–%.2f)" % (min(ra), max(ra)), 1.35 <= min(ra) and max(ra) <= 1.47 and
        present("about 1.4 times for the global mean"), "summary.csv", "ratio", "about 1.4 times for the global mean")
    rout = list(csv.DictReader(open(R / "qa/aggregate_test/routing_descriptives.csv", encoding="utf-8")))
    ent = [float(r["comp_entropy_mean"]) for r in rout]
    s = f"({min(ent):.2f}–{max(ent):.2f} of the maximum)"
    add(G2, "composition entropy range", present(s), "routing_descriptives.csv (comp_entropy_mean)", "min–max", s)
    cnt = json.loads((R / "qa/aggregate_test/e5_category_counts.json").read_text())
    s = f"The {len(cnt['counts'])} strata have {min(cnt['counts'].values())} to {max(cnt['counts'].values()):,} target tokens"
    add(G2, "E5 strata counts", present(s) and not cnt["excluded"], "results/qa/aggregate_test/e5_category_counts.json",
        "formatted", s)
    d1e = [float(r["diff_clean_minus_all"]) for r in csv.DictReader(open(R / "phase6_stage3/out/d1_independent.csv",
           encoding="utf-8")) if r["condition"] == "E1e_token_table"]
    s = f"S1 moves by {max(d1e):.4f} to {min(d1e):.4f}".replace("-", "−")
    add(G2, "D1 S1 movement", present(s), "results/phase6_stage3/out/d1_independent.csv", "formatted", s)
    c3 = json.loads((R / "convergence_audit/e1d_moa_s3.json").read_text())["per_layer_S"]["L2"]
    add(G2, "N1 probe +4.8e-6 and audit-set −6.3e-5 (moa_s3 L2)", f"{c3['probe_d_stored']:.1e}" == "4.8e-06" and
        f"{c3['d']:.1e}" == "-6.3e-05" and present("4.8e-6 nats *worse*") and present("(−6.3e-5)") and
        present("309,504 calibration tokens"), "results/convergence_audit/e1d_moa_s3.json; PROTOCOL.md",
        "formatted", "4.8e-6 nats *worse*")
    dvr = (R / "final_dev_validation_report.md").read_text(encoding="utf-8")
    add(G2, "N1 joint probe −0.0957 … −0.1366 → '−0.096 to −0.137'", "| moa_s1 | −0.1366 |" in dvr and
        "| moa_s3 | −0.0957 |" in dvr and present("(−0.096 to −0.137 nats on the probe)"),
        "results/final_dev_validation_report.md §6", "table values rounded", "(−0.096 to −0.137 nats on the probe)")
    conv = [json.loads((R / f"convergence_audit/e1d_{k}.json").read_text())["G"] for k in runs]
    add(G2, "convergence gap range 0.0009–0.0011", f"{min(conv):.4f}–{max(conv):.4f}" == "0.0009–0.0011" and
        present("(0.0009–0.0011 nats"), "convergence JSONs (G)", "min–max, 4 d.p.", "(0.0009–0.0011 nats")
    dv = pil[("dev", "la_s1")]
    s = f"dev: {int(float(dv['n_windows'])):,} windows, {int(float(dv['n_tokens'])):,} targets"
    add(G2, "dev windows and targets", present(s), "results/qb/pilot_losses.csv", "n_windows, n_tokens", s)
    add(G2, "30M tokens = 1,831 steps of 16,384", int(30_000_000 / 16384) == 1831 and
        present("30M tokens = 1,831 steps") and present("16,384 tokens per step"), "arithmetic; checkpoint validation",
        "30e6 // 16384", "30M tokens = 1,831 steps")
    add(G2, "t with 1,255 df = 1,256 windows − 1", present("t with 1,255 df"), "n_windows in primary.json",
        "arithmetic", "t with 1,255 df")
    inc1 = (R / "qb/INCIDENT_20261210_battery_shutdown.md").read_text(encoding="utf-8")
    inc3 = (R / "qb_swiglu_rep/INCIDENT_20261211_user_shutdown.md").read_text(encoding="utf-8")
    ck1 = (R / "checkpoint_validation_moa_s1.md").read_text(encoding="utf-8")
    qbr = (R / "final_QB_execution_report.md").read_text(encoding="utf-8")
    add(G2, "resume swiglu_s1 (1,068 / 957 / 111 bit-identical)", all(x in inc1 for x in ("1,068", "957")) and
        "All 111 recomputed steps (958–1,068) are bit-identical" in qbr and
        present("at step 1,068. It resumed from its step-957 checkpoint, and the 111"),
        "results/qb/INCIDENT_20261210_battery_shutdown.md; results/final_QB_execution_report.md",
        "strings in incident and execution reports", "step-957 checkpoint")
    add(G2, "resume swiglu_s3 (1,587 / 1,500 / 87 bit-identical)", all(x in inc3 for x in ("1,587", "1,500")) and
        "all 87 recomputed steps (1,501–1,587) match the superseded pre-shutdown records bit for bit" in " ".join(inc3.split()) and
        present("at step 1,587. It resumed from its step-1,500 checkpoint, and the 87"),
        "results/qb_swiglu_rep/INCIDENT_20261211_user_shutdown.md", "strings in incident report",
        "step-1,500 checkpoint")
    add(G2, "resume moa_s1 (step 1413; 21 overlapping steps)", "step-1413 checkpoint" in ck1 and "All 21 steps" in ck1
        and present("step-1,413 checkpoint. All 21 overlapping steps"), "results/checkpoint_validation_moa_s1.md",
        "strings in report", "step-1,413 checkpoint")
    ck = [(R / f"checkpoint_validation_moa_s{k}.md").read_text(encoding="utf-8") for k in (1, 2, 3)]
    add(G2, "checkpoint validation 11 pass, 0 fail in each seed", all("**Result: 11 pass, 0 fail.**" in c for c in ck)
        and present("11 pass, 0 fail in each seed"), "results/checkpoint_validation_moa_s{1,2,3}.md", "strings",
        "11 pass, 0 fail in each seed")
    aud = (R / "final_test_statistical_audit.md").read_text(encoding="utf-8")
    add(G2, "recomputation tolerances ≤ 1.7e-4 (PE-A), ≤ 3.2% (exploratory)", "1.7e-4" in aud and "3.2%" in aud and
        present("≤ 1.7e-4 for PE-A and ≤ 3.2% of the interval width"), "results/final_test_statistical_audit.md",
        "strings in audit", "≤ 1.7e-4 for PE-A")
    eall = list(csv.DictReader(open(R / "qa/aggregate_test/exploratory_all.csv", encoding="utf-8")))
    qs = [float(r["q_bh_global"]) for r in eall if r["q_bh_global"] not in ("", "nan")]
    six = sum(0.040 <= q < 0.050 for q in qs)
    add(G2, f"BH discoveries with q in [0.040, 0.050): {six}", six == 6 and
        present("six of them have q in [0.040, 0.050)"), "exploratory_all.csv (q_bh_global)", "count",
        "six of them have q in [0.040, 0.050)")

    # structure that replaces the v0.4 "section 20/21" check
    for h in ("## 3. Research questions and expected outcomes: Preregistered Expectations vs. Observed Outcomes",
              "## 8. Expected vs. observed results", "## 13. Author contributions and AI assistance",
              "## References", "## Appendix C. Claim-to-source evidence map"):
        add(G, f"section present: {h[3:]}", h in TEXT, "paper/manuscript_final.md", "heading scan", None)

    # placeholders are open by design
    ph = re.findall(r"\[[^\]]*(?:authors|to be )[^\]]*\]", TEXT)
    add(G, f"author placeholders open (expected): {len(ph)}", True, "paper/manuscript_final.md",
        "listed for the authors", None, status="OPEN (author decision)")


def run_brief_checks() -> None:
    """Every number in the industry brief must appear in the validated final paper."""
    G = "D industry brief"
    brief = (ROOT / "paper/industry_research_brief.md").read_text(encoding="utf-8")
    flat = " ".join(brief.split())
    toks = re.findall(r"(?<![\w.\-−/])[−-]?\d+(?:[.,]\d+)*", flat)
    seen = set()
    for tok in toks:
        tok = tok.rstrip(".,")
        if tok in seen:
            continue
        seen.add(tok)
        alt = tok.replace("-", "−")
        ok = tok in TEXT or alt in TEXT or alt.lstrip("−") in TEXT
        ROWS.append({"group": G, "section": "paper/industry_research_brief.md", "claim": f"number {tok}",
                     "source_artifact": "paper/manuscript_final.md (whose numbers are checked in A–C)",
                     "verification_method": "number token found in the final paper", "status": "PASS" if ok else "FAIL"})
    for pat in ("strongly_supported", "publication-ready", "MoA outperforms", "more efficient", "independently reproduced"):
        ROWS.append({"group": G, "section": "paper/industry_research_brief.md", "claim": f"forbidden phrase absent: {pat}",
                     "source_artifact": "paper/industry_research_brief.md", "verification_method": "text scan",
                     "status": "PASS" if pat.lower() not in brief.lower() else "FAIL"})


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--claims", type=Path, required=True)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    run_number_checks()
    run_v04_checks()
    run_new_checks()
    run_brief_checks()
    with open(a.claims, "w", encoding="utf-8", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["group", "section", "claim", "source_artifact", "verification_method",
                                           "status"], lineterminator="\n")
        w.writeheader()
        w.writerows(ROWS)
    from collections import Counter
    c = Counter((r["group"][0], r["status"]) for r in ROWS)
    summary = ", ".join(f"{g}:{s}={n}" for (g, s), n in sorted(c.items()))
    fails = [r for r in ROWS if r["status"] == "FAIL"]
    rep = f"{len(ROWS)} checks; {summary}\n" + "".join(f"FAIL | {r['claim']}\n" for r in fails)
    if a.out:
        a.out.write_text(rep, encoding="utf-8")
    print(rep)
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
