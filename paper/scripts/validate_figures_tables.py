"""Validate the Phase 6 figures and tables against their sources and against the manuscript.

Checks (all read-only):
  1. Every source file listed in paper/figures/MANIFEST.json and paper/tables/MANIFEST.json still has the SHA-256
     recorded at generation (as on disk, or in CRLF or LF form: a fresh clone has LF text files), and no source is
     a data/, array or checkpoint file.
  2. Every figure PNG and data CSV listed in the manifest exists and is non-empty; every figure in manuscript
     Appendix E exists; every table listed in INDEX.md exists.
  3. Plotted values (figure data CSVs) match the values the manuscript prints, at the manuscript's precision.
  4. Plotted values equal their source values (re-read here independently of make_figures.py).
  5. Table rows T4-T7 appear verbatim in the manuscript (Tables 1, 2, 7, 5); T7 D7 values match Table 6;
     T1 parameter counts and T2 split numbers appear in manuscript §5.3 and §6.

Equality in check 4 means |difference| <= 1e-12.

Usage: python paper/scripts/validate_figures_tables.py [--out report.md]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
P = ROOT / "paper"
RUNS = ("moa_s1", "moa_s2", "moa_s3")


TOL = 1e-12  # absolute tolerance for "plotted value equals source value" (CSV float parsing can differ by 1 ulp)


def eq(a, b) -> bool:
    return all(abs(float(x) - float(y)) <= TOL for x, y in zip(a, b)) and len(tuple(a)) == len(tuple(b))


def u(x: str) -> str:
    return x.replace("-", "−")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    ms = (P / "manuscript.md").read_text(encoding="utf-8")
    msf = " ".join(ms.split())
    res: list[tuple[str, str, bool, str]] = []

    def chk(group, label, ok, detail=""):
        res.append((group, label, bool(ok), detail))

    def in_ms(s: str) -> bool:
        return s in ms or " ".join(s.split()) in msf

    figm = json.loads((P / "figures/MANIFEST.json").read_text())["figures"]
    tabm = json.loads((P / "tables/MANIFEST.json").read_text())

    # 1. source integrity
    sources = dict(tabm["sources"])
    for v in figm.values():
        sources.update(v["sources"])
    # The manifests record the SHA-256 of the source bytes on the generating machine, where many text files were
    # CRLF on disk; git stores them LF (reproducibility/07_hashes_and_line_endings.md). A source passes if its bytes
    # match as they are, or after converting its line endings to CRLF or LF; the detail says which form matched.
    for rel, h in sorted(sources.items()):
        p = ROOT / rel
        how = None
        if p.exists():
            b = p.read_bytes()
            lf = b.replace(b"\r\n", b"\n")
            forms = {"as on disk": b, "CRLF form": lf.replace(b"\n", b"\r\n"), "LF form": lf}
            how = next((k for k, v in forms.items() if hashlib.sha256(v).hexdigest() == h), None)
        chk("1 sources", rel, how is not None, f"{h[:12]} ({how or 'no match'})")
        bad = rel.startswith("data/") or rel.endswith((".npy", ".npz", ".pt", ".pth"))
        chk("1 sources", f"{rel} is not data/array/checkpoint", not bad)

    # 2. files exist
    for name, v in figm.items():
        png = ROOT / v["png"]
        chk("2 files", v["png"], png.exists() and png.stat().st_size > 10_000, f"{png.stat().st_size if png.exists() else 0} bytes")
        if v["data"]:
            d = ROOT / v["data"]
            chk("2 files", v["data"], d.exists() and len(pd.read_csv(d)) == v["n_values"], f"{v['n_values']} rows")
    for fig in re.findall(r"`figures/(fig\d\d_[a-z0-9_]+\.png)`", ms):
        chk("2 files", f"manuscript Appendix E lists figures/{fig}", (P / "figures" / fig).exists())
    for t in tabm["tables"]:
        chk("2 files", f"tables/{t['name']}.md and .csv", (P / f"tables/{t['name']}.md").exists() and (P / f"tables/{t['name']}.csv").exists())
    chk("2 files", "manuscript cites paper/tables/INDEX.md and it exists", "INDEX.md" in ms and (P / "tables/INDEX.md").exists())
    for i in range(1, 10):
        chk("2 files", f"Figure {i} cited in manuscript text", f"**Figure {i}**" in ms or f"Figure {i})" in ms or f"(Figure {i}" in ms)

    # 3 and 4. figure values vs manuscript and vs sources
    def fig(name):
        return pd.read_csv(P / f"figures/data/{name}.csv")

    f3 = fig("fig03_pea")
    pe = {r["run"]: r for r in json.loads((ROOT / "results/qa/aggregate_test/primary.json").read_text())["per_seed"]}
    for r in f3.itertuples():
        s = f"| {r.mean:.5f} | [{r.ci_low:.5f}, {r.ci_high:.5f}] |"
        chk("3 fig vs manuscript", f"fig03 {r.run}", in_ms(s), s)
        chk("4 fig vs source", f"fig03 {r.run}", eq((r.mean, r.ci_low, r.ci_high), (pe[r.run]["mean"], pe[r.run]["ci_low"], pe[r.run]["ci_high"])))

    summ = {k: pd.read_csv(ROOT / f"results/qa/{k}/test/summary.csv").set_index("condition") for k in RUNS}
    f4 = fig("fig04_static_gates")
    t3 = {k: [f"{summ[k].loc[c, 'mean']:.3f}" for c in ("E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted", "E1d_optimal_const")] for k in RUNS}
    for k in RUNS:
        chk("3 fig vs manuscript", f"fig04 {k} = Table 3 row", in_ms(f"| {k} | " + " | ".join(
            f"{f4[(f4.run == k) & (f4.category == c)]['mean'].iloc[0]:.3f}" for c in
            ("E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted", "E1d_optimal_const")) + " |"))
    for r in f4.itertuples():
        chk("4 fig vs source", f"fig04 {r.run} {r.category}", eq((r.mean, r.ci_low, r.ci_high), tuple(summ[r.run].loc[r.category, ["mean", "ci_low", "ci_high"]])))
    e1e = [f"{f4[(f4.run == k) & (f4.category == 'E1e_token_table')]['mean'].iloc[0]:.5f}" for k in RUNS]
    chk("3 fig vs manuscript", "fig04 E1e = Table 2 S1", all(in_ms(x) for x in e1e), ", ".join(e1e))

    eqa = pd.read_csv(ROOT / "results/qa/aggregate_test/exploratory_qa.csv").set_index(["run", "test"])
    sec = pd.read_csv(ROOT / "results/qa/aggregate_test/secondary.csv").set_index(["run", "test"])
    f5 = fig("fig05_shuffling")
    for r in f5.itertuples():
        srcdf = sec if r.category.startswith("S3") else eqa
        chk("4 fig vs source", f"fig05 {r.run} {r.category}", eq((r.mean, r.ci_low, r.ci_high), tuple(srcdf.loc[(r.run, r.category), ["mean", "ci_low", "ci_high"]])))
    for c, lab in (("E2_across_joint_avg5", "across/joint"), ("E2_across_indep_avg5", "indep"),
                   ("E2_within_joint_avg5", "within"), ("E2_position_joint_avg5", "position")):
        v = [f5[(f5.run == k) & (f5.category == c)]["mean"].iloc[0] for k in RUNS]
        s = f"{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}"
        chk("3 fig vs manuscript", f"fig05 {lab} (§11.2)", in_ms(s), s)

    f6 = fig("fig06_gain_comp")
    e4 = pd.read_csv(ROOT / "results/qa/aggregate_test/exploratory_all.csv")
    e4 = e4[e4.analysis == "E4_effect"].set_index(["run", "test"])
    for k in RUNS:
        for cond, lab in (("E1d", "E1d per-layer fit"), ("E3gain", "E3-gain")):
            s = f"| {k} | {lab} | " + " | ".join(f"{f6[(f6.run == k) & (f6.category == f'E4_L{l}_total_{cond}')]['mean'].iloc[0]:.3f}" for l in range(4)) + " |"
            chk("3 fig vs manuscript", f"fig06 {k} {cond} = Table 4 row", in_ms(s), s)
    for c, lab in (("E3_gain_fixed", "E3-gain"), ("E3_comp_fixed", "E3-comp")):
        v = [f6[(f6.run == k) & (f6.category == c)]["mean"].iloc[0] for k in RUNS]
        chk("3 fig vs manuscript", f"fig06 {lab} (§10.2)", in_ms(f"{v[0]:.3f}, {v[1]:.3f} and {v[2]:.3f}"))
    for r in f6.itertuples():
        if r.category.startswith("E4"):
            ok = eq((r.mean, r.ci_low, r.ci_high), tuple(e4.loc[(r.run, r.category), ["mean", "ci_low", "ci_high"]]))
        else:
            ok = eq((r.mean, r.ci_low, r.ci_high), tuple(summ[r.run].loc[r.category, ["mean", "ci_low", "ci_high"]]))
        chk("4 fig vs source", f"fig06 {r.run} {r.category}", ok)

    d1 = pd.read_csv(ROOT / "results/phase6_stage3/out/d1_independent.csv").set_index(["run", "condition"])
    f7 = fig("fig07_d1")
    for r in f7.itertuples():
        x = d1.loc[(r.run, "E1d_optimal_const")]
        if r.category == "clean minus all":
            exp = (x.diff_clean_minus_all, x.diff_ci_low, x.diff_ci_high)
            s = f"{u(f'{r.mean:+.5f}')} [{u(f'{r.ci_low:+.5f}')}, {u(f'{r.ci_high:+.5f}')}]"
        else:
            kind = r.category.split()[1]
            exp = (x[f"mean_{kind}"], x[f"ci_low_{kind}"], x[f"ci_high_{kind}"])
            s = f"{r.mean:.5f} [{r.ci_low:.5f}, {r.ci_high:.5f}]"
        chk("4 fig vs source", f"fig07 {r.run} {r.category}", eq((r.mean, r.ci_low, r.ci_high), tuple(exp)))
        chk("3 fig vs manuscript", f"fig07 {r.run} {r.category} (Table 7)", in_ms(s), s)

    pil = pd.read_csv(ROOT / "results/qb/pilot_losses.csv")
    rep = pd.read_csv(ROOT / "results/qb_swiglu_rep/rep_losses_devtest.csv")
    f8 = fig("fig08_qb")
    for r in f8.itertuples():
        if r.category.startswith("Q-B"):
            x = pil[(pil.split == "test") & (pil.arm == r.run)].iloc[0]
            s = f"| {u(f'{r.mean:+.5f}')} | [{u(f'{r.ci_low:+.5f}')}, {u(f'{r.ci_high:+.5f}')}] |"
        else:
            split, arm = r.category.split()[1], r.category.split()[2]
            df = pil if arm.endswith("s1") else rep
            x = df[(df.split == split) & (df.arm == arm)].iloc[0]
            s = f"{u(f'{r.mean:.4f}')} | [{u(f'{r.ci_low:.4f}')}, {u(f'{r.ci_high:.4f}')}]"
        chk("4 fig vs source", f"fig08 {r.category}", eq((r.mean, r.ci_low, r.ci_high), (x.diff_vs_moa, x.ci95_window_low, x.ci95_window_high)))
        chk("3 fig vs manuscript", f"fig08 {r.category} (Table 5/6)", in_ms(s), s)

    rout = pd.read_csv(ROOT / "results/qa/aggregate_test/routing_descriptives.csv")
    e5 = pd.read_csv(ROOT / "results/qa/aggregate_test/e5_categories.csv")
    f9 = fig("fig09_routing")
    n_ok = 0
    for r in f9.itertuples():
        if r.category.startswith("E5"):
            q = r.category.split()[-1]
            v = e5[(e5.run == r.run) & (e5.condition == "E1d_optimal_const") & (e5.category == q)].raw_mean_in.iloc[0]
        else:
            m = re.match(r"(\w+) L(\d) branch (\w)", r.category)
            v = rout[(rout.run == r.run) & (rout.layer == int(m.group(2))) & (rout.branch == m.group(3))][m.group(1)].iloc[0]
        n_ok += abs(v - r.mean) <= TOL
    chk("4 fig vs source", f"fig09 all {len(f9)} values", n_ok == len(f9), f"{n_ok}/{len(f9)}")
    for col, lay, s in (("r2_token_table", 0, "97–98%"), ("r2_token_table", 3, "55–61%"), ("gain_cv", 0, "0.52–0.72"),
                        ("gain_cv", 3, "0.12–0.16")):
        sub = f9[f9.category.str.startswith(f"{col} L{lay}")]["mean"]
        scale, d = (100, 0) if col.startswith("r2") else (1, 2)
        got = f"{sub.min() * scale:.{d}f}–{sub.max() * scale:.{d}f}" + ("%" if col.startswith("r2") else "")
        chk("3 fig vs manuscript", f"fig09 {col} L{lay} range (§11.5)", got == s and in_ms(s), got)
    ce = f9[f9.category.str.startswith("comp_entropy_mean")]["mean"]
    chk("3 fig vs manuscript", "fig09 composition entropy range (§11.5)", f"{ce.min():.2f}–{ce.max():.2f}" == "0.79–0.90", f"{ce.min():.3f}–{ce.max():.3f}")

    # 5. tables vs manuscript
    def md_rows(name):
        lines = (P / f"tables/{name}.md").read_text(encoding="utf-8").splitlines()
        return [l for l in lines if l.startswith("| ") and not l.startswith("| Seed") and not l.startswith("| Endpoint")
                and not l.startswith("| Row") and "**" not in l]

    for name, mtab in (("tab04_pea", "Table 1"), ("tab05_secondary", "Table 2"), ("tab06_d1", "Table 7")):
        for l in md_rows(name):
            chk("5 tables vs manuscript", f"{name} row in {mtab}", in_ms(l), l[:60])
    for l in md_rows("tab07_qb"):
        if l.startswith("| seed"):
            cells = [c.strip() for c in l.strip("|").split("|")]
            chk("5 tables vs manuscript", f"tab07 {cells[0]} in Table 6", in_ms(f"{cells[2]} | {cells[3]}"), cells[0])
        else:
            chk("5 tables vs manuscript", "tab07 Q-B row in Table 5", in_ms(l), l[:60])
    t1 = pd.read_csv(P / "tables/tab01_model_config.csv")
    for ffn, n in t1.groupby("ffn").n_params.first().items():
        chk("5 tables vs manuscript", f"tab01 {ffn} params in §5.3", in_ms(f"| {n:,} |"), f"{n:,}")
    t2 = pd.read_csv(P / "tables/tab02_splits.csv")
    for r in t2.itertuples():
        chk("5 tables vs manuscript", f"tab02 {r.split} in §6", in_ms(f"| {r.articles:,} | {r.tokens:,} |"))

    n_fail = sum(not ok for *_, ok, _ in res)
    by = {}
    for g, *_r in res:
        by.setdefault(g, [0, 0])
        by[g][0] += 1
    for g, _l, ok, _d in res:
        by[g][1] += ok
    lines = [f"{len(res)} checks, {n_fail} failed", ""] + [f"- {g}: {p}/{n} pass" for g, (n, p) in by.items()] + [""]
    lines += [f"- {'PASS' if ok else 'FAIL'} [{g}] {lab}" + (f" — `{d}`" if d else "") for g, lab, ok, d in res]
    rep_text = "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(rep_text, encoding="utf-8")
    print("\n".join(lines[: len(by) + 2]))
    if n_fail:
        print("\n".join(l for l in lines if l.startswith("- FAIL")))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
