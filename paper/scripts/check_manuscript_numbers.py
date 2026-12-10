"""Check the numbers in paper/manuscript.md against the tracked result files.

Each check formats a value from its source file the way the manuscript prints it and confirms that the exact
string occurs in the manuscript. Read-only: it opens tracked result files and the manuscript, and writes nothing
unless --out is given.

Usage: python paper/scripts/check_manuscript_numbers.py [--out report.md]
"""
from __future__ import annotations

import argparse
import json
import sys
sys.stdout.reconfigure(encoding="utf-8")
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
MS = ROOT / "paper" / "manuscript.md"
R = ROOT / "results"
SESOI = 0.005
RUNS = ("moa_s1", "moa_s2", "moa_s3")


def u(s: str) -> str:
    """Use the manuscript's Unicode minus sign."""
    return s.replace("-", "−")


def f(x: float, d: int, sign: bool = False) -> str:
    return u(f"{x:+.{d}f}" if sign else f"{x:.{d}f}")


def ci(lo: float, hi: float, d: int, sign: bool = False) -> str:
    return f"[{f(lo, d, sign)}, {f(hi, d, sign)}]"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()

    text = MS.read_text(encoding="utf-8")
    flat = " ".join(text.split())
    results: list[tuple[str, str, bool]] = []

    def check(label: str, s: str) -> None:
        results.append((label, s, s in text or " ".join(s.split()) in flat))

    # ---- sources
    primary = json.loads((R / "qa/aggregate_test/primary.json").read_text())
    pe = {r["run"]: r for r in primary["per_seed"]}
    sec = pd.read_csv(R / "qa/aggregate_test/secondary.csv")
    sec = {(r.run, r.test): r for r in sec.itertuples()}
    summ = {k: pd.read_csv(R / f"qa/{k}/test/summary.csv").set_index("condition") for k in RUNS}
    eqa = pd.read_csv(R / "qa/aggregate_test/exploratory_qa.csv")
    eqa = {(r.run, r.test): r for r in eqa.itertuples()}
    eall = pd.read_csv(R / "qa/aggregate_test/exploratory_all.csv")
    pilot = pd.read_csv(R / "qb/pilot_losses.csv")
    rep = pd.read_csv(R / "qb_swiglu_rep/rep_losses_devtest.csv")
    d1 = pd.read_csv(R / "phase6_stage3/out/d1_independent.csv").set_index(["run", "condition"])
    d1s = json.loads((R / "phase6_stage3/out/d1_summary.json").read_text())
    rout = pd.read_csv(R / "qa/aggregate_test/routing_descriptives.csv")
    lr = json.loads((R / "lr_selection.json").read_text())
    conv = {k: json.loads((R / f"convergence_audit/e1d_{k}.json").read_text()) for k in RUNS}

    def nll(split: str, arm: str) -> float:
        for df in (pilot, rep):
            m = df[(df.split == split) & (df.arm == arm)]
            if len(m):
                return float(m.nll.iloc[0])
        raise KeyError(arm)

    # ---- Table 1 and abstract
    for k in RUNS:
        r = pe[k]
        assert abs(r["p_signflip"] - 1 / 10001) < 1e-15 and abs(r["p_holm"] - 3 / 10001) < 1e-15, k
        row = (f"| {k} | {nll('test', k):.4f} | {r['mean']:.5f} | {ci(r['ci_low'], r['ci_high'], 5)} | "
               f"{r['d_z']:.2f} | 1/10,001 (< 1e-4) | 3/10,001 (≈ 3.0e-4) | {r['mean'] / SESOI:.1f} |")
        check(f"Table 1 {k}", row)
        check(f"abstract PE-A CI {k}", ci(r["ci_low"], r["ci_high"], 3))
    check("abstract PE-A means", f"{pe['moa_s1']['mean']:.3f}, {pe['moa_s2']['mean']:.3f}")
    check("abstract PE-A means (s3)", f"and {pe['moa_s3']['mean']:.3f} nats/token")
    check(">= 24 x SESOI", f"{min(r['mean'] for r in pe.values()) / SESOI:.1f}")

    # ---- Table 2
    for k in RUNS:
        for test, d in (("S1_token_table_dNLL", 5), ("S2_gain_minus_comp", 5),
                        ("S3_token_matched_shuffle_dNLL", 5), ("S1_ratio_tokentable_over_optconst", 3)):
            key = next(t for (rr, t) in sec if rr == k and t.startswith(test[:20]))
            r = sec[(k, key)]
            if r.role.startswith("secondary (Holm"):
                assert abs(r.p_signflip - 1 / 10001) < 1e-15 and abs(r.p_holm - 3 / 10001) < 1e-15
            check(f"Table 2 {k} {test}", f"{r.mean:.{d}f} {ci(r.ci_low, r.ci_high, d)}")

    # ---- Table 3 and E3 means
    for k in RUNS:
        s = summ[k]["mean"]
        check(f"Table 3 {k}", f"| {k} | {s['E1a_global_mean']:.3f} | {s['E1b_layer_mean']:.3f} | "
                              f"{s['E1c_freq_weighted']:.3f} | {s['E1d_optimal_const']:.3f} |")
    for cond, label in (("E3_gain_fixed", "E3-gain"), ("E3_comp_fixed", "E3-comp"), ("E3_swap_dominant", "E3-swap")):
        v = [summ[k]["mean"][cond] for k in RUNS]
        check(f"{label} means", f"{v[0]:.3f}, {v[1]:.3f} and {v[2]:.3f}")

    # ---- E2 (section 11.2)
    for test, label in (("E2_across_joint_avg5", "across/joint"), ("E2_across_indep_avg5", "indep"),
                        ("E2_within_joint_avg5", "within"), ("E2_position_joint_avg5", "position")):
        v = [eqa[(k, test)].mean for k in RUNS]
        check(f"E2 {label}", f"{v[0]:.3f}, {v[1]:.3f}, {v[2]:.3f}")
    ti = [eqa[(k, "E2_token_indep_avg5")].mean for k in RUNS]
    check("E2 token/indep range", f"{min(ti):.3f}–{max(ti):.3f}")

    # ---- Table 4 and gate-propagated component
    e4 = eall[eall.analysis == "E4_effect"].set_index(["run", "test"])["mean"]
    for k in RUNS:
        for cond, label in (("E1d", "E1d per-layer fit"), ("E3gain", "E3-gain")):
            v = [e4[(k, f"E4_L{l}_total_{cond}")] for l in range(4)]
            check(f"Table 4 {k} {cond}", f"| {k} | {label} | " + " | ".join(f"{x:.3f}" for x in v) + " |")
    gp = [e4[(k, "E4_L0_total_E1b")] - e4[(k, "E4_L0_direct_E1b")] for k in RUNS]
    check("gate-propagated E1b L0", ", ".join(f(x, 4) for x in gp[:2]) + f" and {f(gp[2], 4)}")
    het = eall[eall.analysis == "E4_heterogeneity"]
    check("Wald min", f"χ²₃ ≥ {int(het.wald.min()):,}")
    assert len(het) == 30 and (het.p == 0).all()

    # ---- BH family
    disc = int(eall.discovery_global.sum())
    check("BH discoveries", f"{disc} of the 630")
    dose = eall[eall.analysis == "E3dose"]
    check("dose discoveries", f"{int(dose.discovery_global.sum())} of {len(dose)} conditions")

    # ---- Table 5 (Q-B pilot)
    t5 = pilot[pilot.split == "test"]
    check("Table 5 moa_s1", f"| moa_s1 (ref.) | {nll('test', 'moa_s1'):.5f} |")
    for r in t5[t5.arm != "moa_s1"].itertuples():
        check(f"Table 5 {r.arm}", f"| {r.arm} | {r.nll:.5f} | {f(r.diff_vs_moa, 5, True)} | "
                                 f"{ci(r.ci95_window_low, r.ci95_window_high, 5, True)} | "
                                 f"{ci(r.ci95_token_low, r.ci95_token_high, 5, True)} |")
    dv = pilot[pilot.split == "dev"].set_index("arm")["diff_vs_moa"]
    for arm in ("swiglu_s1", "la_s1", "gain_s1", "comp_s1"):
        check(f"Q-B dev {arm}", f"{arm.split('_')[0]} {f(dv[arm], 4, dv[arm] > 0)}")

    # ---- Table 6 (D7)
    def pair(split: str, k: int):
        df = pilot if k == 1 else rep
        r = df[(df.split == split) & (df.arm == f"swiglu_s{k}")].iloc[0]
        return r
    deltas = []
    for k in (1, 2, 3):
        t, d = pair("test", k), pair("dev", k)
        deltas.append(t.diff_vs_moa)
        check(f"Table 6 seed {k}", f"| {k} | {t.nll:.4f} | {nll('test', f'moa_s{k}'):.4f} | {f(t.diff_vs_moa, 4)} | "
                                  f"{ci(t.ci95_window_low, t.ci95_window_high, 4)} | {f(d.diff_vs_moa, 4)} | "
                                  f"{ci(d.ci95_window_low, d.ci95_window_high, 4)} |")
        assert t.ci95_window_high < 0 and t.ci95_token_high < 0
    check("D7 mean", f"mean {f(sum(deltas) / 3, 4)}")

    # ---- Table 7 (D1)
    for k in RUNS:
        r = d1.loc[(k, "E1d_optimal_const")]
        check(f"Table 7 {k}", f"| {k} | {r.mean_all:.5f} {ci(r.ci_low_all, r.ci_high_all, 5)} | "
                              f"{r.mean_clean:.5f} {ci(r.ci_low_clean, r.ci_high_clean, 5)} | "
                              f"{f(r.diff_clean_minus_all, 5, True)} {ci(r.diff_ci_low, r.diff_ci_high, 5, True)} | "
                              f"{r.mean_contaminated:.5f} {ci(r.ci_low_contam, r.ci_high_contam, 5)} |")
    check("D1 excluded", f"{d1s['excluded_targets']:,} of {d1s['scored_targets']:,} targets ({100 * d1s['frac_excluded']:.2f}%)")
    check("13-gram overlap", f"{100 * d1s['test_13gram_frac_seen']:.2f}% of test 13-grams")

    # ---- routing descriptives (section 11.5)
    def rng(col, layer, scale=1.0, d=0):
        v = rout[rout.layer == layer][col] * scale
        return f"{v.min():.{d}f}–{v.max():.{d}f}"
    check("r2 L0", f"{rng('r2_token_table', 0, 100)}% of gate variance in layer 0")
    check("r2 L1", f"{rng('r2_token_table', 1, 100)}% in layer 1")
    check("r2 L2", f"{rng('r2_token_table', 2, 100)}% in layer 2")
    check("r2 L3", f"{rng('r2_token_table', 3, 100)}% in layer 3")
    check("gain cv L0", f"from {rng('gain_cv', 0, 1, 2)} in layer 0")
    check("gain cv L3", f"to {rng('gain_cv', 3, 1, 2)} in layer")

    # ---- LR sweep and convergence
    sw = lr["sweep"]
    check("LR 0.002 losses", f"moa {sw['moa']['0.002']:.3f}, la {sw['la']['0.002']:.3f} and swiglu {sw['swiglu']['0.002']:.3f}")
    check("LR 0.001 losses", f"{sw['moa']['0.001']:.3f}, {sw['la']['0.001']:.3f} and {sw['swiglu']['0.001']:.3f}")
    g = [conv[k]["G"] for k in RUNS]
    check("convergence G", f"{g[0]:.5f}, {g[1]:.5f} and {g[2]:.5f}")
    fr = [100 * conv[k]["fraction_of_improvement_achieved_by_frozen"] for k in RUNS]
    check("convergence share", f"{min(fr):.1f}–{max(fr):.1f}%")

    # ---- parameter counts
    for arm in ("moa", "la", "gain", "comp", "swiglu"):
        m = json.loads((R / f"runs/{arm}_s1/manifest.json").read_text())
        check(f"params {arm}", f"| `{arm}` |")
        check(f"params {arm} value", f"{m['n_params']:,} |")

    n_fail = sum(not ok for *_, ok in results)
    lines = [f"- {'PASS' if ok else 'FAIL'}: {label}: `{s}`" for label, s, ok in results]
    report = f"{len(results)} checks, {n_fail} failed\n\n" + "\n".join(lines) + "\n"
    if args.out:
        args.out.write_text(report, encoding="utf-8")
    print(report if n_fail else f"{len(results)} checks, all PASS")
    if n_fail:
        print("\n".join(l for l in lines if l.startswith("- FAIL")))
    return 1 if n_fail else 0


if __name__ == "__main__":
    sys.exit(main())
