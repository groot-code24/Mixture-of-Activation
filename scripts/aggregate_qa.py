"""Cross-seed aggregation and preregistered decision rules (prereg Section 6).

    python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test

Writes results/qa/aggregate_<split>/{primary.json, secondary.csv, exploratory.csv, e2_by_type.csv}.
"""
from __future__ import annotations

import argparse
import json

from pathlib import Path

import numpy as np
import pandas as pd

from moa_causal.statistics.inference import SESOI, bh, holm, paired_summary, window_sums

ROOT = Path(__file__).resolve().parents[1]


def load_dnll(run, split, cond):
    return np.load(ROOT / "results/qa" / run / split / "conds" / f"{cond}.npz")["dnll"].astype(np.float64)


def ratio_ci(num: np.ndarray, den: np.ndarray, B=10_000, seed=0):
    """Bootstrap CI of mean(num)/mean(den) with a shared window resample."""
    sn, c = window_sums(num)
    sd, _ = window_sums(den)
    rng = np.random.default_rng(seed)
    n = len(c)
    w = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    r = (w @ sn) / (w @ sd)
    return float(sn.sum() / sd.sum()), *map(float, np.quantile(r, [0.025, 0.975]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    a = ap.parse_args()
    out = ROOT / "results/qa" / f"aggregate_{a.split}"
    out.mkdir(parents=True, exist_ok=True)

    # ---------------- PE-A
    pe = []
    for r in a.runs:
        s = paired_summary(load_dnll(r, a.split, "E1d_optimal_const"))
        pe.append({"run": r, **s})
    ph = holm(np.array([p["p_signflip"] for p in pe]))
    for p, h in zip(pe, ph):
        p["p_holm"] = float(h)
    supported = all(p["p_holm"] < 0.05 and p["mean"] > SESOI for p in pe)
    redundant = all(p["tost_equivalent"] for p in pe)
    verdict = "SUPPORTED" if supported else ("REDUNDANT" if redundant else "INCONCLUSIVE")
    strong = supported and all(p["ci_low"] > SESOI for p in pe)
    primary = {"endpoint": "PE-A: dNLL(E1d optimal constant, all layers) on " + a.split, "sesoi": SESOI,
               "per_seed": pe, "verdict": verdict, "strongly_supported": strong}
    (out / "primary.json").write_text(json.dumps(primary, indent=2))
    print(json.dumps({"verdict": verdict, "strong": strong, "means": [p["mean"] for p in pe]}, indent=2))

    # ---------------- secondary family (Holm within family, per seed)
    sec = []
    for r in a.runs:
        e1d = load_dnll(r, a.split, "E1d_optimal_const")
        e1e = load_dnll(r, a.split, "E1e_token_table")
        g, c = load_dnll(r, a.split, "E3_gain_fixed"), load_dnll(r, a.split, "E3_comp_fixed")
        tok = load_dnll(r, a.split, "E2_token_joint_s0")
        rows = [("S1_token_table_dNLL", paired_summary(e1e)),
                ("S2_gain_minus_comp", paired_summary(g - c)),
                ("S3_token_matched_shuffle_dNLL", paired_summary(tok))]
        ph = holm(np.array([x["p_signflip"] for _, x in rows]))
        ratio, lo, hi = ratio_ci(e1e, e1d)
        for (name, s), h in zip(rows, ph):
            sec.append({"run": r, "test": name, **s, "p_holm": float(h)})
        sec.append({"run": r, "test": "S1_ratio_tokentable_over_optconst", "mean": ratio, "ci_low": lo, "ci_high": hi})
    pd.DataFrame(sec).to_csv(out / "secondary.csv", index=False)

    # ---------------- exploratory (BH across everything else)
    rows = []
    for r in a.runs:
        df = pd.read_csv(ROOT / "results/qa" / r / a.split / "summary.csv")
        df["run"] = r
        rows.append(df)
    allc = pd.concat(rows, ignore_index=True)
    excl = {"E1d_optimal_const", "E1e_token_table", "E3_gain_fixed", "E3_comp_fixed", "E2_token_joint_s0"}
    ex = allc[~allc.condition.isin(excl)].copy()
    ex["q_bh"] = bh(ex.p_signflip.values)
    ex.to_csv(out / "exploratory.csv", index=False)

    # E2 aggregated over permutation seeds (mean of means and range)
    e2 = allc[allc.condition.str.startswith("E2_")].copy()
    e2["type"] = e2.condition.str.replace(r"_s\d+$", "", regex=True)
    agg = e2.groupby(["run", "type"]).agg(mean=("mean", "mean"), min=("mean", "min"), max=("mean", "max"),
                                          kl=("kl_mean", "mean"), flip=("flip_rate", "mean")).reset_index()
    agg.to_csv(out / "e2_by_type.csv", index=False)
    print(agg.pivot(index="type", columns="run", values="mean").round(4).to_string())


if __name__ == "__main__":
    main()
