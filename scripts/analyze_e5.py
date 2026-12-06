"""E5 token-category analysis (prereg Section 7) and D1 contamination robustness (deviations.md).

    python scripts/analyze_e5.py --runs moa_s1 moa_s2 moa_s3 --split test [--limit N]

Inputs are verified exactly as in aggregate_qa.py (provenance C2, preregistered condition set C1).
E2-across-joint enters as the window-level average over permutation seeds 0-4 (D2); D1 uses the S3
quantity averaged the same way. `q_bh_e5_family` is the separate-family sensitivity (D4); the reported
q-value comes from the global exploratory family formed by scripts/exploratory_bh.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from tokenizers import Tokenizer

from moa_causal.analysis.categories import freq_quintiles, token_categories, vocab_classes
from moa_causal.data.wikitext import load_split
from moa_causal.evaluation.runner import all_windows
from moa_causal.evaluation import qa_conditions as qc
from moa_causal.statistics.inference import bh, cluster_ols, paired_summary

ROOT = Path(__file__).resolve().parents[1]
MIN_CATEGORY_TOKENS = 50  # categories with fewer target tokens are reported as excluded
AVG5 = {"E2_across_joint_avg5": [qc.e2_name("across", True, s) for s in qc.E2_SEEDS_ALL_LAYER],
        "E2_token_joint_avg5": [qc.e2_name("token", True, s) for s in qc.E2_SEEDS_ALL_LAYER]}
E5_CONDS = ["E1d_optimal_const", "E1e_token_table", "E2_across_joint_avg5", "E3_gain_fixed", "E3_comp_fixed"]
ROBUST_CONDS = ["E1d_optimal_const", "E1e_token_table", "E3_gain_fixed", "E3_comp_fixed", "E2_token_joint_avg5"]


def cond_dnll(rd, cond):
    return rd.avg(AVG5[cond]) if cond in AVG5 else rd.dnll(cond)


def contamination_mask(split: str, T: int, n_windows: int) -> np.ndarray:
    """True where the 13-gram ending at the target token occurs in train. Shape [N, T]."""
    import importlib.util
    spec = importlib.util.spec_from_file_location("contam", ROOT / "scripts/contamination.py")
    c = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(c)
    ids = np.asarray(load_split(ROOT / "data", split))
    hit = c.overlap(ids, "train")  # hit[j] covers ids[j : j+13], target index j+12
    seen = np.zeros(len(ids), dtype=bool)
    seen[12 : 12 + len(hit)] = hit
    tgt = np.arange(n_windows)[:, None] * T + np.arange(T)[None, :] + 1
    return seen[tgt]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="pipeline test on smoke outputs; never results")
    a = ap.parse_args()
    from aggregate_qa import RunData, check_consistency, out_name

    rds = [RunData(ROOT, r, a.split, a.limit, a.smoke) for r in a.runs]
    check_consistency(rds)
    out = ROOT / "results/qa" / f"aggregate_{out_name(a.split, a.limit, a.smoke)}"
    out.mkdir(parents=True, exist_ok=True)

    tok = Tokenizer.from_file(str(ROOT / "data/processed/wikitext103/bpe8192.json"))
    V = tok.get_vocab_size()
    cal = np.asarray(load_split(ROOT / "data", "calibration"))
    cnt = np.bincount(cal.astype(np.int64), minlength=V)
    log_freq = np.log((cnt + 1) / (cnt.sum() + V))
    vc, quint = vocab_classes(tok), freq_quintiles(cal, V)
    T = 256
    win = all_windows(load_split(ROOT / "data", a.split), T, a.limit).numpy()
    cc = token_categories(win, vc, quint, log_freq)
    cats, cov = cc["cats"], cc["cov"]
    N = win.shape[0]
    for rd in rds:
        if rd.dnll("E1d_optimal_const").shape != (N, T):
            raise SystemExit(f"{rd.run}: outputs cover {rd.dnll('E1d_optimal_const').shape}, windows are {(N, T)}")
    clusters = np.repeat(np.arange(N), T)
    counts = {k: int(v.sum()) for k, v in cats.items()}
    excluded = sorted(k for k, v in counts.items() if v < MIN_CATEGORY_TOKENS)
    (out / "e5_category_counts.json").write_text(json.dumps(
        {"counts": counts, "min_tokens": MIN_CATEGORY_TOKENS, "excluded": excluded, "n_windows": N}, indent=2))

    rows = []
    for rd in rds:
        r = rd.run
        nat = np.load(rd.dir / "native_nll.npy").astype(np.float64).ravel()
        for cond in E5_CONDS:
            d = cond_dnll(rd, cond).ravel()
            for name, ind in cats.items():
                x = ind.ravel().astype(np.float64)
                if x.sum() < MIN_CATEGORY_TOKENS:
                    continue
                cols = [np.ones_like(x), x, nat, cov["log_freq"].ravel()]
                if not name.startswith("pos_"):
                    pb = cov["pos_bin"].ravel()
                    cols += [(pb == 1).astype(float), (pb == 2).astype(float)]
                beta, se = cluster_ols(d, np.column_stack(cols), clusters)
                z = beta[1] / se[1]
                rows.append({"run": r, "condition": cond, "category": name, "n_tokens": int(x.sum()),
                             "raw_mean_in": float(d[x == 1].mean()), "raw_mean_out": float(d[x == 0].mean()),
                             "beta_adj": float(beta[1]), "se": float(se[1]), "p": float(2 * stats.norm.sf(abs(z)))})
    df = pd.DataFrame(rows)
    df["q_bh_e5_family"] = bh(df.p.values)  # D4: separate-family sensitivity
    df.to_csv(out / "e5_categories.csv", index=False)
    piv = df.pivot_table(index="category", columns=["condition"], values="beta_adj", aggfunc="mean")
    print(piv.round(4).to_string())

    # D1: contamination robustness
    mask = ~contamination_mask(a.split, T, N)
    rob = []
    for rd in rds:
        r = rd.run
        for cond in ROBUST_CONDS:
            d = cond_dnll(rd, cond)
            full, clean = paired_summary(d), paired_summary(d, mask)
            rob.append({"run": r, "condition": cond, "mean_all": full["mean"], "mean_clean": clean["mean"],
                        "ci_low_clean": clean["ci_low"], "ci_high_clean": clean["ci_high"],
                        "frac_excluded": float(1 - mask.mean())})
    pd.DataFrame(rob).to_csv(out / "d1_contamination_robustness.csv", index=False)
    print(pd.DataFrame(rob).round(4).to_string())


if __name__ == "__main__":
    main()
