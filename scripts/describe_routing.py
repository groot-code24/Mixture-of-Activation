"""Descriptive statistics of native routing (no interventions): per layer and branch.

    python scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test

* mean composition per activation, dominant-activation frequency (calibration, from fit stage)
* gain quantiles, composition entropy (normalised by log K), on the given split
* out-of-sample R^2 of gates from token identity (calibration table) and position (split-half)
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from moa_causal.data.wikitext import load_split
from moa_causal.evaluation.runner import all_windows
from moa_causal.models import ACT_NAMES, decompose

ROOT = Path(__file__).resolve().parents[1]
K = len(ACT_NAMES)


def r2(values: np.ndarray, pred: np.ndarray) -> float:
    """Out-of-sample share of gate variance explained by a predictor (summed over columns)."""
    return float(1 - ((values - pred) ** 2).sum() / ((values - values.mean(0)) ** 2).sum())


def split_half_group_pred(values: np.ndarray, groups: np.ndarray, fold: np.ndarray) -> np.ndarray:
    """Predict fold-1 rows by group means estimated on fold-0 rows (falls back to fold-0 mean)."""
    G = groups.max() + 1
    s = np.zeros((G, values.shape[1]))
    c = np.zeros(G)
    m0 = fold == 0
    np.add.at(s, groups[m0], values[m0])
    np.add.at(c, groups[m0], 1)
    mean0 = values[m0].mean(0)
    means = np.where(c[:, None] > 0, s / np.maximum(c, 1)[:, None], mean0)
    return means[groups[~m0]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    a = ap.parse_args()
    win = all_windows(load_split(ROOT / "data", a.split), 256, a.limit).numpy()
    sdir = a.split if a.limit is None else f"{a.split}_limit{a.limit}"
    ids = win[:, :-1].ravel()
    pos = np.broadcast_to(np.arange(256), win[:, :-1].shape).ravel()
    rows, comp_rows = [], []
    for r in a.runs:
        fit = torch.load(ROOT / "results/qa" / r / "fit" / "fit.pt", weights_only=False)
        st = fit["stats"]
        g = torch.load(ROOT / "results/qa" / r / sdir / "native_gates_fp16.pt").float()  # [L,N,T,2K]
        table = fit["token_table"].numpy()
        L = g.shape[0]
        fold = np.repeat(np.arange(g.shape[1]) % 2, g.shape[2])
        for l in range(L):
            gl = g[l].reshape(-1, 2 * K)
            gains, comps = decompose(gl)
            for b, (lo, name) in enumerate(((0, "y"), (K, "z"))):
                c = comps[:, lo : lo + K].clamp_min(1e-12)
                ent = (-(c * c.log()).sum(-1) / np.log(K)).numpy()
                q = np.quantile(gains[:, b].numpy(), [0.05, 0.5, 0.95])
                rows.append({"run": r, "layer": l, "branch": name,
                             "gain_q05": q[0], "gain_median": q[1], "gain_q95": q[2],
                             "gain_cv": float(gains[:, b].std() / gains[:, b].mean()),
                             "comp_entropy_mean": float(ent.mean()), "comp_entropy_q05": float(np.quantile(ent, 0.05)),
                             # token: calibration-fitted shrunk table (out-of-sample on this split)
                             "r2_token_table": r2(gl[:, lo : lo + K].numpy(), table[l][ids][:, lo : lo + K]),
                             # position: means from even windows, evaluated on odd windows
                             "r2_position_splithalf": r2(gl[:, lo : lo + K].numpy()[fold == 1],
                                                         split_half_group_pred(gl[:, lo : lo + K].numpy(), pos, fold))})
                for k in range(K):
                    comp_rows.append({"run": r, "layer": l, "branch": name, "activation": ACT_NAMES[k],
                                      "mean_comp": float(st["mean_comp"][l, lo + k]),
                                      "dominant_freq": float(st["dom_freq"][l, lo + k]),
                                      "mean_gate": float(st["layer_mean"][l, lo + k])})
    out = ROOT / "results/qa" / f"aggregate_{sdir}"
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out / "routing_descriptives.csv", index=False)
    pd.DataFrame(comp_rows).to_csv(out / "routing_composition.csv", index=False)
    print(pd.DataFrame(rows).round(3).to_string())


if __name__ == "__main__":
    main()
