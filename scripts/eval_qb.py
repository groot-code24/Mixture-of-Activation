"""Q-B pilot (prereg Section 6, PE-B): test/dev loss per training arm, single seed, descriptive.
CIs are window-bootstrap CIs of the paired per-token difference: evaluation noise only, NOT training
variance (one seed per arm).

    python scripts/eval_qb.py --ref moa_s1 --arms la_s1 swiglu_s1 gain_s1 comp_s1
"""
import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from moa_causal.data.wikitext import load_split
from moa_causal.evaluation.runner import all_windows, load_run, token_nll
from moa_causal.statistics.inference import paired_summary

ROOT = Path(__file__).resolve().parents[1]


@torch.no_grad()
def per_token_nll(run, windows, bs=32):
    m = load_run(ROOT / "results/runs" / run)
    out = torch.empty(windows.shape[0], windows.shape[1] - 1)
    for i in range(0, len(windows), bs):
        w = windows[i : i + bs]
        out[i : i + bs] = token_nll(m(w[:, :-1]), w[:, 1:])
    return out.numpy().astype(np.float64)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="moa_s1")
    ap.add_argument("--arms", nargs="+", required=True)
    a = ap.parse_args()
    torch.set_num_threads(8)
    rows = []
    for split in ("dev", "test"):
        win = all_windows(load_split(ROOT / "data", split), 256)
        ref = per_token_nll(a.ref, win)
        rows.append({"split": split, "arm": a.ref, "nll": ref.mean(), "ppl": float(np.exp(ref.mean()))})
        for arm in a.arms:
            if not (ROOT / "results/runs" / arm / "final.pt").exists():
                continue
            x = per_token_nll(arm, win)
            s = paired_summary(x - ref)
            rows.append({"split": split, "arm": arm, "nll": x.mean(), "ppl": float(np.exp(x.mean())),
                         "diff_vs_ref": s["mean"], "ci_low": s["ci_low"], "ci_high": s["ci_high"]})
    df = pd.DataFrame(rows)
    out = ROOT / "results/qb"
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "pilot_losses.csv", index=False)
    print(df.round(4).to_string())
