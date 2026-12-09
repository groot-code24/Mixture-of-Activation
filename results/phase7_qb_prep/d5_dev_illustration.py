"""Illustration for the D5 proposal: width of window-cluster vs token-bootstrap 95% intervals on DEV per-token
differences that already exist (Q-A dev E1d dnll, moa_s1..s3). Dev only; no test data. Not a Q-B result; it shows
how much within-window correlation widens intervals for a per-token loss difference on this corpus."""
import importlib.util, json, sys
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
s_ = importlib.util.spec_from_file_location("eval_qb", ROOT / "scripts/eval_qb.py")
ev = importlib.util.module_from_spec(s_); s_.loader.exec_module(ev)
from moa_causal.utils.qb_checks import sha256_file
out = []
for s in (1, 2, 3):
    p = ROOT / f"results/qa/moa_s{s}/dev/conds/E1d_optimal_const.npz"
    d = np.load(p)["dnll"].astype(np.float64)
    iv = ev.intervals(d, B=2000, seed_window=0, seed_token=1)
    ww = iv["ci95_window_high"] - iv["ci95_window_low"]; tw = iv["ci95_token_high"] - iv["ci95_token_low"]
    wm = d.mean(1); tok_var = d.var(ddof=1); n = d.shape[1]
    icc = (wm.var(ddof=1) - tok_var / n) / tok_var  # rough within-window correlation (moment estimator)
    out.append({"run": f"moa_s{s}", "input_sha256": sha256_file(p), "windows": d.shape[0], "tokens": d.size,
                "window_ci_width": ww, "token_ci_width": tw, "width_ratio": ww / tw,
                "approx_within_window_corr": icc})
print(json.dumps(out, indent=2))
