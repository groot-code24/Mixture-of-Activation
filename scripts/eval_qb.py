"""Q-B (prereg §6, PE-B): dev and test loss per training arm, against its moa reference. Descriptive only.

    python scripts/eval_qb.py --splits dev test                          # pilot: 4 arms vs moa_s1
    python scripts/eval_qb.py --profile swiglu_rep --splits dev          # D7 replication: swiglu_s<k> vs moa_s<k>

Profiles (as in `scripts/qb_launch.py`):
- `pilot` (default): the preregistered Q-B pilot. Every arm is compared with moa_s1. Output `results/qb/pilot_losses`.
- `swiglu_rep`: the exploratory, post hoc swiglu seed replication (prereg/deviations.md D7;
  results/qb_swiglu_rep/PROTOCOL.md). Each swiglu_s<k> is compared with moa_s<k>, the moa run with the same seed and
  data order. Output `results/qb_swiglu_rep/rep_losses`. The test split is evaluated only after separate approval.

What it reports:
- Per arm: mean per-token NLL and the difference from the arm's reference (column `reference`), as arm − reference;
  positive means the arm is worse than MoA.
- Two 95% intervals, in separate columns:
  - **window-cluster bootstrap:** resamples evaluation windows;
  - **token bootstrap:** resamples tokens independently, as worded in plan §6.
- Which interval is primary is decision D5, not this script's. Both intervals capture evaluation noise only, not
  training variance: there is one seed per arm.
- No hypothesis test and no p-value: PE-B declares none.

Safeguards (master execution prompt §5.2; `results/stage7_QB_preexecution_checklist.md` C7 and C8):
- **Missing arms:** every expected arm of the profile (pilot: la_s1, swiglu_s1, gain_s1, comp_s1) must be present
  and pass its provenance checks, or the script stops. Nothing is skipped silently. A subset needs `--partial-reason`, which is
  recorded.
- **Clean inputs:** the tracked tree must be clean, and FROZEN.json, tokenizer and split hashes must match.
- **Arm provenance:** each arm needs a passing `<arm>.postflight.json` in the profile's provenance directory, with
  `final.pt`, manifest and DONE unchanged since, a clean manifest, the expected ffn, lr, tokens and seed, and FROZEN
  data hashes.
- **Reference reuse:** each reference is the accepted Q-A array `results/qa/<ref>/<split>/native_nll.npy`, checked by
  hash, shape and its Q-A manifest. No reference is evaluated on test again (plan §10: once per model, intervention
  and seed).
- **Dev consistency check:** on dev only, this harness recomputes every reference in use and must reproduce its
  accepted array. It runs before any arm is evaluated.
- **No overwrites:** outputs are never overwritten; the script stops if any exists.
- **Manifest:** a manifest records the command, times, git state, environment, threads, seeds, every input hash and
  every output hash.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moa_causal.data.wikitext import load_split  # noqa: E402
from moa_causal.evaluation.runner import all_windows, load_run, token_nll  # noqa: E402
from moa_causal.statistics.inference import cluster_bootstrap, window_sums  # noqa: E402
from moa_causal.utils import qb_checks as qc  # noqa: E402

DEV_REF_TOL = 1e-5  # max |recomputed − accepted| per token on dev (float32 NLL); see the dev consistency check


class QBError(RuntimeError):
    pass


@torch.no_grad()
def per_token_nll(run_dir: Path, windows: torch.Tensor, bs: int = 32) -> np.ndarray:
    """Same forward pass and NLL definition as the Q-A harness (`record_native`: token_nll, batches of 32)."""
    m = load_run(run_dir)
    out = torch.empty(windows.shape[0], windows.shape[1] - 1)
    for i in range(0, len(windows), bs):
        w = windows[i : i + bs]
        out[i : i + bs] = token_nll(m(w[:, :-1]), w[:, 1:])
    return out.numpy()


def token_bootstrap(x: np.ndarray, B: int, seed: int, chunk: int = 16) -> np.ndarray:
    """Bootstrap distribution of the mean, resampling tokens independently with replacement."""
    x = np.ascontiguousarray(x.ravel(), dtype=np.float64)
    rng = np.random.default_rng(seed)
    n, out = len(x), np.empty(B)
    for i in range(0, B, chunk):
        b = min(chunk, B - i)
        out[i : i + b] = x[rng.integers(0, n, size=(b, n))].mean(1)
    return out


def intervals(diff: np.ndarray, B: int, seed_window: int, seed_token: int) -> dict:
    s, c = window_sums(diff.astype(np.float64))
    wb = cluster_bootstrap(s, c, B=B, seed=seed_window)
    tb = token_bootstrap(diff, B=B, seed=seed_token)
    wl, wh = np.quantile(wb, [0.025, 0.975])
    tl, th = np.quantile(tb, [0.025, 0.975])
    return {"diff_vs_moa": float(s.sum() / c.sum()), "ci95_window_low": float(wl), "ci95_window_high": float(wh),
            "ci95_token_low": float(tl), "ci95_token_high": float(th),
            "n_windows": int((c > 0).sum()), "n_tokens": int(c.sum())}


def evaluate(spec: qc.Spec, splits, arms, partial_reason, out_stem: Path, B: int, threads: int,
             seed_window: int = 0, seed_token: int = 1, git_state=qc.git_state, argv=None) -> dict:
    t_start = qc.now()
    # ---- outputs must not exist
    csv_p, man_p, arr_dir = out_stem.with_suffix(".csv"), out_stem.with_suffix(".manifest.json"), \
        out_stem.parent / (out_stem.name + "_arrays")
    for p in (csv_p, man_p, arr_dir):
        if p.exists():
            raise QBError(f"output exists, refusing to overwrite: {p}")
    # ---- arms requested vs expected
    expected = list(spec.arms)
    unknown = [a for a in arms if a not in spec.arms]
    if unknown:
        raise QBError(f"not Q-B arms: {unknown}")
    if sorted(arms) != sorted(expected) and not partial_reason:
        raise QBError(f"arms {arms} != expected {expected}; pass --partial-reason to evaluate a subset")
    if len(set(arms)) != len(arms):
        raise QBError("duplicate arms")
    arms = [a for a in expected if a in arms]  # plan order
    splits = [s for s in ("dev", "test") if s in splits]
    if not splits:
        raise QBError("no split requested")
    f = []
    g = git_state(spec.root)
    f += qc.check_git(g)
    frozen, ff = qc.check_frozen(spec, splits=tuple(sorted({"dev", *splits})))
    f += ff
    arm_recs = {}
    for a in arms:
        r, ff = qc.verify_arm_for_eval(spec, a)
        arm_recs[a] = r
        f += ff
    if f:
        raise QBError("; ".join(f))

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    data_dir = spec.root / "data"
    T = spec.window_len
    rows, arrays = [], {}
    refs = list(dict.fromkeys(spec.ref_run_for(a) for a in arms))  # each arm's reference, in arm order
    ref_recs = {r: {} for r in refs}

    # ---- dev consistency check: this harness must reproduce every reference's accepted dev array
    dev_win = all_windows(load_split(data_dir, "dev"), T)
    ref_arr, consistency = {}, {}
    for r in refs:
        ref_dev, rr_dev, ff = qc.verify_reference(spec, "dev", dev_win.shape[0], ref_run=r)
        if ff:
            raise QBError("; ".join(ff))
        re_dev = per_token_nll(spec.runs / r, dev_win)
        max_abs = float(np.abs(re_dev.astype(np.float64) - ref_dev.astype(np.float64)).max())
        consistency[r] = {"max_abs_diff": max_abs, "bit_identical": bool(np.array_equal(re_dev, ref_dev)),
                          "tolerance": DEV_REF_TOL}
        if max_abs > DEV_REF_TOL:
            raise QBError(f"dev consistency check failed for {r}: max |recomputed − accepted| = {max_abs} > "
                          f"{DEV_REF_TOL}")
        ref_arr[(r, "dev")], ref_recs[r]["dev"] = ref_dev, rr_dev

    for split in splits:
        win = dev_win if split == "dev" else all_windows(load_split(data_dir, split), T)
        for r in refs:
            if (r, split) not in ref_arr:
                ref, rr, ff = qc.verify_reference(spec, split, win.shape[0], ref_run=r)
                if ff:
                    raise QBError("; ".join(ff))
                ref_arr[(r, split)], ref_recs[r][split] = ref, rr
            ref64 = ref_arr[(r, split)].astype(np.float64)
            rows.append({"split": split, "arm": r, "ffn": "moa", "reference": r, "nll": float(ref64.mean()),
                         "ppl": float(np.exp(ref64.mean())), "source": "accepted Q-A native_nll.npy"})
        for a in arms:
            r = spec.ref_run_for(a)
            x = per_token_nll(spec.runs / a, win)
            arrays[(a, split)] = x
            iv = intervals(x.astype(np.float64) - ref_arr[(r, split)].astype(np.float64), B, seed_window, seed_token)
            rows.append({"split": split, "arm": a, "ffn": spec.arms[a], "reference": r,
                         "nll": float(x.astype(np.float64).mean()), "ppl": float(np.exp(x.astype(np.float64).mean())),
                         "source": "computed", **iv})
    # ---- write outputs (new files only)
    import pandas as pd

    arr_dir.mkdir(parents=True)
    arr_hashes = {}
    for (a, split), x in arrays.items():
        p = arr_dir / f"{a}_{split}_nll.npy"
        with open(p, "xb") as fh:
            np.save(fh, x)
        arr_hashes[p.name] = qc.sha256_file(p)
    df = pd.DataFrame(rows)
    with open(csv_p, "x", newline="\n") as fh:
        df.to_csv(fh, index=False)
    man = {"script": "scripts/eval_qb.py", "command": argv or sys.argv, "start": t_start, "end": qc.now(),
           "git": g, "env": qc.env_record(), "threads": threads, "splits": splits, "arms": arms,
           "partial_reason": partial_reason, "frozen": frozen, "arms_provenance": arm_recs,
           "reference": {r: {"final_pt_sha256": spec.ref_final_sha256_for(r), "per_split": ref_recs[r],
                             "arms": [a for a in arms if spec.ref_run_for(a) == r]} for r in refs},
           "dev_consistency_check": consistency,
           "statistics": {"B": B, "seed_window_bootstrap": seed_window, "seed_token_bootstrap": seed_token,
                          "interval": "95% percentile",
                          "difference": "arm minus its reference (column 'reference') per token",
                          "primary_interval": "per D5 decision (not set by this script)",
                          "hypothesis_tests": "none (PE-B declares no test)"},
           "outputs": {"csv": {"path": csv_p.name, "sha256": qc.sha256_file(csv_p)}, "arrays": arr_hashes}}
    qc.write_once(man_p, man)
    return {"csv": csv_p, "manifest": man_p, "rows": rows}


PROFILES = {"pilot": (qc.Spec, "results/qb/pilot_losses"),
            "swiglu_rep": (qc.swiglu_rep_spec, "results/qb_swiglu_rep/rep_losses")}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=tuple(PROFILES), default="pilot")
    ap.add_argument("--splits", nargs="+", choices=["dev", "test"], required=True)
    ap.add_argument("--arms", nargs="+", default=None, help="default: every arm of the profile")
    ap.add_argument("--partial-reason", default=None)
    ap.add_argument("--out", default=None, help="default: the profile's output stem")
    ap.add_argument("--B", type=int, default=10_000)
    ap.add_argument("--threads", type=int, default=4, help="4 = the Q-A harness setting that produced the reference")
    a = ap.parse_args(argv)
    make_spec, default_out = PROFILES[a.profile]
    spec = make_spec()
    arms = a.arms if a.arms is not None else list(spec.arms)
    try:
        res = evaluate(spec, a.splits, arms, a.partial_reason, ROOT / (a.out or default_out), a.B, a.threads,
                       argv=argv)
    except QBError as e:
        print("STOP:", e, flush=True)
        return 1
    import pandas as pd

    print(pd.DataFrame(res["rows"]).round(5).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
