"""Question A pipeline for one trained MoA model (prereg Sections 5-6).

    python scripts/run_qa.py --run moa_s1 --split dev  [--limit 200]   # debugging / development
    python scripts/run_qa.py --run moa_s1 --split test                 # only after prereg freeze

Stages: fit (calibration stats, lambda on dev, optimal constants) -> all-layer -> single-layer -> dose.
Outputs: results/qa/<run>/fit/*, results/qa/<run>/<split>/conds/*.npz, summary.csv, manifest.json
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from moa_causal.data.wikitext import load_split
from moa_causal.evaluation.runner import (all_windows, calibration_stats, eval_conditions, fit_constants,
                                          load_run, record_native, token_table)
from moa_causal.interventions.gates import (K, comp_fixed_spec, const_spec, dose_spec, gain_fixed_spec,
                                            patch_spec, shuffled_gates, swap_dominant_spec, table_spec)
from moa_causal.statistics.inference import paired_summary
from moa_causal.utils.manifest import build_manifest

ROOT = Path(__file__).resolve().parents[1]
LAMBDAS = [1.0, 10.0, 100.0, 1000.0]
SHUFFLE_KINDS = ["across", "within", "position", "token"]


def check_frozen() -> str:
    fz = ROOT / "prereg" / "FROZEN.json"
    if not fz.exists():
        raise SystemExit("Refusing to evaluate on test: prereg/FROZEN.json missing (prereg not frozen).")
    h = hashlib.sha256((ROOT / "prereg" / "analysis_plan.md").read_bytes()).hexdigest()
    if json.loads(fz.read_text())["analysis_plan_sha256"] != h:
        raise SystemExit("Refusing to evaluate on test: analysis_plan.md changed after freezing.")
    return h


def fit_stage(model, fit_dir: Path, T: int, log, smoke: bool = False) -> dict:
    fit_dir.mkdir(parents=True, exist_ok=True)
    p = fit_dir / "fit.pt"
    if p.exists():
        return torch.load(p, weights_only=False)
    L = len(model.ffns)
    steps = 10 if smoke else 300
    cal = all_windows(load_split(ROOT / "data", "calibration"), T, 64 if smoke else None)
    t = time.time()
    st = calibration_stats(model, cal, model.cfg.vocab_size)
    log(f"calibration stats: {st['n_tokens']} tokens, native NLL {st['native_nll']:.4f} ({time.time() - t:.0f}s)")
    # lambda for the token table: chosen on dev (never test)
    dev = all_windows(load_split(ROOT / "data", "dev"), T, 32 if smoke else None)
    specs = [table_spec(f"lam{l}", token_table(st, l), range(L)) for l in LAMBDAS]
    res = eval_conditions(model, dev, specs)
    dev_nll = {l: float(r["nll"].mean()) for l, r in zip(LAMBDAS, res)}
    lam = min(dev_nll, key=dev_nll.get)
    log(f"lambda dev NLL {dev_nll} -> {lam}")
    # optimal constants: joint all-layer and per-layer (others native)
    probe = cal[:256]
    c_joint, h_joint = fit_constants(model, cal, st["layer_mean"], range(L), steps=steps, seed=0)
    log(f"E1d joint fit: {h_joint[0]} -> {h_joint[-1]}")
    c_layer, h_layer = [], []
    for l in range(L):
        c, h = fit_constants(model, cal, st["layer_mean"], [l], steps=steps, seed=0)
        c_layer.append(c[l])
        h_layer.append(h)
        log(f"E1d layer {l} fit: {h[0]} -> {h[-1]}")
    # convergence diagnostics on a fixed calibration probe
    diag_specs = [None, const_spec("init", st["layer_mean"], range(L)), const_spec("opt", c_joint, range(L))]
    for l in range(L):
        c_l = st["layer_mean"].clone()
        c_l[l] = c_layer[l]
        diag_specs += [const_spec("init_l", st["layer_mean"], [l]), const_spec("opt_l", c_l, [l])]
    diag = [float(r["nll"].mean()) for r in eval_conditions(model, probe, diag_specs)]
    log(f"calibration probe NLL native/layer-mean/optimal: {diag[:3]}")
    for l in range(L):
        log(f"  layer {l} probe NLL layer-mean/optimal: {diag[3 + 2 * l]:.5f} / {diag[4 + 2 * l]:.5f}")
    diag_named = dict(zip(["native", "layer_mean", "optimal_joint"], diag[:3]))
    for l in range(L):
        diag_named[f"L{l}_layer_mean"], diag_named[f"L{l}_optimal"] = diag[3 + 2 * l], diag[4 + 2 * l]
    keep = {k: v for k, v in st.items() if k not in ("tok_sum",)}
    fit = {"stats": keep, "token_table": token_table(st, lam), "lambda": lam, "lambda_dev_nll": dev_nll,
           "c_joint": c_joint, "c_layer": torch.stack(c_layer), "hist_joint": h_joint, "hist_layer": h_layer,
           "probe_nll": diag_named}
    torch.save(fit, p)
    return fit


def build_all_layer(fit, native_gates, ids, L):
    st, R = fit["stats"], range(L)
    specs = [
        ("E1a_global_mean", "E1", const_spec("E1a", st["global_mean"], R)),
        ("E1b_layer_mean", "E1", const_spec("E1b", st["layer_mean"], R)),
        ("E1c_freq_weighted", "E1", const_spec("E1c", st["freq_weighted"], R)),
        ("E1d_optimal_const", "E1", const_spec("E1d", fit["c_joint"], R)),
        ("E1e_token_table", "E1", table_spec("E1e", fit["token_table"], R)),
        ("E3_gain_fixed", "E3", gain_fixed_spec("E3g", st["mean_gain"], R)),
        ("E3_comp_fixed", "E3", comp_fixed_spec("E3c", st["mean_comp"], R)),
        ("E3_swap_dominant", "E3", swap_dominant_spec("E3s", R)),
    ]
    for kind in SHUFFLE_KINDS:
        for joint in (True, False):
            for s in range(5):  # prereg v1.0: permutation seeds 0-4 (all-layer)
                name = f"E2_{kind}_{'joint' if joint else 'indep'}_s{s}"
                specs.append((name, "E2", lambda kind=kind, joint=joint, s=s, name=name:
                              patch_spec(name, shuffled_gates(native_gates, ids, kind, s, joint), R)))
    return specs


def build_single_layer(fit, native_gates, ids, L):
    st, specs = fit["stats"], []
    for l in range(L):
        for direct in (False, True):
            mode = "direct" if direct else "total"
            kw = dict(direct_effect=direct, native=native_gates)
            c_l = st["layer_mean"].clone()
            c_l[l] = fit["c_layer"][l]
            specs += [
                (f"E4_L{l}_{mode}_E1b", "E4", const_spec("b", st["layer_mean"], [l], **kw)),
                (f"E4_L{l}_{mode}_E1d", "E4", const_spec("d", c_l, [l], **kw)),
                (f"E4_L{l}_{mode}_E3gain", "E4", gain_fixed_spec("g", st["mean_gain"], [l], **kw)),
                (f"E4_L{l}_{mode}_E3comp", "E4", comp_fixed_spec("c", st["mean_comp"], [l], **kw)),
            ]
            for s in range(3):  # prereg v1.0: permutation seeds 0-2 (single-layer)
                specs.append((f"E4_L{l}_{mode}_E2across_s{s}", "E4",
                              lambda l=l, s=s, kw=kw: patch_spec("p", shuffled_gates(native_gates, ids, "across", s, True), [l], **kw)))
    return specs


def build_dose(L):
    return [(f"E3dose_L{l}_k{k}_d{d:+.1f}", "E3dose", dose_spec("dose", k, d, [l]))
            for l in range(L) for k in range(2 * K) for d in (-0.2, -0.1, 0.1, 0.2)]


def run_group(model, windows, items, cond_dir: Path, log, group: int = 12) -> list[dict]:
    rows = []
    todo = [(n, f, s) for n, f, s in items if not (cond_dir / f"{n}.npz").exists()]
    for n, f, s in items:
        if (cond_dir / f"{n}.npz").exists():
            rows.append(json.loads((cond_dir / f"{n}.json").read_text()))
    for i in range(0, len(todo), group):
        chunk = todo[i : i + group]
        specs = [s() if callable(s) else s for _, _, s in chunk]  # lazily built shuffles (memory)
        t = time.time()
        outs = eval_conditions(model, windows, specs)
        for (name, fam, _), o in zip(chunk, outs):
            d = (o["nll"] - o["nll_native"]).numpy()
            row = {"condition": name, "family": fam, **paired_summary(d),
                   "kl_mean": float(o["kl"].mean()), "flip_rate": float(o["flip"].float().mean()),
                   "top5_overlap": float(o["topk_overlap"].float().mean() / 5), "resid_norm_ratio": o["resid_norm_ratio"]}
            np.savez_compressed(cond_dir / f"{name}.npz", dnll=d.astype(np.float32), kl=o["kl"].numpy().astype(np.float16),
                                flip=o["flip"].numpy().astype(np.uint8), overlap=o["topk_overlap"].numpy())
            (cond_dir / f"{name}.json").write_text(json.dumps(row))
            rows.append(row)
        log(f"  {len(chunk)} conds in {time.time() - t:.0f}s: " + ", ".join(f"{n}={r['mean']:+.4f}" for (n, _, _), r in zip(chunk, rows[-len(chunk):])))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--stages", default="all,single,dose")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--smoke", action="store_true", help="tiny fit stage; pipeline test only, never for results")
    a = ap.parse_args()
    if a.smoke and a.split == "test":
        raise SystemExit("--smoke is not allowed on test")
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    prereg_hash = check_frozen() if a.split == "test" else None

    base = ROOT / "results/qa" / a.run
    out = base / (a.split if a.limit is None else f"{a.split}_limit{a.limit}")
    if a.smoke:
        out = base / f"smoke_{a.split}"
    cond_dir = out / "conds"
    cond_dir.mkdir(parents=True, exist_ok=True)
    logf = open(out / "log.txt", "a", encoding="utf-8")

    def log(msg):
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        logf.write(line + "\n")
        logf.flush()

    model = load_run(ROOT / "results/runs" / a.run)
    T, L = model.cfg.max_seq_len, len(model.ffns)
    fit = fit_stage(model, base / ("fit_smoke" if a.smoke else "fit"), T, log, smoke=a.smoke)

    windows = all_windows(load_split(ROOT / "data", a.split), T, a.limit)
    rec = record_native(model, windows)
    np.save(out / "native_nll.npy", rec["nll"].numpy())
    torch.save(rec["gates"].half(), out / "native_gates_fp16.pt")
    ids = windows[:, :-1].numpy()
    log(f"{a.split}: {windows.shape[0]} windows, native NLL {rec['nll'].mean():.4f}")

    man = build_manifest({"run": a.run, "split": a.split, "limit": a.limit, "stages": a.stages},
                         {"prereg_sha256": prereg_hash, "lambda": fit["lambda"], "probe_nll": fit["probe_nll"]})
    (out / "manifest.json").write_text(json.dumps(man, indent=2))

    rows = []
    stages = a.stages.split(",")
    if "all" in stages:
        rows += run_group(model, windows, build_all_layer(fit, rec["gates"], ids, L), cond_dir, log)
    if "single" in stages:
        rows += run_group(model, windows, build_single_layer(fit, rec["gates"], ids, L), cond_dir, log)
    if "dose" in stages:
        rows += run_group(model, windows[:128], build_dose(L), cond_dir, log, group=24)
    pd.DataFrame(rows).to_csv(out / "summary.csv", index=False)
    log(f"done: {len(rows)} conditions")


if __name__ == "__main__":
    main()
