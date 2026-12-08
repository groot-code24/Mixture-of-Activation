"""E1d convergence audit on calibration data only (protocol: results/convergence_audit/PROTOCOL.md).

Diagnostic, not part of the frozen analysis. Reads frozen final.pt / fit.pt (hashes recorded before and after),
opens only calibration.u16 (dev.* and test.* are refused by an audit hook), writes only
results/convergence_audit/e1d_<run>.json. Constants produced here are never used on dev or test.

  python scripts/convergence_audit_e1d.py --run moa_s1 [--threads 4]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OPENED: list[str] = []


def _guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0]).replace("\\", "/")
        if "/processed/wikitext103/" in p:
            name = p.rsplit("/", 1)[-1]
            OPENED.append(name)
            if name.startswith(("test.", "dev.")):
                raise PermissionError(f"convergence audit: calibration only, refused {name}")


sys.addaudithook(_guard)
sys.path.insert(0, str(ROOT / "src"))

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from moa_causal.data.wikitext import load_split  # noqa: E402
from moa_causal.evaluation.runner import all_windows, load_run  # noqa: E402
from moa_causal.interventions.gates import Binder, Spec, const_spec  # noqa: E402

OUT = ROOT / "results/convergence_audit"
STRIDE, STEPS, BS, LR, SEED, EVAL_AT, SESOI = 8, 400, 32, 0.01, 1, (100, 200, 300, 400), 0.005


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def mean_nll(model, windows, spec, bs=32) -> float:
    tot, n = 0.0, 0
    with Binder(model, spec):
        for i in range(0, len(windows), bs):
            w = windows[i : i + bs]
            nll = F.cross_entropy(model(w[:, :-1]).transpose(1, 2), w[:, 1:], reduction="none")
            tot += float(nll.double().sum())
            n += nll.numel()
    return tot / n


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--threads", type=int, default=4)
    a = ap.parse_args()
    torch.set_num_threads(a.threads)
    torch.use_deterministic_algorithms(True)
    out = OUT / f"e1d_{a.run}.json"
    if out.exists():
        raise SystemExit(f"{out} exists; never overwrite")
    ck, fp = ROOT / "results/runs" / a.run / "final.pt", ROOT / "results/qa" / a.run / "fit/fit.pt"
    h0 = {"final_pt": sha256(ck), "fit_pt": sha256(fp)}
    t0 = time.time()
    model = load_run(ROOT / "results/runs" / a.run)
    fit = torch.load(fp, weights_only=False)
    L, T = len(model.ffns), model.cfg.max_seq_len
    cal = all_windows(load_split(DATA, "calibration"), T)
    S = cal[::STRIDE]
    lm, cj, cl = fit["stats"]["layer_mean"], fit["c_joint"], fit["c_layer"]
    R = range(L)
    res = {"run": a.run, "protocol": "results/convergence_audit/PROTOCOL.md", "n_cal_windows": len(cal),
           "eval_set": {"stride": STRIDE, "n_windows": len(S), "n_tokens": len(S) * T},
           "continuation": {"optimizer": "Adam", "lr": LR, "batch_windows": BS, "steps": STEPS, "seed": SEED,
                            "init": "frozen c_joint"}}

    def log(m):
        print(f"[{time.strftime('%H:%M:%S')}] {m}", flush=True)

    probe = mean_nll(model, cal[:256], const_spec("opt", cj, R))
    res["probe_sanity"] = {"recomputed_optimal_joint": probe, "stored": fit["probe_nll"]["optimal_joint"],
                           "abs_diff": abs(probe - fit["probe_nll"]["optimal_joint"])}
    log(f"probe sanity: {res['probe_sanity']}")
    ref = {"native": mean_nll(model, S, None), "layer_mean": mean_nll(model, S, const_spec("lm", lm, R)),
           "frozen_joint": mean_nll(model, S, const_spec("cj", cj, R))}
    res["S_nll"] = ref
    log(f"S NLL: {ref}")

    # continuation from the frozen joint constants
    theta = torch.logit(cj.clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=LR)
    g = torch.Generator().manual_seed(SEED)
    spec = Spec("cont", list(R), lambda l, gg, c: torch.sigmoid(theta[l]).expand_as(gg))
    curve, consts = [{"step": 0, "S_nll": ref["frozen_joint"]}], {}
    for step in range(1, STEPS + 1):
        idx = torch.randint(0, len(cal), (BS,), generator=g)
        w = cal[idx]
        with Binder(model, spec):
            loss = F.cross_entropy(model(w[:, :-1]).transpose(1, 2), w[:, 1:])
        opt.zero_grad()
        loss.backward()
        opt.step()
        if step in EVAL_AT:
            c = torch.sigmoid(theta.detach()).clone()
            v = mean_nll(model, S, const_spec("c", c, R))
            curve.append({"step": step, "S_nll": v, "minibatch_loss": float(loss.detach()),
                          "max_abs_const_change": float((c - cj).abs().max())})
            consts[step] = c.tolist()
            log(f"step {step}: S NLL {v:.6f} (frozen {ref['frozen_joint']:.6f})")
    best = min(curve[1:], key=lambda r: r["S_nll"])
    G = ref["frozen_joint"] - best["S_nll"]
    span = ref["layer_mean"] - min(best["S_nll"], ref["frozen_joint"])
    res["continuation_curve"] = curve
    res["continued_constants_DIAGNOSTIC_ONLY"] = consts
    res["G"] = G
    res["G_best_step"] = best["step"]
    res["fraction_of_improvement_achieved_by_frozen"] = (ref["layer_mean"] - ref["frozen_joint"]) / span
    res["criterion"] = {"G_lt_SESOI": G < SESOI, "SESOI": SESOI}

    # per-layer constants (N1) on S
    per = {}
    for l in R:
        c_l = lm.clone()
        c_l[l] = cl[l]
        a_ = mean_nll(model, S, const_spec("init_l", lm, [l]))
        b_ = mean_nll(model, S, const_spec("opt_l", c_l, [l]))
        per[f"L{l}"] = {"layer_mean": a_, "frozen_c_layer": b_, "d": b_ - a_,
                        "probe_d_stored": fit["probe_nll"][f"L{l}_optimal"] - fit["probe_nll"][f"L{l}_layer_mean"]}
        log(f"layer {l}: layer-mean {a_:.6f}, frozen per-layer {b_:.6f}, d {b_ - a_:+.2e}")
    res["per_layer_S"] = per

    h1 = {"final_pt": sha256(ck), "fit_pt": sha256(fp)}
    res["hashes_before"], res["hashes_after"], res["hashes_unchanged"] = h0, h1, h0 == h1
    res["data_files_opened"] = sorted(set(OPENED))
    res["seconds"] = round(time.time() - t0, 1)
    OUT.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(res, indent=2))
    log(f"G = {G:+.6f} (criterion G < {SESOI}: {G < SESOI}); hashes unchanged {h0 == h1}; opened {res['data_files_opened']}")


if __name__ == "__main__":
    main()
