"""Phase 4 item E/F: independent checks of the full-dev Q-A outputs (dev split only).

Written separately from scripts/validate_qa_pipeline.py and from moa_causal.statistics: the statistics
below (window means, bootstrap, sign-flip, Holm, BH, TOST, Wald) are re-implemented here, and the
provenance is re-derived from files on disk. A Python audit hook blocks any open() of a file named
test.* under data/processed/wikitext103/ in this process.

  python scripts/independent_dev_check.py inventory --runs moa_s1 moa_s2 moa_s3
  python scripts/independent_dev_check.py forward --run moa_s1 [--threads 2]
  python scripts/independent_dev_check.py stats --runs moa_s1 moa_s2 moa_s3   # needs results/qa/aggregate_dev

Writes results/qa_validation/independent_<mode>[_<run>].json. Prints PASS/FAIL per check.
"""
from __future__ import annotations

import os
import sys

OPENED: list[str] = []


def _guard(event, args):
    if event != "open" or not args or isinstance(args[0], int):
        return
    try:
        p = os.fsdecode(os.fspath(args[0])).replace("\\", "/")
    except TypeError:
        return
    if "/wikitext103/" in p:
        name = p.rsplit("/", 1)[-1]
        OPENED.append(name)
        if name.startswith("test."):
            raise PermissionError(f"independent check: test-split access blocked: {p}")


sys.addaudithook(_guard)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/processed/wikitext103"
OUTV = ROOT / "results/qa_validation"
T = 256
SESOI = 0.005
CHECKS: list[dict] = []
ALLOWED_DATA = {"bpe8192.json", "calibration.u16", "calibration.starts.npy", "dev.u16", "dev.starts.npy",
                "manifest.json"}


def check(sec, name, ok, detail=""):
    ok = bool(ok)
    CHECKS.append({"section": sec, "check": name, "pass": ok, "detail": str(detail)})
    print(f"{'PASS' if ok else 'FAIL'} [{sec}] {name}: {detail}", flush=True)
    return ok


def sha(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def save(tag, extra=None):
    OUTV.mkdir(parents=True, exist_ok=True)
    rec = {"checks": CHECKS, "n_pass": sum(c["pass"] for c in CHECKS), "n_fail": sum(not c["pass"] for c in CHECKS),
           "data_files_opened": sorted(set(OPENED)), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    rec.update(extra or {})
    (OUTV / f"independent_{tag}.json").write_text(json.dumps(rec, indent=2, default=str))
    print(f"== independent_{tag}: {rec['n_pass']} pass, {rec['n_fail']} fail; data files opened {rec['data_files_opened']}")


# ------------------------------------------------------------------ condition list from the plan (own copy)
def plan_conditions(dose: bool) -> set[str]:
    n = {"E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted", "E1d_optimal_const", "E1e_token_table",
         "E3_gain_fixed", "E3_comp_fixed", "E3_swap_dominant"}
    n |= {f"E2_{k}_{j}_s{s}" for k in ("across", "within", "position", "token") for j in ("joint", "indep")
          for s in range(5)}
    for l in range(4):
        for m in ("total", "direct"):
            n |= {f"E4_L{l}_{m}_{x}" for x in ("E1b", "E1d", "E3gain", "E3comp")}
            n |= {f"E4_L{l}_{m}_E2across_s{s}" for s in range(3)}
    if dose:
        n |= {f"E3dose_L{l}_k{k}_d{d:+.1f}" for l in range(4) for k in range(12) for d in (-0.2, -0.1, 0.1, 0.2)}
    return n


def dev_windows() -> np.ndarray:
    s = np.fromfile(DATA / "dev.u16", dtype="<u2").astype(np.int64)
    n = (len(s) - 1) // T
    return np.stack([s[i * T: i * T + T + 1] for i in range(n)])


# ------------------------------------------------------------------ inventory / provenance (item A, F)
def mode_inventory(runs):
    fz = json.loads((ROOT / "prereg/FROZEN.json").read_text())
    disk = {"prereg": sha(ROOT / "prereg/analysis_plan.md"), "tokenizer": sha(DATA / "bpe8192.json"),
            "calibration": sha(DATA / "calibration.u16"), "dev": sha(DATA / "dev.u16"),
            "data_manifest": sha(DATA / "manifest.json")}
    check("A", "on-disk plan, tokenizer, calibration and dev split hashes = FROZEN.json",
          disk["prereg"] == fz["analysis_plan_sha256"] and disk["tokenizer"] == fz["tokenizer_sha256"]
          and disk["calibration"] == fz["splits"]["calibration"]["sha256"] and disk["dev"] == fz["splits"]["dev"]["sha256"],
          f"plan {disk['prereg'][:12]}, tok {disk['tokenizer'][:12]}, cal {disk['calibration'][:12]}, dev {disk['dev'][:12]}")
    head = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, cwd=ROOT).stdout.strip()
    dirty = subprocess.run(["git", "status", "--porcelain", "--untracked-files=no"], capture_output=True, text=True,
                           cwd=ROOT).stdout.strip()
    Nd = dev_windows().shape[0]
    check("A", "dev split gives N_dev = 1,099 windows of 257 tokens", Nd == 1099, f"N_dev = {Nd}")
    info = {}
    for run in runs:
        S = f"A:{run}"
        rd, qd = ROOT / "results/runs" / run, ROOT / "results/qa" / run
        out, fitp = qd / "dev", qd / "fit/fit.pt"
        man = json.loads((out / "manifest.json").read_text())
        pv = man["provenance"]
        tman = json.loads((rd / "manifest.json").read_text())
        seed = tman["config"]["seed"]
        ck = json.loads((OUTV / f"ckpt_{run}.json").read_text())["runs"][run]
        f_disk = sha(rd / "final.pt")
        check(S, "checkpoint: final.pt on disk = evaluation provenance = Phase 3 checkpoint validation",
              f_disk == pv["train"]["final_pt_sha256"] == ck["sha256"], f_disk[:16])
        check(S, "checkpoint is the main 30M-token MoA run of this seed (lr 0.002, clean training tree)",
              pv["train"]["ffn"] == "moa" and pv["train"]["seed"] == seed == int(run[-1]) and pv["train"]["lr"] == 0.002
              and pv["train"]["total_tokens"] == 30_000_000 and pv["train"]["train_git"]["dirty"] is False,
              f"seed {seed}, train git {pv['train']['train_git']['sha'][:7]}")
        import torch
        fit = torch.load(fitp, weights_only=False)
        fsha = sha(fitp)
        check(S, "fit artifact: fit.pt on disk = provenance; fitted on this checkpoint; not smoke; 300 steps",
              fsha == pv["fit_pt_sha256"] and fit["provenance"]["final_pt_sha256"] == f_disk
              and fit["provenance"]["smoke"] is False and fit["provenance"]["steps"] == 300,
              f"fit.pt {fsha[:16]}, fit git {fit['provenance']['git']}")
        check(S, "tokenizer / plan / dev / calibration hashes in provenance = FROZEN.json = disk",
              pv["static"]["prereg_sha256"] == disk["prereg"] and pv["static"]["tokenizer_sha256"] == disk["tokenizer"]
              and pv["static"]["split_sha256"]["dev"] == disk["dev"]
              and pv["static"]["split_sha256"]["calibration"] == disk["calibration"]
              and pv["static"]["data_manifest_sha256"] == disk["data_manifest"] and all(pv["static"]["matches_frozen"].values()))
        check(S, "code: evaluation git SHA = current HEAD, clean tracked tree at evaluation and now",
              pv["git"]["sha"] == head and pv["git"]["dirty"] is False and man["git"]["dirty"] is False and dirty == "",
              f"eval {pv['git']['sha'][:7]}, HEAD {head[:7]}, tracked changes now: {len(dirty.splitlines())}")
        dose = seed == 1
        want_st = ["all", "dose", "single"] if dose else ["all", "single"]
        ec = pv["eval_config"]
        check(S, "C1: stages = schedule (dose only for seed 1); split dev; no limit; not smoke",
              ec["stages"] == want_st and ec["split"] == "dev" and ec["limit"] is None and ec["smoke"] is False,
              f"{ec}")
        names = {p.stem for p in (out / "conds").glob("*.npz")}
        jsn = {p.stem for p in (out / "conds").glob("*.json")}
        want = plan_conditions(dose)
        check(S, "condition set = plan list (own copy): npz and json, nothing missing or extra",
              names == want == jsn, f"{len(names)} npz, {len(jsn)} json, {len(want)} expected; "
              f"missing {sorted(want - names)[:3]}, extra {sorted(names - want)[:3]}")
        bad_shape, pid = [], set()
        for n_ in sorted(names & want):
            z = np.load(out / "conds" / f"{n_}.npz")
            nw = 128 if n_.startswith("E3dose") else Nd
            if z["dnll"].shape != (nw, T):
                bad_shape.append(n_)
            pid.add(json.loads((out / "conds" / f"{n_}.json").read_text()).get("prov_id"))
        check(S, f"every condition covers all {Nd} dev windows (E3-dose: first 128, per the compute amendment)",
              not bad_shape, f"bad {bad_shape[:3]}")
        check(S, "C2: one prov_id across manifest and all condition JSONs", pid == {pv["prov_id"]}, pv["prov_id"])
        nat = np.load(out / "native_nll.npy")
        check(S, "native NLL array covers all windows", nat.shape == (Nd, T), f"{nat.shape}")
        imp, pn = fit["fit_improves_on_init"], fit["probe_nll"]
        own = {"joint": pn["optimal_joint"] <= pn["layer_mean"],
               **{f"L{l}": pn[f"L{l}_optimal"] <= pn[f"L{l}_layer_mean"] for l in range(4)}}
        # (the saved fit histories are single-minibatch losses every 50 steps, so they say nothing about convergence)
        check(S, "N1: E1d fitted constants do not do worse than their layer-mean start on the fixed calibration probe "
                 "(joint + each layer; stored flags = own comparison)", imp == own and all(own.values()),
              {k: round(pn[k], 5) for k in pn})
        lam = fit["lambda_dev_nll"]
        check(S, "lambda = argmin dev NLL over {1, 10, 100, 1000}",
              sorted(lam) == [1.0, 10.0, 100.0, 1000.0] and fit["lambda"] == min(lam, key=lam.get), f"lambda {fit['lambda']}")
        dr = json.loads((OUTV / f"drive_{run}_dev.json").read_text())
        check(S, "driver: exit clean; final.pt sha256 before = after = now; only allowed data files opened, no test file",
              dr["exit"] is None and dr["final_pt_sha256_before"] == dr["final_pt_sha256_after"] == f_disk
              and set(dr["data_files_opened"]) <= ALLOWED_DATA and not any(f.startswith("test.") for f in dr["data_files_opened"]),
              f"opened {dr['data_files_opened']}, {dr['seconds']} s")
        l3 = [f"E4_L3_{{}}_{x}" for x in ("E1b", "E1d", "E3gain", "E3comp", "E2across_s0", "E2across_s1", "E2across_s2")]
        bad = [n_ for n_ in l3 if not all(np.array_equal(np.load(out / "conds" / f"{n_.format('total')}.npz")[k],
                                                         np.load(out / "conds" / f"{n_.format('direct')}.npz")[k])
                                          for k in ("dnll", "kl", "flip", "overlap"))]
        check(S, "C4: layer 3 total == direct bit-for-bit (7 E4 conditions, all 4 arrays)", not bad, f"bad {bad}")
        info[run] = {"final_pt": f_disk, "fit_pt": fsha, "prov_id": pv["prov_id"], "seed": seed, "git": pv["git"],
                     "eval_config": ec, "n_conditions": len(names), "lambda": fit["lambda"], "probe_nll": pn,
                     "drive_seconds": dr["seconds"], "drive_files": dr["data_files_opened"]}
    if len(info) > 1:
        same = lambda k: len({json.dumps(info[r][k] if k != "eval_config" else
                                         {a: b for a, b in info[r]["eval_config"].items() if a != "stages"},
                                         sort_keys=True) for r in info}) == 1
        check("C2", "cross-seed: same git SHA (clean), same eval config except stages",
              same("git") and same("eval_config"), "")
        check("C2", "cross-seed: distinct checkpoints, distinct fits, distinct prov_ids, distinct seeds",
              all(len({info[r][k] for r in info}) == len(info) for k in ("final_pt", "fit_pt", "prov_id", "seed")))
    save("inventory", {"runs": info, "frozen_disk": disk, "head": head})


# ------------------------------------------------------------------ independent statistics (item E)
def wmeans(d):
    d = np.asarray(d, np.float64)
    return d.mean(1)  # equal token counts per window: window mean; overall mean = mean of window means


def boot_idx(wm, B=20_000, seed=2027):
    rng = np.random.default_rng(seed)
    n, out = len(wm), np.empty(B)
    for i in range(0, B, 2000):
        idx = rng.integers(0, n, size=(min(2000, B - i), n))
        out[i:i + idx.shape[0]] = wm[idx].mean(1)
    return out


def boot_multinomial_documented(wm, B=10_000, seed=0, chunk=1000):
    """Re-implementation of the documented algorithm (seed 0, multinomial weights, chunks of 1000)."""
    rng = np.random.default_rng(seed)
    n, s, c = len(wm), wm * T, np.full(len(wm), float(T))
    out = np.empty(B)
    for i in range(0, B, chunk):
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=min(chunk, B - i)).astype(np.float64)
        out[i:i + w.shape[0]] = (w @ s) / (w @ c)
    return out


def signflip_ind(wm, n=100_000, seed=99):
    rng = np.random.default_rng(seed)
    obs, hits = abs(wm.mean()), 0
    for i in range(0, n, 5000):
        sg = rng.choice([-1.0, 1.0], size=(5000, len(wm)))
        hits += int((np.abs(sg @ wm) / len(wm) >= obs - 1e-15).sum())
    from scipy.stats import norm
    z = wm.sum() / math.sqrt((wm ** 2).sum())
    return (hits + 1) / (n + 1), float(2 * norm.sf(abs(z)))


def holm_ind(p):
    p = np.asarray(p, float)
    o = np.argsort(p, kind="stable")
    adj = np.empty(len(p))
    run = 0.0
    for r, i in enumerate(o):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def bh_ind(p):
    p = np.asarray(p, float)
    m = len(p)
    o = np.argsort(p, kind="stable")
    q = np.empty(m)
    prev = 1.0
    for r in range(m - 1, -1, -1):
        prev = min(prev, p[o[r]] * m / (r + 1))
        q[o[r]] = prev
    return q


def summary_ind(d, label, ref, sec):
    """Compare a stored summary row `ref` with independent recomputation from per-token d [N, T]."""
    wm = wmeans(d)
    n = len(wm)
    mean = wm.mean()
    se = wm.std(ddof=1) / math.sqrt(n)
    bi = boot_idx(wm)
    lo, hi = np.quantile(bi, [0.025, 0.975])
    lo90, hi90 = np.quantile(bi, [0.05, 0.95])
    doc = boot_multinomial_documented(wm)
    dlo, dhi = np.quantile(doc, [0.025, 0.975])
    p_mc, p_norm = signflip_ind(wm)
    dz = mean / wm.std(ddof=1)
    tol = 0.1 * se + 2e-6
    ok_mean = abs(mean - ref["mean"]) < 1e-9
    ok_exact = abs(dlo - ref["ci_low"]) < 1e-12 and abs(dhi - ref["ci_high"]) < 1e-12
    ok_ind = abs(lo - ref["ci_low"]) < tol and abs(hi - ref["ci_high"]) < tol \
        and abs((mean - 1.96 * se) - ref["ci_low"]) < 0.25 * se + 2e-6 and abs((mean + 1.96 * se) - ref["ci_high"]) < 0.25 * se + 2e-6
    pr = float(ref["p_signflip"] if "p_signflip" in ref else ref["p"])
    if pr <= 2 / 10_001:   # stored p is at the Monte Carlo floor: independent p must also be tiny
        ok_p = p_mc < 1e-3 and p_norm < 1e-3
    else:
        ok_p = abs(p_mc - pr) <= 3 * math.sqrt(pr * (1 - pr) * (1 / 1e4 + 1 / 1e5)) + 5e-4
    ok_dz = abs(dz - ref["d_z"]) < 1e-9 * max(1, abs(dz))
    tost = bool(lo90 > -SESOI and hi90 < SESOI)
    near = min(abs(abs(lo90) - SESOI), abs(abs(hi90) - SESOI)) < tol
    ok_tost = tost == bool(ref["tost_equivalent"]) or near
    check(sec, f"{label}: mean, d_z, CI (exact re-implementation and independent index bootstrap / normal), "
               f"sign-flip p, TOST decision",
          ok_mean and ok_exact and ok_ind and ok_p and ok_dz and ok_tost and n == 1099,
          f"n={n}; mean {mean:.6f} vs {ref['mean']:.6f}; CI ind [{lo:.5f}, {hi:.5f}] vs stored [{ref['ci_low']:.5f}, "
          f"{ref['ci_high']:.5f}] (exact re-impl {'equal' if ok_exact else 'DIFFERS'}); p stored {pr:.2e}, "
          f"ind MC {p_mc:.2e}, normal {p_norm:.1e}; TOST {tost} vs {ref['tost_equivalent']}" + (" (near bound)" if near else ""))
    return {"mean": mean, "lo": lo, "hi": hi, "p": p_mc, "p_norm": p_norm, "tost": tost, "lo90": lo90, "hi90": hi90}


def mode_stats(runs):
    import pandas as pd

    ad = ROOT / "results/qa/aggregate_dev"
    prim = json.loads((ad / "primary.json").read_text())
    sec = pd.read_csv(ad / "secondary.csv")
    ex = pd.read_csv(ad / "exploratory_qa.csv")
    scope = json.loads((ad / "analysis_scope.json").read_text())
    load = lambda r, c: np.load(ROOT / "results/qa" / r / "dev/conds" / f"{c}.npz")["dnll"].astype(np.float64)
    check("scope", "aggregate_dev covers exactly the 3 seeds; dose only moa_s1",
          sorted(scope["analyses"]["PE-A"]) == sorted(runs) and scope.get("dose_runs", ["moa_s1"]) == ["moa_s1"], f"{scope}")
    # PE-A
    pe = {p["run"]: p for p in prim["per_seed"]}
    own = {r: summary_ind(load(r, "E1d_optimal_const"), f"PE-A {r}", pe[r], "E:PE-A") for r in runs}
    ph = holm_ind([pe[r]["p_signflip"] for r in runs])
    check("E:PE-A", "Holm across the 3 seeds (own implementation) = stored p_holm",
          np.allclose(ph, [pe[r]["p_holm"] for r in runs], atol=1e-12), f"{np.round(ph, 6)}")
    sup = all(pe[r]["p_holm"] < 0.05 and own[r]["mean"] > SESOI for r in runs)
    red = all(own[r]["tost"] for r in runs)
    v = "SUPPORTED" if sup else ("REDUNDANT" if red else "INCONCLUSIVE")
    check("E:PE-A", "frozen decision rule re-applied to independent values gives the stored dev verdict",
          v == prim["verdict"], f"own {v}, stored {prim['verdict']} (dev split: validation only, not a study result)")
    # S1-S3 (Holm per seed), S3 averaged over permutation seeds 0-4 (C3 / D2), seed-0 sensitivity row
    sb = sec[sec.role == "secondary (Holm family)"]
    for r in runs:
        rows = sb[sb.run == r].set_index("test")
        s3 = np.mean([load(r, f"E2_token_joint_s{s}") for s in range(5)], 0)
        ds = {"S1_token_table_dNLL": load(r, "E1e_token_table"),
              "S2_gain_minus_comp": load(r, "E3_gain_fixed") - load(r, "E3_comp_fixed"),
              "S3_token_matched_shuffle_dNLL_avg5": s3}
        for t_, d_ in ds.items():
            summary_ind(d_, f"{t_} {r}", rows.loc[t_], "E:S")
        check("E:S", f"S1-S3 Holm within {r} (own) = stored",
              np.allclose(holm_ind(rows.loc[list(ds), "p_signflip"].values), rows.loc[list(ds), "p_holm"].values, atol=1e-12))
        s0 = sec[(sec.run == r) & (sec.test == "S3_seed0_only")].iloc[0]
        check("C3", f"{r}: S3 avg of seeds 0-4 differs from the seed-0-only sensitivity row (they are distinct quantities); "
                    f"seed-0 row reproduces", abs(s0["mean"] - load(r, "E2_token_joint_s0").mean()) < 1e-9
              and abs(rows.loc["S3_token_matched_shuffle_dNLL_avg5", "mean"] - s3.mean()) < 1e-9
              and not np.array_equal(s3, load(r, "E2_token_joint_s0")),
              f"avg5 {s3.mean():.6f}, s0 {s0['mean']:.6f}")
    # D3 / C4: gate-propagated contrasts (total - direct) and layer heterogeneity, first seed
    r = runs[0]
    exr = ex[ex.run == r].set_index("test")
    for q in runs:
        e = ex[ex.run == q]
        check("C4", f"{q}: 40 E4 effects, 15 total-minus-direct contrasts (layers 0-2 only), 10 heterogeneity tests",
              (e.analysis == "E4_effect").sum() == 40 and (e.analysis == "E4_gate_propagated").sum() == 15
              and (e.analysis == "E4_heterogeneity").sum() == 10
              and not e.test.astype(str).str.startswith("E4_L3_").where(e.analysis == "E4_gate_propagated", False).any())

    def e4(l, mode, iv):
        if iv == "E2across":
            return np.mean([load(r, f"E4_L{l}_{mode}_E2across_s{s}") for s in range(3)], 0)
        return load(r, f"E4_L{l}_{mode}_{iv}")

    for l, iv in ((0, "E1d"), (1, "E2across")):
        summary_ind(e4(l, "total", iv) - e4(l, "direct", iv), f"D3 contrast E4_L{l}_{iv}_total_minus_direct ({r})",
                    exr.loc[f"E4_L{l}_{iv}_total_minus_direct"], "C4")
    from scipy.stats import chi2
    for mode, iv in (("total", "E1d"), ("direct", "E2across")):
        hr = exr.loc[f"E4_het_{mode}_{iv}"]
        S = np.stack([wmeans(e4(l, mode, iv)) for l in range(4)], 1)
        est, n = S.mean(0), S.shape[0]
        rng = np.random.default_rng(0)  # documented algorithm: shared multinomial window weights, B = 10k, seed 0
        bt = np.empty((10_000, 4))
        for i in range(0, 10_000, 1000):
            w = rng.multinomial(n, np.full(n, 1.0 / n), size=1000).astype(np.float64)
            bt[i:i + 1000] = (w @ S) / w.sum(1, keepdims=True)
        Dm = np.diff(np.eye(4), axis=0)
        g = Dm @ est
        W = float(g @ np.linalg.solve(Dm @ np.cov(bt, rowvar=False) @ Dm.T, g))
        # independent version: index bootstrap with another RNG (same windows for all layers)
        rng2 = np.random.default_rng(7)
        bi = np.stack([S[rng2.integers(0, n, n)].mean(0) for _ in range(4000)])
        W2 = float(g @ np.linalg.solve(Dm @ np.cov(bi, rowvar=False) @ Dm.T, g))
        p1, p2 = chi2.sf(W, 3), chi2.sf(W2, 3)
        check("C4", f"heterogeneity E4_het_{mode}_{iv} ({r}): Wald re-implemented = stored; independent bootstrap "
                    f"gives the same decision at 0.05",
              abs(W - hr["wald"]) <= 1e-6 * max(1.0, W) and abs(p1 - hr["p"]) <= 1e-9 + 1e-6 * hr["p"]
              and (p2 < 0.05) == (hr["p"] < 0.05) and np.allclose(est, [hr[f"est_L{l}"] for l in range(4)], atol=1e-10),
              f"W {W:.3f} (stored {hr['wald']:.3f}, independent {W2:.3f}); p {p1:.2e} / {p2:.2e}")
    # C5: global BH family
    allp = ad / "exploratory_all_validation.csv"
    if allp.exists():
        al = pd.read_csv(allp)
        e5 = pd.read_csv(ad / "e5_categories.csv")
        q = bh_ind(al.p.values)
        n_qa = 76 * len(runs) + 192
        check("C5", "global exploratory family = all Q-A exploratory tests (76 per seed + 192 dose) + all E5 tests; "
                    "BH q (own implementation) = stored; no PE-A / S1-S3 inside",
              len(ex) == n_qa and len(al) == len(ex) + len(e5) and np.allclose(q, al.q_bh_global.values, atol=1e-12)
              and not al.test.astype(str).isin(["S1_token_table_dNLL", "S2_gain_minus_comp",
                                                "S3_token_matched_shuffle_dNLL_avg5"]).any()
              and "E1d_optimal_const" not in set(ex[ex.analysis.astype(str).str.startswith("E1")].test.astype(str)),
              f"{len(ex)} Q-A + {len(e5)} E5 = {len(al)} tests; discoveries at q<0.05: {int((q < 0.05).sum())}")
    else:
        check("C5", "exploratory_all_validation.csv present (written by validate_qa_pipeline.py stats)", False, str(allp))
    save("stats", {"runs": runs})


# ------------------------------------------------------------------ forward recomputation away from batch 0 (item E)
def mode_forward(run, threads):
    import torch

    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    sys.path.insert(0, str(ROOT / "scripts"))
    import importlib.util

    from moa_causal.evaluation import runner as R
    from moa_causal.interventions import gates as G

    spec_ = importlib.util.spec_from_file_location("run_qa_i", ROOT / "scripts/run_qa.py")
    qa = importlib.util.module_from_spec(spec_)
    spec_.loader.exec_module(qa)
    out = ROOT / "results/qa" / run / "dev"
    model = R.load_run(ROOT / "results/runs" / run)
    fit = torch.load(ROOT / "results/qa" / run / "fit/fit.pt", weights_only=False)
    wn = dev_windows()
    win = torch.from_numpy(wn)
    check("E:fwd", "own window construction = runner.all_windows (whole dev split)",
          torch.equal(win, R.all_windows(__import__("moa_causal.data.wikitext", fromlist=["load_split"])
                                         .load_split(ROOT / "data", "dev"), T, None).to(win.dtype)), f"{tuple(win.shape)}")
    rec = R.record_native(model, win)
    ids = win[:, :-1].numpy()
    items = {n: s for n, _, s in qa.build_all_layer(fit, rec["gates"], ids, 4) + qa.build_single_layer(fit, rec["gates"], ids, 4)}
    names = ["E1d_optimal_const", "E1e_token_table", "E3_gain_fixed", "E3_comp_fixed", "E2_token_joint_s0",
             "E2_token_joint_s4", "E4_L1_direct_E2across_s2", "E4_L2_total_E1d", "E4_L0_direct_E3comp"]
    res = []
    nat_saved = np.load(out / "native_nll.npy")
    for start in (544, 1088):  # driver batches are [i, i+32): a middle batch and the last (partial) batch
        idx = torch.arange(start, min(start + 32, win.shape[0]))
        w = win[idx]
        x, y = w[:, :-1], w[:, 1:]
        with torch.no_grad():
            ln = model(x)
        lpn = torch.log_softmax(ln.double(), -1)
        nll_nat64 = -lpn.gather(-1, y[..., None])[..., 0]
        nat32 = R.token_nll(ln, y)
        res.append(dict(cond="native", start=start, bit=bool(np.array_equal(nat32.numpy(), nat_saved[idx.numpy()])),
                        maxdiff=float(np.abs(nll_nat64.numpy() - nat_saved[idx.numpy()]).max())))
        for n_ in names:
            sp = items[n_]
            sp = sp() if callable(sp) else sp
            with torch.no_grad(), G.Binder(model, sp) as b:
                b.set_batch(idx, x)
                li = model(x)
            z = np.load(out / "conds" / f"{n_}.npz")
            saved = z["dnll"][idx.numpy()]
            d32 = (R.token_nll(li, y) - nat32).numpy()
            lpi = torch.log_softmax(li.double(), -1)
            d64 = (-lpi.gather(-1, y[..., None])[..., 0] - nll_nat64).numpy()
            kl64 = (lpn.exp() * (lpn - lpi)).sum(-1).numpy()
            kst = z["kl"][idx.numpy()]
            # driver formula in float32, stored as fp16: must match bit for bit
            lpn32, lpi32 = torch.log_softmax(ln, -1), torch.log_softmax(li, -1)
            kl32h = (lpn32.exp() * (lpn32 - lpi32)).sum(-1).half().numpy()
            ka = np.abs(kl64 - kst.astype(np.float64))
            # run 1 used |diff| / (KL + 1e-4) < 3e-3, too strict for a float32 log-softmax at tiny KL; diagnosed
            # 2026-12-07 (stored == fp16(float32 KL) exactly); now the validation harness tolerance 2e-3*KL + 5e-5
            res.append(dict(cond=n_, start=start, bit=bool(np.array_equal(d32, saved)),
                            maxdiff=float(np.abs(d64 - saved).max()), kl_bit=bool(np.array_equal(kl32h, kst)),
                            kl_tol=bool((ka <= 2e-3 * kl64 + 5e-5).all()), kl_maxabs=float(ka.max()),
                            kl_maxrel_above_1e2=float((ka / kl64)[kl64 > 1e-2].max()) if (kl64 > 1e-2).any() else 0.0))
            if n_.startswith("E2_"):
                del sp
    check("E:fwd", f"native NLL and {len(names)} conditions recomputed on driver batches starting at windows 544 and "
                   f"1088: float32 bit-identical to the saved arrays", all(r_["bit"] for r_ in res),
          f"{sum(r_['bit'] for r_ in res)}/{len(res)} bit-identical")
    cr = [r_ for r_ in res if r_["cond"] != "native"]
    check("E:fwd", "dNLL within 5e-5 of a float64 recomputation", max(r_["maxdiff"] for r_ in res) < 5e-5,
          f"max |dNLL diff| {max(r_['maxdiff'] for r_ in res):.2e}")
    check("E:fwd", "stored KL = fp16 of the float32 driver formula, bit for bit", all(r_["kl_bit"] for r_ in cr),
          f"{sum(r_['kl_bit'] for r_ in cr)}/{len(cr)}")
    check("E:fwd", "stored KL vs float64 KL within 2e-3*KL + 5e-5 (harness tolerance, fp16 storage)",
          all(r_["kl_tol"] for r_ in cr), f"max abs {max(r_['kl_maxabs'] for r_ in cr):.2e}; max rel where KL > 0.01: "
          f"{max(r_['kl_maxrel_above_1e2'] for r_ in cr):.2e}")
    save(f"forward_{run}", {"rows": res})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["inventory", "stats", "forward"])
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--run")
    ap.add_argument("--threads", type=int, default=2)
    a = ap.parse_args()
    if a.mode == "inventory":
        mode_inventory(a.runs)
    elif a.mode == "stats":
        mode_stats(a.runs)
    else:
        mode_forward(a.run, a.threads)
    if any(f.startswith("test.") for f in OPENED):
        print("FAIL: a test-split file was opened")
        sys.exit(2)
