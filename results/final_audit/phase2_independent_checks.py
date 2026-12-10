"""Phase 2 final audit: independent checks (third implementation).

Imports nothing from moa_causal or scripts/. Uses algorithms different from the frozen code (multinomial-weight
bootstrap, PCG64 seed 0) and from Stage 2 (index resampling, Philox):
  * Bayesian (Dirichlet-weight) bootstrap of window means, B = 10,000, seed 20261210
  * t-based 95% CI and TOST on window means
  * own sign-flip test (10,000 flips, seed 31337), own Holm, own BH
Reads only accepted outputs, frozen inputs and manifests. Writes JSON/CSV under results/final_audit/out/.

    python results/final_audit/phase2_independent_checks.py
"""
import csv
import hashlib
import json
import os
from datetime import datetime
from pathlib import Path

import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "results/final_audit/out"
OUT.mkdir(parents=True, exist_ok=True)
RUNS = ["moa_s1", "moa_s2", "moa_s3"]
SESOI = 0.005
NW, T = 1256, 256
B = 10_000
report = {"generated": datetime.now().astimezone().isoformat(timespec="seconds"), "checks": {}, "failures": []}


def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def fail(msg):
    report["failures"].append(msg)
    print("FAIL:", msg)


def wmeans(x):
    return x.reshape(NW if x.size == NW * T else -1, T).astype(np.float64).mean(1)


def dirichlet_ci(w, rng):
    out = np.empty(B)
    for i in range(0, B, 500):
        g = rng.gamma(1.0, size=(min(500, B - i), w.size))
        out[i:i + g.shape[0]] = (g * w).sum(1) / g.sum(1)
    return np.percentile(out, [2.5, 97.5])


def signflip_p(w, rng):
    obs = abs(w.mean())
    cnt = 0
    for i in range(0, B, 1000):
        s = rng.choice([-1.0, 1.0], size=(min(1000, B - i), w.size))
        cnt += int((np.abs((s * w).mean(1)) >= obs - 1e-15).sum())
    return (1 + cnt) / (1 + B), cnt


def holm(ps):
    order = np.argsort(ps)
    adj, run = np.empty(len(ps)), 0.0
    for r, i in enumerate(order):
        run = max(run, (len(ps) - r) * ps[i])
        adj[i] = min(1.0, run)
    return adj


def bh(ps):
    ps = np.asarray(ps)
    n = len(ps)
    o = np.argsort(ps)
    q = ps[o] * n / np.arange(1, n + 1)
    q = np.minimum.accumulate(q[::-1])[::-1]
    out = np.empty(n)
    out[o] = np.minimum(q, 1.0)
    return out


def summarize(w, seed):
    rng_b, rng_s = np.random.default_rng(20261210 + seed), np.random.default_rng(31337 + seed)
    m, sd = w.mean(), w.std(ddof=1)
    se = sd / np.sqrt(w.size)
    tq = stats.t.ppf(0.975, w.size - 1)
    t90 = stats.t.ppf(0.95, w.size - 1)
    p, cnt = signflip_p(w, rng_s)
    lo, hi = dirichlet_ci(w, rng_b)
    return {"mean": m, "ci_dirichlet": [lo, hi], "ci_t": [m - tq * se, m + tq * se], "d_z": m / sd,
            "p_signflip": p, "flips_reaching_obs": cnt, "t_stat": m / se,
            "tost_equivalent": bool(m - t90 * se > -SESOI and m + t90 * se < SESOI), "n_windows": int(w.size)}


def load(run, cond, split="test"):
    return np.load(ROOT / f"results/qa/{run}/{split}/conds/{cond}.npz")["dnll"]


# ---------------------------------------------------------------- 1. frozen / reference integrity
FROZEN = {
    "prereg/analysis_plan.md": "317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41",
    "prereg/FROZEN.json": "b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b",
    "results/qa/aggregate_test/primary.json": None,
    "results/qa/moa_s1/test/native_nll.npy": None,
}
frozen = json.loads((ROOT / "prereg/FROZEN.json").read_text())
integ = {k: sha(ROOT / k) for k in FROZEN}
for k, v in FROZEN.items():
    if v and integ[k] != v:
        fail(f"hash changed: {k}")
report["checks"]["integrity"] = integ

# ---------------------------------------------------------------- 2. denominators and shapes
den = {}
for r in RUNS:
    d = ROOT / f"results/qa/{r}/test/conds"
    files = sorted(p for p in d.glob("*.npz"))
    shapes, nonfinite, dose = set(), 0, 0
    for p in files:
        a = np.load(p)["dnll"]
        shapes.add(a.shape)
        nonfinite += int((~np.isfinite(a)).sum())
        dose += "dose" in p.name
    nat = np.load(ROOT / f"results/qa/{r}/test/native_nll.npy")
    den[r] = {"n_condition_files": len(files), "n_dose_files": dose, "shapes": sorted(map(list, shapes)),
              "nonfinite_values": nonfinite, "native_shape": list(nat.shape), "native_finite": bool(np.isfinite(nat).all())}
    if nonfinite or not np.isfinite(nat).all():
        fail(f"{r}: non-finite values")
test_len = np.memmap(ROOT / "data/processed/wikitext103/test.u16", dtype=np.uint16, mode="r").size
den["test_u16_tokens"] = int(test_len)
den["expected_windows_targets"] = [NW, NW * T]
den["note"] = "windows = floor((test_tokens - 1) / 256) if non-overlapping; checked below"
den["windows_from_split"] = int((test_len - 1) // T)
if den["windows_from_split"] != NW:
    fail("window count does not follow from test split length")
report["checks"]["denominators"] = den

# ---------------------------------------------------------------- 3. PE-A and S1-S3 (third implementation)
prim = json.loads((ROOT / "results/qa/aggregate_test/primary.json").read_text())
sec_rows = list(csv.DictReader(open(ROOT / "results/qa/aggregate_test/secondary.csv")))
pe = {}
for i, r in enumerate(RUNS):
    pe[r] = summarize(wmeans(load(r, "E1d_optimal_const")), i)
ph = holm(np.array([pe[r]["p_signflip"] for r in RUNS]))
for r, h in zip(RUNS, ph):
    pe[r]["p_holm"] = h
    f = next(x for x in prim["per_seed"] if x["run"] == r)
    pe[r]["frozen"] = {k: f[k] for k in ("mean", "ci_low", "ci_high", "p_signflip", "p_holm", "d_z")}
    pe[r]["abs_diff_mean"] = abs(pe[r]["mean"] - f["mean"])
    pe[r]["abs_diff_dz"] = abs(pe[r]["d_z"] - f["d_z"])
    pe[r]["max_abs_diff_ci_dirichlet_vs_frozen"] = max(abs(pe[r]["ci_dirichlet"][0] - f["ci_low"]),
                                                       abs(pe[r]["ci_dirichlet"][1] - f["ci_high"]))
    if pe[r]["abs_diff_mean"] > 1e-9 or pe[r]["abs_diff_dz"] > 1e-6:
        fail(f"PE-A mean/d_z mismatch {r}")
    if pe[r]["max_abs_diff_ci_dirichlet_vs_frozen"] > 5e-4:
        fail(f"PE-A CI mismatch beyond Monte Carlo tolerance {r}")
supported = all(pe[r]["p_holm"] < 0.05 and pe[r]["mean"] > SESOI for r in RUNS)
redundant = all(pe[r]["tost_equivalent"] for r in RUNS)
verdict = "SUPPORTED" if supported else ("REDUNDANT" if redundant else "INCONCLUSIVE")
if verdict != prim["verdict"]:
    fail(f"verdict mismatch {verdict} vs {prim['verdict']}")
report["checks"]["PE_A"] = {"per_seed": pe, "verdict_independent": verdict, "verdict_frozen": prim["verdict"],
                            "min_mean_over_sesoi": min(pe[r]["mean"] for r in RUNS) / SESOI}

sec = {}
for i, r in enumerate(RUNS):
    nat = None
    s1 = wmeans(load(r, "E1e_token_table"))
    s2 = wmeans(load(r, "E3_gain_fixed")) - wmeans(load(r, "E3_comp_fixed"))
    s3 = np.mean([wmeans(load(r, f"E2_token_joint_s{k}")) for k in range(5)], axis=0)
    res = {"S1": summarize(s1, 10 + i), "S2": summarize(s2, 20 + i), "S3": summarize(s3, 30 + i)}
    hp = holm(np.array([res[k]["p_signflip"] for k in ("S1", "S2", "S3")]))
    for k, h in zip(("S1", "S2", "S3"), hp):
        res[k]["p_holm"] = h
    names = {"S1": "S1_token_table_dNLL", "S2": "S2_gain_minus_comp", "S3": "S3_token_matched_shuffle_dNLL_avg5"}
    for k, nm in names.items():
        f = next(x for x in sec_rows if x["run"] == r and x["test"] == nm)
        res[k]["frozen_mean"] = float(f["mean"])
        res[k]["abs_diff_mean"] = abs(res[k]["mean"] - float(f["mean"]))
        if res[k]["abs_diff_mean"] > 1e-9:
            fail(f"{r} {k} mean mismatch")
        if res[k]["p_holm"] >= 0.05:
            fail(f"{r} {k} not significant in independent check")
    sec[r] = res
report["checks"]["secondary"] = sec

# ---------------------------------------------------------------- 4. exploratory BH family (own BH on frozen p)
rows = list(csv.DictReader(open(ROOT / "results/qa/aggregate_test/exploratory_all.csv")))
fam = [x for x in rows if x.get("q_bh_global") not in ("", None)]
ps = np.array([float(x["p"]) if x["p"] not in ("", None) else np.nan for x in fam])
q = bh(ps)
qf = np.array([float(x["q_bh_global"]) for x in fam])
disc_own, disc_frozen = int((q < 0.05).sum()), int(sum(x["discovery_global"] == "True" for x in fam))
report["checks"]["exploratory_bh"] = {"n_tests": len(fam), "discoveries_own_bh": disc_own,
                                      "discoveries_frozen": disc_frozen, "max_abs_diff_q": float(np.nanmax(np.abs(q - qf))),
                                      "n_q_in_0.04_0.05": int(((qf >= 0.04) & (qf < 0.05)).sum())}
if len(fam) != 630 or disc_own != disc_frozen:
    fail("exploratory BH family mismatch")

# ---------------------------------------------------------------- 5. D1 clean PE-A from the independent mask
mask = np.load(ROOT / "results/phase6_stage3/out/d1_mask_independent.npy")
d1 = {"excluded_targets": int(mask.sum()), "frac": float(mask.mean())}
for i, r in enumerate(RUNS):
    a = load(r, "E1d_optimal_const").astype(np.float64)
    keep = ~mask
    wsum, wcnt = np.where(keep, a, 0).sum(1), keep.sum(1)
    ok = wcnt > 0
    m = wsum[ok].sum() / wcnt[ok].sum()
    rng = np.random.default_rng(777 + i)
    bs = np.empty(B)
    for j in range(0, B, 500):
        g = rng.gamma(1.0, size=(min(500, B - j), ok.sum()))
        bs[j:j + g.shape[0]] = (g * wsum[ok]).sum(1) / (g * wcnt[ok]).sum(1)
    d1[r] = {"clean_mean": m, "ci_dirichlet_ratio": list(np.percentile(bs, [2.5, 97.5])),
             "windows_used": int(ok.sum()), "all_mean": float(a.mean())}
if d1["excluded_targets"] != 22102:
    fail("D1 excluded count differs")
report["checks"]["D1"] = d1

# ---------------------------------------------------------------- 6. run identities and chronology
ident = {}
for r in RUNS:
    tm = json.loads((ROOT / f"results/qa/{r}/test/manifest.json").read_text())
    prov = tm["provenance"]
    fit = ROOT / f"results/qa/{r}/fit/fit.pt"
    final = ROOT / f"results/runs/{r}/final.pt"
    import torch  # read-only metadata
    fp = torch.load(fit, weights_only=False, map_location="cpu")
    ident[r] = {
        "test_git": tm["git"], "test_started": tm["started"], "test_finished": tm["finished"],
        "n_conditions": tm["n_conditions"],
        "final_pt_matches_manifest": sha(final) == prov["train"]["final_pt_sha256"],
        "fit_pt_matches_manifest": sha(fit) == prov["fit_pt_sha256"],
        "train_git": prov["train"]["train_git"],
        "fit_created": fp["provenance"]["created"], "fit_git": fp["provenance"]["git"],
        "fit_final_pt_matches": fp["provenance"]["final_pt_sha256"] == prov["train"]["final_pt_sha256"],
        "fit_calibration_tokens": int(fp["stats"]["n_tokens"]),
        "e1e_lambda_selected_on_dev": {str(k): v for k, v in fp["lambda_dev_nll"].items()},
        "lambda": fp["lambda"],
        "prereg_sha_at_test": tm["prereg_sha256"],
    }
    x = ident[r]
    if tm["git"]["dirty"] or not x["final_pt_matches_manifest"] or not x["fit_pt_matches_manifest"] \
            or not x["fit_final_pt_matches"] or x["prereg_sha_at_test"] != FROZEN["prereg/analysis_plan.md"]:
        fail(f"{r}: identity/provenance mismatch")
    if not (x["fit_created"] < x["test_started"]):
        fail(f"{r}: fit not created before test evaluation")
cal_len = np.memmap(ROOT / "data/processed/wikitext103/calibration.u16", dtype=np.uint16, mode="r").size
ident["calibration_u16_tokens"] = int(cal_len)
ident["calibration_windows_x256"] = int(((cal_len - 1) // T) * T)
lrsel = json.loads((ROOT / "results/lr_selection.json").read_text())
ident["lr_selection"] = lrsel["chosen"]
ident["lr_selection_commit"] = "2c3d62f (2026-12-05 21:05 IST), before any test access (first: 2026-12-08 19:14 IST)"
arch = {}
for d in sorted((ROOT / "results/qa_archive").iterdir()):
    if d.is_dir():
        ms = list(d.rglob("manifest.json"))
        arch[d.name] = [{"path": str(m.relative_to(ROOT)), "git": json.loads(m.read_text()).get("git")} for m in ms]
ident["archived"] = arch
report["checks"]["identities_chronology"] = ident

# ---------------------------------------------------------------- 7. Q-B (independent recompute of PE-B)
qb = {}
qcsv = list(csv.DictReader(open(ROOT / "results/qb/pilot_losses.csv")))
qman = json.loads((ROOT / "results/qb/pilot_losses.manifest.json").read_text())
for split, nw in (("dev", 1099), ("test", 1256)):
    ref = np.load(ROOT / f"results/qa/moa_s1/{split}/native_nll.npy").astype(np.float64).reshape(nw, T)
    for a in ("la_s1", "swiglu_s1", "gain_s1", "comp_s1"):
        p = ROOT / f"results/qb/pilot_losses_arrays/{a}_{split}_nll.npy"
        if sha(p) != qman["outputs"]["arrays"][p.name]:
            fail(f"Q-B array hash mismatch {p.name}")
        x = np.load(p).astype(np.float64).reshape(nw, T)
        w = (x - ref).mean(1)
        rng = np.random.default_rng(4040)
        g = rng.gamma(1.0, size=(B, nw))
        bs = (g * w).sum(1) / g.sum(1)
        row = next(r for r in qcsv if r["split"] == split and r["arm"] == a)
        qb[f"{split}/{a}"] = {"diff": w.mean(), "frozen_diff": float(row["diff_vs_moa"]),
                              "ci_dirichlet": list(np.percentile(bs, [2.5, 97.5])),
                              "ci_window_csv": [float(row["ci95_window_low"]), float(row["ci95_window_high"])]}
        if abs(w.mean() - float(row["diff_vs_moa"])) > 5e-6:
            fail(f"Q-B diff mismatch {split}/{a}")
report["checks"]["QB"] = qb
report["checks"]["P1_moa_beats_swiglu"] = {s: qb[f"{s}/swiglu_s1"]["diff"] > 0 for s in ("dev", "test")}

report["status"] = "PASS" if not report["failures"] else "FAIL"


def default(o):
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    if isinstance(o, np.bool_):
        return bool(o)
    if isinstance(o, np.ndarray):
        return o.tolist()
    raise TypeError(type(o))


(OUT / "phase2_independent_checks.json").write_text(json.dumps(report, indent=1, default=default))
print("STATUS", report["status"], "failures", report["failures"])
