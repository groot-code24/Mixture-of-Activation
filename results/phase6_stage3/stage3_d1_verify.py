"""Stage 3: independent verification of D1 (contamination-robustness, exploratory; prereg/deviations.md D1).

Read-only. No model is loaded or evaluated. Inputs: frozen token streams (train/test .u16), the per-condition
dnll arrays of the three accepted test runs, and the frozen D1 output for comparison.

Independent mask: a test target at stream index i (i >= 12) is "contaminated" if the 13-gram ids[i-12 .. i]
(ending at and including the target) occurs anywhere in train. Matching uses two independent 64-bit hashes
(128 bits jointly), unlike the frozen single polynomial hash. The frozen mask is also rebuilt with the frozen
function (scripts/contamination.py, imported exactly as analyze_e5.py does) for an element-wise comparison.

Statistics: own window-index bootstrap (Philox, seed 20261210), B = 10,000; token-weighted means over
unmasked tokens with the window as the resampling unit. No p-values: D1 is reported with CIs only.

usage: python -I stage3_d1_verify.py <out_dir>
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, pandas as pd

ROOT = Path("D:/cfamoa"); OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
AGG = ROOT / "results/qa/aggregate_test"; RUNS = ["moa_s1", "moa_s2", "moa_s3"]
T, NG, B, SESOI = 256, 13, 10_000, 0.005
t0 = time.time()
def log(*a): print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)

# ------------------------------------------------------------------ 1. independent mask (two 64-bit hashes)
M1, M2 = np.uint64(0x9E3779B97F4A7C15), np.uint64(0xD6E8FEB86659FD93)
A1, A2 = np.uint64(0x632BE59BD9B4E019), np.uint64(0x2545F4914F6CDD1D)
def hashes(ids):
    ids = ids.astype(np.uint64); m = len(ids) - NG + 1
    h1 = np.full(m, A1, np.uint64); h2 = np.full(m, A2, np.uint64)
    with np.errstate(over="ignore"):
        for j in range(NG):
            x = ids[j:j + m] + np.uint64(j * 8192 + 1)
            h1 = (h1 ^ x) * M1
            h2 = (h2 + x * np.uint64(0x9FB21C651E98DF25)) * M2
            h2 ^= h2 >> np.uint64(29)
    return h1, h2

test = np.fromfile(ROOT / "data/processed/wikitext103/test.u16", dtype=np.uint16)
th1, th2 = hashes(test)                        # th[j] covers test[j : j+13], target index j+12
keys = np.unique(np.stack([th1, th2], 1), axis=0)
o = np.argsort(keys[:, 0], kind="stable"); k1, k2 = keys[o, 0], keys[o, 1]
assert len(np.unique(k1)) == len(k1), "h1 collision among test keys"
found = np.zeros(len(k1), bool)
train = np.memmap(ROOT / "data/processed/wikitext103/train.u16", dtype=np.uint16, mode="r")
CH = 16_000_000
for s in range(0, len(train) - NG + 1, CH):
    part = np.asarray(train[s:s + CH + NG - 1]); h1, h2 = hashes(part)
    pos = np.searchsorted(k1, h1); pos[pos == len(k1)] = 0
    hit = (k1[pos] == h1) & (k2[pos] == h2)
    found[np.unique(pos[hit])] = True
log("train scanned:", len(train), "tokens; test 13-gram keys", len(k1), "found", int(found.sum()))
pos = np.searchsorted(k1, th1); ng_hit = found[pos] & (k2[pos] == th2)
seen = np.zeros(len(test), bool); seen[NG - 1: NG - 1 + len(ng_hit)] = ng_hit
N = (len(test) - 1) // T
tgt = np.arange(N)[:, None] * T + np.arange(T)[None, :] + 1
mask_mine = seen[tgt]                           # True = contaminated (excluded)
res = {"test_tokens": int(len(test)), "test_13grams": int(len(ng_hit)), "test_13gram_frac_seen": float(ng_hit.mean()),
       "n_windows": N, "scored_targets": int(mask_mine.size), "excluded_targets": int(mask_mine.sum()),
       "frac_excluded": float(mask_mine.mean()),
       "targets_without_full_13gram": int((tgt < NG - 1).sum())}

# ------------------------------------------------------------------ 2. frozen mask, element-wise comparison
sys.path.insert(0, str(ROOT / "src"))
spec = importlib.util.spec_from_file_location("contam", ROOT / "scripts/contamination.py")
c = importlib.util.module_from_spec(spec); spec.loader.exec_module(c)
hit = c.overlap(np.asarray(test), "train")
fseen = np.zeros(len(test), bool); fseen[12:12 + len(hit)] = hit
mask_frozen = fseen[tgt]
res["frozen_excluded_targets"] = int(mask_frozen.sum())
res["mask_elementwise_equal"] = bool(np.array_equal(mask_mine, mask_frozen))
res["mask_n_disagree"] = int((mask_mine != mask_frozen).sum())
res["frozen_test_13gram_frac_seen"] = float(hit.mean())
log("masks equal:", res["mask_elementwise_equal"], "excluded", res["excluded_targets"], res["frozen_excluded_targets"])

per_win = mask_mine.sum(1)
res["per_window_excluded"] = {"min": int(per_win.min()), "median": float(np.median(per_win)), "max": int(per_win.max()),
                              "windows_with_any": int((per_win > 0).sum()),
                              "windows_fully_excluded": int((per_win == T).sum())}
res["excluded_by_position_bin"] = {b: float(mask_mine[:, lo:hi].mean()) for b, (lo, hi) in
                                   {"0_16": (0, 16), "16_64": (16, 64), "64_256": (64, 256)}.items()}
np.save(OUT / "d1_mask_independent.npy", mask_mine)

# ------------------------------------------------------------------ 3. estimates per seed
def dn(run, cond):
    return np.load(ROOT / f"results/qa/{run}/test/conds/{cond}.npz")["dnll"].astype(np.float64)
CONDS = {"E1d_optimal_const": ["E1d_optimal_const"], "E1e_token_table": ["E1e_token_table"],
         "E3_gain_fixed": ["E3_gain_fixed"], "E3_comp_fixed": ["E3_comp_fixed"],
         "E2_token_joint_avg5": [f"E2_token_joint_s{s}" for s in range(5)]}
keep = ~mask_mine
c_all = np.full(N, float(T)); c_cl = keep.sum(1).astype(float); c_ct = mask_mine.sum(1).astype(float)
rows = []
for r in RUNS:
    rng_seed = 20261210
    for cond, cs in CONDS.items():
        x = np.mean([dn(r, q) for q in cs], axis=0); assert x.shape == (N, T) and np.isfinite(x).all()
        s_all = x.sum(1); s_cl = np.where(keep, x, 0).sum(1); s_ct = s_all - s_cl
        est = dict(all=s_all.sum() / c_all.sum(), clean=s_cl.sum() / c_cl.sum(), contaminated=s_ct.sum() / c_ct.sum())
        rng = np.random.Generator(np.random.Philox(rng_seed))   # same window draws for every quantity
        bt = {k: np.empty(B) for k in ("all", "clean", "contaminated", "diff")}
        for i in range(0, B, 1000):
            idx = rng.integers(0, N, size=(1000, N))
            a = s_all[idx].sum(1) / c_all[idx].sum(1); cl = s_cl[idx].sum(1) / c_cl[idx].sum(1)
            bt["all"][i:i+1000] = a; bt["clean"][i:i+1000] = cl; bt["diff"][i:i+1000] = cl - a
            bt["contaminated"][i:i+1000] = s_ct[idx].sum(1) / c_ct[idx].sum(1)
        q = {k: np.quantile(v, [0.025, 0.975]) for k, v in bt.items()}
        rows.append(dict(run=r, condition=cond, mean_all=est["all"], ci_low_all=q["all"][0], ci_high_all=q["all"][1],
                         mean_clean=est["clean"], ci_low_clean=q["clean"][0], ci_high_clean=q["clean"][1],
                         ci90_low_clean=np.quantile(bt["clean"], 0.05), ci90_high_clean=np.quantile(bt["clean"], 0.95),
                         diff_clean_minus_all=est["clean"] - est["all"], diff_ci_low=q["diff"][0], diff_ci_high=q["diff"][1],
                         mean_contaminated=est["contaminated"], ci_low_contam=q["contaminated"][0], ci_high_contam=q["contaminated"][1],
                         n_tokens_clean=int(c_cl.sum()), n_tokens_contam=int(c_ct.sum())))
    log(r, "done")
d = pd.DataFrame(rows); d.to_csv(OUT / "d1_independent.csv", index=False)

# ------------------------------------------------------------------ 4. compare with frozen D1 output
f = pd.read_csv(AGG / "d1_contamination_robustness.csv")
m = d.merge(f, on=["run", "condition"], suffixes=("", "_frozen"), how="outer", indicator=True)
assert (m._merge == "both").all() and len(m) == 15
res["frozen_frac_excluded_values"] = sorted(set(f.frac_excluded.round(15)))
res["frac_excluded_matches_frozen"] = bool(np.allclose(f.frac_excluded, res["frac_excluded"], rtol=0, atol=1e-15))
res["max_abs_diff_mean_all"] = float((m.mean_all - m.mean_all_frozen).abs().max())
res["max_abs_diff_mean_clean"] = float((m.mean_clean - m.mean_clean_frozen).abs().max())
res["max_abs_diff_ci_clean"] = float(np.maximum((m.ci_low_clean - m.ci_low_clean_frozen).abs(),
                                                (m.ci_high_clean - m.ci_high_clean_frozen).abs()).max())
pe = json.load(open(AGG / "primary.json"))["per_seed"]
res["mean_all_matches_primary_json"] = {p["run"]: float(abs(d[(d.run == p["run"]) & (d.condition == "E1d_optimal_const")].mean_all.iloc[0] - p["mean"])) for p in pe}
m.to_csv(OUT / "d1_compare.csv", index=False)
json.dump(res, open(OUT / "d1_summary.json", "w"), indent=1)
print(json.dumps(res, indent=1))
print(d[d.condition == "E1d_optimal_const"].T.to_string())
log("done")
