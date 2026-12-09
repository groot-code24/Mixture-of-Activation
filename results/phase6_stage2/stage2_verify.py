"""Stage 2: independent statistical verification of the frozen test aggregation.

Written from analysis_plan.md sections 6-7 only. Imports nothing from moa_causal or scripts/.
Different RNG family (Philox), different resampling algorithm (index resampling, not multinomial weights),
own Holm / BH / CR1 / category code. Read-only: reads per-condition .npz, native_nll.npy, token files,
tokenizer, and the frozen aggregate outputs for comparison. Writes only to the output dir given as argv[1].
"""
import json, sys, time, unicodedata
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path("D:/cfamoa")
OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)
AGG = ROOT / "results/qa/aggregate_test"
RUNS = ["moa_s1", "moa_s2", "moa_s3"]
SESOI, B, T = 0.005, 10_000, 256
SEED = 20261209
t0 = time.time()


def log(*a):
    print(f"[{time.time()-t0:7.1f}s]", *a, flush=True)


# ---------------------------------------------------------------- data access
_cache = {}
def dn(run, cond):
    k = (run, cond)
    if k not in _cache:
        z = np.load(ROOT / f"results/qa/{run}/test/conds/{cond}.npz")
        a = z["dnll"].astype(np.float64)
        assert np.isfinite(a).all(), (run, cond)
        _cache[k] = a
    return _cache[k]

def avg(run, conds):
    return np.mean([dn(run, c) for c in conds], axis=0)


# ---------------------------------------------------------------- statistics (plan section 6)
def summary(x, mask=None, seed=SEED):
    """x [N,T] per-token dNLL. Window = cluster. Token-weighted mean; window-index bootstrap."""
    m = np.ones_like(x, bool) if mask is None else mask
    s = np.where(m, x, 0).sum(1); c = m.sum(1).astype(float)
    keep = c > 0; s, c = s[keep], c[keep]; n = len(s)
    est = s.sum() / c.sum()
    rng = np.random.Generator(np.random.Philox(seed))
    bt = np.empty(B)
    for i in range(0, B, 1000):
        idx = rng.integers(0, n, size=(1000, n))
        bt[i:i+1000] = s[idx].sum(1) / c[idx].sum(1)
    lo, hi = np.quantile(bt, [0.025, 0.975]); lo90, hi90 = np.quantile(bt, [0.05, 0.95])
    wm = s / c
    # sign flip on window-level paired differences, statistic = token-weighted mean
    rng2 = np.random.Generator(np.random.Philox(seed + 1))
    obs = abs(est); cnt = 0
    for i in range(0, B, 1000):
        sg = rng2.integers(0, 2, size=(1000, n)) * 2.0 - 1.0
        cnt += int((np.abs(sg @ s / c.sum()) >= obs * (1 - 1e-12)).sum())
    p_sf = (cnt + 1) / (B + 1)
    sd = wm.std(ddof=1); tstat = wm.mean() / (sd / np.sqrt(n))
    # analytic cross-checks (window means; equal-size windows so mean(wm)==est when unmasked)
    tl, th = stats.t.interval(0.95, n - 1, loc=wm.mean(), scale=sd / np.sqrt(n))
    p_tost_t = max(stats.t.sf((wm.mean() + SESOI) / (sd / np.sqrt(n)), n - 1),
                   stats.t.cdf((wm.mean() - SESOI) / (sd / np.sqrt(n)), n - 1))
    return dict(mean=est, ci_low=lo, ci_high=hi, ci90_low=lo90, ci90_high=hi90, p_signflip=p_sf,
                n_flip_ge=cnt, d_z=wm.mean() / sd, t=tstat, p_t_two_sided=2 * stats.t.sf(abs(tstat), n - 1),
                t_ci_low=tl, t_ci_high=th, tost_equivalent=bool(lo90 > -SESOI and hi90 < SESOI),
                p_tost_t=p_tost_t, n_windows=n, n_tokens=int(c.sum()))


def holm(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p, kind="stable")
    adj = np.minimum(1, np.maximum.accumulate((m - np.arange(m)) * p[o]))
    out = np.empty(m); out[o] = adj; return out

def bh(p):
    p = np.asarray(p, float); m = len(p); o = np.argsort(p, kind="stable")
    q = p[o] * m / np.arange(1, m + 1)
    q = np.minimum(1, np.minimum.accumulate(q[::-1])[::-1])
    out = np.empty(m); out[o] = q; return out

def ratio_ci(num, den, seed=SEED + 7):
    a, b = num.sum(1), den.sum(1); n = len(a)
    rng = np.random.Generator(np.random.Philox(seed)); r = np.empty(B)
    for i in range(0, B, 1000):
        idx = rng.integers(0, n, size=(1000, n)); r[i:i+1000] = a[idx].sum(1) / b[idx].sum(1)
    return a.sum() / b.sum(), *np.quantile(r, [0.025, 0.975])

def wald_het(per_layer, seed=SEED + 11):
    S = np.stack([x.sum(1) for x in per_layer], 1); c = np.full(S.shape[0], float(T)); n, L = S.shape
    est = S.sum(0) / c.sum(); rng = np.random.Generator(np.random.Philox(seed)); bt = np.empty((B, L))
    for i in range(0, B, 1000):
        idx = rng.integers(0, n, size=(1000, n)); bt[i:i+1000] = S[idx].sum(1) / c[idx].sum(1)[:, None]
    D = np.eye(L)[1:] - np.eye(L)[:-1]; g = D @ est; V = D @ np.cov(bt.T) @ D.T
    W = float(g @ np.linalg.solve(V, g)); return W, float(stats.chi2.sf(W, L - 1)), est


# ---------------------------------------------------------------- 1. confirmatory
def e2(kind, joint, seeds=range(5)):
    return [f"E2_{kind}_{'joint' if joint else 'indep'}_s{s}" for s in seeds]

log("confirmatory")
pe = []
for r in RUNS:
    x = dn(r, "E1d_optimal_const"); assert x.shape == (1256, T)
    pe.append(dict(run=r, **summary(x)))
ph = holm([p["p_signflip"] for p in pe])
for p, h in zip(pe, ph): p["p_holm"] = h
supported = all(p["p_holm"] < 0.05 and p["mean"] > SESOI for p in pe)
redundant = all(p["tost_equivalent"] for p in pe)
verdict = "Supported" if supported else ("Redundant" if redundant else "Inconclusive")
sec = []
for r in RUNS:
    e1d, e1e = dn(r, "E1d_optimal_const"), dn(r, "E1e_token_table")
    rows = [("S1_token_table_dNLL", summary(e1e)),
            ("S2_gain_minus_comp", summary(dn(r, "E3_gain_fixed") - dn(r, "E3_comp_fixed"))),
            ("S3_token_matched_shuffle_dNLL_avg5", summary(avg(r, e2("token", True))))]
    for (nm, s), h in zip(rows, holm([s["p_signflip"] for _, s in rows])):
        sec.append(dict(run=r, test=nm, **s, p_holm=h))
    m, lo, hi = ratio_ci(e1e, e1d)
    sec.append(dict(run=r, test="S1_ratio_tokentable_over_optconst", mean=m, ci_low=lo, ci_high=hi))
    sec.append(dict(run=r, test="S3_seed0_only", **summary(dn(r, "E2_token_joint_s0"))))
    # per-realization S3 (descriptive only: 5 realizations of one quantity, NOT replications)
    for s_ in range(5):
        sec.append(dict(run=r, test=f"S3_realization_s{s_}", mean=dn(r, f"E2_token_joint_s{s_}").mean()))
json.dump(dict(per_seed=pe, verdict=verdict, supported=supported, redundant=redundant), open(OUT / "pe_a.json", "w"),
          indent=1, default=float)
pd.DataFrame(sec).to_csv(OUT / "secondary.csv", index=False)

# compare with frozen
fp = json.load(open(AGG / "primary.json"))
cmp = []
for mine, theirs in zip(pe, fp["per_seed"]):
    assert mine["run"] == theirs["run"]
    for k in ["mean", "ci_low", "ci_high", "p_signflip", "p_holm", "d_z", "tost_equivalent", "n_windows", "n_tokens"]:
        cmp.append(dict(block="PE-A", run=mine["run"], field=k, mine=mine[k], frozen=theirs[k]))
fs = pd.read_csv(AGG / "secondary.csv")
for row in sec:
    if row["test"].startswith("S3_realization"): continue
    t_ = fs[(fs.run == row["run"]) & (fs.test == row["test"])]
    assert len(t_) == 1, row["test"]
    for k in ["mean", "ci_low", "ci_high", "p_signflip", "p_holm", "d_z", "tost_equivalent"]:
        if k in row and k in t_.columns and pd.notna(t_.iloc[0][k]):
            cmp.append(dict(block="secondary", run=row["run"], field=f"{row['test']}:{k}", mine=row[k], frozen=t_.iloc[0][k]))
pd.DataFrame(cmp).to_csv(OUT / "compare_confirmatory.csv", index=False)
log("verdict", verdict, "frozen verdict", fp["verdict"], "frozen strong", fp.get("strongly_supported"))

# ---------------------------------------------------------------- 2. exploratory Q-A (all 420 rows)
log("exploratory Q-A")
fx = pd.read_csv(AGG / "exploratory_qa.csv")
KINDS = ["across", "within", "position", "token"]
E4I = ["E1b", "E1d", "E2across", "E3gain", "E3comp"]
def e4c(l, mode, i):
    return [f"E4_L{l}_{mode}_E2across_s{s}" for s in range(3)] if i == "E2across" else [f"E4_L{l}_{mode}_{i}"]
ex = []
for r in RUNS:
    for c in ["E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted"]:
        ex.append(dict(run=r, test=c, **summary(dn(r, c))))
    ex.append(dict(run=r, test="E3_swap_dominant", **summary(dn(r, "E3_swap_dominant"))))
    for k in KINDS:
        for j in (True, False):
            if k == "token" and j: continue
            ex.append(dict(run=r, test=f"E2_{k}_{'joint' if j else 'indep'}_avg5", **summary(avg(r, e2(k, j)))))
    for l in range(4):
        for mode in ("total", "direct"):
            for i in E4I:
                ex.append(dict(run=r, test=f"E4_L{l}_{mode}_{i}" + ("_avg3" if i == "E2across" else ""),
                               **summary(avg(r, e4c(l, mode, i)))))
    for i in E4I:  # last layer: total must equal direct
        for a_, b_ in zip(e4c(3, "total", i), e4c(3, "direct", i)):
            assert np.array_equal(dn(r, a_), dn(r, b_)), (r, a_)
    for l in range(3):
        for i in E4I:
            ex.append(dict(run=r, test=f"E4_L{l}_{i}_total_minus_direct",
                           **summary(avg(r, e4c(l, "total", i)) - avg(r, e4c(l, "direct", i)))))
    for mode in ("total", "direct"):
        for i in E4I:
            W, p, est = wald_het([avg(r, e4c(l, mode, i)) for l in range(4)])
            ex.append(dict(run=r, test=f"E4_het_{mode}_{i}", wald=W, p_signflip=p, mean=np.nan))
    log(r, "non-dose done")
dose_files = sorted(p.stem for p in (ROOT / "results/qa/moa_s1/test/conds").glob("E3dose_*.npz"))
for c in dose_files:
    z = np.load(ROOT / f"results/qa/moa_s1/test/conds/{c}.npz")["dnll"].astype(np.float64)
    ex.append(dict(run="moa_s1", test=c, **summary(z)))
for r in ("moa_s2", "moa_s3"):
    assert not list((ROOT / f"results/qa/{r}/test/conds").glob("E3dose_*")), r
exd = pd.DataFrame(ex)
exd["q_bh_qa_family_mine"] = bh(exd.p_signflip.values)
exd.to_csv(OUT / "exploratory_qa_mine.csv", index=False)
m = exd.merge(fx, on=["run", "test"], how="outer", indicator=True, suffixes=("_mine", "_frozen"))
log("exploratory merge:", m["_merge"].value_counts().to_dict(), "mine", len(exd), "frozen", len(fx))
m.to_csv(OUT / "compare_exploratory_qa.csv", index=False)

# ---------------------------------------------------------------- 3. E5 categories (plan section 7), independent
log("E5 categories")
def bytes_to_unicode():
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("\xa1"), ord("\xac") + 1)) + list(range(ord("\xae"), ord("\xff") + 1))
    cs = bs[:]; n = 0
    for b in range(256):
        if b not in bs: bs.append(b); cs.append(256 + n); n += 1
    return {chr(c): b for b, c in zip(bs, cs)}
tj = json.load(open(ROOT / "data/processed/wikitext103/bpe8192.json", encoding="utf8"))
vocab = tj["model"]["vocab"]; V = 8192
inv = {i: s for s, i in vocab.items()}
for a in tj["added_tokens"]: inv[a["id"]] = a["content"]
u2b = bytes_to_unicode()
EOS = 0
text = {}
for i in range(V):
    if i == EOS: text[i] = None; continue
    text[i] = bytes(u2b[ch] for ch in inv[i]).decode("utf-8", errors="replace")
def is_alpha(s): return len(s) > 0 and s.isalpha()
cls = {k: np.zeros(V, bool) for k in ["eos", "number", "punct", "word_initial", "continuation", "cap_initial", "sentence_end", "header"]}
cls["eos"][EOS] = True
for i in range(V):
    s = text[i]
    if s is None: continue
    ns = "".join(ch for ch in s if not ch.isspace())
    cls["number"][i] = any(ch.isdigit() for ch in s)
    cls["punct"][i] = len(ns) > 0 and all(unicodedata.category(ch)[0] in "PS" for ch in ns)
    cls["word_initial"][i] = s.startswith(" ") and is_alpha(s[1:])
    cls["continuation"][i] = (not s[:1].isspace()) and is_alpha(s)
    cls["cap_initial"][i] = cls["word_initial"][i] and s[1].isupper()
    cls["sentence_end"][i] = ns in {".", "!", "?"}
    cls["header"][i] = len(ns) > 0 and set(ns) == {"="}
cal = np.fromfile(ROOT / "data/processed/wikitext103/calibration.u16", dtype=np.uint16).astype(np.int64)
cnt = np.bincount(cal, minlength=V)
order = np.lexsort((np.arange(V), -cnt))  # most frequent first, ties by id
cum_before = np.concatenate([[0], np.cumsum(cnt[order])[:-1]]) / cnt.sum()
quint = np.empty(V, int); quint[order] = np.minimum(5, np.floor(cum_before * 5).astype(int) + 1)
log_freq = np.log((cnt + 1) / (cnt.sum() + V))
test = np.fromfile(ROOT / "data/processed/wikitext103/test.u16", dtype=np.uint16).astype(np.int64)
N = (len(test) - 1) // T; assert N == 1256
idx = np.arange(N)[:, None] * T + np.arange(T + 1)[None, :]
win = test[idx]; prev, tgt = win[:, :-1], win[:, 1:]
pos = np.broadcast_to(np.arange(T), (N, T))
cats = {"eos": cls["eos"][tgt], "number": cls["number"][tgt], "punct": cls["punct"][tgt],
        "word_initial": cls["word_initial"][tgt], "continuation": cls["continuation"][tgt],
        "cap_mid": cls["cap_initial"][tgt] & ~cls["sentence_end"][prev] & (prev != EOS) & ~cls["header"][prev]}
for q in range(1, 6): cats[f"freq_q{q}"] = quint[tgt] == q
cats["pos_0_16"] = pos < 16; cats["pos_16_64"] = (pos >= 16) & (pos < 64); cats["pos_64_256"] = pos >= 64
counts = {k: int(v.sum()) for k, v in cats.items()}
fc = json.load(open(AGG / "e5_category_counts.json"))["counts"]
json.dump(dict(mine=counts, frozen=fc, equal={k: counts[k] == fc[k] for k in fc}), open(OUT / "e5_counts_compare.json", "w"), indent=1)
log("category counts equal:", all(counts[k] == fc[k] for k in fc), {k: (counts[k], fc[k]) for k in fc if counts[k] != fc[k]})

def cr1(y, X, G_size=T):
    """OLS via QR; CR1 sandwich with contiguous equal-size clusters (windows)."""
    n, k = X.shape; Q, R = np.linalg.qr(X); beta = np.linalg.solve(R, Q.T @ y); u = y - X @ beta
    Rinv = np.linalg.inv(R); bread = Rinv @ Rinv.T
    sc = (X * u[:, None]).reshape(-1, G_size, k).sum(1); G = sc.shape[0]
    V_ = (G / (G - 1)) * ((n - 1) / (n - k)) * bread @ (sc.T @ sc) @ bread
    return beta, np.sqrt(np.diag(V_)), G

lf_t = log_freq[tgt].ravel(); pb1 = cats["pos_16_64"].ravel().astype(float); pb2 = cats["pos_64_256"].ravel().astype(float)
E5C = {"E1d_optimal_const": ["E1d_optimal_const"], "E1e_token_table": ["E1e_token_table"],
       "E2_across_joint_avg5": e2("across", True), "E3_gain_fixed": ["E3_gain_fixed"], "E3_comp_fixed": ["E3_comp_fixed"]}
e5 = []
for r in RUNS:
    nat = np.load(ROOT / f"results/qa/{r}/test/native_nll.npy").astype(np.float64).ravel()
    for cond, cs in E5C.items():
        y = avg(r, cs).ravel()
        for name, ind in cats.items():
            x = ind.ravel().astype(float)
            cols = [np.ones_like(x), x, nat, lf_t] + ([] if name.startswith("pos_") else [pb1, pb2])
            b_, se_, G = cr1(y, np.column_stack(cols))
            z = b_[1] / se_[1]
            e5.append(dict(run=r, condition=cond, category=name, n_tokens=int(x.sum()), beta_adj=b_[1], se=se_[1],
                           p_normal=2 * stats.norm.sf(abs(z)), p_t_G1=2 * stats.t.sf(abs(z), G - 1)))
    log(r, "E5 done")
e5d = pd.DataFrame(e5); e5d.to_csv(OUT / "e5_mine.csv", index=False)
fe = pd.read_csv(AGG / "e5_categories.csv")
me = e5d.merge(fe, on=["run", "condition", "category"], how="outer", indicator=True, suffixes=("_mine", "_frozen"))
me.to_csv(OUT / "compare_e5.csv", index=False)
log("E5 merge", me["_merge"].value_counts().to_dict())

# ---------------------------------------------------------------- 4. global BH (D4) on frozen p-values, and on mine
fa = pd.read_csv(AGG / "exploratory_all.csv")
fa["q_mine_from_frozen_p"] = bh(fa.p.values)
fa.to_csv(OUT / "compare_global_bh.csv", index=False)
qa_p = m.loc[m._merge == "both", ["run", "test", "p_signflip"]].rename(columns={"p_signflip": "p"})
mine_all = np.concatenate([exd.p_signflip.values, e5d.p_normal.values])
q_all_mine = bh(mine_all)
json.dump(dict(n_frozen=len(fa), n_comp=fa.component.value_counts().to_dict(),
               max_abs_q_diff_same_p=float(np.abs(fa.q_mine_from_frozen_p - fa.q_bh_global).max()),
               disc_frozen=int(fa.discovery_global.sum()), disc_mine_same_p=int((fa.q_mine_from_frozen_p < 0.05).sum()),
               n_mine=len(mine_all), disc_mine_own_p=int((q_all_mine < 0.05).sum()),
               disc_mine_own_p_t=int((bh(np.concatenate([exd.p_signflip.values, e5d.p_t_G1.values])) < 0.05).sum())),
          open(OUT / "global_bh.json", "w"), indent=1)
log("done")
