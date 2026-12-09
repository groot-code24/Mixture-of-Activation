"""Stage 2 follow-up: (a) E5 quintile rows under the frozen 'inclusive' boundary rule, own code;
(b) numeric comparison tables for all blocks; (c) BH classification differences."""
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy import stats
sys.argv = [sys.argv[0], sys.argv[1]]
OUT = Path(sys.argv[1])
ROOT = Path("D:/cfamoa"); AGG = ROOT / "results/qa/aggregate_test"; T = 256; V = 8192
exec(open(Path(__file__).with_name("stage2_verify.py")).read().split("# ---------------------------------------------------------------- 1. confirmatory")[0]
     .replace('OUT = Path(sys.argv[1]); OUT.mkdir(parents=True, exist_ok=True)', ''))
def e2(kind, joint, seeds=range(5)):
    return [f"E2_{kind}_{'joint' if joint else 'indep'}_s{s}" for s in seeds]
def cr1(y, X, G_size=T):
    n, k = X.shape; Q, R = np.linalg.qr(X); beta = np.linalg.solve(R, Q.T @ y); u = y - X @ beta
    Rinv = np.linalg.inv(R); bread = Rinv @ Rinv.T
    sc = (X * u[:, None]).reshape(-1, G_size, k).sum(1); G = sc.shape[0]
    V_ = (G / (G - 1)) * ((n - 1) / (n - k)) * bread @ (sc.T @ sc) @ bread
    return beta, np.sqrt(np.diag(V_)), G

res = {}
# (a) inclusive-boundary quintiles (rule as stated in plan-compatible frozen implementation), own code
cal = np.fromfile(ROOT / "data/processed/wikitext103/calibration.u16", dtype=np.uint16).astype(np.int64)
cnt = np.bincount(cal, minlength=V); order = np.lexsort((np.arange(V), -cnt))
cum_incl = np.cumsum(cnt[order]) / cnt.sum()
quint = np.empty(V, int); quint[order] = np.minimum(5, np.floor(cum_incl * 5).astype(int) + 1); quint[cnt == 0] = 5
log_freq = np.log((cnt + 1) / (cnt.sum() + V))
test = np.fromfile(ROOT / "data/processed/wikitext103/test.u16", dtype=np.uint16).astype(np.int64)
N = (len(test) - 1) // T; win = test[np.arange(N)[:, None] * T + np.arange(T + 1)[None, :]]; tgt = win[:, 1:]
fc = json.load(open(AGG / "e5_category_counts.json"))["counts"]
qc_ = {f"freq_q{q}": int((quint[tgt] == q).sum()) for q in range(1, 6)}
res["quintile_counts_inclusive_rule"] = {k: [qc_[k], fc[k]] for k in qc_}
# boundary tokens that move between rules
cum_before = np.concatenate([[0], cum_incl[:-1]])
qb = np.empty(V, int); qb[order] = np.minimum(5, np.floor(cum_before * 5).astype(int) + 1)
moved = np.where(qb != quint)[0]
tc = np.bincount(tgt.ravel(), minlength=V)
res["boundary_tokens_moved"] = [dict(id=int(i), q_before_rule=int(qb[i]), q_inclusive_rule=int(quint[i]),
                                      cal_share=float(cnt[i] / cnt.sum()), test_count=int(tc[i])) for i in moved]
pos = np.broadcast_to(np.arange(T), (N, T))
pb1 = ((pos >= 16) & (pos < 64)).ravel().astype(float); pb2 = (pos >= 64).ravel().astype(float)
lf = log_freq[tgt].ravel()
E5C = {"E1d_optimal_const": ["E1d_optimal_const"], "E1e_token_table": ["E1e_token_table"],
       "E2_across_joint_avg5": e2("across", True), "E3_gain_fixed": ["E3_gain_fixed"], "E3_comp_fixed": ["E3_comp_fixed"]}
rows = []
for r in ["moa_s1", "moa_s2", "moa_s3"]:
    nat = np.load(ROOT / f"results/qa/{r}/test/native_nll.npy").astype(np.float64).ravel()
    for cond, cs in E5C.items():
        y = avg(r, cs).ravel()
        for q in range(1, 6):
            x = (quint[tgt] == q).ravel().astype(float)
            b_, se_, G = cr1(y, np.column_stack([np.ones_like(x), x, nat, lf, pb1, pb2]))
            z = b_[1] / se_[1]
            rows.append(dict(run=r, condition=cond, category=f"freq_q{q}", beta_incl=b_[1], se_incl=se_[1],
                             p_incl=2 * stats.norm.sf(abs(z))))
qi = pd.DataFrame(rows)

# (b) comparisons
cc = pd.read_csv(OUT / "compare_confirmatory.csv")
def num(df):
    d = df.copy(); d["mine"] = pd.to_numeric(d.mine, errors="coerce"); d["frozen"] = pd.to_numeric(d.frozen, errors="coerce"); return d
cn = num(cc[~cc.field.str.contains("tost")])
cn["absdiff"] = (cn.mine - cn.frozen).abs()
res["confirmatory_mean_max_absdiff"] = float(cn[cn.field.str.endswith("mean")].absdiff.max())
res["confirmatory_dz_max_absdiff"] = float(cn[cn.field.str.endswith("d_z")].absdiff.max())
res["confirmatory_ci_max_absdiff"] = float(cn[cn.field.str.contains("ci_")].absdiff.max())
res["confirmatory_p_pairs"] = cn[cn.field.str.contains("p_")][["run", "field", "mine", "frozen"]].values.tolist()
res["confirmatory_tost"] = cc[cc.field.str.contains("tost")][["run", "field", "mine", "frozen"]].values.tolist()

ce = pd.read_csv(OUT / "compare_exploratory_qa.csv")
ne = ce[ce.analysis != "E4_heterogeneity"]
res["expl_qa_mean_max_absdiff"] = float((ne.mean_mine - ne.mean_frozen).abs().max())
res["expl_qa_ci_low_max_absdiff"] = float((ne.ci_low_mine - ne.ci_low_frozen).abs().max())
res["expl_qa_ci_high_max_absdiff"] = float((ne.ci_high_mine - ne.ci_high_frozen).abs().max())
res["expl_qa_dz_max_absdiff"] = float((ne.d_z_mine - ne.d_z_frozen).abs().max())
# CI width-relative MC error
w = (ne.ci_high_frozen - ne.ci_low_frozen)
res["expl_qa_ci_absdiff_over_width_max"] = float(np.maximum((ne.ci_low_mine - ne.ci_low_frozen).abs(), (ne.ci_high_mine - ne.ci_high_frozen).abs()).div(w).max())
pm, pf = ne.p_signflip, ne.p
res["expl_qa_p_both_floor"] = int(((pm <= 1/10001 + 1e-12) & (pf <= 1/10001 + 1e-12)).sum())
res["expl_qa_n_nonfloor"] = int(len(ne) - res["expl_qa_p_both_floor"])
nf = ne[~((pm <= 1/10001 + 1e-12) & (pf <= 1/10001 + 1e-12))]
res["expl_qa_nonfloor_p_pairs"] = nf[["run", "test", "p_signflip", "p", "mean_mine", "mean_frozen"]].values.tolist()
res["expl_qa_sign_agree"] = bool((np.sign(ne.mean_mine) == np.sign(ne.mean_frozen)).all())
res["expl_qa_exceeds_sesoi_agree"] = int(((ne.ci_low_mine > 0.005) | (ne.ci_high_mine < -0.005)).eq(ne.exceeds_sesoi.astype(bool)).sum())
he = ce[ce.analysis == "E4_heterogeneity"]
res["het_wald_pairs"] = he[["run", "test", "wald_mine", "wald_frozen", "p_signflip", "p"]].values.tolist()
res["het_est_check"] = None

me = pd.read_csv(OUT / "compare_e5.csv")
nq = me[~me.category.str.startswith("freq_")]
res["e5_nonquintile_n"] = len(nq)
res["e5_nonquintile_beta_max_absdiff"] = float((nq.beta_adj_mine - nq.beta_adj_frozen).abs().max())
res["e5_nonquintile_se_max_reldiff"] = float(((nq.se_mine - nq.se_frozen).abs() / nq.se_frozen).max())
res["e5_nonquintile_p_max_logratio"] = float(np.nanmax(np.abs(np.log10(np.maximum(nq.p_normal, 1e-300)) - np.log10(np.maximum(nq.p, 1e-300)))))
mq = me[me.category.str.startswith("freq_")].merge(qi, on=["run", "condition", "category"])
res["e5_quintile_incl_n"] = len(mq)
res["e5_quintile_incl_beta_max_absdiff"] = float((mq.beta_incl - mq.beta_adj_frozen).abs().max())
res["e5_quintile_incl_se_max_reldiff"] = float(((mq.se_incl - mq.se_frozen).abs() / mq.se_frozen).max())
res["e5_quintile_beforerule_beta_max_absdiff"] = float((mq.beta_adj_mine - mq.beta_adj_frozen).abs().max())
res["e5_quintile_beforerule_sign_agree"] = bool((np.sign(mq.beta_adj_mine) == np.sign(mq.beta_adj_frozen)).all())
res["e5_quintile_beforerule_sig_agree"] = int(((mq.p_normal < 0.05) == (mq.p < 0.05)).sum())
res["e5_p_t_vs_normal_max_ratio"] = float((me.p_t_G1 / np.maximum(me.p_normal, 1e-300)).replace([np.inf], np.nan).max())

# (c) global BH: frozen-equivalent recomputation using my p-values with the inclusive quintile rule
fa = pd.read_csv(AGG / "exploratory_all.csv")
qa_m = ce[["run", "test", "p_signflip"]].rename(columns={"p_signflip": "p_mine"})
e5_m = me[["run", "condition", "category", "p_normal"]].merge(qi[["run", "condition", "category", "p_incl"]], how="left", on=["run", "condition", "category"])
e5_m["p_mine"] = e5_m.p_incl.fillna(e5_m.p_normal)
a = fa.merge(qa_m, on=["run", "test"], how="left").merge(e5_m[["run", "condition", "category", "p_mine"]], on=["run", "condition", "category"], how="left", suffixes=("", "_e5"))
a["p_mine"] = a.p_mine.fillna(a.p_mine_e5)
assert a.p_mine.notna().all() and len(a) == 630
a["q_mine"] = bh(a.p_mine.values); a["disc_mine"] = a.q_mine < 0.05
res["global_bh_mine_inclrule_discoveries"] = int(a.disc_mine.sum())
diff = a[a.disc_mine != a.discovery_global.astype(bool)]
res["global_bh_classification_diffs"] = diff[["component", "run", "test", "condition", "category", "p", "p_mine", "q_bh_global", "q_mine"]].astype(str).values.tolist()
res["bh_threshold_frozen_max_p_discovered"] = float(fa[fa.discovery_global.astype(bool)].p.max())
res["bh_frozen_min_p_not_discovered"] = float(fa[~fa.discovery_global.astype(bool)].p.min())
a.to_csv(OUT / "global_bh_mine_vs_frozen.csv", index=False)
json.dump(res, open(OUT / "stage2_comparison.json", "w"), indent=1, default=str)
print(json.dumps({k: v for k, v in res.items() if k not in ("het_wald_pairs", "expl_qa_nonfloor_p_pairs")}, indent=1, default=str))
