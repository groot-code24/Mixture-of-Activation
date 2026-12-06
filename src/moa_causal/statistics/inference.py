"""Statistical procedures (prereg Section 6).

Unit of resampling within a trained model = evaluation window (cluster of T tokens).
Unit of replication across models = training seed.

  paired_summary : mean per-token difference, window-cluster bootstrap CI (percentile, B=10k),
                   sign-flip randomisation p-value on window-level paired differences,
                   effect size d_z on window means, TOST equivalence against +/- SESOI.
  holm, bh       : multiplicity corrections.
  cluster_ols    : OLS with cluster-robust (CR1) standard errors, for covariate-adjusted
                   token-category analyses.
"""
from __future__ import annotations

import numpy as np

SESOI = 0.005  # nats / token (prereg)


def window_sums(diff: np.ndarray, mask: np.ndarray | None = None):
    """diff: [N, T] per-token differences. Returns per-window sums and counts."""
    if mask is None:
        mask = np.ones_like(diff, dtype=bool)
    d = np.where(mask, diff, 0.0)
    return d.sum(1).astype(np.float64), mask.sum(1).astype(np.float64)


def cluster_bootstrap(sums: np.ndarray, counts: np.ndarray, B: int = 10_000, seed: int = 0, chunk: int = 1000) -> np.ndarray:
    """Bootstrap distribution of sum(sums)/sum(counts), resampling windows with replacement."""
    rng = np.random.default_rng(seed)
    keep = counts > 0
    s, c = sums[keep], counts[keep]
    n = len(s)
    out = np.empty(B)
    for i in range(0, B, chunk):
        b = min(chunk, B - i)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float64)
        out[i : i + b] = (w @ s) / (w @ c)
    return out


def sign_flip_p(window_means: np.ndarray, weights: np.ndarray, n_perm: int = 10_000, seed: int = 0) -> float:
    """Two-sided randomisation test of H0: paired differences symmetric about 0 (weighted mean)."""
    rng = np.random.default_rng(seed)
    keep = weights > 0
    m, w = window_means[keep], weights[keep]
    obs = abs((m * w).sum() / w.sum())
    cnt = 0
    for i in range(0, n_perm, 1000):
        b = min(1000, n_perm - i)
        signs = rng.choice([-1.0, 1.0], size=(b, len(m)))
        stat = np.abs((signs * (m * w)).sum(1) / w.sum())
        cnt += int((stat >= obs - 1e-15).sum())
    return (cnt + 1) / (n_perm + 1)


def paired_summary(diff: np.ndarray, mask: np.ndarray | None = None, B: int = 10_000, seed: int = 0,
                   sesoi: float = SESOI, alpha: float = 0.05) -> dict:
    s, c = window_sums(diff, mask)
    mean = s.sum() / c.sum()
    boot = cluster_bootstrap(s, c, B=B, seed=seed)
    lo, hi = np.quantile(boot, [alpha / 2, 1 - alpha / 2])
    lo90, hi90 = np.quantile(boot, [alpha, 1 - alpha])
    keep = c > 0
    wm = s[keep] / c[keep]
    dz = wm.mean() / wm.std(ddof=1) if len(wm) > 1 and wm.std(ddof=1) > 0 else np.nan
    return {
        "mean": float(mean),
        "ci_low": float(lo), "ci_high": float(hi),
        "p_signflip": float(sign_flip_p(s / np.maximum(c, 1), c, seed=seed)),
        "d_z": float(dz),
        "n_windows": int(keep.sum()), "n_tokens": int(c.sum()),
        "tost_equivalent": bool(lo90 > -sesoi and hi90 < sesoi),
        "exceeds_sesoi": bool(lo > sesoi or hi < -sesoi),
    }


def holm(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for r, i in enumerate(order):
        run = max(run, (m - r) * p[i])
        adj[i] = min(1.0, run)
    return adj


def bh(p: np.ndarray) -> np.ndarray:
    p = np.asarray(p, dtype=float)
    m = len(p)
    order = np.argsort(p)
    ranked = p[order] * m / np.arange(1, m + 1)
    q = np.minimum.accumulate(ranked[::-1])[::-1]
    out = np.empty(m)
    out[order] = np.minimum(q, 1.0)
    return out


def cluster_ols(y: np.ndarray, X: np.ndarray, clusters: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """OLS coefficients and CR1 cluster-robust standard errors."""
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    uniq, inv = np.unique(clusters, return_inverse=True)
    G = len(uniq)
    S = np.zeros((G, k))
    np.add.at(S, inv, X * u[:, None])
    meat = S.T @ S
    corr = (G / (G - 1)) * ((n - 1) / (n - k))
    V = corr * XtX_inv @ meat @ XtX_inv
    return beta, np.sqrt(np.clip(np.diag(V), 0, None))


def layer_heterogeneity_wald(diffs: list, B: int = 10_000, seed: int = 0, chunk: int = 1000) -> dict:
    """C4 omnibus test of H0: equal mean effect in every layer (exploratory).

    diffs: per-layer per-token differences, each [N, T], same windows. Estimates are the token-weighted
    means sum(s_l)/sum(c). Their covariance comes from one window-cluster bootstrap (the same
    multinomial window weights for every layer, so between-layer correlation is kept). The Wald statistic
    on the L-1 successive differences is compared with chi^2(L-1).
    """
    from scipy import stats

    sums, counts = zip(*(window_sums(d) for d in diffs))
    S, c = np.stack(sums, 1), counts[0]  # [N, L], [N]
    keep = c > 0
    S, c = S[keep], c[keep]
    n, L = S.shape
    est = S.sum(0) / c.sum()
    rng = np.random.default_rng(seed)
    boot = np.empty((B, L))
    for i in range(0, B, chunk):
        b = min(chunk, B - i)
        w = rng.multinomial(n, np.full(n, 1.0 / n), size=b).astype(np.float64)
        boot[i : i + b] = (w @ S) / (w @ c)[:, None]
    D = np.diff(np.eye(L), axis=0)  # [L-1, L] successive differences
    V = D @ np.cov(boot, rowvar=False) @ D.T
    g = D @ est
    W = float(g @ np.linalg.solve(V, g))
    return {"wald": W, "df": L - 1, "p": float(stats.chi2.sf(W, L - 1)), "estimates": est.tolist(),
            "n_windows": int(n)}
