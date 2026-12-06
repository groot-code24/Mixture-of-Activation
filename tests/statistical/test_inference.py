import numpy as np
import pytest
from scipy import stats

from moa_causal.statistics.inference import bh, cluster_bootstrap, cluster_ols, holm, paired_summary


def test_holm_bh_match_reference():
    p = np.array([0.01, 0.04, 0.03, 0.005, 0.2])
    assert np.allclose(bh(p), stats.false_discovery_control(p, method="bh"))
    # Holm reference by definition
    order = np.argsort(p)
    ref = np.empty(5)
    run = 0
    for r, i in enumerate(order):
        run = max(run, (5 - r) * p[i])
        ref[i] = min(1, run)
    assert np.allclose(holm(p), ref)
    assert np.allclose(holm([0.01, 0.02]), [0.02, 0.02])


def test_bootstrap_coverage_known_effect():
    """95% cluster-bootstrap CI covers the true mean ~95% of the time (clustered synthetic data)."""
    rng = np.random.default_rng(0)
    cover, R = 0, 200
    for r in range(R):
        cl = rng.normal(0.01, 0.02, size=(150, 1))  # window effects
        diff = cl + rng.normal(0, 0.05, size=(150, 32))
        s = paired_summary(diff, B=1000, seed=r)
        cover += s["ci_low"] <= 0.01 <= s["ci_high"]
    assert 0.90 <= cover / R <= 0.99


def test_null_pvalue_roughly_uniform_and_power():
    rng = np.random.default_rng(1)
    ps = [paired_summary(rng.normal(0, 0.05, (60, 16)), B=200, seed=i)["p_signflip"] for i in range(100)]
    assert 0.02 <= np.mean(np.array(ps) < 0.05) <= 0.12
    eff = paired_summary(rng.normal(0.02, 0.05, (200, 32)), B=500)
    assert eff["p_signflip"] < 0.001 and eff["exceeds_sesoi"]


def test_tost_equivalence():
    rng = np.random.default_rng(2)
    tiny = paired_summary(rng.normal(0.0, 0.01, (400, 64)), B=1000)
    assert tiny["tost_equivalent"] and not tiny["exceeds_sesoi"]
    big = paired_summary(rng.normal(0.02, 0.01, (400, 64)), B=1000)
    assert not big["tost_equivalent"]


def test_paired_difference_and_seed_reproducibility():
    rng = np.random.default_rng(3)
    a, b = rng.normal(size=(30, 8)), rng.normal(size=(30, 8))
    s1 = paired_summary(a - b, B=500, seed=5)
    s2 = paired_summary(a - b, B=500, seed=5)
    assert s1 == s2
    assert np.isclose(s1["mean"], (a - b).mean())


def test_cluster_ols_recovers_coefficients():
    rng = np.random.default_rng(4)
    n_cl, per = 200, 20
    cl = np.repeat(np.arange(n_cl), per)
    x = rng.normal(size=n_cl * per)
    y = 1.0 + 2.0 * x + np.repeat(rng.normal(0, 1, n_cl), per) + rng.normal(0, 1, n_cl * per)
    X = np.column_stack([np.ones_like(x), x])
    beta, se = cluster_ols(y, X, cl)
    assert np.allclose(beta, [1, 2], atol=0.2)
    assert se[0] > 0.05  # intercept SE reflects cluster noise, not iid


def test_layer_heterogeneity_wald_size_and_power():
    """C4 omnibus: about 5% rejections under equal layer effects (correlated layers, window clusters);
    high rejection rate when one layer differs."""
    from moa_causal.statistics.inference import layer_heterogeneity_wald

    rng = np.random.default_rng(7)

    def sim(shift):
        w = rng.normal(0, 0.03, (150, 1, 1))  # shared window effect -> correlated layers
        d = [0.02 + (shift if l == 2 else 0) + w[:, :, 0] + 0.02 * rng.normal(size=(150, 1))
             + rng.normal(0, 0.2, (150, 32)) for l in range(4)]
        return layer_heterogeneity_wald(d, B=1000, seed=int(rng.integers(1 << 30)))["p"]

    null = np.array([sim(0.0) for _ in range(200)])
    assert 0.02 <= (null < 0.05).mean() <= 0.10
    alt = np.array([sim(0.03) for _ in range(40)])
    assert (alt < 0.05).mean() >= 0.8
