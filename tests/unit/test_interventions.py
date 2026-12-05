import numpy as np
import pytest
import torch

from moa_causal.evaluation.runner import (calibration_stats, eval_condition, fit_constants, record_native,
                                          token_table)
from moa_causal.interventions.gates import (K, comp_fixed_spec, const_spec, dose_spec, gain_fixed_spec,
                                            patch_spec, permutation, shuffled_gates, swap_dominant_spec,
                                            table_spec)
from moa_causal.models import decompose


@pytest.fixture
def setup(make_model):
    m = make_model("moa")
    for p in m.parameters():
        p.requires_grad_(False)
    g = torch.Generator().manual_seed(7)
    win = torch.randint(0, m.cfg.vocab_size, (10, 17), generator=g)
    return m, win


def test_native_patch_reproduces_baseline_exactly(setup):
    m, win = setup
    rec = record_native(m, win, bs=4)
    out = eval_condition(m, win, patch_spec("native", rec["gates"], range(3)), bs=4)
    assert torch.equal(out["nll"], out["nll_native"])
    assert torch.equal(out["nll_native"], rec["nll"])
    assert out["kl"].abs().max() < 1e-6 and not out["flip"].any()
    assert abs(out["resid_norm_ratio"] - 1) < 1e-9


def test_static_gates_fixed_and_change_output(setup):
    m, win = setup
    c = torch.rand(3, 2 * K)
    f = m.ffns[1]
    f.record = True
    from moa_causal.interventions.gates import Binder
    with Binder(m, const_spec("c", c, [1])) as b:
        b.set_batch(torch.arange(4), win[:4, :-1])
        m(win[:4, :-1])
    f.record = False
    assert torch.equal(f.last_gates, c[1].expand_as(f.last_gates))
    out = eval_condition(m, win, const_spec("c", c, [1]), bs=4)
    assert out["kl"].mean() > 0


@pytest.mark.parametrize("kind", ["across", "within", "position", "token"])
def test_permutations_are_bijections_preserving_constraints(kind):
    rng = np.random.default_rng(0)
    ids = rng.integers(0, 5, size=(8, 6))
    perm = permutation(kind, ids, rng)
    assert np.array_equal(np.sort(perm), np.arange(48))
    assert (perm != np.arange(48)).any()
    src_n, src_t = np.divmod(perm, 6)
    dst_n, dst_t = np.divmod(np.arange(48), 6)
    if kind == "within":
        assert np.array_equal(src_n, dst_n)
    if kind == "position":
        assert np.array_equal(src_t, dst_t)
    if kind == "token":
        assert np.array_equal(ids.ravel()[perm], ids.ravel())


@pytest.mark.parametrize("joint", [True, False])
def test_shuffled_gates_preserve_multiset(setup, joint):
    m, win = setup
    rec = record_native(m, win, bs=4)
    sh = shuffled_gates(rec["gates"], win[:, :-1].numpy(), "across", seed=1, joint=joint)
    for l in range(3):
        a = rec["gates"][l].reshape(-1, 2 * K)
        b = sh[l].reshape(-1, 2 * K)
        assert not torch.equal(a, b)
        assert torch.equal(a[a[:, 0].argsort()], b[b[:, 0].argsort()])
    if joint:  # same permutation: layer-0 and layer-1 rows move together
        a0, b0 = rec["gates"][0].reshape(-1, 2 * K), sh[0].reshape(-1, 2 * K)
        a1, b1 = rec["gates"][1].reshape(-1, 2 * K), sh[1].reshape(-1, 2 * K)
        src = torch.tensor([int((a0 == b0[j]).all(1).nonzero()[0]) for j in range(5)])
        assert torch.equal(b1[:5], a1[src])


def test_layer_specific_total_vs_direct(setup):
    m, win = setup
    rec = record_native(m, win, bs=4)
    from moa_causal.interventions.gates import Binder
    c = torch.full((3, 2 * K), 0.3)
    for direct in (False, True):
        spec = const_spec("c", c, [1], direct_effect=direct, native=rec["gates"])
        for f in m.ffns:
            f.record = True
        with Binder(m, spec) as b:
            b.set_batch(torch.arange(4), win[:4, :-1])
            m(win[:4, :-1])
        for f in m.ffns:
            f.record = False
        assert torch.equal(m.ffns[0].last_gates, rec["gates"][0, :4])  # upstream untouched
        same_downstream = torch.equal(m.ffns[2].last_gates, rec["gates"][2, :4])
        assert same_downstream == direct  # direct effect clamps downstream to native


def test_decomposition_interventions(setup):
    m, win = setup
    rec = record_native(m, win, bs=4)
    g = rec["gates"][0, :2]
    mean_gain = torch.full((3, 2), 2.0)
    mean_comp = torch.full((3, 2 * K), 1.0 / K)
    gf = gain_fixed_spec("gf", mean_gain, [0]).fn(0, g, None)
    cf = comp_fixed_spec("cf", mean_comp, [0]).fn(0, g, None)
    gains_gf, comps_gf = decompose(gf)
    gains_cf, comps_cf = decompose(cf)
    gains, comps = decompose(g)
    assert torch.allclose(gains_gf, torch.full_like(gains_gf, 2.0)) and torch.allclose(comps_gf, comps, atol=1e-6)
    assert torch.allclose(gains_cf, gains, atol=1e-6) and torch.allclose(comps_cf, mean_comp[0].expand_as(comps_cf))


def test_dose_and_swap_only_touch_intended(setup):
    m, win = setup
    g = record_native(m, win, bs=4)["gates"][0, :2]
    d = dose_spec("d", 3, 0.2, [0]).fn(0, g, None)
    changed = (d != g).any(0).any(0)
    assert changed[3] and changed.sum() == 1
    s = swap_dominant_spec("s", [0]).fn(0, g, None)
    for lo in (0, K):
        assert torch.equal(s[..., lo:lo + K].sort(-1).values, g[..., lo:lo + K].sort(-1).values)
        assert torch.equal(s[..., lo:lo + K].argmax(-1), g[..., lo:lo + K].argmin(-1))


def test_calibration_stats_and_token_table(setup):
    m, win = setup
    st = calibration_stats(m, win, m.cfg.vocab_size, bs=4)
    rec = record_native(m, win, bs=4)
    assert torch.allclose(st["layer_mean"], rec["gates"].reshape(3, -1, 2 * K).mean(1), atol=1e-5)
    assert torch.allclose(st["mean_comp"][:, :K].sum(-1), torch.ones(3), atol=1e-5)
    assert torch.allclose(st["dom_freq"][:, K:].sum(-1), torch.ones(3), atol=1e-6)
    assert abs(st["native_nll"] - rec["nll"].mean().item()) < 1e-4
    # lam -> 0: exact per-token means; lam -> inf: layer mean
    tt0 = token_table(st, 1e-9)
    ids = win[:, :-1].reshape(-1)
    v = int(ids[0])
    sel = (ids == v)
    assert torch.allclose(tt0[0, v], rec["gates"][0].reshape(-1, 2 * K)[sel].mean(0), atol=1e-5)
    assert torch.allclose(token_table(st, 1e12)[1, v], st["layer_mean"][1], atol=1e-5)
    out = eval_condition(m, win, table_spec("t", tt0, [0, 1, 2]), bs=4)
    assert torch.isfinite(out["nll"]).all()


def test_fit_constants_improves_over_init(setup):
    m, win = setup
    st = calibration_stats(m, win, m.cfg.vocab_size, bs=4)
    c, hist = fit_constants(m, win, torch.full((3, 2 * K), 0.9), [0, 1, 2], steps=60, bs=4, lr=0.1, log_every=10)
    assert ((c > 0) & (c < 1)).all()
    assert hist[-1][1] < hist[0][1]
    assert all(p.grad is None for p in m.parameters())
