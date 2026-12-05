import pytest
import torch
import torch.nn.functional as F

from moa_causal.models import ACT_NAMES, FFN_REGISTRY, decompose, recompose
from moa_causal.models.ffn import ACT_FNS, act_stack, mix, routing_param_names
from moa_causal.train.trainer import TrainConfig, make_optimizer

K = len(ACT_NAMES)
KINDS = list(FFN_REGISTRY)


@pytest.mark.parametrize("ffn", KINDS)
def test_shapes_and_finite(make_model, batch, ffn):
    m = make_model(ffn)
    out = m(batch)
    assert out.shape == (*batch.shape, m.cfg.vocab_size)
    assert torch.isfinite(out).all()


def test_activation_definitions():
    x = torch.linspace(-3, 3, 101, dtype=torch.float64)  # float64: exact-erf GELU check is not a rounding test
    assert torch.allclose(ACT_FNS["relu2"](x), torch.relu(x) ** 2)
    assert torch.allclose(ACT_FNS["leakyrelu"](x), torch.where(x > 0, x, 0.01 * x))
    assert torch.allclose(ACT_FNS["gelu"](x), 0.5 * x * (1 + torch.erf(x / 2**0.5)))


def test_mix_matches_stack():
    x = torch.randn(2, 5, 7)
    w = torch.rand(2, 5, K)
    ref = (act_stack(x) * w[..., None, :]).sum(-1)
    assert torch.allclose(mix(x, w), ref, atol=1e-6)


@pytest.mark.parametrize("ffn", ["moa", "gain", "comp"])
def test_gate_ranges(make_model, batch, ffn):
    m = make_model(ffn)
    f = m.ffns[0]
    f.record = True
    m(batch)
    g = f.last_gates
    assert g.shape == (*batch.shape, 2 * K)
    if ffn == "moa":
        assert ((g > 0) & (g < 1)).all()
    if ffn == "comp":
        gains, comps = decompose(g)
        assert torch.allclose(gains, f.scale.expand_as(gains), atol=1e-5)
    if ffn == "gain":
        _, comps = decompose(g)
        ref = torch.cat([f.coef[:K] / f.coef[:K].sum(), f.coef[K:] / f.coef[K:].sum()])
        assert torch.allclose(comps, ref.expand_as(comps), atol=1e-6)


def test_moa_with_constant_gates_equals_static_mix(make_model, batch):
    """MoA contains LA: forcing MoA gates to constants c reproduces a StaticMix with coef = c."""
    moa = make_model("moa")
    la = make_model("la")
    sd = {k: v for k, v in moa.state_dict().items() if ".gate." not in k}
    c = torch.rand(2 * K) + 0.1
    la_sd = la.state_dict()
    for k in la_sd:
        if k.endswith(".coef"):
            la_sd[k] = c.clone()
        else:
            la_sd[k] = sd[k]
    la.load_state_dict(la_sd)
    for f in moa.ffns:
        f.intervention = lambda l, g: c.expand_as(g)
    assert torch.allclose(moa(batch), la(batch), atol=1e-5)


def test_identity_intervention_bit_exact(make_model, batch):
    m = make_model("moa")
    ref = m(batch)
    for f in m.ffns:
        f.intervention = lambda l, g: g.clone()
    assert torch.equal(m(batch), ref)


def test_layer_patch_leaves_earlier_layers_untouched(make_model, batch):
    m = make_model("moa")
    for f in m.ffns:
        f.record = True
    m(batch)
    native = [f.last_native_gates.clone() for f in m.ffns]
    m.ffns[2].intervention = lambda l, g: torch.full_like(g, 0.3)
    m(batch)
    for l in (0, 1):
        assert torch.equal(m.ffns[l].last_native_gates, native[l])
    assert not torch.equal(m.ffns[2].last_gates, native[2])


def test_causality(make_model, batch):
    m = make_model("moa")
    a = m(batch)
    b2 = batch.clone()
    b2[:, 10] = (b2[:, 10] + 1) % m.cfg.vocab_size
    b = m(b2)
    assert torch.allclose(a[:, :10], b[:, :10], atol=1e-6)
    assert not torch.allclose(a[:, 10:], b[:, 10:])


def test_decompose_recompose_roundtrip():
    g = torch.rand(4, 9, 2 * K) + 1e-3
    gains, comps = decompose(g)
    assert torch.allclose(recompose(gains, comps), g, atol=1e-6)
    assert torch.allclose(comps[..., :K].sum(-1), torch.ones(4, 9))
    assert torch.allclose(comps[..., K:].sum(-1), torch.ones(4, 9))


@pytest.mark.parametrize("ffn", KINDS)
def test_gradcheck_ffn(ffn):
    torch.manual_seed(0)
    f = FFN_REGISTRY[ffn](6, 8).double()
    x = torch.randn(1, 3, 6, dtype=torch.double, requires_grad=True)
    # ReLU-family kinks: random inputs avoid exact zeros with probability one
    assert torch.autograd.gradcheck(f, (x,), eps=1e-6, atol=1e-5)


def test_routing_params_not_decayed(make_model):
    m = make_model("moa")
    names = routing_param_names(m)
    assert names == {f"blocks.{i}.ffn.gate.weight" for i in range(3)}
    opt = make_optimizer(m, TrainConfig(run_id="x"))
    decayed = {id(p) for p in opt.param_groups[0]["params"]}
    for n, p in m.named_parameters():
        assert (id(p) in decayed) == (p.dim() >= 2 and n not in names)
    for kind, expect in [("la", ".coef"), ("gain", None), ("comp", None)]:
        mm = make_model(kind)
        rn = routing_param_names(mm)
        assert rn and all((".coef" in n) or (".gate." in n) or (".gain." in n) or (".scale" in n) for n in rn)


def test_overfit_single_batch(make_model, batch):
    torch.manual_seed(0)
    m = make_model("moa").train()
    opt = torch.optim.AdamW(m.parameters(), lr=3e-3)
    for _ in range(150):
        loss = F.cross_entropy(m(batch[:, :-1]).flatten(0, 1), batch[:, 1:].flatten())
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.5
