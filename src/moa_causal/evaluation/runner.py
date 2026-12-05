"""Evaluation harness: native gate recording, calibration statistics, intervention evaluation,
optimal-constant fitting. Per-token outputs are aligned to [N windows, T positions]; the outcome
at (n, t) is the prediction of token t+1 from inputs <= t.
"""
from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn.functional as F

from ..interventions.gates import Binder, Spec
from ..models import LM, ModelConfig
from ..models.ffn import ACT_NAMES, decompose

K = len(ACT_NAMES)


def load_run(run_dir: Path) -> LM:
    ck = torch.load(Path(run_dir) / "final.pt", weights_only=False)
    m = LM(ModelConfig(**ck["model_config"]))
    m.load_state_dict(ck["model"])
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def all_windows(stream: np.ndarray, T: int, limit: Optional[int] = None) -> torch.Tensor:
    n = (len(stream) - 1) // T
    if limit is not None:
        n = min(n, limit)
    idx = np.arange(n)[:, None] * T + np.arange(T + 1)[None, :]
    return torch.from_numpy(np.asarray(stream[idx], dtype=np.int64))


class _ResidTap:
    """Captures the final pre-norm residual stream (off-distribution diagnostic)."""

    def __init__(self, model: LM):
        self.x = None
        self.h = model.norm.register_forward_pre_hook(lambda mod, inp: setattr(self, "x", inp[0]))

    def remove(self):
        self.h.remove()


def token_nll(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Single NLL definition used everywhere (bit-identical across code paths)."""
    return -F.log_softmax(logits, -1).gather(-1, targets[..., None])[..., 0]


def _set_record(model: LM, on: bool):
    for f in model.ffns:
        if hasattr(f, "record"):
            f.record = on


@torch.no_grad()
def record_native(model: LM, windows: torch.Tensor, bs: int = 32) -> dict:
    N, T = windows.shape[0], windows.shape[1] - 1
    L = len(model.ffns)
    gates = torch.empty(L, N, T, 2 * K)
    nll = torch.empty(N, T)
    _set_record(model, True)
    try:
        for i in range(0, N, bs):
            w = windows[i : i + bs]
            nll[i : i + bs] = token_nll(model(w[:, :-1]), w[:, 1:])
            for l, f in enumerate(model.ffns):
                gates[l, i : i + bs] = f.last_native_gates
    finally:
        _set_record(model, False)
    return {"gates": gates, "nll": nll}


@torch.no_grad()
def calibration_stats(model: LM, windows: torch.Tensor, vocab: int, bs: int = 32) -> dict:
    """Streaming statistics of native gates on the calibration split (never on test)."""
    L = len(model.ffns)
    s = {
        "n": 0,
        "sum": torch.zeros(L, 2 * K, dtype=torch.float64),
        "gain_sum": torch.zeros(L, 2, dtype=torch.float64),
        "comp_sum": torch.zeros(L, 2 * K, dtype=torch.float64),
        "dom_count": torch.zeros(L, 2 * K, dtype=torch.float64),
        "tok_sum": torch.zeros(L, vocab, 2 * K, dtype=torch.float64),
        "tok_n": torch.zeros(vocab, dtype=torch.float64),
        "nll_sum": 0.0,
    }
    _set_record(model, True)
    try:
        for i in range(0, len(windows), bs):
            w = windows[i : i + bs]
            x = w[:, :-1]
            logits = model(x)
            s["nll_sum"] += F.cross_entropy(logits.transpose(1, 2), w[:, 1:], reduction="sum").item()
            s["n"] += x.numel()
            ids = x.reshape(-1)
            s["tok_n"].index_add_(0, ids, torch.ones(ids.numel(), dtype=torch.float64))
            for l, f in enumerate(model.ffns):
                g = f.last_native_gates.reshape(-1, 2 * K).double()
                gains, comps = decompose(g)
                s["sum"][l] += g.sum(0)
                s["gain_sum"][l] += gains.sum(0)
                s["comp_sum"][l] += comps.sum(0)
                for lo in (0, K):
                    am = comps[:, lo : lo + K].argmax(-1) + lo
                    s["dom_count"][l].index_add_(0, am, torch.ones(am.numel(), dtype=torch.float64))
                s["tok_sum"][l].index_add_(0, ids, g)
    finally:
        _set_record(model, False)
    n = s["n"]
    out = {
        "n_tokens": n,
        "native_nll": s["nll_sum"] / n,
        "layer_mean": (s["sum"] / n).float(),                      # E1b
        "mean_gain": (s["gain_sum"] / n).float(),                  # [L,2]
        "mean_comp": (s["comp_sum"] / n).float(),                  # [L,2K] (each branch sums to 1)
        "dom_freq": (s["dom_count"] / n).float(),                  # [L,2K] (each branch sums to 1)
        "tok_sum": s["tok_sum"], "tok_n": s["tok_n"],
    }
    out["global_mean"] = out["layer_mean"].mean(0, keepdim=True).expand(L, -1).clone()  # E1a
    g = out["mean_gain"]
    out["freq_weighted"] = torch.cat([g[:, :1] * out["dom_freq"][:, :K], g[:, 1:] * out["dom_freq"][:, K:]], -1)  # E1c
    return out


def token_table(stats: dict, lam: float) -> torch.Tensor:
    """Empirical-Bayes shrunk token-ID conditional gate means [L, V, 2K] (E1e)."""
    n = stats["tok_n"][None, :, None]
    mu = stats["layer_mean"].double()[:, None, :]
    return ((stats["tok_sum"] + lam * mu) / (n + lam)).float()


@torch.no_grad()
def eval_condition(model: LM, windows: torch.Tensor, spec: Optional[Spec], bs: int = 32, topk: int = 5) -> dict:
    """Per-token outcomes of an intervention vs the native model on identical inputs."""
    N, T = windows.shape[0], windows.shape[1] - 1
    out = {k: torch.empty(N, T) for k in ("nll", "nll_native", "kl")}
    flip = torch.empty(N, T, dtype=torch.bool)
    overlap = torch.empty(N, T, dtype=torch.uint8)
    tap = _ResidTap(model)
    norm_ratio_num, norm_ratio_den = 0.0, 0.0
    try:
        with Binder(model, spec) as b:
            for i in range(0, N, bs):
                w = windows[i : i + bs]
                x, y = w[:, :-1], w[:, 1:]
                # native pass (no hooks) -- reuse binder by temporarily detaching
                saved = [f.intervention if hasattr(f, "intervention") else None for f in model.ffns]
                for f in model.ffns:
                    if hasattr(f, "intervention"):
                        f.intervention = None
                logits_nat = model(x)
                lp_nat = F.log_softmax(logits_nat, -1)
                r_nat = tap.x.norm(dim=-1)
                for f, s in zip(model.ffns, saved):
                    if hasattr(f, "intervention"):
                        f.intervention = s
                b.set_batch(torch.arange(i, i + w.shape[0]), x)
                logits = model(x)
                lp = F.log_softmax(logits, -1)
                r_int = tap.x.norm(dim=-1)
                out["nll"][i : i + bs] = token_nll(logits, y)
                out["nll_native"][i : i + bs] = token_nll(logits_nat, y)
                out["kl"][i : i + bs] = (lp_nat.exp() * (lp_nat - lp)).sum(-1)
                flip[i : i + bs] = lp_nat.argmax(-1) != lp.argmax(-1)
                tn, ti = lp_nat.topk(topk, -1).indices, lp.topk(topk, -1).indices
                overlap[i : i + bs] = (tn[..., :, None] == ti[..., None, :]).any(-1).sum(-1).to(torch.uint8)
                norm_ratio_num += r_int.sum().item()
                norm_ratio_den += r_nat.sum().item()
    finally:
        tap.remove()
    out["flip"] = flip
    out["topk_overlap"] = overlap
    out["resid_norm_ratio"] = norm_ratio_num / norm_ratio_den
    return out


def fit_constants(model: LM, windows: torch.Tensor, init: torch.Tensor, layers, steps: int = 300, bs: int = 16,
                  lr: float = 0.05, seed: int = 0, log_every: int = 50) -> tuple[torch.Tensor, list]:
    """E1d optimal constant gates c* = sigmoid(theta) minimising calibration NLL (model frozen).

    Constants are restricted to (0, 1), the range the sigmoid gate can produce. Layers not in
    ``layers`` stay native.
    """
    theta = torch.logit(init.clamp(1e-4, 1 - 1e-4)).clone().requires_grad_(True)
    opt = torch.optim.Adam([theta], lr=lr)
    g = torch.Generator().manual_seed(seed)
    layers = list(layers)
    spec = Spec("opt_const_fit", layers, lambda l, gg, c: torch.sigmoid(theta[l]).expand_as(gg))
    hist = []
    with Binder(model, spec):
        for step in range(steps):
            idx = torch.randint(0, len(windows), (bs,), generator=g)
            w = windows[idx]
            loss = F.cross_entropy(model(w[:, :-1]).transpose(1, 2), w[:, 1:])
            opt.zero_grad()
            loss.backward()
            opt.step()
            if step % log_every == 0 or step == steps - 1:
                hist.append((step, loss.item()))
    return torch.sigmoid(theta.detach()), hist
