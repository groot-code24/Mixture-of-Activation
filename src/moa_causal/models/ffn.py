"""Feed-forward variants.

Reimplementation of bi-sided Type-II MoA from Wang et al. 2026 (arXiv 2605.26647 v1, Eq. 9)
and its controls. Every choice the paper leaves unstated is listed in docs/architecture/
reimplementation_decisions.md and repeated here:

  R1  Gate input is the FFN input a = RMSNorm(h) (paper: "x", the FFN input).
  R2  Gate is sigmoid(u_k^T a), no bias (paper Eq. 7-9 have no bias; sigmoid best in Table 2).
  R3  Dictionary for both branches: GELU(exact erf), SiLU, ReLU^2, LeakyReLU(slope 0.01), tanh, ReLU.
  R4  Gate vectors init N(0, 0.02^2) (paper). Static-mixture (LA) coefficients init 1.0 (paper).
  R5  No weight decay on any gating / mixing parameter (paper unstated; decay would bias gates
      toward a constant, which is the very thing under study).

Controls (not in the paper; ours):
  GainOnly : bi-LA mixture x one sigmoid scalar gate per branch: s_y(a) * s_z(a). Same init scale
             as MoA (0.5 per activation weight at init).
  CompOnly : softmax-normalised MoA gates x one learned scalar per branch (init K/2, so each
             activation weight starts at 0.5 as in MoA). Token-adaptive composition, static gain.

Intervention hook: MoA-family modules call ``self.intervention(layer_idx, gates)`` if set, where
``gates`` is a tensor [B, T, 2K] = concat(rho, pi) (rho: y/left branch, pi: z/right branch). The
hook returns a tensor of the same shape. ``self.last_gates`` keeps the (post-intervention) gates
when ``self.record`` is True.
"""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

ACT_NAMES = ("gelu", "silu", "relu2", "leakyrelu", "tanh", "relu")


def _relu2(x: torch.Tensor) -> torch.Tensor:
    return torch.relu(x).square()


ACT_FNS: dict[str, Callable[[torch.Tensor], torch.Tensor]] = {
    "gelu": lambda x: F.gelu(x, approximate="none"),
    "silu": F.silu,
    "relu2": _relu2,
    "leakyrelu": lambda x: F.leaky_relu(x, negative_slope=0.01),
    "tanh": torch.tanh,
    "relu": torch.relu,
}


def act_stack(x: torch.Tensor, names=ACT_NAMES) -> torch.Tensor:
    """Return [..., D, K] stack of activations applied to x [..., D]."""
    return torch.stack([ACT_FNS[n](x) for n in names], dim=-1)


def mix(x: torch.Tensor, w: torch.Tensor, names=ACT_NAMES) -> torch.Tensor:
    """sum_k w[..., k] * act_k(x). x: [B,T,D]; w: [B,T,K] or [K]. Loop form (lower memory than stack)."""
    out = None
    for k, n in enumerate(names):
        wk = w[..., k] if w.dim() == 1 else w[..., k : k + 1]
        term = wk * ACT_FNS[n](x)
        out = term if out is None else out + term
    return out


class SwiGLU(nn.Module):
    kind = "swiglu"

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)  # gate branch y
        self.w2 = nn.Linear(d, d_ff, bias=False)  # linear branch z
        self.w3 = nn.Linear(d_ff, d, bias=False)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self.w3(F.silu(self.w1(a)) * self.w2(a))


class _GatedBase(nn.Module):
    """Shared projections for the bi-sided family."""

    K = len(ACT_NAMES)

    def __init__(self, d: int, d_ff: int):
        super().__init__()
        self.w1 = nn.Linear(d, d_ff, bias=False)
        self.w2 = nn.Linear(d, d_ff, bias=False)
        self.w3 = nn.Linear(d_ff, d, bias=False)
        self.layer_idx: int = -1
        self.intervention: Optional[Callable[[int, torch.Tensor], torch.Tensor]] = None
        self.record: bool = False
        self.last_gates: Optional[torch.Tensor] = None
        self.last_native_gates: Optional[torch.Tensor] = None

    def _apply_hooks(self, gates: torch.Tensor) -> torch.Tensor:
        if self.record:
            self.last_native_gates = gates.detach()
        if self.intervention is not None:
            gates = self.intervention(self.layer_idx, gates)
        if self.record:
            self.last_gates = gates.detach()
        return gates

    def _out(self, a: torch.Tensor, gates: torch.Tensor) -> torch.Tensor:
        K = self.K
        y, z = self.w1(a), self.w2(a)
        return self.w3(mix(y, gates[..., :K]) * mix(z, gates[..., K:]))


class StaticMix(_GatedBase):
    """bi-LA (paper Eq. 5): input-independent coefficients, init 1.0."""

    kind = "la"

    def __init__(self, d: int, d_ff: int):
        super().__init__(d, d_ff)
        self.coef = nn.Parameter(torch.ones(2 * self.K))

    def gates(self, a: torch.Tensor) -> torch.Tensor:
        return self.coef.expand(*a.shape[:-1], 2 * self.K)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self._out(a, self._apply_hooks(self.gates(a)))


class MoA(_GatedBase):
    """bi-MoA with sigmoid gates (paper Eq. 9, Table 2 'sigmoid')."""

    kind = "moa"

    def __init__(self, d: int, d_ff: int):
        super().__init__(d, d_ff)
        self.gate = nn.Linear(d, 2 * self.K, bias=False)  # rows: v_1..v_K (rho), u_1..u_K (pi)
        nn.init.normal_(self.gate.weight, std=0.02)

    def gates(self, a: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.gate(a))

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self._out(a, self._apply_hooks(self.gates(a)))


class GainOnly(_GatedBase):
    """Control: static mixture composition, token-adaptive scalar gain per branch."""

    kind = "gain"

    def __init__(self, d: int, d_ff: int):
        super().__init__(d, d_ff)
        self.coef = nn.Parameter(torch.ones(2 * self.K))
        self.gain = nn.Linear(d, 2, bias=False)
        nn.init.normal_(self.gain.weight, std=0.02)

    def gates(self, a: torch.Tensor) -> torch.Tensor:
        g = torch.sigmoid(self.gain(a))  # [B,T,2]
        K = self.K
        return torch.cat([g[..., :1] * self.coef[:K], g[..., 1:] * self.coef[K:]], dim=-1)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self._out(a, self._apply_hooks(self.gates(a)))


class CompOnly(_GatedBase):
    """Control: token-adaptive softmax composition, static learned gain per branch."""

    kind = "comp"

    def __init__(self, d: int, d_ff: int):
        super().__init__(d, d_ff)
        self.gate = nn.Linear(d, 2 * self.K, bias=False)
        nn.init.normal_(self.gate.weight, std=0.02)
        self.scale = nn.Parameter(torch.full((2,), self.K / 2.0))

    def gates(self, a: torch.Tensor) -> torch.Tensor:
        K = self.K
        logits = self.gate(a)
        p_y = torch.softmax(logits[..., :K], dim=-1) * self.scale[0]
        p_z = torch.softmax(logits[..., K:], dim=-1) * self.scale[1]
        return torch.cat([p_y, p_z], dim=-1)

    def forward(self, a: torch.Tensor) -> torch.Tensor:
        return self._out(a, self._apply_hooks(self.gates(a)))


FFN_REGISTRY = {"swiglu": SwiGLU, "la": StaticMix, "moa": MoA, "gain": GainOnly, "comp": CompOnly}


def routing_param_names(module: nn.Module) -> set[str]:
    """Names of gating / mixing parameters (excluded from weight decay, R5)."""
    return {
        n
        for n, _ in module.named_parameters()
        if n.endswith((".coef", ".scale")) or ".gate." in n or ".gain." in n
    }


def decompose(gates: torch.Tensor, K: int = len(ACT_NAMES)):
    """Split gates [...,2K] into gains [...,2] and compositions [...,2K] (each branch sums to 1)."""
    gy, gz = gates[..., :K], gates[..., K:]
    sy, sz = gy.sum(-1, keepdim=True), gz.sum(-1, keepdim=True)
    return torch.cat([sy, sz], -1), torch.cat([gy / sy, gz / sz], -1)


def recompose(gains: torch.Tensor, comps: torch.Tensor, K: int = len(ACT_NAMES)) -> torch.Tensor:
    return torch.cat([gains[..., :1] * comps[..., :K], gains[..., 1:] * comps[..., K:]], -1)
