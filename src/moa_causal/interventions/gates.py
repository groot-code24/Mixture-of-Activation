"""Gate interventions (prereg Section 4). All act only through the FFN gate hook.

Notation: gates G[l] has shape [B, T, 2K] (rho | pi). Native gate recordings for a split have shape
[L, N, T, 2K] where N indexes evaluation windows. An intervention is a ``Spec`` that maps
(layer, current_gates, ctx) -> new gates, where ctx carries the window indices and input ids of the
current batch. Layers not in ``spec.layers`` are left native (total effect) unless
``direct_effect=True``, in which case layers after the earliest intervened layer are clamped to
their recorded native gates (path-specific / direct effect).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional, Sequence

import numpy as np
import torch

from ..models.ffn import ACT_NAMES, decompose, recompose

K = len(ACT_NAMES)


@dataclass
class Ctx:
    win_idx: Optional[torch.Tensor] = None  # [B] indices into the split's windows
    input_ids: Optional[torch.Tensor] = None  # [B, T]


@dataclass
class Spec:
    name: str
    layers: Sequence[int]
    fn: Callable[[int, torch.Tensor, Ctx], torch.Tensor]
    direct_effect: bool = False
    native: Optional[torch.Tensor] = None  # [L, N, T, 2K], required if direct_effect
    meta: dict = field(default_factory=dict)


class Binder:
    """Attach a Spec to a model for the duration of a ``with`` block."""

    def __init__(self, model, spec: Optional[Spec]):
        self.model, self.spec, self.ctx = model, spec, Ctx()

    def __enter__(self):
        if self.spec is None:
            return self
        layers = set(self.spec.layers)
        first = min(layers) if layers else None
        for l, f in enumerate(self.model.ffns):
            if l in layers:
                f.intervention = lambda ll, g, s=self: s.spec.fn(ll, g, s.ctx)
            elif self.spec.direct_effect and first is not None and l > first:
                f.intervention = lambda ll, g, s=self: s.spec.native[ll][s.ctx.win_idx].to(g.dtype)
            else:
                f.intervention = None
        return self

    def set_batch(self, win_idx: torch.Tensor, input_ids: torch.Tensor):
        self.ctx.win_idx, self.ctx.input_ids = win_idx, input_ids

    def __exit__(self, *a):
        for f in self.model.ffns:
            f.intervention = None


# ---------------------------------------------------------------- static replacements (E1)

def const_spec(name: str, consts: torch.Tensor, layers: Sequence[int], **kw) -> Spec:
    """consts: [L, 2K] (per-layer constant) -- E1a/E1b/E1c/E1d."""
    return Spec(name, list(layers), lambda l, g, c: consts[l].to(g.dtype).expand_as(g), **kw)


def table_spec(name: str, table: torch.Tensor, layers: Sequence[int], **kw) -> Spec:
    """table: [L, V, 2K]; gate at position t := table[l, input_id_t] -- E1e (token-ID conditional)."""
    return Spec(name, list(layers), lambda l, g, c: table[l][c.input_ids].to(g.dtype), **kw)


def patch_spec(name: str, arrays: torch.Tensor, layers: Sequence[int], **kw) -> Spec:
    """arrays: [L, N, T, 2K] precomputed gates (e.g. shuffled native gates) -- E2."""
    return Spec(name, list(layers), lambda l, g, c: arrays[l][c.win_idx].to(g.dtype), **kw)


# ---------------------------------------------------------------- decomposition (E3)

def gain_fixed_spec(name, mean_gain: torch.Tensor, layers, **kw) -> Spec:
    """Keep token composition p(a), replace gain by constant s_bar[l] ([L, 2])."""

    def fn(l, g, c):
        _, comps = decompose(g)
        return recompose(mean_gain[l].to(g.dtype).expand(*g.shape[:-1], 2), comps)

    return Spec(name, list(layers), fn, **kw)


def comp_fixed_spec(name, mean_comp: torch.Tensor, layers, **kw) -> Spec:
    """Keep token gain s(a), replace composition by constant p_bar[l] ([L, 2K])."""

    def fn(l, g, c):
        gains, _ = decompose(g)
        return recompose(gains, mean_comp[l].to(g.dtype).expand_as(g))

    return Spec(name, list(layers), fn, **kw)


def dose_spec(name, k: int, delta: float, layers, **kw) -> Spec:
    """Additive shift of one gate coordinate k in [0, 2K), clipped to [0, 1]."""

    def fn(l, g, c):
        g = g.clone()
        g[..., k] = (g[..., k] + delta).clamp(0.0, 1.0)
        return g

    return Spec(name, list(layers), fn, meta={"k": k, "delta": delta}, **kw)


def swap_dominant_spec(name, layers, **kw) -> Spec:
    """Within each branch, swap the largest gate with the smallest (same multiset, changed assignment)."""

    def fn(l, g, c):
        g = g.clone()
        for lo in (0, K):
            br = g[..., lo : lo + K]
            imax, imin = br.argmax(-1, keepdim=True), br.argmin(-1, keepdim=True)
            vmax, vmin = br.gather(-1, imax), br.gather(-1, imin)
            br.scatter_(-1, imax, vmin)
            br.scatter_(-1, imin, vmax)
        return g

    return Spec(name, list(layers), fn, **kw)


# ---------------------------------------------------------------- permutations (E2)

def permutation(kind: str, ids: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Return a permutation of flat positions (N*T) of the given kind.

    ids: [N, T] input token ids (for token-matched shuffles).
      across   : uniform over all positions
      within   : within each window
      position : across windows, same position t
      token    : among positions with the same input token id
    Every kind is a bijection on positions, so the per-layer gate multiset is preserved exactly.
    """
    N, T = ids.shape
    flat = np.arange(N * T)
    if kind == "across":
        return rng.permutation(flat)
    if kind == "within":
        return (np.arange(N)[:, None] * T + rng.permuted(np.tile(np.arange(T), (N, 1)), axis=1)).ravel()
    if kind == "position":
        return (rng.permuted(np.tile(np.arange(N)[:, None], (1, T)), axis=0) * T + np.arange(T)[None, :]).ravel()
    if kind == "token":
        out = flat.copy()
        f = ids.ravel()
        order = np.argsort(f, kind="stable")
        bounds = np.flatnonzero(np.diff(f[order])) + 1
        for grp in np.split(order, bounds):
            if len(grp) > 1:
                out[grp] = grp[rng.permutation(len(grp))]
        return out
    raise ValueError(kind)


def shuffled_gates(native: torch.Tensor, ids: np.ndarray, kind: str, seed: int, joint: bool) -> torch.Tensor:
    """Apply permutation(s) to native gates [L, N, T, 2K]. joint: same permutation for every layer."""
    L, N, T, D = native.shape
    rng = np.random.default_rng(seed)
    out = torch.empty_like(native)
    perm = permutation(kind, ids, rng)
    for l in range(L):
        if l > 0 and not joint:
            perm = permutation(kind, ids, rng)
        out[l] = native[l].reshape(N * T, D)[torch.from_numpy(perm)].reshape(N, T, D)
    return out
