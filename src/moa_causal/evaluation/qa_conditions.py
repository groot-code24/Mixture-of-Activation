"""Canonical Q-A condition set and seed schedule (prereg Section 5; C1 in results/pretest_decision_report.md).

One definition shared by run_qa.py (what is evaluated), aggregate_qa.py / analyze_e5.py (what is expected)
and the tests, so the evaluated and the analysed sets cannot drift apart.
"""
from __future__ import annotations

SHUFFLE_KINDS = ("across", "within", "position", "token")
E2_SEEDS_ALL_LAYER = tuple(range(5))     # prereg 5 E2: permutation seeds 0-4 (all-layer)
E2_SEEDS_SINGLE_LAYER = tuple(range(3))  # prereg 5 E2: permutation seeds 0-2 (single-layer)
E4_INTERVENTIONS = ("E1b", "E1d", "E3gain", "E3comp")  # + E2across (permutation seeds)
N_LAYERS = 4
N_GATES = 12  # 2K, K = 6
DOSE_DELTAS = (-0.2, -0.1, 0.1, 0.2)
DOSE_WINDOWS = 128  # prereg 5 E3-dose: first 128 windows

E1_E3_ALL_LAYER = ("E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted", "E1d_optimal_const",
                   "E1e_token_table", "E3_gain_fixed", "E3_comp_fixed", "E3_swap_dominant")


def e2_name(kind: str, joint: bool, seed: int) -> str:
    return f"E2_{kind}_{'joint' if joint else 'indep'}_s{seed}"


def e4_name(layer: int, mode: str, intervention: str, seed: int | None = None) -> str:
    base = f"E4_L{layer}_{mode}_{intervention}"
    return base if seed is None else f"{base}_s{seed}"


def dose_name(layer: int, k: int, d: float) -> str:
    return f"E3dose_L{layer}_k{k}_d{d:+.1f}"


def all_layer_names() -> list[str]:
    names = list(E1_E3_ALL_LAYER)
    names += [e2_name(k, j, s) for k in SHUFFLE_KINDS for j in (True, False) for s in E2_SEEDS_ALL_LAYER]
    return names


def single_layer_names(n_layers: int = N_LAYERS) -> list[str]:
    out = []
    for l in range(n_layers):
        for mode in ("total", "direct"):
            out += [e4_name(l, mode, i) for i in E4_INTERVENTIONS]
            out += [e4_name(l, mode, "E2across", s) for s in E2_SEEDS_SINGLE_LAYER]
    return out


def dose_names(n_layers: int = N_LAYERS, n_gates: int = N_GATES) -> list[str]:
    return [dose_name(l, k, d) for l in range(n_layers) for k in range(n_gates) for d in DOSE_DELTAS]


# ------------------------------------------------------------------ C1: seed schedule
def dose_allowed(ffn: str, seed: int) -> bool:
    """prereg 5 E3-dose: '`moa` seed 1 only (exploratory)'."""
    return ffn == "moa" and int(seed) == 1


def scheduled_stages(ffn: str, seed: int) -> tuple[str, ...]:
    return ("all", "single", "dose") if dose_allowed(ffn, seed) else ("all", "single")


def resolve_stages(requested: str | None, ffn: str, seed: int, smoke: bool = False) -> tuple[str, ...]:
    """Stages to run. Default = the preregistered schedule. Requesting 'dose' for any model other than
    moa seed 1 is refused, except in --smoke pipeline tests (never results)."""
    if requested is None:
        return scheduled_stages(ffn, seed)
    st = tuple(s for s in requested.split(",") if s)
    bad = [s for s in st if s not in ("all", "single", "dose")]
    if bad:
        raise SystemExit(f"unknown stage(s): {bad}")
    if "dose" in st and not dose_allowed(ffn, seed) and not smoke:
        raise SystemExit(f"Refusing stage 'dose' for ffn={ffn} seed={seed}: the preregistration runs E3-dose "
                         "on moa seed 1 only (prereg Section 5).")
    return st


def expected_names(stages) -> set[str]:
    out = set()
    if "all" in stages:
        out |= set(all_layer_names())
    if "single" in stages:
        out |= set(single_layer_names())
    if "dose" in stages:
        out |= set(dose_names())
    return out
