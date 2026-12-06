"""Cross-seed aggregation and preregistered decision rules (prereg Section 6), with the pre-test
decisions approved at Gate A (results/pretest_decision_report.md; prereg/deviations.md D2-D4).

    python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test [--limit N]

Inputs are verified before use (C2): every run's manifest provenance must hash to its prov_id, match
final.pt / fit.pt on disk and every condition JSON; all runs must share the evaluation configuration,
frozen-plan / data hashes and git commit; each run's condition set must equal its preregistered
schedule (C1: E3-dose for moa seed 1 only).

Outputs (results/qa/aggregate_<split>[_limitN]/):
  primary.json       PE-A (unchanged: E1d all-layer, Holm across seeds, frozen decision rule)
  secondary.csv      S1, S2, S3 (S3 = 5-permutation-seed window-level average, D2), Holm per seed;
                     S1 ratio CI; S3-on-seed-0 sensitivity row (outside the Holm family)
  exploratory_qa.csv every Q-A exploratory test (D2 averaging, D3 E4 contrasts and heterogeneity) with
                     raw p and q_bh_qa_family (separate-family sensitivity, D4). The reported global BH
                     family is formed by scripts/exploratory_bh.py together with E5.
  e2_seed_realizations.csv  every permutation seed's estimate (descriptive only)
  analysis_scope.json       which runs / windows enter each analysis
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moa_causal.evaluation import qa_conditions as qc
from moa_causal.evaluation.provenance import sha256_json, verify_outputs
from moa_causal.statistics.inference import SESOI, bh, holm, layer_heterogeneity_wald, paired_summary, window_sums

ROOT = Path(__file__).resolve().parents[1]
E4_ALL = qc.E4_INTERVENTIONS + ("E2across",)


class AggregationError(RuntimeError):
    pass


def out_name(split: str, limit: int | None, smoke: bool = False) -> str:
    if smoke:
        return f"smoke_{split}"
    return split if limit is None else f"{split}_limit{limit}"


class RunData:
    """One model's verified Q-A outputs."""

    def __init__(self, root: Path, run: str, split: str, limit: int | None, smoke: bool = False):
        self.run = run
        self.dir = root / "results/qa" / run / out_name(split, limit, smoke)
        fit = root / "results/qa" / run / ("fit_smoke" if smoke else "fit") / "fit.pt"
        self.prov = verify_outputs(self.dir, root / "results/runs" / run, fit)
        tr = self.prov["train"]
        self.ffn, self.seed = tr["ffn"], tr["seed"]
        self.stages = tuple(self.prov["eval_config"]["stages"])
        if not smoke and set(self.stages) != set(qc.scheduled_stages(self.ffn, self.seed)):
            raise AggregationError(f"{run}: stages {self.stages} differ from the preregistered schedule "
                                   f"{qc.scheduled_stages(self.ffn, self.seed)} (C1)")
        present = {p.stem for p in (self.dir / "conds").glob("*.npz")}
        expected = qc.expected_names(self.stages)
        if present != expected:
            raise AggregationError(f"{run}: missing {sorted(expected - present)[:5]} / unexpected "
                                   f"{sorted(present - expected)[:5]} conditions")
        self.has_dose = "dose" in self.stages
        self._cache = {}

    def npz(self, cond):
        if cond not in self._cache:
            self._cache[cond] = dict(np.load(self.dir / "conds" / f"{cond}.npz"))
        return self._cache[cond]

    def dnll(self, cond) -> np.ndarray:
        return self.npz(cond)["dnll"].astype(np.float64)

    def avg(self, conds) -> np.ndarray:
        """D2: per-token mean over permutation-seed realizations (same windows, same model)."""
        return np.mean([self.dnll(c) for c in conds], axis=0)

    def desc(self, conds) -> dict:
        return {"kl_mean": float(np.mean([self.npz(c)["kl"].astype(np.float64).mean() for c in conds])),
                "flip_rate": float(np.mean([self.npz(c)["flip"].mean() for c in conds])),
                "top5_overlap": float(np.mean([self.npz(c)["overlap"].mean() / 5 for c in conds]))}


def e2_conds(kind, joint):
    return [qc.e2_name(kind, joint, s) for s in qc.E2_SEEDS_ALL_LAYER]


def e4_conds(l, mode, i):
    if i == "E2across":
        return [qc.e4_name(l, mode, "E2across", s) for s in qc.E2_SEEDS_SINGLE_LAYER]
    return [qc.e4_name(l, mode, i)]


def ratio_ci(num: np.ndarray, den: np.ndarray, B=10_000, seed=0):
    """Bootstrap CI of mean(num)/mean(den) with a shared window resample."""
    sn, c = window_sums(num)
    sd, _ = window_sums(den)
    rng = np.random.default_rng(seed)
    n = len(c)
    w = rng.multinomial(n, np.full(n, 1 / n), size=B).astype(float)
    r = (w @ sn) / (w @ sd)
    return float(sn.sum() / sd.sum()), *map(float, np.quantile(r, [0.025, 0.975]))


def check_consistency(runs: list[RunData]) -> dict:
    # stages legitimately differ (C1: dose for seed 1 only) and are checked against the schedule per run;
    # every other evaluation setting must be identical across runs
    same_eval = lambda r: sha256_json({k: v for k, v in r.prov["eval_config"].items() if k != "stages"})
    keys = {"eval_config_except_stages": same_eval,
            "git_sha": lambda r: (r.prov["git"] or {}).get("sha"),
            "prereg_sha256": lambda r: r.prov["static"]["prereg_sha256"],
            "tokenizer_sha256": lambda r: r.prov["static"]["tokenizer_sha256"],
            "data_manifest_sha256": lambda r: r.prov["static"]["data_manifest_sha256"]}
    out = {}
    for k, f in keys.items():
        vals = {f(r) for r in runs}
        if len(vals) != 1:
            raise AggregationError(f"runs differ in {k}: {vals}")
        out[k] = vals.pop()
    if any((r.prov["git"] or {}).get("dirty") for r in runs):
        raise AggregationError("an evaluation ran from a dirty working tree")
    if not all(r.prov["static"]["matches_frozen"].values() for r in runs):
        raise AggregationError("an evaluation's plan / tokenizer / split hashes differ from FROZEN.json")
    seeds = [r.seed for r in runs]
    if len(set(seeds)) != len(seeds) or any(r.ffn != "moa" for r in runs):
        raise AggregationError(f"Q-A needs distinct moa training seeds, got {[(r.ffn, r.seed) for r in runs]}")
    dose = [r.run for r in runs if r.has_dose]
    return {**out, "runs": [r.run for r in runs], "seeds": seeds, "dose_runs": dose}


def primary(runs):
    pe = [{"run": r.run, **paired_summary(r.dnll("E1d_optimal_const"))} for r in runs]
    ph = holm(np.array([p["p_signflip"] for p in pe]))
    for p, h in zip(pe, ph):
        p["p_holm"] = float(h)
    supported = all(p["p_holm"] < 0.05 and p["mean"] > SESOI for p in pe)
    redundant = all(p["tost_equivalent"] for p in pe)
    verdict = "SUPPORTED" if supported else ("REDUNDANT" if redundant else "INCONCLUSIVE")
    strong = supported and all(p["ci_low"] > SESOI for p in pe)
    return {"endpoint": "PE-A: dNLL(E1d optimal constant, all layers)", "sesoi": SESOI, "per_seed": pe,
            "verdict": verdict, "strongly_supported": strong}


def secondary(runs):
    sec = []
    for r in runs:
        e1d, e1e = r.dnll("E1d_optimal_const"), r.dnll("E1e_token_table")
        g, c = r.dnll("E3_gain_fixed"), r.dnll("E3_comp_fixed")
        s3 = r.avg(e2_conds("token", True))  # D2: mean over permutation seeds 0-4
        rows = [("S1_token_table_dNLL", paired_summary(e1e)),
                ("S2_gain_minus_comp", paired_summary(g - c)),
                ("S3_token_matched_shuffle_dNLL_avg5", paired_summary(s3))]
        ph = holm(np.array([x["p_signflip"] for _, x in rows]))
        for (name, s), h in zip(rows, ph):
            sec.append({"run": r.run, "test": name, "role": "secondary (Holm family)", **s, "p_holm": float(h)})
        ratio, lo, hi = ratio_ci(e1e, e1d)
        sec.append({"run": r.run, "test": "S1_ratio_tokentable_over_optconst", "role": "secondary (CI only)",
                    "mean": ratio, "ci_low": lo, "ci_high": hi})
        sec.append({"run": r.run, "test": "S3_seed0_only", "role": "sensitivity (not in Holm family; D2)",
                    **paired_summary(r.dnll(qc.e2_name("token", True, 0)))})
    return pd.DataFrame(sec)


def exploratory(runs):
    rows = []

    def add(r, analysis, test, d, **extra):
        rows.append({"run": r.run, "analysis": analysis, "test": test, **paired_summary(d), **extra})

    for r in runs:
        for c in ("E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted"):
            add(r, "E1", c, r.dnll(c), **r.desc([c]))
        add(r, "E3", "E3_swap_dominant", r.dnll("E3_swap_dominant"), **r.desc(["E3_swap_dominant"]))
        for kind in qc.SHUFFLE_KINDS:
            for joint in (True, False):
                if kind == "token" and joint:
                    continue  # S3 (secondary family)
                cs = e2_conds(kind, joint)
                add(r, "E2", f"E2_{kind}_{'joint' if joint else 'indep'}_avg5", r.avg(cs), **r.desc(cs))
        for l in range(qc.N_LAYERS):
            for mode in ("total", "direct"):
                for i in E4_ALL:
                    cs = e4_conds(l, mode, i)
                    add(r, "E4_effect", f"E4_L{l}_{mode}_{i}" + ("_avg3" if i == "E2across" else ""),
                        r.avg(cs), layer=l, mode=mode, intervention=i, **r.desc(cs))
        # D3: total - direct is identically 0 in the last layer (no downstream gates); assert, then skip it
        last = qc.N_LAYERS - 1
        for i in E4_ALL:
            for ct, cd in zip(e4_conds(last, "total", i), e4_conds(last, "direct", i)):
                if not np.array_equal(r.npz(ct)["dnll"], r.npz(cd)["dnll"]):
                    raise AggregationError(f"{r.run}: {ct} != {cd} although layer {last} has no downstream gates")
        for l in range(last):
            for i in E4_ALL:
                d = r.avg(e4_conds(l, "total", i)) - r.avg(e4_conds(l, "direct", i))
                add(r, "E4_gate_propagated", f"E4_L{l}_{i}_total_minus_direct", d, layer=l, intervention=i)
        for mode in ("total", "direct"):
            for i in E4_ALL:
                h = layer_heterogeneity_wald([r.avg(e4_conds(l, mode, i)) for l in range(qc.N_LAYERS)])
                rows.append({"run": r.run, "analysis": "E4_heterogeneity", "test": f"E4_het_{mode}_{i}",
                             "mode": mode, "intervention": i, "wald": h["wald"], "df": h["df"],
                             "p_signflip": h["p"], "n_windows": h["n_windows"],
                             **{f"est_L{l}": e for l, e in enumerate(h["estimates"])}})
        if r.has_dose:
            for c in qc.dose_names():
                add(r, "E3dose", c, r.dnll(c), **r.desc([c]))
    ex = pd.DataFrame(rows).rename(columns={"p_signflip": "p"})
    ex["q_bh_qa_family"] = bh(ex["p"].values)  # D4: separate-family q (sensitivity)
    return ex


def e2_realizations(runs):
    rows = []
    for r in runs:
        for kind in qc.SHUFFLE_KINDS:
            for joint in (True, False):
                for s in qc.E2_SEEDS_ALL_LAYER:
                    c = qc.e2_name(kind, joint, s)
                    rows.append({"run": r.run, "type": f"E2_{kind}_{'joint' if joint else 'indep'}", "perm_seed": s,
                                 "mean": float(r.dnll(c).mean()), **r.desc([c])})
    return pd.DataFrame(rows)


def aggregate(runs_names, split, limit=None, root: Path = ROOT, smoke=False) -> Path:
    runs = [RunData(root, n, split, limit, smoke) for n in runs_names]
    scope = check_consistency(runs)
    out = root / "results/qa" / f"aggregate_{out_name(split, limit, smoke)}"
    out.mkdir(parents=True, exist_ok=True)
    pe = primary(runs)
    (out / "primary.json").write_text(json.dumps(pe, indent=2))
    secondary(runs).to_csv(out / "secondary.csv", index=False)
    ex = exploratory(runs)
    ex.to_csv(out / "exploratory_qa.csv", index=False)
    e2_realizations(runs).to_csv(out / "e2_seed_realizations.csv", index=False)
    n_win = {r.run: int(r.dnll("E1d_optimal_const").shape[0]) for r in runs}
    scope.update({"n_windows": n_win, "dose_windows": qc.DOSE_WINDOWS,
                  "analyses": {"PE-A": scope["runs"], "secondary": scope["runs"], "E1/E2/E3swap/E4": scope["runs"],
                               "E3dose": scope["dose_runs"]},
                  "n_exploratory_qa_tests": int(len(ex)),
                  "provenance": {r.run: r.prov["prov_id"] for r in runs}})
    (out / "analysis_scope.json").write_text(json.dumps(scope, indent=2))
    print(json.dumps({"verdict": pe["verdict"], "strong": pe["strongly_supported"],
                      "means": [p["mean"] for p in pe["per_seed"]], "n_exploratory_qa": len(ex)}, indent=2))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", required=True)
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true", help="pipeline test on smoke outputs; never results")
    a = ap.parse_args()
    aggregate(a.runs, a.split, a.limit, smoke=a.smoke)


if __name__ == "__main__":
    main()
