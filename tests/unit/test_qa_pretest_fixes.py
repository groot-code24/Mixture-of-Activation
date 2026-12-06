"""Regression tests for the pre-test fixes (results/pretest_decision_report.md; prereg/deviations.md D2-D4):
C1 seed schedule, C2 provenance, C3 permutation-seed averaging, C4 E4 contrasts, C5 single BH family."""
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

from moa_causal.evaluation import qa_conditions as qc
from moa_causal.evaluation.provenance import (ProvenanceError, build_provenance, check_fit, check_resume,
                                              require_frozen, sha256_file, static_provenance,
                                              training_provenance, verify_outputs)
from moa_causal.statistics.inference import bh, paired_summary

REPO = Path(__file__).resolve().parents[2]


def load_script(name):
    sys.path.insert(0, str(REPO / "scripts"))
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


# ------------------------------------------------------------------ C1
def test_dose_schedule():
    assert qc.dose_allowed("moa", 1) and not qc.dose_allowed("moa", 2) and not qc.dose_allowed("la", 1)
    assert qc.scheduled_stages("moa", 1) == ("all", "single", "dose")
    assert qc.scheduled_stages("moa", 2) == qc.scheduled_stages("moa", 3) == ("all", "single")
    assert qc.resolve_stages(None, "moa", 3) == ("all", "single")
    with pytest.raises(SystemExit, match="moa seed 1 only"):
        qc.resolve_stages("all,single,dose", "moa", 2)
    assert "dose" in qc.resolve_stages("all,dose", "moa", 0, smoke=True)  # pipeline tests only
    with pytest.raises(SystemExit):
        qc.resolve_stages("all,bogus", "moa", 1)


def test_condition_counts():
    assert len(qc.all_layer_names()) == 48 and len(qc.single_layer_names()) == 56 and len(qc.dose_names()) == 192
    assert len(qc.expected_names(("all", "single"))) == 104
    assert len(qc.expected_names(("all", "single", "dose"))) == 296


def test_run_qa_builders_match_canonical_names():
    rq = load_script("run_qa")
    L, V, K2 = 4, 50, 12
    z = lambda *s: torch.full(s, 0.5)
    fit = {"stats": {"global_mean": z(L, K2), "layer_mean": z(L, K2), "freq_weighted": z(L, K2),
                     "mean_gain": z(L, 2), "mean_comp": torch.full((L, K2), 1 / 6)},
           "c_joint": z(L, K2), "c_layer": z(L, K2), "token_table": z(L, V, K2)}
    g, ids = z(L, 2, 8, K2), np.zeros((2, 8), dtype=np.int64)
    assert {n for n, _, _ in rq.build_all_layer(fit, g, ids, L)} == set(qc.all_layer_names())
    assert {n for n, _, _ in rq.build_single_layer(fit, g, ids, L)} == set(qc.single_layer_names())
    assert {n for n, _, _ in rq.build_dose(L)} == set(qc.dose_names())


# ------------------------------------------------------------------ synthetic Q-A tree with real provenance
N, T = 12, 8


def write_static(root: Path):
    (root / "prereg").mkdir(parents=True)
    (root / "prereg/analysis_plan.md").write_text("plan v1\n")
    d = root / "data/processed/wikitext103"
    d.mkdir(parents=True)
    (d / "bpe8192.json").write_text("{}")
    (d / "manifest.json").write_text("{}")
    for s in ("calibration", "dev", "test"):
        (d / f"{s}.u16").write_bytes(s.encode())
    fz = {"analysis_plan_sha256": sha256_file(root / "prereg/analysis_plan.md"),
          "tokenizer_sha256": sha256_file(d / "bpe8192.json"),
          "splits": {s: {"sha256": sha256_file(d / f"{s}.u16")} for s in ("calibration", "dev", "test")}}
    (root / "prereg/FROZEN.json").write_text(json.dumps(fz))


def write_run(root: Path, run: str, seed: int, stages, rng, eval_extra=None, skip=(), l3_break=False):
    rd = root / "results/runs" / run
    rd.mkdir(parents=True)
    (rd / "final.pt").write_bytes(rng.bytes(64))
    (rd / "manifest.json").write_text(json.dumps({"config": {"model": {"ffn": "moa"}, "seed": seed, "lr": 0.002,
                                                             "total_tokens": 30_000_000}, "config_hash": "x",
                                                  "git": {"sha": "abc", "dirty": False}}))
    (rd / "DONE").write_text("{}")
    fitd = root / "results/qa" / run / "fit"
    fitd.mkdir(parents=True)
    (fitd / "fit.pt").write_bytes(rng.bytes(32))
    eval_config = {"split": "dev", "limit": None, "smoke": False, "stages": sorted(stages), **(eval_extra or {})}
    prov = build_provenance(training_provenance(rd), sha256_file(fitd / "fit.pt"),
                            static_provenance(root, ("calibration", "dev")), {"sha": "abc", "dirty": False},
                            eval_config)
    out = root / "results/qa" / run / "dev"
    (out / "conds").mkdir(parents=True)
    (out / "manifest.json").write_text(json.dumps({"provenance": prov}))
    base = {}
    l3_direct = lambda n: n.startswith("E4_L3_direct_")
    for name in sorted(qc.expected_names(stages), key=lambda n: (l3_direct(n), n)):  # L3 direct after L3 total
        if name in skip:
            continue
        nn = qc.DOSE_WINDOWS if name.startswith("E3dose") else N
        nn = min(nn, N)
        if "_direct_" in name and name.startswith("E4_L3_"):  # last layer: direct == total by construction
            d = base[name.replace("_direct_", "_total_")].copy()
            if l3_break:
                d[0, 0] += 1e-3
        else:
            d = (rng.normal(0.02, 0.05, (nn, T))).astype(np.float32)
        base[name] = d
        np.savez_compressed(out / "conds" / f"{name}.npz", dnll=d, kl=np.abs(d).astype(np.float16),
                            flip=(d > 0.05).astype(np.uint8), overlap=np.full((nn, T), 5, np.uint8))
        (out / "conds" / f"{name}.json").write_text(json.dumps({"condition": name, "prov_id": prov["prov_id"]}))
    return out


@pytest.fixture
def tree(tmp_path):
    rng = np.random.default_rng(0)
    write_static(tmp_path)
    for run, seed in (("moa_s1", 1), ("moa_s2", 2), ("moa_s3", 3)):
        write_run(tmp_path, run, seed, qc.scheduled_stages("moa", seed), rng)
    return tmp_path


# ------------------------------------------------------------------ C2
def test_static_provenance_refuses_changed_plan(tree):
    assert all(static_provenance(tree, ("dev",))["matches_frozen"].values())
    (tree / "prereg/analysis_plan.md").write_text("plan v2\n")
    with pytest.raises(ProvenanceError, match="prereg"):
        require_frozen(static_provenance(tree, ("dev",)))


def test_fit_must_match_checkpoint(tmp_path):
    check_fit({"provenance": {"final_pt_sha256": "a" * 64}}, "a" * 64, tmp_path / "fit.pt")
    with pytest.raises(ProvenanceError, match="fitted on"):
        check_fit({"provenance": {"final_pt_sha256": "a" * 64}}, "b" * 64, tmp_path / "fit.pt")
    with pytest.raises(ProvenanceError, match="no provenance"):
        check_fit({}, "a" * 64, tmp_path / "fit.pt")


def test_resume_refuses_other_provenance(tree):
    out = tree / "results/qa/moa_s1/dev"
    pid = json.loads((out / "manifest.json").read_text())["provenance"]["prov_id"]
    check_resume(out, pid)
    with pytest.raises(ProvenanceError, match="new output directory"):
        check_resume(out, "different")
    (out / "manifest.json").unlink()
    with pytest.raises(ProvenanceError, match="without a manifest"):
        check_resume(out, pid)


def test_verify_outputs_detects_tampering(tree):
    out, run, fit = tree / "results/qa/moa_s2/dev", tree / "results/runs/moa_s2", tree / "results/qa/moa_s2/fit/fit.pt"
    verify_outputs(out, run, fit)
    j = next((out / "conds").glob("*.json"))
    j.write_text(json.dumps({"condition": j.stem, "prov_id": "other"}))
    with pytest.raises(ProvenanceError, match="prov_id"):
        verify_outputs(out, run, fit)


@pytest.mark.parametrize("target", ["final", "fit", "manifest"])
def test_verify_outputs_detects_changed_artifacts(tree, target):
    out, run, fit = tree / "results/qa/moa_s2/dev", tree / "results/runs/moa_s2", tree / "results/qa/moa_s2/fit/fit.pt"
    if target == "final":
        (run / "final.pt").write_bytes(b"retrained")
    elif target == "fit":
        fit.write_bytes(b"refit")
    else:
        m = json.loads((out / "manifest.json").read_text())
        m["provenance"]["fit_pt_sha256"] = "0" * 64
        (out / "manifest.json").write_text(json.dumps(m))
    with pytest.raises(ProvenanceError):
        verify_outputs(out, run, fit)


# ------------------------------------------------------------------ aggregation (C1, C3, C4)
def test_aggregate_end_to_end(tree):
    agg = load_script("aggregate_qa")
    out = agg.aggregate(["moa_s1", "moa_s2", "moa_s3"], "dev", root=tree)
    ex = pd.read_csv(out / "exploratory_qa.csv")
    # C1: dose only for seed 1; per seed 76 tests (3 E1 + 1 swap + 7 E2 + 40 E4 + 15 contrasts + 10 heterogeneity)
    assert len(ex) == 76 * 3 + 192
    assert set(ex[ex.analysis == "E3dose"].run) == {"moa_s1"}
    scope = json.loads((out / "analysis_scope.json").read_text())
    assert scope["dose_runs"] == ["moa_s1"] and scope["analyses"]["PE-A"] == ["moa_s1", "moa_s2", "moa_s3"]
    # C3: no single-seed E2 test in the exploratory family; averaged tests instead
    assert not ex.test.str.contains(r"^E2_.*_s\d$").any() and ex.test.str.endswith("_avg5").sum() == 7 * 3
    assert "E2_token_joint_avg5" not in set(ex.test)  # that one is S3
    sec = pd.read_csv(out / "secondary.csv")
    d = np.load(tree / "results/qa/moa_s2/dev/conds/E2_token_joint_s0.npz")["dnll"].astype(np.float64)
    ds = [np.load(tree / f"results/qa/moa_s2/dev/conds/E2_token_joint_s{s}.npz")["dnll"].astype(np.float64)
          for s in range(5)]
    s3 = sec[(sec.run == "moa_s2") & (sec.test == "S3_token_matched_shuffle_dNLL_avg5")].iloc[0]
    ref = paired_summary(np.mean(ds, 0))
    assert s3["mean"] == pytest.approx(ref["mean"], abs=1e-12) and s3["p_signflip"] == ref["p_signflip"]
    s0 = sec[(sec.run == "moa_s2") & (sec.test == "S3_seed0_only")].iloc[0]
    assert s0["mean"] == pytest.approx(paired_summary(d)["mean"], abs=1e-12) and np.isnan(s0.get("p_holm", np.nan))
    # C4: contrasts for layers 0-2 only; definition total - direct, window-level summary
    gp = ex[ex.analysis == "E4_gate_propagated"]
    assert len(gp) == 15 * 3 and set(gp.layer) == {0, 1, 2}
    r = gp[(gp.run == "moa_s1") & (gp.test == "E4_L1_E1d_total_minus_direct")].iloc[0]
    load = lambda c: np.load(tree / f"results/qa/moa_s1/dev/conds/{c}.npz")["dnll"].astype(np.float64)
    assert r["mean"] == pytest.approx(paired_summary(load("E4_L1_total_E1d") - load("E4_L1_direct_E1d"))["mean"])
    het = ex[ex.analysis == "E4_heterogeneity"]
    assert len(het) == 10 * 3 and het.p.between(0, 1).all() and (het.df == 3).all()
    assert np.allclose(ex["q_bh_qa_family"].values, bh(ex.p.values), rtol=1e-12, atol=1e-15)


def test_aggregate_refuses_dose_for_seed_2(tmp_path):
    rng = np.random.default_rng(1)
    write_static(tmp_path)
    write_run(tmp_path, "moa_s2", 2, ("all", "single", "dose"), rng)
    agg = load_script("aggregate_qa")
    with pytest.raises(agg.AggregationError, match="preregistered schedule"):
        agg.aggregate(["moa_s2"], "dev", root=tmp_path)


def test_aggregate_refuses_missing_condition(tmp_path):
    rng = np.random.default_rng(2)
    write_static(tmp_path)
    write_run(tmp_path, "moa_s3", 3, ("all", "single"), rng, skip={"E2_token_joint_s4"})
    agg = load_script("aggregate_qa")
    with pytest.raises(agg.AggregationError, match="missing"):
        agg.aggregate(["moa_s3"], "dev", root=tmp_path)


def test_aggregate_refuses_last_layer_total_direct_mismatch(tmp_path):
    rng = np.random.default_rng(3)
    write_static(tmp_path)
    write_run(tmp_path, "moa_s3", 3, ("all", "single"), rng, l3_break=True)
    agg = load_script("aggregate_qa")
    with pytest.raises(agg.AggregationError, match="no downstream gates"):
        agg.aggregate(["moa_s3"], "dev", root=tmp_path)


def test_aggregate_refuses_mixed_eval_config(tmp_path):
    rng = np.random.default_rng(4)
    write_static(tmp_path)
    write_run(tmp_path, "moa_s2", 2, ("all", "single"), rng)
    write_run(tmp_path, "moa_s3", 3, ("all", "single"), rng, eval_extra={"bootstrap_B": 999})
    agg = load_script("aggregate_qa")
    with pytest.raises(agg.AggregationError, match="eval_config_except_stages"):
        agg.aggregate(["moa_s2", "moa_s3"], "dev", root=tmp_path)


# ------------------------------------------------------------------ C5
def test_global_bh_family():
    eb = load_script("exploratory_bh")
    rng = np.random.default_rng(5)
    qa = pd.DataFrame({"run": "r", "analysis": "E1", "test": [f"t{i}" for i in range(30)],
                       "p": rng.uniform(0, 1, 30) ** 3})
    qa["q_bh_qa_family"] = bh(qa.p.values)
    e5 = pd.DataFrame({"run": "r", "condition": "E1d", "category": [f"c{i}" for i in range(20)],
                       "p": rng.uniform(0, 1, 20)})
    e5["q_bh_e5_family"] = bh(e5.p.values)
    allr = eb.combine(qa, e5)
    assert len(allr) == 50
    assert np.allclose(allr.q_bh_global.values, bh(np.r_[qa.p.values, e5.p.values]))
    assert (allr.classification_differs == ((allr.q_bh_global < 0.05) != (allr.q_bh_separate < 0.05))).all()
    with pytest.raises(SystemExit):
        eb.combine(qa.assign(p=np.nan), e5)
