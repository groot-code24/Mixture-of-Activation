"""Q-B safeguards: the training launcher (`scripts/qb_launch.py`), the evaluator (`scripts/eval_qb.py`) and
`moa_causal.utils.qb_checks`. Background: `results/stage7_QB_preexecution_checklist.md` items C4, C7 and C8.

Every test builds a synthetic git repository in `tmp_path`, with tiny models, tiny random token streams and its own
FROZEN.json. No test reads the real data splits. Two read-only tests compare config resolution against the real
repository's resolved configs and manifests.
"""
import importlib.util
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from moa_causal.models import LM, ModelConfig
from moa_causal.utils import qb_checks as qc

REPO = Path(__file__).resolve().parents[2]
T = 8  # window length in the synthetic tree
TOTAL_TOKENS = 160  # 10 steps of 16 tokens
MODEL = dict(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=48, max_seq_len=T)


def load_script(name):
    spec = importlib.util.spec_from_file_location(f"_qb_{name}", REPO / "scripts" / f"{name}.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


qb_launch = load_script("qb_launch")
eval_qb = load_script("eval_qb")


def git(root, *a):
    return subprocess.run(["git", "-c", "user.email=t@t", "-c", "user.name=t", "-c", "core.autocrlf=false", *a],
                          cwd=root, check=True, capture_output=True, text=True).stdout.strip()


def save_model(path: Path, ffn: str, seed: int, steps: int):
    torch.manual_seed(seed)
    mcfg = ModelConfig(ffn=ffn, **MODEL)
    m = LM(mcfg)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"model": m.state_dict(), "model_config": mcfg.to_dict(), "step": steps}, path)


def base_cfg():
    return {"run_id": "base", "model": dict(MODEL, ffn="moa"), "seed": 0, "lr": 0.004, "total_tokens": 5000,
            "micro_batch": 2, "grad_accum": 1, "seq_len": T, "warmup_frac": 0.02, "final_lr_frac": 0.05,
            "weight_decay": 0.1, "grad_clip": 1.0, "eval_every": 5, "eval_windows": 4, "ckpt_minutes": 15,
            "threads": 1, "data_dir": "data", "out_dir": "results/runs"}


def fake_outputs(root: Path, cfg: dict, sha: str, dirty=False, steps=None):
    """What a finished training run leaves behind (manifest written as trainer.build_manifest would)."""
    run_id = cfg["run_id"]
    d = root / "results/runs" / run_id
    steps = qc.total_steps(cfg) if steps is None else steps
    save_model(d / "final.pt", cfg["model"]["ffn"], seed=hash(run_id) % 1000, steps=steps)
    (d / "checkpoint.pt").write_bytes(b"ck")
    fz = json.loads((root / "prereg/FROZEN.json").read_text())
    man = {"config": cfg | {"model_resolved": cfg["model"]}, "config_hash": "x", "git": {"sha": sha, "dirty": dirty},
           "versions": {}, "host": {}, "n_params": 1, "total_steps": qc.total_steps(cfg),
           "data": {"revision": "r", "tokenizer_sha256": fz["tokenizer_sha256"],
                    "splits": {k: v["sha256"] for k, v in fz["splits"].items()}}}
    (d / "manifest.json").write_text(json.dumps(man))
    (d / "train_log.jsonl").write_text(json.dumps({"step": steps, "loss": 4.0, "dev_loss": 4.1}) + "\n")
    (d / "DONE").write_text(json.dumps({"step": steps, "final_dev_loss": 4.1}))


FAKE_TRAIN = r'''
import json, subprocess, sys
from pathlib import Path
import yaml
sys.path.insert(0, sys.argv[2])
import test_qb_safeguards as t
cfg = yaml.safe_load(Path(sys.argv[1]).read_text())
root = Path.cwd()
if cfg["run_id"] in json.loads(sys.argv[3]).get("fail", []):
    sys.exit(3)
sha = subprocess.run(["git", "rev-parse", "HEAD"], cwd=root, capture_output=True, text=True).stdout.strip()
t.fake_outputs(root, cfg, sha, dirty=cfg["run_id"] in json.loads(sys.argv[3]).get("dirty", []))
'''


@pytest.fixture
def tree(tmp_path):
    """A clean synthetic repository: frozen inputs, base config, Q-B queue, the moa_s1 reference and its Q-A arrays."""
    root = tmp_path / "repo"
    root.mkdir()
    rng = np.random.default_rng(0)
    dd = root / "data/processed/wikitext103"
    dd.mkdir(parents=True)
    (dd / "bpe8192.json").write_text("{}")
    sizes = {"train": 2000, "calibration": 200, "dev": T * 20 + 1, "test": T * 24 + 1}
    for s, n in sizes.items():
        rng.integers(0, MODEL["vocab_size"], n).astype(np.uint16).tofile(dd / f"{s}.u16")
    (root / "prereg").mkdir()
    (root / "prereg/analysis_plan.md").write_text("plan\n")
    fz = {"analysis_plan_sha256": qc.sha256_file(root / "prereg/analysis_plan.md"),
          "tokenizer_sha256": qc.sha256_file(dd / "bpe8192.json"),
          "splits": {s: {"sha256": qc.sha256_file(dd / f"{s}.u16")} for s in sizes}}
    (root / "prereg/FROZEN.json").write_text(json.dumps(fz))
    (root / "configs/train").mkdir(parents=True)
    (root / "configs/train/base.yaml").write_text(yaml.safe_dump(base_cfg(), sort_keys=False))
    q = "".join(f"{a} | model.ffn={f} lr=0.002 total_tokens={TOTAL_TOKENS} seed=1\n" for a, f in qc.QB_ARMS.items())
    (root / "configs/train/pilot_qb.queue").write_text(q)
    (root / "src").mkdir()
    (root / "src/x.py").write_text("x = 1\n")
    (root / "tracked.txt").write_text("a\n")
    # reference run moa_s1 and its accepted Q-A arrays
    ref_cfg = qc.resolve_spec(root, "moa_s1", ["model.ffn=moa", "lr=0.002", f"total_tokens={TOTAL_TOKENS}", "seed=1"])
    rd = root / "results/runs/moa_s1"
    save_model(rd / "final.pt", "moa", seed=1, steps=qc.total_steps(ref_cfg))
    (rd / "manifest.json").write_text(json.dumps({"config": ref_cfg, "git": {"sha": "ref", "dirty": False}}))
    ref_sha = qc.sha256_file(rd / "final.pt")
    from moa_causal.data.wikitext import load_split
    from moa_causal.evaluation.runner import all_windows

    nll_sha = {}
    for s in ("dev", "test"):
        win = all_windows(load_split(root / "data", s), T)
        arr = eval_qb.per_token_nll(rd, win)
        qd = root / "results/qa/moa_s1" / s
        qd.mkdir(parents=True)
        np.save(qd / "native_nll.npy", arr)
        nll_sha[s] = qc.sha256_file(qd / "native_nll.npy")
        (qd / "manifest.json").write_text(json.dumps({"git": {"sha": "qa", "dirty": False}, "config": {"split": s},
                                                      "provenance": {"train": {"final_pt_sha256": ref_sha}}}))
    git(root, "init", "-q")
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "init")
    spec = qc.Spec(root=root, frozen_json_sha256=qc.sha256_file(root / "prereg/FROZEN.json"),
                   queue_sha256=qc.sha256_file(root / "configs/train/pilot_qb.queue"),
                   expected={"lr": 0.002, "total_tokens": TOTAL_TOKENS, "seed": 1}, ref_final_sha256=ref_sha,
                   ref_nll_sha256=nll_sha, window_len=T, min_free_gb=0.0, source_globs=("src/**/*.py",))
    return spec


def fake_cmd(tmp_path, fail=(), dirty=()):
    script = tmp_path / "fake_train.py"
    script.write_text(FAKE_TRAIN)
    opts = json.dumps({"fail": list(fail), "dirty": list(dirty)})
    return lambda cfg_path: [sys.executable, str(script), str(cfg_path), str(Path(__file__).parent), opts]


def train_all(spec, tmp_path):
    """Finished, verified arms for the evaluator tests. Made in-process; the launcher's own path is tested above."""
    sha = git(spec.root, "rev-parse", "HEAD")
    entries = dict(qc.parse_queue(spec.root / spec.queue_rel))
    for a in spec.arms:
        cfg = qc.resolve_spec(spec.root, a, entries[a])
        fake_outputs(spec.root, cfg, sha)
        rec, f = qc.postflight(spec, a, cfg, sha)
        assert f == []
        qc.write_once(spec.prov_dir / f"{a}.postflight.json", rec)


# ============================================================================ launcher: pre-flight
def test_preflight_passes_on_clean_tree(tree):
    rec, f = qb_launch.preflight(tree)
    assert f == []
    assert rec["git"]["dirty"] is False and set(rec["run_states"].values()) == {"absent"}
    assert rec["sources"] and rec["frozen"]["FROZEN.json"] == tree.frozen_json_sha256


def test_preflight_fails_on_dirty_tree(tree):
    (tree.root / "tracked.txt").write_text("changed\n")
    _, f = qb_launch.preflight(tree)
    assert any("dirty" in x for x in f)


def test_preflight_fails_on_frozen_mismatch(tree):
    tree.frozen_json_sha256 = "0" * 64
    _, f = qb_launch.preflight(tree)
    assert any("FROZEN.json sha256" in x for x in f)


def test_preflight_fails_on_split_mismatch(tree):
    p = tree.data_dir / "dev.u16"
    p.write_bytes(p.read_bytes()[:-2] + b"\x01\x00")
    _, f = qb_launch.preflight(tree)
    assert any("split dev" in x for x in f)


def test_preflight_fails_on_queue_change(tree):
    tree.arms = dict(reversed(list(tree.arms.items())))
    _, f = qb_launch.preflight(tree)
    assert any("arms/order" in x for x in f)


def test_preflight_fails_when_config_differs_from_reference(tree):
    p = tree.runs / "moa_s1/manifest.json"
    m = json.loads(p.read_text())
    m["config"]["micro_batch"] = 4
    p.write_text(json.dumps(m))
    _, f = qb_launch.preflight(tree)
    assert any("micro_batch" in x and "moa_s1" in x for x in f)


def test_preflight_fails_when_reference_checkpoint_changed(tree):
    tree.ref_final_sha256 = "1" * 64
    _, f = qb_launch.preflight(tree)
    assert any("reference" in x for x in f)


def test_preflight_blocks_partial_run_from_other_commit(tree):
    d = tree.runs / "la_s1"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text(json.dumps({"git": {"sha": "deadbeef", "dirty": False}}))
    _, f = qb_launch.preflight(tree)
    assert any("not launch HEAD" in x for x in f)


# ============================================================================ launcher: run
def test_run_trains_all_arms_and_records_provenance(tree, tmp_path):
    assert qb_launch.run(tree, ["test"], train_cmd=fake_cmd(tmp_path)) == 0
    pd_ = tree.prov_dir
    for a in tree.arms:
        rec = json.loads((pd_ / f"{a}.postflight.json").read_text())
        assert rec["failures"] == [] and rec["final.pt_sha256"] == qc.sha256_file(tree.runs / a / "final.pt")
        end = json.loads((pd_ / f"{a}.attempt1.end.json").read_text())
        start = json.loads((pd_ / f"{a}.attempt1.start.json").read_text())
        assert end["exit_status"] == 0 and start["command"] and start["git"]["dirty"] is False
    ends = [json.loads(p.read_text()) for p in pd_.glob("launch_*.end.json")]
    assert [e["status"] for e in ends] == ["complete"]
    before = {p.name: p.read_bytes() for p in pd_.glob("*.json")}
    # a second launch verifies the finished arms, trains nothing and overwrites no record
    assert qb_launch.run(tree, ["test"], train_cmd=fake_cmd(tmp_path, fail=list(tree.arms))) == 0
    assert all((pd_ / n).read_bytes() == b for n, b in before.items())
    assert not list(pd_.glob("*.attempt2.*"))


def test_run_stops_at_failed_arm_and_skips_later_arms(tree, tmp_path):
    rc = qb_launch.run(tree, ["test"], train_cmd=fake_cmd(tmp_path, fail=["swiglu_s1"]))
    assert rc == 1
    pd_ = tree.prov_dir
    assert (pd_ / "la_s1.postflight.json").exists()
    assert json.loads((pd_ / "swiglu_s1.attempt1.end.json").read_text())["exit_status"] == 3
    assert not (pd_ / "gain_s1.attempt1.start.json").exists() and not (tree.runs / "gain_s1").exists()
    end = json.loads(next(pd_.glob("launch_*.end.json")).read_text())
    assert end["status"] == "stopped" and end["completed"] == ["la_s1"]


def test_run_stops_when_postflight_fails(tree, tmp_path):
    rc = qb_launch.run(tree, ["test"], train_cmd=fake_cmd(tmp_path, dirty=["la_s1"]))
    assert rc == 1
    assert not (tree.prov_dir / "la_s1.postflight.json").exists()
    assert not (tree.runs / "swiglu_s1").exists()


def test_run_refuses_to_start_on_dirty_tree(tree, tmp_path):
    (tree.root / "tracked.txt").write_text("changed\n")
    assert qb_launch.run(tree, ["test"], train_cmd=fake_cmd(tmp_path)) == 1
    assert not (tree.runs / "la_s1").exists()


def test_postflight_detects_wrong_step_count(tree):
    cfg = qc.resolve_spec(tree.root, "la_s1", ["model.ffn=la", "lr=0.002", f"total_tokens={TOTAL_TOKENS}", "seed=1"])
    fake_outputs(tree.root, cfg, git(tree.root, "rev-parse", "HEAD"), steps=3)
    _, f = qc.postflight(tree, "la_s1", cfg, git(tree.root, "rev-parse", "HEAD"))
    assert any("step" in x for x in f)


def test_write_once_refuses_overwrite(tmp_path):
    p = tmp_path / "r.json"
    qc.write_once(p, {"a": 1})
    with pytest.raises(FileExistsError):
        qc.write_once(p, {"a": 2})
    assert json.loads(p.read_text()) == {"a": 1}


# ============================================================================ evaluator
def run_eval(spec, tmp_path, name="out", **kw):
    args = dict(splits=["dev", "test"], arms=list(spec.arms), partial_reason=None, B=200, threads=1)
    args.update(kw)
    return eval_qb.evaluate(spec, args["splits"], args["arms"], args["partial_reason"],
                            spec.root / "results/qb" / name, args["B"], args["threads"])


def test_eval_happy_path_reuses_reference_and_reports_both_intervals(tree, tmp_path, monkeypatch):
    train_all(tree, tmp_path)
    calls = []
    real = eval_qb.per_token_nll
    monkeypatch.setattr(eval_qb, "per_token_nll", lambda d, w, bs=32: calls.append((Path(d).name, w.shape[0]))
                        or real(d, w, bs))
    res = run_eval(tree, tmp_path)
    import pandas as pd

    df = pd.read_csv(res["csv"])
    assert set(df.arm) == {"moa_s1", *tree.arms} and set(df.split) == {"dev", "test"}
    for c in ("ci95_window_low", "ci95_window_high", "ci95_token_low", "ci95_token_high", "diff_vs_moa"):
        assert c in df.columns and df[df.arm != "moa_s1"][c].notna().all()
    assert not [c for c in df.columns if "p_" in c or "pval" in c]
    # moa_s1 is recomputed once, on dev, for the consistency check, and never on test
    n_dev = (T * 20) // T
    assert [c for c in calls if c[0] == "moa_s1"] == [("moa_s1", n_dev)]
    man = json.loads(res["manifest"].read_text())
    assert list(man["dev_consistency_check"]) == ["moa_s1"]
    assert man["dev_consistency_check"]["moa_s1"]["bit_identical"] is True
    assert man["reference"]["moa_s1"]["arms"] == list(tree.arms)
    assert set(df.reference) == {"moa_s1"}
    assert man["statistics"]["hypothesis_tests"].startswith("none")
    assert set(man["outputs"]["arrays"]) == {f"{a}_{s}_nll.npy" for a in tree.arms for s in ("dev", "test")}
    ref_row = df[(df.arm == "moa_s1") & (df.split == "test")].iloc[0]
    assert ref_row.source == "accepted Q-A native_nll.npy"


def test_eval_fails_on_missing_arm(tree, tmp_path):
    train_all(tree, tmp_path)
    (tree.runs / "comp_s1" / "final.pt").unlink()
    with pytest.raises(eval_qb.QBError, match="missing arm"):
        run_eval(tree, tmp_path)


def test_eval_subset_requires_reason(tree, tmp_path):
    train_all(tree, tmp_path)
    with pytest.raises(eval_qb.QBError, match="partial-reason"):
        run_eval(tree, tmp_path, arms=["la_s1", "swiglu_s1"])
    res = run_eval(tree, tmp_path, arms=["la_s1", "swiglu_s1"], partial_reason="compute stopped", splits=["dev"])
    assert json.loads(res["manifest"].read_text())["partial_reason"] == "compute stopped"


def test_eval_fails_when_arm_changed_after_postflight(tree, tmp_path):
    train_all(tree, tmp_path)
    save_model(tree.runs / "gain_s1" / "final.pt", "gain", seed=999, steps=qc.total_steps(base_cfg() | {
        "total_tokens": TOTAL_TOKENS}))
    with pytest.raises(eval_qb.QBError, match="changed since postflight"):
        run_eval(tree, tmp_path)


def test_eval_fails_on_wrong_arm_config(tree, tmp_path):
    train_all(tree, tmp_path)
    tree.expected = dict(tree.expected, lr=0.004)
    with pytest.raises(eval_qb.QBError, match="lr"):
        run_eval(tree, tmp_path)


def test_eval_fails_without_postflight_record(tree, tmp_path):
    train_all(tree, tmp_path)
    (tree.prov_dir / "la_s1.postflight.json").unlink()
    with pytest.raises(eval_qb.QBError, match="no postflight record"):
        run_eval(tree, tmp_path)


def test_eval_fails_on_reference_hash_mismatch(tree, tmp_path):
    train_all(tree, tmp_path)
    tree.ref_nll_sha256 = dict(tree.ref_nll_sha256, test="2" * 64)
    with pytest.raises(eval_qb.QBError, match="native_nll.npy sha256"):
        run_eval(tree, tmp_path)


def test_eval_fails_on_dirty_tree(tree, tmp_path):
    train_all(tree, tmp_path)
    (tree.root / "tracked.txt").write_text("changed\n")
    with pytest.raises(eval_qb.QBError, match="dirty"):
        run_eval(tree, tmp_path)


def test_eval_refuses_to_overwrite_outputs(tree, tmp_path):
    train_all(tree, tmp_path)
    out = tree.root / "results/qb/out.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("keep\n")
    with pytest.raises(eval_qb.QBError, match="overwrite"):
        run_eval(tree, tmp_path)
    assert out.read_text() == "keep\n"


def test_window_interval_wider_than_token_interval_under_within_window_correlation():
    rng = np.random.default_rng(0)
    diff = rng.normal(0, 1, (200, 1)) + rng.normal(0, 0.2, (200, 64))  # strong window effect
    iv = eval_qb.intervals(diff, B=2000, seed_window=0, seed_token=1)
    w = iv["ci95_window_high"] - iv["ci95_window_low"]
    t = iv["ci95_token_high"] - iv["ci95_token_low"]
    assert w > 3 * t
    iid = rng.normal(0, 1, (200, 64))
    iv = eval_qb.intervals(iid, B=2000, seed_window=0, seed_token=1)
    w = iv["ci95_window_high"] - iv["ci95_window_low"]
    t = iv["ci95_token_high"] - iv["ci95_token_low"]
    assert 0.7 < w / t < 1.4


# ============================================================================ real repository (read-only)
def test_resolution_matches_run_queue_for_moa_s1():
    entries = dict(qc.parse_queue(REPO / "configs/train/main_qa.queue"))
    got = qc.resolve_spec(REPO, "moa_s1", entries["moa_s1"])
    assert got == yaml.safe_load((REPO / "configs/train/resolved/moa_s1.yaml").read_text())


def test_real_qb_queue_resolves_to_moa_s1_settings():
    spec = qc.Spec()
    entries, f = qc.check_queue(spec)
    assert f == []
    for run_id, ov in entries:
        cfg = qc.resolve_spec(REPO, run_id, ov)
        assert qc.check_resolved(spec, run_id, cfg) == []
        assert qc.total_steps(cfg) == 1831


# ============================================================================ swiglu replication profile (D7)
@pytest.fixture
def rep_tree(tree):
    """The synthetic tree plus moa_s2/moa_s3 references and the replication queue, committed."""
    root = tree.root
    refs = {}
    for k in (2, 3):
        cfg = qc.resolve_spec(root, f"moa_s{k}", ["model.ffn=moa", "lr=0.002", f"total_tokens={TOTAL_TOKENS}",
                                                   f"seed={k}"])
        d = root / f"results/runs/moa_s{k}"
        save_model(d / "final.pt", "moa", seed=k, steps=qc.total_steps(cfg))
        (d / "manifest.json").write_text(json.dumps({"config": cfg, "git": {"sha": "ref", "dirty": False}}))
        refs[f"moa_s{k}"] = qc.sha256_file(d / "final.pt")
    q = root / qc.SWIGLU_REP_QUEUE
    q.write_text("# comment\n" + "".join(
        f"swiglu_s{k} | model.ffn=swiglu lr=0.002 total_tokens={TOTAL_TOKENS} seed={k}\n" for k in (2, 3)))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "rep")
    return qc.swiglu_rep_spec(root=root, frozen_json_sha256=tree.frozen_json_sha256, queue_sha256=qc.sha256_file(q),
                              expected={"lr": 0.002, "total_tokens": TOTAL_TOKENS},
                              ref_final_sha256=tree.ref_final_sha256, extra_ref_final_sha256=refs,
                              ref_nll_sha256=tree.ref_nll_sha256, window_len=T, min_free_gb=0.0,
                              source_globs=("src/**/*.py", qc.SWIGLU_REP_QUEUE))


def test_rep_preflight_passes_and_pairs_each_arm_with_its_moa_seed(rep_tree):
    rec, f = qb_launch.preflight(rep_tree)
    assert f == []
    assert list(rec["resolved"]) == ["swiglu_s2", "swiglu_s3"]
    assert [rec["resolved"][a]["seed"] for a in rec["resolved"]] == [2, 3]


def test_rep_preflight_fails_on_wrong_seed(rep_tree):
    q = rep_tree.root / rep_tree.queue_rel
    q.write_text(q.read_text().replace("seed=3", "seed=1"))
    rep_tree.queue_sha256 = qc.sha256_file(q)
    git(rep_tree.root, "commit", "-q", "-am", "x")
    _, f = qb_launch.preflight(rep_tree)
    assert any("swiglu_s3: seed 1 != 3" in x for x in f)
    assert any("swiglu_s3: seed 1 != moa_s3 3" in x for x in f)


def test_rep_preflight_fails_when_paired_moa_checkpoint_changed(rep_tree):
    rep_tree.extra_ref_final_sha256["moa_s3"] = "2" * 64
    _, f = qb_launch.preflight(rep_tree)
    assert any("moa_s3/final.pt" in x for x in f)


def test_rep_run_records_to_its_own_provenance_dir(rep_tree, tmp_path):
    assert qb_launch.run(rep_tree, ["test"], train_cmd=fake_cmd(tmp_path)) == 0
    assert rep_tree.prov_dir == rep_tree.root / "results/qb_swiglu_rep/provenance"
    for a in ("swiglu_s2", "swiglu_s3"):
        assert json.loads((rep_tree.prov_dir / f"{a}.postflight.json").read_text())["failures"] == []
        assert not (rep_tree.root / "results/qb/provenance" / f"{a}.postflight.json").exists()


def test_pilot_spec_unchanged_by_profile_fields():
    s = qc.Spec()
    assert s.arm_expected == {} and s.ref_for == {} and s.extra_ref_final_sha256 == {}
    assert s.prov_rel == "results/qb/provenance" and s.expected_for("swiglu_s1") == s.expected
    assert s.ref_run_for("swiglu_s1") == "moa_s1"


def test_real_rep_queue_resolves_to_paired_moa_settings():
    spec = qc.swiglu_rep_spec()
    entries, f = qc.check_queue(spec)
    assert f == []
    for run_id, ov in entries:
        cfg = qc.resolve_spec(REPO, run_id, ov)
        assert qc.check_resolved(spec, run_id, cfg) == []
        assert qc.total_steps(cfg) == 1831


# ============================================================================ evaluator: swiglu replication profile
def add_rep_references(rep_tree):
    """Accepted Q-A dev/test arrays for moa_s2 and moa_s3, as the Q-A harness leaves them; hashes into the spec."""
    from moa_causal.data.wikitext import load_split
    from moa_causal.evaluation.runner import all_windows

    root = rep_tree.root
    for k in (2, 3):
        rd = root / f"results/runs/moa_s{k}"
        rep_tree.extra_ref_nll_sha256[f"moa_s{k}"] = {}
        for s in ("dev", "test"):
            arr = eval_qb.per_token_nll(rd, all_windows(load_split(root / "data", s), T))
            qd = root / f"results/qa/moa_s{k}" / s
            qd.mkdir(parents=True)
            np.save(qd / "native_nll.npy", arr)
            rep_tree.extra_ref_nll_sha256[f"moa_s{k}"][s] = qc.sha256_file(qd / "native_nll.npy")
            (qd / "manifest.json").write_text(json.dumps({
                "git": {"sha": "qa", "dirty": False}, "config": {"split": s},
                "provenance": {"train": {"final_pt_sha256": rep_tree.extra_ref_final_sha256[f"moa_s{k}"]}}}))
    git(root, "add", "-A")
    git(root, "commit", "-q", "-m", "rep refs")
    return rep_tree


@pytest.fixture
def rep_eval_tree(rep_tree, tmp_path):
    spec = add_rep_references(rep_tree)
    train_all(spec, tmp_path)
    return spec


def run_rep_eval(spec, name="rep", **kw):
    args = dict(splits=["dev"], arms=list(spec.arms), partial_reason=None, B=200, threads=1)
    args.update(kw)
    return eval_qb.evaluate(spec, args["splits"], args["arms"], args["partial_reason"],
                            spec.root / "results/qb_swiglu_rep" / name, args["B"], args["threads"])


def test_rep_eval_pairs_each_arm_with_its_own_moa_seed(rep_eval_tree, monkeypatch):
    spec = rep_eval_tree
    calls = []
    real = eval_qb.per_token_nll
    monkeypatch.setattr(eval_qb, "per_token_nll", lambda d, w, bs=32: calls.append((Path(d).name, w.shape[0]))
                        or real(d, w, bs))
    res = run_rep_eval(spec, splits=["dev", "test"])
    import pandas as pd

    df = pd.read_csv(res["csv"])
    arm_rows = df[df.source == "computed"].set_index(["arm", "split"])
    for k in (2, 3):
        for s in ("dev", "test"):
            row = arm_rows.loc[(f"swiglu_s{k}", s)]
            assert row.reference == f"moa_s{k}"
            ref = np.load(spec.root / f"results/qa/moa_s{k}/{s}/native_nll.npy").astype(np.float64)
            x = np.load(spec.root / f"results/qb_swiglu_rep/rep_arrays/swiglu_s{k}_{s}_nll.npy").astype(np.float64)
            assert row.diff_vs_moa == pytest.approx((x - ref).mean(), abs=1e-12)
    assert set(df[df.source != "computed"].arm) == {"moa_s2", "moa_s3"}  # moa_s1 is not a reference here
    # each paired reference is recomputed once, on dev only; moa_s1 is never touched
    n_dev = (T * 20) // T
    assert sorted(c for c in calls if c[0].startswith("moa")) == [("moa_s2", n_dev), ("moa_s3", n_dev)]
    man = json.loads(res["manifest"].read_text())
    assert set(man["dev_consistency_check"]) == {"moa_s2", "moa_s3"}
    assert all(v["bit_identical"] for v in man["dev_consistency_check"].values())
    assert man["reference"]["moa_s2"]["arms"] == ["swiglu_s2"] and man["reference"]["moa_s3"]["arms"] == ["swiglu_s3"]
    assert man["reference"]["moa_s3"]["final_pt_sha256"] == spec.extra_ref_final_sha256["moa_s3"]


def test_rep_eval_dev_only_opens_no_test_reference(rep_eval_tree):
    res = run_rep_eval(rep_eval_tree, splits=["dev"])
    man = json.loads(res["manifest"].read_text())
    assert all(list(v["per_split"]) == ["dev"] for v in man["reference"].values())
    assert set(man["outputs"]["arrays"]) == {"swiglu_s2_dev_nll.npy", "swiglu_s3_dev_nll.npy"}


def test_rep_eval_fails_on_paired_reference_hash_mismatch(rep_eval_tree):
    rep_eval_tree.extra_ref_nll_sha256["moa_s3"]["dev"] = "3" * 64
    with pytest.raises(eval_qb.QBError, match="reference moa_s3 dev: native_nll.npy sha256"):
        run_rep_eval(rep_eval_tree)
    assert not (rep_eval_tree.root / "results/qb_swiglu_rep/rep.csv").exists()


def test_rep_eval_fails_when_paired_reference_not_reproduced(rep_eval_tree):
    spec = rep_eval_tree
    p = spec.root / "results/qa/moa_s3/dev/native_nll.npy"
    arr = np.load(p)
    arr[0, 0] += 0.01
    np.save(p, arr)
    spec.extra_ref_nll_sha256["moa_s3"]["dev"] = qc.sha256_file(p)
    git(spec.root, "commit", "-q", "-am", "perturbed")
    with pytest.raises(eval_qb.QBError, match="dev consistency check failed for moa_s3"):
        run_rep_eval(spec)


def test_rep_eval_fails_on_undeclared_reference(rep_eval_tree):
    rep_eval_tree.ref_for = dict(rep_eval_tree.ref_for, swiglu_s3="moa_s9")
    with pytest.raises(eval_qb.QBError, match="moa_s9"):
        run_rep_eval(rep_eval_tree)


def test_rep_eval_fails_when_paired_moa_checkpoint_changed(rep_eval_tree):
    rep_eval_tree.extra_ref_final_sha256["moa_s2"] = "4" * 64
    with pytest.raises(eval_qb.QBError, match="moa_s2"):
        run_rep_eval(rep_eval_tree)


def test_eval_main_profiles_select_spec_and_output(monkeypatch):
    seen = {}

    def fake_evaluate(spec, splits, arms, partial_reason, out_stem, B, threads, **kw):
        seen.update(spec=spec, splits=splits, arms=arms, out=out_stem)
        return {"rows": []}

    monkeypatch.setattr(eval_qb, "evaluate", fake_evaluate)
    assert eval_qb.main(["--profile", "swiglu_rep", "--splits", "dev"]) == 0
    assert seen["arms"] == ["swiglu_s2", "swiglu_s3"] and seen["splits"] == ["dev"]
    assert seen["out"] == eval_qb.ROOT / "results/qb_swiglu_rep/rep_losses"
    assert seen["spec"].ref_run_for("swiglu_s3") == "moa_s3"
    assert eval_qb.main(["--splits", "dev"]) == 0
    assert seen["arms"] == list(qc.QB_ARMS) and seen["out"] == eval_qb.ROOT / "results/qb/pilot_losses"
    assert seen["spec"].ref_run_for("swiglu_s1") == "moa_s1"


def test_real_rep_spec_reference_hashes_match_protocol_and_files():
    """Read-only: the declared moa_s2/moa_s3 reference hashes are the ones committed in the protocol."""
    spec = qc.swiglu_rep_spec()
    protocol = (REPO / "results/qb_swiglu_rep/PROTOCOL.md").read_text(encoding="utf-8")
    for run in ("moa_s2", "moa_s3"):
        for s in ("dev", "test"):
            h = spec.ref_nll_sha256_for(run)[s]
            assert h in protocol
            p = REPO / f"results/qa/{run}/{s}/native_nll.npy"
            if p.exists():  # the arrays are not in git; check them when present
                assert qc.sha256_file(p) == h
    assert spec.ref_final_sha256_for("moa_s1") == qc.Spec().ref_final_sha256
    assert spec.ref_final_sha256_for("moa_s9") is None and spec.ref_nll_sha256_for("moa_s9") == {}
