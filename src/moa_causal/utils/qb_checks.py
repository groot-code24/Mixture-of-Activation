"""Q-B provenance checks, shared by `scripts/qb_launch.py` (training) and `scripts/eval_qb.py` (evaluation).

Background:
- Required fields: master execution prompt §2.4.
- Gaps these checks close: `results/stage7_QB_preexecution_checklist.md` items C4, C7 and C8.

Every check returns a list of failure strings. Callers stop on any failure.

Nothing in this module modifies a file it checks. Writing goes only through `write_once`, which refuses to replace an
existing file.

All expected values sit in one `Spec`, so the tests can run the same checks on a synthetic tree. The defaults are the
real, audited values from `results/stage7_repository_finalization_audit.md`.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import math
import os
import platform
import shutil
import subprocess
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[3]

# The Q-B arms in plan §4 order, mapped to the FFN type each must train.
QB_ARMS = {"la_s1": "la", "swiglu_s1": "swiglu", "gain_s1": "gain", "comp_s1": "comp"}

SOURCE_GLOBS = (
    "src/moa_causal/**/*.py",
    "scripts/train.py",
    "scripts/run_queue.py",
    "scripts/keep_awake.py",
    "scripts/qb_launch.py",
    "scripts/eval_qb.py",
    "configs/train/base.yaml",
    "configs/train/pilot_qb.queue",
    "pyproject.toml",
    "requirements.lock.txt",
)


@dataclass
class Spec:
    root: Path = REPO_ROOT
    frozen_json_sha256: str = "b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b"
    queue_rel: str = "configs/train/pilot_qb.queue"
    queue_sha256: str = "eabcc70453aee6a181bbdf806776a2b74cfb88a5d8bb7c02c5acbb2dd0407f31"
    arms: dict = field(default_factory=lambda: dict(QB_ARMS))
    expected: dict = field(default_factory=lambda: {"lr": 0.002, "total_tokens": 30_000_000, "seed": 1})
    ref_run: str = "moa_s1"
    ref_final_sha256: str = "40cb6c46abc627a40253547de7cbc34c7660256569ba015b93611a2c2505537c"
    ref_nll_sha256: dict = field(default_factory=lambda: {
        "dev": "c7d265fd3029bc320bec85ee7068f56a69d33e98ba6502f2650f38eb7444cf2f",
        "test": "23f6dabf7a240049423e9355d5e448ffac345df619df2f051755932052ae436c",
    })
    window_len: int = 256
    min_free_gb: float = 2.0
    source_globs: tuple = SOURCE_GLOBS
    # Per-arm additions, used by the swiglu replication profile (prereg/deviations.md D7). Empty for the pilot.
    arm_expected: dict = field(default_factory=dict)  # arm -> extra expected values, e.g. {"seed": 2}
    ref_for: dict = field(default_factory=dict)  # arm -> run whose config it must equal (default ref_run)
    extra_ref_final_sha256: dict = field(default_factory=dict)  # further reference runs that must be unchanged
    extra_ref_nll_sha256: dict = field(default_factory=dict)  # run -> {split: sha256} of its accepted Q-A native_nll
    prov_rel: str = "results/qb/provenance"

    def expected_for(self, run_id: str) -> dict:
        return {**self.expected, **self.arm_expected.get(run_id, {})}

    def ref_run_for(self, run_id: str) -> str:
        return self.ref_for.get(run_id, self.ref_run)

    def ref_final_sha256_for(self, ref_run: str):
        """Expected final.pt hash of a reference run; None if the run is not a declared reference."""
        return self.ref_final_sha256 if ref_run == self.ref_run else self.extra_ref_final_sha256.get(ref_run)

    def ref_nll_sha256_for(self, ref_run: str) -> dict:
        """Expected {split: sha256} of a reference run's accepted Q-A native_nll.npy ({} if undeclared)."""
        return self.ref_nll_sha256 if ref_run == self.ref_run else self.extra_ref_nll_sha256.get(ref_run, {})

    @property
    def runs(self) -> Path:
        return self.root / "results" / "runs"

    @property
    def prov_dir(self) -> Path:
        return self.root / self.prov_rel

    @property
    def data_dir(self) -> Path:
        return self.root / "data" / "processed" / "wikitext103"


SWIGLU_REP_QUEUE = "configs/train/swiglu_rep.queue"


def swiglu_rep_spec(**kw) -> Spec:
    """Post-hoc exploratory swiglu seed replication (prereg/deviations.md D7; results/qb_swiglu_rep/PROTOCOL.md).

    swiglu_s<k> must equal moa_s<k> in every setting except model.ffn, so each new arm pairs with an existing moa
    seed. moa_s1, moa_s2 and moa_s3 final.pt must all be unchanged. Records go to a separate provenance directory.
    """
    base = dict(
        queue_rel=SWIGLU_REP_QUEUE,
        queue_sha256="a166fd2f209fa4bae7a0cfb8defbfd2d68a3fd965bc56ee3ec94a01bf91c0f8c",
        arms={"swiglu_s2": "swiglu", "swiglu_s3": "swiglu"},
        expected={"lr": 0.002, "total_tokens": 30_000_000},
        arm_expected={"swiglu_s2": {"seed": 2}, "swiglu_s3": {"seed": 3}},
        ref_for={"swiglu_s2": "moa_s2", "swiglu_s3": "moa_s3"},
        extra_ref_final_sha256={
            "moa_s2": "f7c93c04cf1e08b29a6efa198df9d2e87c5c38c5d85819b9506a3d44765687bd",
            "moa_s3": "b3567ef7d6d4802cca5d6ddfe31ae7d46cbb07f7a42eae2ae8d7f9d6aabdc305",
        },
        # accepted Q-A native per-token NLL of each paired reference (results/qb_swiglu_rep/PROTOCOL.md table)
        extra_ref_nll_sha256={
            "moa_s2": {"dev": "1e6027f1bf92f824ab49af37734f638b0cd4dcf899ca9934df6a8170f70bb376",
                       "test": "5a104c335da86157cd045071c590212771cb0d3f783142e9be54246665ab2097"},
            "moa_s3": {"dev": "2be5f6b7a5e7e64241f347569be47ceef82d765001dce7ca48d6243b6001c02a",
                       "test": "3680a84b1890860dc4d73c425e34a855ec144ba948e34d32d03c39acbf5aabec"},
        },
        prov_rel="results/qb_swiglu_rep/provenance",
        source_globs=SOURCE_GLOBS + (SWIGLU_REP_QUEUE,),
    )
    base.update(kw)
    return Spec(**base)


# ----------------------------------------------------------------------------------------------- basics
from ..evaluation.provenance import sha256_file  # noqa: E402  (the Q-A harness's hash function)


def now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def write_once(path: Path, obj) -> str:
    """Write JSON to a new file and return its SHA-256. Refuses to replace an existing file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(obj, indent=2, sort_keys=False, default=str).encode()
    with open(path, "xb") as f:  # "x": fail if it exists
        f.write(data)
    return hashlib.sha256(data).hexdigest()


def git_state(root: Path) -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=root, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    status = run("status", "--porcelain", "--untracked-files=no")
    return {"sha": run("rev-parse", "HEAD"), "dirty": None if status is None else bool(status), "status": status}


def check_git(gs: dict, expect_sha: str | None = None) -> list[str]:
    f = []
    if not gs.get("sha"):
        f.append("git: HEAD could not be read")
    if gs.get("dirty") is None:
        f.append("git: status could not be read")
    elif gs["dirty"]:
        f.append(f"git: tracked tree is dirty: {gs.get('status')!r}")
    if expect_sha and gs.get("sha") != expect_sha:
        f.append(f"git: HEAD {gs.get('sha')} differs from launch HEAD {expect_sha}")
    return f


def env_record() -> dict:
    import torch

    from .manifest import versions

    return {"versions": versions(), "python_executable": sys.executable, "platform": platform.platform(),
            "processor": platform.processor(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads()}


def free_gb(root: Path) -> float:
    return shutil.disk_usage(root).free / 2**30


def source_hashes(spec: Spec) -> dict:
    out = {}
    for g in spec.source_globs:
        for p in sorted(spec.root.glob(g)):
            if p.is_file() and "__pycache__" not in p.parts:
                out[p.relative_to(spec.root).as_posix()] = sha256_file(p)
    return out


# ----------------------------------------------------------------------------------------------- frozen inputs
def check_frozen(spec: Spec, splits=("train", "calibration", "dev", "test")) -> tuple[dict, list[str]]:
    f, rec = [], {}
    fz_path = spec.root / "prereg" / "FROZEN.json"
    if not fz_path.exists():
        return rec, ["frozen: prereg/FROZEN.json missing"]
    rec["FROZEN.json"] = sha256_file(fz_path)
    if rec["FROZEN.json"] != spec.frozen_json_sha256:
        f.append(f"frozen: FROZEN.json sha256 {rec['FROZEN.json']} != {spec.frozen_json_sha256}")
    fz = json.loads(fz_path.read_text())
    plan = spec.root / "prereg" / "analysis_plan.md"
    rec["analysis_plan.md"] = sha256_file(plan) if plan.exists() else None
    if rec["analysis_plan.md"] != fz.get("analysis_plan_sha256"):
        f.append("frozen: analysis_plan.md hash does not match FROZEN.json")
    tok = spec.data_dir / "bpe8192.json"
    rec["tokenizer"] = sha256_file(tok) if tok.exists() else None
    if rec["tokenizer"] != fz.get("tokenizer_sha256"):
        f.append("frozen: tokenizer hash does not match FROZEN.json")
    for s in splits:
        p = spec.data_dir / f"{s}.u16"
        rec[f"split_{s}"] = sha256_file(p) if p.exists() else None
        if rec[f"split_{s}"] != fz.get("splits", {}).get(s, {}).get("sha256"):
            f.append(f"frozen: split {s} hash does not match FROZEN.json")
    return rec, f


def frozen_data_hashes(spec: Spec) -> dict:
    fz = json.loads((spec.root / "prereg" / "FROZEN.json").read_text())
    return {"tokenizer_sha256": fz["tokenizer_sha256"], "splits": {k: v["sha256"] for k, v in fz["splits"].items()}}


def check_manifest_data(man: dict, spec: Spec, who: str) -> list[str]:
    """The data hashes a training manifest recorded must equal FROZEN.json."""
    want = frozen_data_hashes(spec)
    d = man.get("data") or {}
    f = []
    if d.get("tokenizer_sha256") != want["tokenizer_sha256"]:
        f.append(f"{who}: manifest tokenizer hash differs from FROZEN.json")
    for s, h in want["splits"].items():
        if (d.get("splits") or {}).get(s) != h:
            f.append(f"{who}: manifest split {s} hash differs from FROZEN.json")
    return f


# ----------------------------------------------------------------------------------------------- queue and configs
def parse_queue(path: Path):
    """Same parsing as scripts/run_queue.py: `run_id | key=value ...`, '#' comments."""
    out = []
    for line in path.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        run_id, ov = (s.strip() for s in line.split("|", 1))
        out.append((run_id, ov.split()))
    return out


def resolve_spec(root: Path, run_id: str, overrides: list[str]) -> dict:
    """Same resolution as scripts/run_queue.py `resolve`, without writing a file."""
    spec = yaml.safe_load((root / "configs/train/base.yaml").read_text())
    spec["run_id"] = run_id
    for kv in overrides:
        k, v = kv.split("=", 1)
        tgt = spec
        *path, leaf = k.split(".")
        for p in path:
            tgt = tgt[p]
        tgt[leaf] = yaml.safe_load(v)
    return spec


def resolved_yaml_text(spec_dict: dict) -> str:
    return yaml.safe_dump(spec_dict, sort_keys=False)


def total_steps(cfg: dict) -> int:
    return max(1, cfg["total_tokens"] // (cfg["micro_batch"] * cfg["grad_accum"] * cfg["seq_len"]))


def check_queue(spec: Spec) -> tuple[list, list[str]]:
    q = spec.root / spec.queue_rel
    if not q.exists():
        return [], [f"queue: {spec.queue_rel} missing"]
    f = []
    h = sha256_file(q)
    if h != spec.queue_sha256:
        f.append(f"queue: sha256 {h} != {spec.queue_sha256}")
    entries = parse_queue(q)
    ids = [r for r, _ in entries]
    if ids != list(spec.arms):
        f.append(f"queue: arms/order {ids} != {list(spec.arms)}")
    return entries, f


def check_resolved(spec: Spec, run_id: str, cfg: dict) -> list[str]:
    """Resolved arm config: ffn as expected, plan values, and every other setting equal to the moa reference."""
    f = []
    want_ffn = spec.arms.get(run_id)
    if want_ffn is None:
        return [f"config {run_id}: not a Q-B arm"]
    if cfg.get("model", {}).get("ffn") != want_ffn:
        f.append(f"config {run_id}: model.ffn {cfg.get('model', {}).get('ffn')} != {want_ffn}")
    for k, v in spec.expected_for(run_id).items():
        if cfg.get(k) != v:
            f.append(f"config {run_id}: {k} {cfg.get(k)!r} != {v!r}")
    ref_run = spec.ref_run_for(run_id)
    ref_man = spec.runs / ref_run / "manifest.json"
    if not ref_man.exists():
        return f + [f"config {run_id}: reference manifest {ref_run} missing"]
    ref = json.loads(ref_man.read_text())["config"]
    for k, v in cfg.items():
        if k == "run_id":
            continue
        if k == "model":
            for mk, mv in v.items():
                if mk != "ffn" and ref.get("model", {}).get(mk) != mv:
                    f.append(f"config {run_id}: model.{mk} {mv!r} != {ref_run} {ref.get('model', {}).get(mk)!r}")
        elif ref.get(k) != v:
            f.append(f"config {run_id}: {k} {v!r} != {ref_run} {ref.get(k)!r}")
    return f


def check_reference_untouched(spec: Spec) -> list[str]:
    f = []
    for run, want in {spec.ref_run: spec.ref_final_sha256, **spec.extra_ref_final_sha256}.items():
        p = spec.runs / run / "final.pt"
        if not p.exists():
            f.append(f"reference: {run}/final.pt missing")
            continue
        h = sha256_file(p)
        if h != want:
            f.append(f"reference: {run}/final.pt sha256 {h} != {want}")
    return f


# ----------------------------------------------------------------------------------------------- run directories
def run_state(spec: Spec, run_id: str, launch_sha: str | None) -> tuple[str, list[str]]:
    """'absent', 'done' or 'partial'. A partial run may only be resumed if it began at the launch HEAD, clean."""
    d = spec.runs / run_id
    if not d.exists():
        return "absent", []
    if (d / "DONE").exists():
        return "done", []
    man = d / "manifest.json"
    if not man.exists():
        return "partial", [f"run {run_id}: directory exists without manifest.json; inspect before resuming"]
    m = json.loads(man.read_text())
    f = []
    if m.get("git", {}).get("dirty") is not False:
        f.append(f"run {run_id}: partial run was started from a dirty tree")
    if launch_sha and m.get("git", {}).get("sha") != launch_sha:
        f.append(f"run {run_id}: partial run started at {m.get('git', {}).get('sha')}, not launch HEAD {launch_sha}")
    return "partial", f


def _last_train_record(log: Path) -> dict | None:
    last = None
    for line in log.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            if "event" not in r:
                last = r
    return last


def postflight(spec: Spec, run_id: str, cfg: dict, launch_sha: str) -> tuple[dict, list[str]]:
    """Verify a finished arm and return its record (hashes of everything it produced)."""
    import torch

    d = spec.runs / run_id
    f, rec = [], {"run_id": run_id, "checked_at": now(), "launch_sha": launch_sha}
    steps = total_steps(cfg)
    rec["expected_steps"] = steps
    for name in ("DONE", "final.pt", "manifest.json", "train_log.jsonl", "checkpoint.pt"):
        p = d / name
        rec[f"{name}_sha256"] = sha256_file(p) if p.exists() else None
        if not p.exists():
            f.append(f"postflight {run_id}: {name} missing")
    if f:
        return rec, f
    done = json.loads((d / "DONE").read_text())
    if done.get("step") != steps:
        f.append(f"postflight {run_id}: DONE step {done.get('step')} != {steps}")
    if not (isinstance(done.get("final_dev_loss"), float) and math.isfinite(done["final_dev_loss"])):
        f.append(f"postflight {run_id}: DONE final_dev_loss not finite")
    ck = torch.load(d / "final.pt", weights_only=False, map_location="cpu")
    if ck.get("step") != steps:
        f.append(f"postflight {run_id}: final.pt step {ck.get('step')} != {steps}")
    if ck.get("model_config", {}).get("ffn") != spec.arms.get(run_id):
        f.append(f"postflight {run_id}: final.pt ffn {ck.get('model_config', {}).get('ffn')} != {spec.arms.get(run_id)}")
    man = json.loads((d / "manifest.json").read_text())
    g = man.get("git", {})
    if g.get("dirty") is not False:
        f.append(f"postflight {run_id}: manifest git.dirty is {g.get('dirty')!r}")
    if g.get("sha") != launch_sha:
        f.append(f"postflight {run_id}: manifest git.sha {g.get('sha')} != launch HEAD {launch_sha}")
    for k, v in cfg.items():
        mv = man.get("config", {}).get(k)
        if k == "model":
            mv = {mk: man.get("config", {}).get("model", {}).get(mk) for mk in v}
        if mv != v:
            f.append(f"postflight {run_id}: manifest config {k} {mv!r} != resolved {v!r}")
    if man.get("total_steps") != steps:
        f.append(f"postflight {run_id}: manifest total_steps {man.get('total_steps')} != {steps}")
    f += check_manifest_data(man, spec, f"postflight {run_id}")
    last = _last_train_record(d / "train_log.jsonl")
    if not last or last.get("step") != steps:
        f.append(f"postflight {run_id}: train_log last step {None if not last else last.get('step')} != {steps}")
    elif not math.isfinite(last.get("dev_loss", float("nan"))):
        f.append(f"postflight {run_id}: train_log final dev_loss missing or not finite")
    rec["final_dev_loss_trainer_128_windows"] = done.get("final_dev_loss")
    rec["n_params"] = man.get("n_params")
    rec["failures"] = f
    return rec, f


# ----------------------------------------------------------------------------------------------- evaluation
def verify_arm_for_eval(spec: Spec, run_id: str) -> tuple[dict, list[str]]:
    """An arm may be evaluated only if it has a passing postflight record and is unchanged since."""
    rec_path = spec.prov_dir / f"{run_id}.postflight.json"
    d = spec.runs / run_id
    if not (d / "final.pt").exists():
        return {}, [f"eval: arm {run_id} has no final.pt (missing arm)"]
    if not rec_path.exists():
        return {}, [f"eval: arm {run_id} has no postflight record {rec_path.name}"]
    rec = json.loads(rec_path.read_text())
    f = []
    if rec.get("failures"):
        f.append(f"eval: arm {run_id} postflight recorded failures {rec['failures']}")
    for name in ("final.pt", "manifest.json", "DONE"):
        h = sha256_file(d / name) if (d / name).exists() else None
        if h != rec.get(f"{name}_sha256"):
            f.append(f"eval: arm {run_id} {name} changed since postflight ({h} != {rec.get(f'{name}_sha256')})")
    man = json.loads((d / "manifest.json").read_text())
    if man.get("git", {}).get("dirty") is not False:
        f.append(f"eval: arm {run_id} manifest is dirty")
    c = man.get("config", {})
    if c.get("model", {}).get("ffn") != spec.arms.get(run_id):
        f.append(f"eval: arm {run_id} ffn {c.get('model', {}).get('ffn')} != {spec.arms.get(run_id)}")
    for k, v in spec.expected_for(run_id).items():
        if c.get(k) != v:
            f.append(f"eval: arm {run_id} {k} {c.get(k)!r} != {v!r}")
    f += check_manifest_data(man, spec, f"eval {run_id}")
    return {"postflight_record_sha256": sha256_file(rec_path), "final_pt_sha256": rec.get("final.pt_sha256"),
            "train_git_sha": man.get("git", {}).get("sha"), "launch_sha": rec.get("launch_sha")}, f


def verify_reference(spec: Spec, split: str, n_windows: int, ref_run: str | None = None):
    """The accepted Q-A native per-token NLL of a reference run, checked by hash, shape and Q-A manifest.

    ``ref_run`` defaults to ``spec.ref_run`` (moa_s1, the pilot). Any other reference must be declared in
    ``spec.extra_ref_final_sha256`` and ``spec.extra_ref_nll_sha256``.
    """
    import numpy as np

    run = ref_run or spec.ref_run
    tag = f"reference {run} {split}"
    want_final, want_nll = spec.ref_final_sha256_for(run), spec.ref_nll_sha256_for(run).get(split)
    if want_final is None or want_nll is None:
        return None, {}, [f"{tag}: not a declared reference (final.pt or native_nll {split} hash missing from spec)"]
    f = []
    f += check_reference_untouched(spec)
    qd = spec.root / "results" / "qa" / run / split
    arr_p, man_p = qd / "native_nll.npy", qd / "manifest.json"
    if not arr_p.exists() or not man_p.exists():
        return None, {}, f + [f"{tag}: {arr_p.name} or manifest.json missing"]
    h = sha256_file(arr_p)
    if h != want_nll:
        f.append(f"{tag}: native_nll.npy sha256 {h} != {want_nll}")
    man = json.loads(man_p.read_text())
    prov = man.get("provenance", {})
    if prov.get("train", {}).get("final_pt_sha256") != want_final:
        f.append(f"{tag}: Q-A manifest final_pt_sha256 differs from {run} final.pt")
    if man.get("git", {}).get("dirty") is not False:
        f.append(f"{tag}: Q-A manifest git.dirty is {man.get('git', {}).get('dirty')!r}")
    if man.get("config", {}).get("split") != split:
        f.append(f"{tag}: Q-A manifest split is {man.get('config', {}).get('split')!r}")
    arr = np.load(arr_p)
    if arr.shape != (n_windows, spec.window_len):
        f.append(f"{tag}: shape {arr.shape} != {(n_windows, spec.window_len)}")
    return arr, {"native_nll_sha256": h, "qa_manifest_sha256": sha256_file(man_p),
                 "qa_git_sha": man.get("git", {}).get("sha")}, f
