"""Q-B training launcher with provenance pre-flight and post-flight checks.

    python scripts/qb_launch.py preflight          # every check; writes nothing; exit 1 on any failure
    python scripts/qb_launch.py run                # pre-flight, then train la_s1, swiglu_s1, gain_s1, comp_s1 in order
    python scripts/qb_launch.py postflight ARM     # re-verify a finished arm (read-only)
    python scripts/qb_launch.py --profile swiglu_rep run   # swiglu_s2, swiglu_s3 (prereg/deviations.md D7)

Profiles: `pilot` (default) is the Q-B pilot exactly as run at `8410bfe`. `swiglu_rep` is the post-hoc exploratory
swiglu seed replication: each swiglu_s<k> must equal moa_s<k> except `model.ffn`; records go to
`results/qb_swiglu_rep/provenance/` (see `qb_checks.swiglu_rep_spec`).

Why this exists:
- Master execution prompt §2.4 lists the provenance fields every new experiment must record.
- Checklist item C4 in `results/stage7_QB_preexecution_checklist.md` records which ones the trainer lacks: the
  command, the start and end times, the exit status, the output hashes and the source hashes. The trainer also
  records a dirty tree instead of refusing it.
- `trainer.py` is deliberately left unchanged, so the Q-B arms train with exactly the code that trained moa_s1.

What `run` does:
- **Before the first arm:**
  - tracked tree clean;
  - FROZEN.json, plan, tokenizer and the four splits match;
  - queue hash and order as frozen;
  - moa_s1 `final.pt` unchanged;
  - disk space sufficient.
  It records HEAD (the launch HEAD), every source file's hash and the environment.
- **Before each arm:**
  - tree still clean and HEAD equal to the launch HEAD;
  - source hashes unchanged;
  - resolved config equal to moa_s1's in every setting except `model.ffn`;
  - lr, tokens and seed as the plan says;
  - a partial run only if it began at the launch HEAD from a clean tree.
- **Each arm:** `scripts/train.py configs/train/resolved/<arm>.yaml` runs in its own process, as `run_queue.py` does.
  Output goes to a per-attempt log. The command, process ID, start, end and exit status are recorded.
- **After each arm:**
  - DONE and the step count;
  - the `final.pt` step and FFN type;
  - the manifest: clean, launch HEAD, config, FROZEN data hashes;
  - the final train-log record;
  - hashes of every output.
  Any failure stops the queue; later arms are not started.

Records go to `results/qb/provenance/`, and each is written once, never overwritten:
- `launch_<ts>.json` and `launch_<ts>.end.json`;
- `<arm>.attempt<k>.start.json` and `<arm>.attempt<k>.end.json`;
- `<arm>.postflight.json`;
- `logs/<arm>.attempt<k>.log`.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from moa_causal.utils import qb_checks as qc  # noqa: E402


def preflight(spec: qc.Spec) -> tuple[dict, list[str]]:
    rec, f = {"at": qc.now()}, []
    rec["git"] = qc.git_state(spec.root)
    f += qc.check_git(rec["git"])
    rec["frozen"], ff = qc.check_frozen(spec)
    f += ff
    entries, ff = qc.check_queue(spec)
    f += ff
    rec["queue"] = {"path": spec.queue_rel, "sha256": qc.sha256_file(spec.root / spec.queue_rel)
                    if (spec.root / spec.queue_rel).exists() else None, "entries": entries}
    rec["resolved"] = {}
    for run_id, ov in entries:
        cfg = qc.resolve_spec(spec.root, run_id, ov)
        rec["resolved"][run_id] = cfg
        f += qc.check_resolved(spec, run_id, cfg)
        state, ff = qc.run_state(spec, run_id, rec["git"].get("sha"))
        rec.setdefault("run_states", {})[run_id] = state
        f += ff
    f += qc.check_reference_untouched(spec)
    rec["free_gb"] = round(qc.free_gb(spec.root), 2)
    if rec["free_gb"] < spec.min_free_gb:
        f.append(f"disk: {rec['free_gb']} GB free < {spec.min_free_gb} GB")
    rec["sources"] = qc.source_hashes(spec)
    rec["env"] = qc.env_record()
    rec["failures"] = f
    return rec, f


def _write_resolved(spec: qc.Spec, run_id: str, cfg: dict) -> tuple[Path, list[str]]:
    p = spec.root / "configs/train/resolved" / f"{run_id}.yaml"
    text = qc.resolved_yaml_text(cfg)
    if p.exists():
        return p, ([] if p.read_text() == text else [f"resolved config {p.name} exists with different content"])
    p.parent.mkdir(parents=True, exist_ok=True)
    with open(p, "x", newline="\n") as fh:
        fh.write(text)
    return p, []


def _next_attempt(spec: qc.Spec, run_id: str) -> int:
    k = 1
    while (spec.prov_dir / f"{run_id}.attempt{k}.start.json").exists():
        k += 1
    return k


def _stop(msg_list, end_path, launch_rec_extra):
    for m in msg_list:
        print("STOP:", m, flush=True)
    qc.write_once(end_path, {"at": qc.now(), "status": "stopped", "failures": msg_list, **launch_rec_extra})
    return 1


def run(spec: qc.Spec, argv: list[str], train_cmd=None) -> int:
    """Train every arm in queue order. `train_cmd` is only overridden by the tests."""
    ts = time.strftime("%Y%m%dT%H%M%S") + f"_{time.time_ns() % 1_000_000_000:09d}"
    start_path = spec.prov_dir / f"launch_{ts}.json"
    end_path = spec.prov_dir / f"launch_{ts}.end.json"
    pre, f = preflight(spec)
    qc.write_once(start_path, {"command": argv, "cwd": str(spec.root), "preflight": pre})
    if f:
        return _stop(f, end_path, {})
    launch_sha, launch_src = pre["git"]["sha"], pre["sources"]
    done_arms = []
    for run_id, _ in pre["queue"]["entries"]:
        cfg = pre["resolved"][run_id]
        state, f = qc.run_state(spec, run_id, launch_sha)
        if f:
            return _stop(f, end_path, {"completed": done_arms})
        pf_path = spec.prov_dir / f"{run_id}.postflight.json"
        if state == "done":
            rec, f = qc.postflight(spec, run_id, cfg, launch_sha)
            if f:
                return _stop(f, end_path, {"completed": done_arms})
            if pf_path.exists():
                old = json.loads(pf_path.read_text())
                if old.get("final.pt_sha256") != rec["final.pt_sha256"]:
                    return _stop([f"{run_id}: final.pt differs from its postflight record"], end_path,
                                 {"completed": done_arms})
            else:
                qc.write_once(pf_path, rec)
            print(f"skip {run_id} (done, verified)", flush=True)
            done_arms.append(run_id)
            continue
        # per-arm gate
        g = qc.git_state(spec.root)
        f = qc.check_git(g, launch_sha)
        if qc.source_hashes(spec) != launch_src:
            f.append("sources changed since launch")
        _, ff = qc.check_frozen(spec)
        f += ff + qc.check_reference_untouched(spec)
        if qc.free_gb(spec.root) < spec.min_free_gb:
            f.append("disk space below minimum")
        resolved_path, ff = _write_resolved(spec, run_id, cfg)
        f += ff
        if f:
            return _stop(f, end_path, {"completed": done_arms})
        k = _next_attempt(spec, run_id)
        log_path = spec.prov_dir / "logs" / f"{run_id}.attempt{k}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        cmd = train_cmd(resolved_path) if train_cmd else [sys.executable, str(spec.root / "scripts/train.py"),
                                                           str(resolved_path)]
        start_rec = {"run_id": run_id, "attempt": k, "command": cmd, "cwd": str(spec.root), "start": qc.now(),
                     "git": g, "state_before": state, "resolved_config_path": str(resolved_path),
                     "resolved_config_sha256": qc.sha256_file(resolved_path), "log": str(log_path),
                     "expected_steps": qc.total_steps(cfg)}
        qc.write_once(spec.prov_dir / f"{run_id}.attempt{k}.start.json", start_rec)
        print(f"start {run_id} attempt {k}", flush=True)
        t0 = time.time()
        with open(log_path, "xb") as lf:
            proc = subprocess.Popen(cmd, cwd=spec.root, stdout=lf, stderr=subprocess.STDOUT)
            rc = proc.wait()
        g_after = qc.git_state(spec.root)
        f = qc.check_git(g_after, launch_sha)
        if qc.source_hashes(spec) != launch_src:
            f.append("sources changed during training")
        qc.write_once(spec.prov_dir / f"{run_id}.attempt{k}.end.json",
                      {"run_id": run_id, "attempt": k, "pid": proc.pid, "end": qc.now(), "exit_status": rc,
                       "minutes": round((time.time() - t0) / 60, 2), "git_after": g_after,
                       "log_sha256": qc.sha256_file(log_path), "failures_after": f})
        print(f"end {run_id} rc={rc} {(time.time() - t0) / 60:.1f} min", flush=True)
        if rc != 0:
            return _stop([f"{run_id}: training exited with status {rc}"] + f, end_path, {"completed": done_arms})
        if f:
            return _stop(f, end_path, {"completed": done_arms})
        rec, f = qc.postflight(spec, run_id, cfg, launch_sha)
        if f:
            return _stop(f, end_path, {"completed": done_arms})
        qc.write_once(pf_path, rec)
        done_arms.append(run_id)
    qc.write_once(end_path, {"at": qc.now(), "status": "complete", "completed": done_arms})
    print("all arms complete and verified", flush=True)
    return 0


def postflight_cmd(spec: qc.Spec, run_id: str) -> int:
    rec_path = spec.prov_dir / f"{run_id}.postflight.json"
    if not rec_path.exists():
        print(f"no postflight record for {run_id}")
        return 1
    old = json.loads(rec_path.read_text())
    entries = dict(qc.parse_queue(spec.root / spec.queue_rel))
    cfg = qc.resolve_spec(spec.root, run_id, entries[run_id])
    rec, f = qc.postflight(spec, run_id, cfg, old["launch_sha"])
    for k in ("final.pt_sha256", "manifest.json_sha256", "DONE_sha256"):
        if rec.get(k) != old.get(k):
            f.append(f"{run_id}: {k} differs from the postflight record")
    print(json.dumps({"run_id": run_id, "failures": f}, indent=2))
    return 1 if f else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--profile", choices=("pilot", "swiglu_rep"), default="pilot")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("preflight")
    sub.add_parser("run")
    p = sub.add_parser("postflight")
    p.add_argument("arm")
    a = ap.parse_args(argv)
    spec = qc.Spec() if a.profile == "pilot" else qc.swiglu_rep_spec()
    if a.cmd == "preflight":
        rec, f = preflight(spec)
        show = {k: v for k, v in rec.items() if k not in ("sources", "resolved")}
        show["n_sources"] = len(rec["sources"])
        print(json.dumps(show, indent=2, default=str))
        print("PREFLIGHT", "FAIL" if f else "PASS")
        return 1 if f else 0
    if a.cmd == "postflight":
        return postflight_cmd(spec, a.arm)
    sys.path.insert(0, str(ROOT / "scripts"))
    from keep_awake import awake  # standby throttles CPU training ~40x; see keep_awake.py

    with awake():
        return run(spec, [sys.executable, *sys.argv])


if __name__ == "__main__":
    sys.exit(main())
