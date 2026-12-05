"""Run a queue of training jobs sequentially, each in its own process; skips runs with a DONE marker
and resumes interrupted ones from their checkpoint.

    python scripts/run_queue.py configs/train/lr_sweep.queue
"""
import subprocess
import sys
import time
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def parse(queue: Path):
    for line in queue.read_text().splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        run_id, ov = (s.strip() for s in line.split("|", 1))
        yield run_id, ov.split()


def resolve(run_id: str, overrides: list[str]) -> Path:
    spec = yaml.safe_load((ROOT / "configs/train/base.yaml").read_text())
    spec["run_id"] = run_id
    for kv in overrides:
        k, v = kv.split("=", 1)
        tgt = spec
        *path, leaf = k.split(".")
        for p in path:
            tgt = tgt[p]
        tgt[leaf] = yaml.safe_load(v)
    out = ROOT / "configs/train/resolved" / f"{run_id}.yaml"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(yaml.safe_dump(spec, sort_keys=False))
    return out


def main(queue: Path):
    for run_id, ov in parse(queue):
        if (ROOT / "results/runs" / run_id / "DONE").exists():
            print(f"skip {run_id} (done)", flush=True)
            continue
        cfg = resolve(run_id, ov)
        t = time.time()
        print(f"start {run_id}", flush=True)
        r = subprocess.run([sys.executable, str(ROOT / "scripts/train.py"), str(cfg)], cwd=ROOT)
        print(f"end {run_id} rc={r.returncode} {(time.time() - t) / 60:.1f} min", flush=True)
        if r.returncode != 0:
            sys.exit(r.returncode)


if __name__ == "__main__":
    sys.path.insert(0, str(ROOT / "scripts"))
    from keep_awake import awake  # standby throttles CPU training ~40x; see keep_awake.py

    with awake():
        main(Path(sys.argv[1]))
