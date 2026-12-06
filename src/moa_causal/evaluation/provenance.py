"""Q-A provenance (C2 in results/pretest_decision_report.md).

Every Q-A output directory carries a manifest whose `provenance` block identifies the exact model
(final.pt sha256), fitting artifact (fit.pt sha256), training configuration, tokenizer, data, frozen
plan, code and evaluation configuration. `prov_id` hashes the result-determining fields; every
condition JSON stores it, and the aggregation refuses any output whose provenance is missing or does
not match the artifacts on disk.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path


class ProvenanceError(RuntimeError):
    pass


def sha256_file(path: Path, chunk: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while b := f.read(chunk):
            h.update(b)
    return h.hexdigest()


def sha256_json(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True).encode()).hexdigest()


def training_provenance(run_dir: Path) -> dict:
    """Identity of a trained model, read from its run directory (final.pt + training manifest)."""
    run_dir = Path(run_dir)
    final, man_p = run_dir / "final.pt", run_dir / "manifest.json"
    for p in (final, man_p, run_dir / "DONE"):
        if not p.exists():
            raise ProvenanceError(f"{p} missing: model is not a completed training run")
    man = json.loads(man_p.read_text())
    cfg = man["config"]
    return {
        "run": run_dir.name,
        "final_pt_sha256": sha256_file(final),
        "train_manifest_sha256": sha256_file(man_p),
        "train_config_hash": man["config_hash"],
        "train_git": man.get("git"),
        "ffn": cfg["model"]["ffn"],
        "seed": int(cfg["seed"]),
        "lr": cfg["lr"],
        "total_tokens": cfg["total_tokens"],
    }


def static_provenance(root: Path, splits=("calibration",)) -> dict:
    """Frozen plan, tokenizer, data-manifest and split hashes, compared against prereg/FROZEN.json."""
    root = Path(root)
    data = root / "data/processed/wikitext103"
    fz = json.loads((root / "prereg/FROZEN.json").read_text())
    out = {
        "prereg_sha256": sha256_file(root / "prereg/analysis_plan.md"),
        "tokenizer_sha256": sha256_file(data / "bpe8192.json"),
        "data_manifest_sha256": sha256_file(data / "manifest.json"),
        "split_sha256": {s: sha256_file(data / f"{s}.u16") for s in sorted(set(splits))},
    }
    out["matches_frozen"] = {"prereg": out["prereg_sha256"] == fz["analysis_plan_sha256"],
                             "tokenizer": out["tokenizer_sha256"] == fz["tokenizer_sha256"],
                             **{f"split_{s}": h == fz["splits"][s]["sha256"] for s, h in out["split_sha256"].items()}}
    return out


def require_frozen(static: dict) -> None:
    bad = [k for k, ok in static["matches_frozen"].items() if not ok]
    if bad:
        raise ProvenanceError(f"Refusing to evaluate: {bad} differ from prereg/FROZEN.json")


def prov_id(core: dict) -> str:
    return sha256_json(core)[:24]


def build_provenance(train: dict, fit_sha256: str, static: dict, git: dict, eval_config: dict) -> dict:
    core = {"train": train, "fit_pt_sha256": fit_sha256, "static": static, "git": git,
            "eval_config": eval_config, "eval_config_hash": sha256_json(eval_config)[:16]}
    return {**core, "prov_id": prov_id(core)}


def check_fit(fit: dict, final_sha256: str, fit_path: Path) -> None:
    """A cached fit.pt may only be reused for the checkpoint it was fitted on."""
    got = (fit.get("provenance") or {}).get("final_pt_sha256")
    if got is None:
        raise ProvenanceError(f"{fit_path} has no provenance (fitted before C2); refit into a new directory")
    if got != final_sha256:
        raise ProvenanceError(f"{fit_path} was fitted on final.pt {got[:12]}, but the model is {final_sha256[:12]}")


def check_resume(out_dir: Path, pid: str) -> None:
    """Refuse to add conditions to an output directory produced under different provenance."""
    man_p, conds = Path(out_dir) / "manifest.json", Path(out_dir) / "conds"
    has_conds = conds.exists() and any(conds.glob("*.npz"))
    if not man_p.exists():
        if has_conds:
            raise ProvenanceError(f"{out_dir}: condition outputs exist without a manifest; use a new output directory")
        return
    old = json.loads(man_p.read_text()).get("provenance", {}).get("prov_id")
    if has_conds and old != pid:
        raise ProvenanceError(f"{out_dir}: existing outputs have prov_id {old}, current run is {pid}; "
                              "use a new output directory")


def verify_outputs(out_dir: Path, run_dir: Path, fit_path: Path) -> dict:
    """Aggregation-time check: manifest present, hashes equal the artifacts on disk, every condition
    JSON carries the manifest's prov_id. Returns the provenance block."""
    out_dir = Path(out_dir)
    man_p = out_dir / "manifest.json"
    if not man_p.exists():
        raise ProvenanceError(f"{man_p} missing")
    prov = json.loads(man_p.read_text()).get("provenance")
    if not prov or "prov_id" not in prov:
        raise ProvenanceError(f"{man_p} has no provenance block")
    core = {k: v for k, v in prov.items() if k != "prov_id"}
    if prov_id(core) != prov["prov_id"]:
        raise ProvenanceError(f"{man_p}: provenance block does not hash to its prov_id (edited?)")
    if sha256_file(Path(run_dir) / "final.pt") != prov["train"]["final_pt_sha256"]:
        raise ProvenanceError(f"{out_dir}: final.pt on disk differs from the evaluated checkpoint")
    if sha256_file(fit_path) != prov["fit_pt_sha256"]:
        raise ProvenanceError(f"{out_dir}: fit.pt on disk differs from the fitting artifact used")
    for j in sorted((out_dir / "conds").glob("*.json")):
        if json.loads(j.read_text()).get("prov_id") != prov["prov_id"]:
            raise ProvenanceError(f"{j}: prov_id missing or different from the run manifest")
    return prov
