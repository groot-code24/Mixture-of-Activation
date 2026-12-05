"""Provenance: git SHA, dirty flag, package versions, config hash, host info."""
from __future__ import annotations

import hashlib
import json
import platform
import subprocess
from importlib import metadata
from pathlib import Path

PKGS = ["torch", "numpy", "scipy", "pandas", "pyarrow", "tokenizers", "huggingface_hub", "matplotlib"]
ROOT = Path(__file__).resolve().parents[3]


def git_state() -> dict:
    def run(*a):
        try:
            return subprocess.run(["git", *a], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()
        except Exception:
            return None

    return {"sha": run("rev-parse", "HEAD"), "dirty": bool(run("status", "--porcelain", "--untracked-files=no"))}


def versions() -> dict:
    out = {"python": platform.python_version()}
    for p in PKGS:
        try:
            out[p] = metadata.version(p)
        except metadata.PackageNotFoundError:
            out[p] = None
    return out


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True).encode()).hexdigest()[:16]


def build_manifest(cfg: dict, extra: dict | None = None) -> dict:
    import torch

    m = {
        "config": cfg,
        "config_hash": config_hash(cfg),
        "git": git_state(),
        "versions": versions(),
        "host": {"platform": platform.platform(), "processor": platform.processor(), "torch_threads": torch.get_num_threads()},
    }
    data_manifest = ROOT / "data" / "processed" / "wikitext103" / "manifest.json"
    if data_manifest.exists():
        d = json.loads(data_manifest.read_text())
        m["data"] = {"revision": d["download"]["revision"], "tokenizer_sha256": d["tokenizer"]["sha256"],
                     "splits": {k: v["sha256"] for k, v in d["splits"].items()}}
    if extra:
        m.update(extra)
    return m
