"""Determinism check: clean moa_s2 dev re-run vs the archived git-dirty run (researcher option b, 2026-12-07).

Read-only on both output trees. Compares every tensor/array bit for bit and every scalar exactly; the
only fields allowed to differ are provenance bookkeeping (git.dirty, created timestamp, prov_id).
Writes results/qa_validation/rerun_determinism_moa_s2.json.

  python scripts/compare_rerun_determinism.py
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
NEW = ROOT / "results/qa/moa_s2"
OLD = ROOT / "results/qa_archive/moa_s2_gitdirty_20261207"
ALLOWED = {"provenance.git.dirty", "provenance.created", "prov_id"}


def flat(x, p=""):
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            out.update(flat(v, f"{p}.{k}" if p else str(k)))
        return out
    return {p: x}


def same(a, b):
    if isinstance(a, torch.Tensor):
        return isinstance(b, torch.Tensor) and a.dtype == b.dtype and a.shape == b.shape and torch.equal(a, b)
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and np.array_equal(a, b)
    if isinstance(a, (list, tuple)):
        return isinstance(b, (list, tuple)) and len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return a == b


def cmp_dicts(a, b):
    fa, fb = flat(a), flat(b)
    keys = sorted(set(fa) | set(fb))
    diff = [k for k in keys if k not in fa or k not in fb or not same(fa[k], fb[k])]
    return len(keys), diff


res = {}
n, diff = cmp_dicts(torch.load(NEW / "fit/fit.pt", weights_only=False), torch.load(OLD / "fit/fit.pt", weights_only=False))
res["fit_pt"] = {"n_fields": n, "differing": diff}
res["native_nll_equal"] = bool(np.array_equal(np.load(NEW / "dev/native_nll.npy"), np.load(OLD / "dev/native_nll.npy")))
gn, go = torch.load(NEW / "dev/native_gates_fp16.pt"), torch.load(OLD / "dev/native_gates_fp16.pt")
res["native_gates_equal"] = bool(same(gn, go))

new_c, old_c = sorted(p.name for p in (NEW / "dev/conds").iterdir()), sorted(p.name for p in (OLD / "dev/conds").iterdir())
res["cond_file_sets_equal"] = new_c == old_c
npz_bad, json_bad, n_arr = [], [], 0
for f in new_c:
    if f.endswith(".npz"):
        a, b = np.load(NEW / "dev/conds" / f), np.load(OLD / "dev/conds" / f)
        if sorted(a.files) != sorted(b.files):
            npz_bad.append(f)
            continue
        for k in a.files:
            n_arr += 1
            if not same(a[k], b[k]):
                npz_bad.append(f"{f}:{k}")
    elif f.endswith(".json"):
        _, d = cmp_dicts(json.loads((NEW / "dev/conds" / f).read_text()), json.loads((OLD / "dev/conds" / f).read_text()))
        d = [k for k in d if k not in ALLOWED]
        if d:
            json_bad.append(f"{f}:{d}")
res["cond_npz"] = {"files": sum(f.endswith(".npz") for f in new_c), "arrays": n_arr, "differing": npz_bad}
res["cond_json_differing_beyond_prov_id"] = json_bad


def rows(p):
    with open(p, newline="") as fh:
        return [{k: v for k, v in r.items() if k != "prov_id"} for r in csv.DictReader(fh)]


res["summary_csv_equal_except_prov_id"] = rows(NEW / "dev/summary.csv") == rows(OLD / "dev/summary.csv")
res["pass"] = (set(res["fit_pt"]["differing"]) <= ALLOWED and res["native_nll_equal"] and res["native_gates_equal"]
               and res["cond_file_sets_equal"] and not npz_bad and not json_bad and res["summary_csv_equal_except_prov_id"])
out = ROOT / "results/qa_validation/rerun_determinism_moa_s2.json"
assert not out.exists(), f"{out} exists"
out.write_text(json.dumps(res, indent=2))
print(json.dumps(res, indent=2))
