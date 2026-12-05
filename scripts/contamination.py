"""13-gram overlap of dev/test token streams with train and calibration (prereg Section 3).
Writes results/data_checks/contamination.json."""
import json
from pathlib import Path

import numpy as np

from moa_causal.data.wikitext import load_split

ROOT = Path(__file__).resolve().parents[1]
N, P = 13, np.uint64(1_000_003)


def ngram_hashes(ids: np.ndarray) -> np.ndarray:
    ids = ids.astype(np.uint64)
    m = len(ids) - N + 1
    h = np.zeros(m, dtype=np.uint64)
    with np.errstate(over="ignore"):
        for j in range(N):
            h = h * P + ids[j : j + m] + np.uint64(1)
    return h


def overlap(query: np.ndarray, ref_name: str, chunk: int = 20_000_000) -> np.ndarray:
    qh = ngram_hashes(query)
    uniq = np.unique(qh)
    seen = np.zeros(len(uniq), dtype=bool)
    ref = load_split(ROOT / "data", ref_name)
    for s in range(0, len(ref) - N + 1, chunk):
        part = np.asarray(ref[s : s + chunk + N - 1])
        rh = np.unique(ngram_hashes(part))
        seen |= np.isin(uniq, rh, assume_unique=True)
    return np.isin(qh, uniq[seen])


if __name__ == "__main__":
    out = {}
    for q in ("dev", "test"):
        ids = np.asarray(load_split(ROOT / "data", q))
        for ref in ("train", "calibration"):
            hit = overlap(ids, ref)
            out[f"{q}_vs_{ref}"] = {"ngrams": int(hit.size), "frac_seen": float(hit.mean())}
            print(q, ref, out[f"{q}_vs_{ref}"], flush=True)
    p = ROOT / "results/data_checks/contamination.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(out, indent=2))
