"""The single exploratory Benjamini-Hochberg family (prereg Section 6; decision D4 / C5).

    python scripts/exploratory_bh.py --split test [--limit N]

Run after aggregate_qa.py and analyze_e5.py. Combines every exploratory test that exists -- the Q-A
exploratory tests (E1a-c, averaged E2 variants, E3-swap, E3-dose, E4 effects / gate-propagated contrasts /
layer heterogeneity) and the E5 category coefficients -- into ONE BH family at FDR 0.05 (q_bh_global,
the reported value). The separate-family q-values computed by the two scripts are kept as the
sensitivity analysis, and rows whose classification at 0.05 differs between the two are flagged.
Q-B, OOD and H contribute no tests (Q-B declares none; OOD and H were not performed).
PE-A and the secondary family are not part of this family.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from moa_causal.statistics.inference import bh

ROOT = Path(__file__).resolve().parents[1]
ALPHA = 0.05


def combine(qa: pd.DataFrame, e5: pd.DataFrame) -> pd.DataFrame:
    a = qa.assign(component="Q-A", q_bh_separate=qa["q_bh_qa_family"])
    b = e5.assign(component="E5", analysis="E5", test=e5["condition"] + "|" + e5["category"],
                  q_bh_separate=e5["q_bh_e5_family"])
    allr = pd.concat([a, b], ignore_index=True, sort=False)
    if allr["p"].isna().any() or not np.isfinite(allr["p"].values).all():
        raise SystemExit("non-finite or missing p-values in the exploratory family")
    allr["q_bh_global"] = bh(allr["p"].values)
    allr["discovery_global"] = allr["q_bh_global"] < ALPHA
    allr["discovery_separate"] = allr["q_bh_separate"] < ALPHA
    allr["classification_differs"] = allr["discovery_global"] != allr["discovery_separate"]
    return allr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    name = f"smoke_{a.split}" if a.smoke else (a.split if a.limit is None else f"{a.split}_limit{a.limit}")
    d = ROOT / "results/qa" / f"aggregate_{name}"
    qa, e5 = d / "exploratory_qa.csv", d / "e5_categories.csv"
    for p in (qa, e5):
        if not p.exists():
            raise SystemExit(f"{p} missing: run aggregate_qa.py and analyze_e5.py first")
    allr = combine(pd.read_csv(qa), pd.read_csv(e5))
    allr.to_csv(d / "exploratory_all.csv", index=False)
    summ = {"alpha": ALPHA, "n_tests": int(len(allr)),
            "n_by_component": allr.component.value_counts().to_dict(),
            "n_discoveries_global": int(allr.discovery_global.sum()),
            "n_discoveries_separate": int(allr.discovery_separate.sum()),
            "n_classification_differs": int(allr.classification_differs.sum()),
            "not_in_family": ["PE-A (Holm across seeds)", "S1-S3 (Holm per seed)", "Q-B (no test declared)",
                              "OOD (not performed)", "H (not performed)", "D1 (CIs only)"]}
    (d / "exploratory_family.json").write_text(json.dumps(summ, indent=2))
    print(json.dumps(summ, indent=2))


if __name__ == "__main__":
    main()
