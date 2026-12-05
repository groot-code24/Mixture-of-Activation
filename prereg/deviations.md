# Deviations from the frozen plan (prereg/analysis_plan.md v1.0, sha256 317bdbd9…)

Each entry: date, what, why, which results are affected. Entries are additive; nothing is removed.

## D1 — 2026-12-05 — added exploratory contamination-robustness analysis
* What: re-compute PE-A and the secondary endpoints excluding target tokens whose preceding
  13-gram (ending at the target) occurs in train. Labelled exploratory.
* Why: `scripts/contamination.py` found 6.9% of test (4.8% of dev) 13-grams also occur in train
  (shared Wikipedia phrasing; splits are article-disjoint).
* Affects: adds one robustness table; no primary/secondary definition changes.
