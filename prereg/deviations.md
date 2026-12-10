# Deviations from the frozen plan (prereg/analysis_plan.md v1.0, sha256 317bdbd9…)

Each entry: date, what, why, which results are affected. Entries are additive; nothing is removed.

## D1 — 2026-12-05 — added exploratory contamination-robustness analysis
* What: re-compute PE-A and the secondary endpoints excluding target tokens whose preceding
  13-gram (ending at the target) occurs in train. Labelled exploratory.
* Why: `scripts/contamination.py` found 6.9% of test (4.8% of dev) 13-grams also occur in train
  (shared Wikipedia phrasing; splits are article-disjoint).
* Affects: adds one robustness table; no primary/secondary definition changes.

## D2 — 2026-12-06 — E2 permutation seeds: window-level average (C3; approved at Gate A)
* What:
  * S3 is now the per-token ΔNLL averaged over E2 `token`/joint permutation seeds 0–4, then summarized at
    window level: bootstrap, sign-flip, Holm in the secondary family as frozen.
  * E5's E2-across-joint and D1's S3 quantity use the same 5-seed average.
  * In the exploratory family, each E2 variant is one test per model on its 5-seed average. The E4
    single-layer E2-across is one test per (layer × mode × model) on its 3-seed average.
  * Each seed's estimate is reported descriptively, and S3 on seed 0 alone is reported as a labelled
    sensitivity analysis outside the Holm family.
* Why:
  * The plan (§5, §6) defines E2 with seeds 0–4 (all-layer) and 0–2 (single-layer) but does not say how
    seeds combine or designate seed 0. The code's use of s0 was an implementation default.
  * Permutation seeds are draws from the intervention's randomization distribution, not replicates.
    Averaging keeps the estimand (the expected effect under random shuffling) and the inferential unit
    (window), and removes Monte Carlo noise.
  * Permutation seeds are never counted as independent observations. Cross-seed claims still refer to
    the 3 training seeds.
* Approval: researcher, 2026-12-06 (Gate A), on `results/pretest_decision_report.md`. Decided before
  any test-split evaluation.
* Affects: S3, E5 (E2-across-joint rows), D1 (S3 row), and the exploratory E2 and E4-E2across tests.
  PE-A is unaffected.

## D3 — 2026-12-06 — E4 contrasts operationalized (C4; approved at Gate A)
* What: per model, layer l and intervention i ∈ {E1b, E1d, E2-across (3-seed avg), E3-gain, E3-comp}:
  * **Gate-propagated contrast**, Δ_total(l,i) − Δ_direct(l,i), formed per token and summarized at window
    level (bootstrap CI, sign-flip p), for l = 0–2. At l = 3 it is identically 0 because nothing is
    downstream; the aggregation asserts bit-equality instead.
  * **Layer heterogeneity:** an omnibus Wald test of equal effects across the 4 layers, per (model,
    intervention, mode). The covariance comes from the same window-cluster bootstrap (B = 10,000), with
    χ²(3) as the reference distribution.
  * Pairwise layer differences are descriptive only.
  * All are exploratory and enter the exploratory BH family.
* Interpretation limit: "direct" clamps downstream *gates* to their native values while downstream
  states still change. Total − direct is therefore the gate-propagated component at fixed weights. It is
  **not** a natural indirect or causal-mediation effect.
* Why: §6 lists "E4 layer and total-vs-direct contrasts" without defining them.
* Approval: researcher, 2026-12-06 (Gate A). Decided before any test-split evaluation.
* Affects: adds 25 exploratory tests per model (15 contrasts + 10 heterogeneity). No confirmatory
  endpoint changes.

## D4 — 2026-12-06 — one exploratory BH family (C5; approved at Gate A)
* What:
  * A single Benjamini–Hochberg family at FDR 0.05 covers every exploratory test that exists: E1a–c,
    averaged E2 variants, E3-swap, E3-dose (seed 1), E4 effects, contrasts and heterogeneity, and the E5
    category coefficients across categories × interventions × seeds (`scripts/exploratory_bh.py`,
    `q_bh_global`).
  * Separate-family q-values (Q-A exploratory alone; E5 alone) are reported in full as a sensitivity
    analysis, and tests whose classification differs between the two are flagged.
  * Q-B declares no test (§6), and OOD and H were not performed, so none of them contributes a test.
  * PE-A (Holm across seeds) and S1–S3 (Holm per seed) are unchanged and outside this family.
* Why: §6 defines the exploratory family as "all remaining tests" and lists E5 in it. §7's "BH across
  categories × interventions × seeds" is read as listing the E5 index set within that family. The
  earlier code used two families.
* Approval: researcher, 2026-12-06 (Gate A). Decided before any test-split evaluation.
* Affects: q-values of exploratory tests only.

## D5 — 2026-12-09 — PE-B interval method (Q-B pilot)
* What: PE-B intervals are window-cluster bootstrap 95% percentile intervals (B = 10,000, seed 0), the
  resampling unit used for every Q-A quantity. Token-bootstrap intervals (B = 10,000, seed 1), the method
  named in §6, are reported alongside as a sensitivity analysis. Point estimates are unchanged.
* Why: §6 sets the window-cluster bootstrap as the within-model method (lines 82–83) but names a
  token bootstrap in the PE-B sentence (lines 101–103); the two conflict for PE-B. Tokens within a
  256-token window share article and context, so per-token loss differences are
  correlated within windows; a token bootstrap treats them as independent and gives intervals that are too
  narrow (dev illustration: about 15–25% narrower; results/D5_proposal_PE-B_intervals_DRAFT.md §4).
  `scripts/eval_qb.py` as committed before Q-B already used the window-cluster method.
* When: decided after the Q-A test results were known and before any Q-B arm was trained or evaluated.
* Approval: researcher, 2026-12-09 (approved before any Q-B arm was trained; HEAD 08584b6).
* Affects: PE-B interval presentation only. No hypothesis test is declared for Q-B; no Q-A result changes.

## D6 — 2026-12-10 — provenance-only reruns of moa_s2 (dev) and moa_s2/moa_s3 (test) (disclosure)
* What: three Q-A evaluation runs were run a second time with the identical command, code and inputs,
  because the first runs had recorded `dirty: True` in their provenance. No run had crashed.
  * moa_s2 dev and calibration fit: first run 2026-12-07; rerun 2026-12-07 23:07 to 2026-12-08 03:24.
    Cause: a tracked file (`results/qa_validation/drive_refusal.json`) was rewritten by a concurrently
    running validation subprocess, so the driver read a dirty tree.
  * moa_s2 and moa_s3 test: first runs 2026-12-08 19:13 to 2026-12-09 03:51 (launch HEAD `11ba4c7`);
    reruns 2026-12-09 06:03 to 08:33 (s2) and 08:33 to 12:30 (s3). Cause: untracked `results/` files had
    been staged in the editor during the run, so the drivers read a dirty index. No code changed.
  * The first runs were moved, unmodified, to `results/qa_archive/moa_s2_gitdirty_20261207/`,
    `results/qa_archive/moa_s2_test_gitdirty_20261209/` and `results/qa_archive/moa_s3_test_gitdirty_20261209/`,
    each with a SHA-256 list. Nothing was deleted.
  * The reruns are byte-identical to the archived first runs: all 416 dev arrays, and for each test seed all 104
    condition `.npz` files, `native_nll.npy` and `native_gates_fp16.pt`. Sidecar files differ only in
    provenance identifiers and timestamps. The accepted results are the reruns.
* Why: §10 says test evaluation "runs exactly once per (model, intervention, seed); reruns only for crashes,
  logged". These test reruns were not for crashes; they restored a clean provenance record, which the
  aggregation code requires. The dev rerun is outside that sentence but is disclosed here with them.
* When: the reruns happened on 2026-12-07/08 and 2026-12-09, approved by the researcher at the time (ledger L4;
  `results/phase5_gate_b_execution.md`). This entry was added on 2026-12-10, after all results were known, as a
  disclosure only. It changes no procedure.
* Approval: researcher, 2026-12-10 (entry requested as decision R6).
* Affects: nothing in any result, because the data are byte-identical. Incidental exposure during the first
  test runs (driver-printed native test NLLs and the last moa_s1 log lines) is recorded in ledger L4.

## D7 — 2026-12-10 — added exploratory swiglu seed replication (swiglu_s2, swiglu_s3)
* What: two more swiglu runs, seeds 2 and 3, each configured identically to moa_s2 / moa_s3 except
  `model.ffn` (lr 0.002, 30M tokens). They are compared descriptively with their paired moa seed using the Q-B
  method (window-cluster bootstrap, D5). The protocol, the analysis and a reporting rule are fixed in
  `results/qb_swiglu_rep/PROTOCOL.md` before training.
* Why: the Q-B finding that moa does not beat swiglu (P1 false) rests on one swiglu model; the replication asks
  whether it holds across training seeds. The plan's Q-B pilot (§4) is seed 1 only.
* When: decided after all Q-A results and the Q-B seed-1 dev and test results were known. Post hoc;
  exploratory; no hypothesis test is declared.
* Approval: researcher, 2026-12-10 (ledger L19). Test-split evaluation needs separate approval.
* Affects: adds exploratory descriptive results only. PE-A, S1–S3, the exploratory BH family, Q-B seed-1 results
  and the P1 framing of Q-A are unchanged.
