# Final pre-test audit (Phase A)

**Date:** 2026-12-08
**Repository state audited:** HEAD `1b1ba65`. Executed code is identical to validated commit `0bf9fd0`.
**Test split:** **not accessed.** No file under `data/processed/wikitext103/test.*` was opened by any job in this
audit. No test output exists (`results/qa/moa_s*/test` absent).

**Verdict:** the audit passes. All three MoA seeds are valid. All frozen hashes match. The frozen statistical
pipeline regenerates its dev outputs byte-for-byte. The E1d convergence audit meets its pre-specified criterion for all
three seeds. N1 is confined to exploratory rows and does not replicate on the larger calibration evaluation set. One
residual limitation is recorded in §5; it is not material to any decision. **The project is ready for the frozen test
evaluation, subject to explicit human authorisation (Gate B).**

---

## 1. Are all three MoA seeds valid?

**Yes.** This rests on four things.

- **Checkpoint validation:** 11/11 checks for each of moa_s1, moa_s2 and moa_s3 (Phase 3 / Phase 4 records).
- **Dev Q-A runs:** these are the final, clean runs.
  - All three dev manifests and fits record git `0bf9fd0…`, `dirty: False`.
  - moa_s2 is the clean re-run (researcher's Option B). The git-dirty first run is archived, unmodified, at
    `results/qa_archive/moa_s2_gitdirty_20261207/`. The re-run was bit-identical in all 416 arrays.
- **Phase 4 validation:**
  - `pipeline --full`: 61/61, 61/61 and 60/61 (the single failure is N1, §6).
  - Independent forward check: 5/5 for each seed.
  - Harness statistics: 18/18. Independent statistics: 29/29.
  - Determinism (moa_s2 re-run): pass.
- **Test suite:** `pytest` gives 61 passed (`results/phaseA_pytest.log`).

No seed, layer or condition has been removed.

## 2. Do all hashes match?

**Yes.** Every value below was re-computed on disk during Phase A and compared with `results/pretest_freeze_record.md`
and `prereg/FROZEN.json`.

| Artifact | SHA-256 (re-computed) | Match |
|---|---|---|
| `prereg/analysis_plan.md` | `317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41` | ✓ |
| `prereg/FROZEN.json` | `b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b` | ✓ |
| Tokenizer `bpe8192.json` | `fa6dbdb3942df57486f41eb64b2d2f6ecfa29d21029fa9723f5c0d8b93bf6a00` | ✓ |
| `calibration.u16` | `323ba9d82a0c822e15619261786ae40666d53c3f1c3186c3c7898f79cbeac58c` | ✓ |
| `dev.u16` | `714a492c352bc78bd493d1709ba0a500046824ac4394eacedd41ba682af61fca` | ✓ |
| `test.u16` | `7bcb996a…fbb358` (FROZEN.json) | not re-hashed: re-hashing would open the test split |
| moa_s1 `final.pt` | `40cb6c46abc627a40253547de7cbc34c7660256569ba015b93611a2c2505537c` | ✓ |
| moa_s1 `fit.pt` | `836c7df06f4e3dd4c1c1b3743991abeccf5449942ba52d0f89f7bfd5840dc02a` | ✓ |
| moa_s2 `final.pt` | `f7c93c04cf1e08b29a6efa198df9d2e87c5c38c5d85819b9506a3d44765687bd` | ✓ |
| moa_s2 `fit.pt` | `220a0a5ed9db8adacf094ea8de982939414664c941e69b5ac4be821bb04d12d5` | ✓ |
| moa_s3 `final.pt` | `b3567ef7d6d4802cca5d6ddfe31ae7d46cbb07f7a42eae2ae8d7f9d6aabdc305` | ✓ |
| moa_s3 `fit.pt` | `b39f3ad44c3af00c04daf7576324939ae0422c3b1ec93eb6449493932aa728db` | ✓ |

The checkpoint and fit hashes were also recorded before and after
each convergence-audit run (`hashes_before` / `hashes_after` in `results/convergence_audit/e1d_moa_s*.json`); all six
are unchanged.

- **Plan history:** `prereg/analysis_plan.md` was last changed in freeze commit `32d2051` (2026-12-05).
- **Code identity:** `git diff --quiet 0bf9fd0 HEAD -- src scripts/run_qa.py scripts/aggregate_qa.py
  scripts/analyze_e5.py scripts/exploratory_bh.py scripts/describe_routing.py scripts/contamination.py prereg` gives
  CODE_OK.
- **Tracked tree:** clean. Only new untracked audit files are present.

## 3. Is the frozen statistical pipeline reproducible?

**Yes.**

The frozen analysis scripts were re-run on dev (`results/phaseA_regen_dev.log`):
`aggregate_qa`, `analyze_e5`, `exploratory_bh` and `describe_routing`, all with `--split dev`. Each ran under
`scripts/run_guarded_dev.py`, an audit hook that refuses any open of `test.*`.

| Step | rc | Data files opened |
|---|---|---|
| aggregate_qa | 0 | none (reads run outputs) |
| analyze_e5 | 0 | calibration, dev, train (D1 mask) |
| exploratory_bh | 0 | none |
| describe_routing | 0 | dev |

- **Every committed file** in `results/qa/aggregate_dev/` regenerated **byte-identical** (`git status` shows no
  modification). This covers `primary.json`, `secondary.csv`, `e2_seed_realizations.csv`, `e5_categories.csv`,
  `exploratory_qa.csv` and the others.
- **The new `exploratory_all.csv`** is byte-identical to the committed `exploratory_all_validation.csv`.
- **New dev outputs, not previously produced:**
  - `d1_contamination_robustness.csv`. This uses the **real** D1 mask on dev; the committed file uses a stubbed mask.
    It excludes 4.76% of dev windows. For moa_s1, E1d moves from 0.1771 (all windows) to 0.1752 [0.1724, 0.1782]
    (clean windows).
  - `exploratory_family.json`, `routing_descriptives.csv`, `routing_composition.csv`.

  These are dev-only validation outputs, not results.

The dev PE-A values are validation only and are not results: moa_s1 0.1771, moa_s2 0.1330, moa_s3 0.1268
nats/token, each with Holm-p = 0.0003, n = 1,099 windows.

## 4. Does the E1d convergence issue affect PE-A?

### 4a. Joint fit or per-layer fit?

**PE-A uses the joint fit.** Plan line 88 defines PE-A as ΔNLL(E1d, all layers), i.e. `fit.pt["c_joint"]`. The per-layer
fit `c_layer` feeds only the exploratory E4 rows (`E4_L*_E1d`).

### 4b. Calibration-only convergence audit

The protocol, `results/convergence_audit/PROTOCOL.md`, was written **before** the audit ran. The script is
`scripts/convergence_audit_e1d.py`.

- **Evaluation set S:** every 8th calibration window, 1,209 windows (309,504 tokens).
- **Continuation:** starts from the frozen `c_joint`. Adam, lr 0.01, batch 32, seed 1, 400 steps.
- **Criterion (pre-specified):** G = S-NLL(frozen) − best continuation S-NLL must be < 0.005 (the SESOI) for every
  seed.
- **Data opened:** `calibration.u16` only, for every seed.

| Seed | Probe sanity, abs diff | S-NLL native | S-NLL layer-mean | S-NLL frozen `c_joint` | Best continued (step) | **G** | Frozen share of improvement | Δ on S (frozen − native) | G / Δ |
|---|---|---|---|---|---|---|---|---|---|
| moa_s1 | 4.1e-6 | 4.147290 | 4.463457 | 4.319214 | 4.318116 (400) | **0.00110** | 99.24% | 0.1719 | 0.64% |
| moa_s2 | 4.0e-6 | 4.131169 | 4.396737 | 4.264095 | 4.263023 (400) | **0.00107** | 99.20% | 0.1329 | 0.81% |
| moa_s3 | 4.7e-6 | 4.140283 | 4.360723 | 4.263990 | 4.263135 (400) | **0.00086** | 99.12% | 0.1237 | 0.69% |

**Result: criterion met for all three seeds** (G < 0.005). The frozen procedure reaches about 99% of the improvement
from the layer-mean starting point to the best constants found. Further optimisation of the joint constants lowers
calibration NLL by about 0.001 nats/token. That is under a quarter of the SESOI and under 1% of the effect.

The probe-sanity differences of about 4e-6 are float32 storage against float64 accumulation.

**Bias direction and size:** under-convergence makes PE-A overstate "native vs best static constants" by roughly
0.001 nats/token. It cannot change any PE-A decision:

- Dev PE-A is 0.127–0.177 against a SESOI of 0.005.
- Equivalence would need the effect to be within ±0.005.

The frozen analysis is unchanged. PE-A remains the preregistered procedure, and the continued constants are recorded
as `continued_constants_DIAGNOSTIC_ONLY`. They are never evaluated on dev or test.

**Not plateaued:** see §5, limitation L1.

## 5. Remaining limitations and gaps

- **L1 — G is a lower bound.**
  - The continuation curve was still falling slowly at step 400. The step-300→400 drop was 0.00013 (s1), 0.00006 (s2)
    and 0.00013 (s3).
  - The true remaining gap is therefore somewhat larger than G. It is very unlikely to approach 0.005: the drop per
    100 steps is about 40× smaller than the remaining margin.
  - When reporting, PE-A should be described as "ΔNLL relative to constants fitted by the preregistered E1d procedure,
    which attains ≈99% of the reachable calibration improvement". It should not be described as relative to exactly
    optimal constants.
  - This is a disclosure, not a deviation.
- **L2 — S is calibration data.** This audit measures **optimisation** of the calibration objective, not
  generalisation. That is by design: it is a pre-test audit and must not touch dev or test for fitting.
- **L3 — the test pipeline is unexercised on real test data.**
  - The test runs must call `scripts/run_qa.py` directly; the validation harness's audit hook blocks test files.
  - `run_qa.fit_stage` re-uses the existing `fit.pt` after the C2 `check_fit`, so nothing is refitted.
  - Expected counts were taken from code and frozen records, not from reading the test file: 1,256 windows (from the
    FROZEN count of 321,623 tokens), and 296 / 104 / 104 scheduled conditions.
  - The exact commands, pre-launch checks and post-run checks are in `results/pretest_freeze_record.md` §§2–5.
  - **The test manifests will record the HEAD at launch** (≥ `800f722`), not `0bf9fd0`.
    - This is expected. Commits after `0bf9fd0` add only records, audit scripts and dev outputs, and pre-launch check
      (1) proves the executed code and prereg are identical to `0bf9fd0`.
    - `check_fit` (`src/moa_causal/evaluation/provenance.py:87`) keys fit reuse on the `final.pt` hash only, so the
      frozen fits are reused, not refitted.
    - `aggregate_qa` requires one git SHA across the runs it aggregates. All three test runs must therefore be
      launched from the same HEAD, with no commit between them.
- **L4 — no provenance gaps were found.**
  - All dev runs and fits record a clean git state.
  - The earlier moa_s2 dirty-state incident is resolved and archived.
  - `validate_qa_pipeline.py pipeline` rewrites a tracked file (`results/qa_validation/drive_refusal.json`), so it must
    not run while any test driver runs. This is already in the freeze record's known items.
- **Large per-run arrays are not committed.** These are under `results/qa/moa_s*/`, `results/qa_archive/…/dev`, `fit`.
  This is project policy: no checkpoints or data in git. They stay on local disk, and their provenance is in the
  manifests and the archive's `SHA256SUMS`.

## 6. Is N1 restricted to exploratory E4 E1d results?

**Yes.**

- **What N1 is:** on the harness probe `cal[:256]`, moa_s3 layer 2's per-layer E1d constant was 4.8e-6 nats worse
  than the layer-mean. Only the `E4_L2_*_E1d` exploratory rows use that constant.
- **What it does not touch:** PE-A, S1–S3, and every other confirmatory quantity use `c_joint` or no fitted constant.
- **Larger evaluation set S (1,209 windows):** every per-layer constant beats the layer-mean for every seed.

| Seed | d₀ | d₁ | d₂ | d₃ |
|---|---|---|---|---|
| moa_s1 | −1.37e-1 | −1.09e-4 | −1.36e-4 | −2.77e-4 |
| moa_s2 | −1.21e-1 | −4.68e-4 | −3.16e-4 | −1.94e-5 |
| moa_s3 | −8.62e-2 | −1.06e-3 | **−6.29e-5** | −1.55e-4 |

d_l = S-NLL(frozen `c_layer[l]`) − S-NLL(layer-mean at l); negative is better.

N1 therefore **does not replicate on S**. It looks like a small-probe artefact of a near-zero improvement at moa_s3
layer 2.

**The N1 check itself was not changed and still reads as failed.** It remains a disclosed diagnostic, and accepting it
is part of the Gate B decision.

## 7. Readiness and stop

All Phase A items are satisfied:

- all three seeds are valid;
- all hashes match;
- the pipeline is reproducible;
- PE-A uses the joint fit, and the convergence criterion is met for all seeds;
- N1 is exploratory-only and does not replicate;
- no provenance gaps were found.

**The project is ready for the frozen test evaluation.**

**STOP.** Accessing the test split requires explicit human authorisation (Gate B). That authorisation should cover:

1. accepting N1 as a disclosed diagnostic that affects only exploratory E4 rows;
2. accepting limitation L1 as a disclosure in reporting;
3. authorising the test commands exactly as written in `results/pretest_freeze_record.md` §3.

### Artifacts produced in Phase A

- `results/final_pretest_audit.md` (this file)
- `results/convergence_audit/PROTOCOL.md`
- `results/convergence_audit/e1d_moa_s{1,2,3}.json`
- `results/convergence_audit/e1d_moa_s{1,2,3}.log`
- `scripts/convergence_audit_e1d.py`
- `scripts/run_guarded_dev.py`
- `results/phaseA_regen_dev.log`
- `results/phaseA_pytest.log`
- the new dev outputs in `results/qa/aggregate_dev/`: `d1_contamination_robustness.csv`, `exploratory_all.csv`,
  `exploratory_family.json`, `routing_descriptives.csv`, `routing_composition.csv`
