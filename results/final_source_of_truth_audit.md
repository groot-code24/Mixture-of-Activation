# Source-of-truth audit (Phase 0)

- **Date:** 2026-12-08, about 19:10 +0530.
- **HEAD:** `bc8fcda`.
- **Method:** read-only. Each item compares a reported claim with the higher-ranked source in the master prompt's
  hierarchy:

  plan > artifacts > manifests and logs > code > validated outputs > reports > summaries.

- **Test split:** not opened, not hashed.

## 1. The reported baseline (master prompt §4), checked against the repository

| Reported claim | Highest source checked | Status |
|---|---|---|
| Validated code `0bf9fd0`; commits `1b1ba65`, `800f722`, `bc8fcda` | `git log` | **VERIFIED.** HEAD = `bc8fcda93471…`. |
| The executed code is identical to `0bf9fd0` | `git diff --quiet 0bf9fd0 HEAD -- src scripts/run_qa.py scripts/aggregate_qa.py scripts/analyze_e5.py scripts/exploratory_bh.py scripts/describe_routing.py scripts/contamination.py prereg`, plus per-file hashes | **VERIFIED** (CODE_OK). No file that existed at `0bf9fd0` differs at HEAD; later commits only add files. |
| All three seeds pass checkpoint validation 11/11 | `results/checkpoint_validation_moa_s{1,2,3}.md` | **VERIFIED** from the records ("11 pass, 0 fail" each). Not re-executed in Phase 0. |
| The final dev runs are clean | `results/qa/moa_s*/dev/manifest.json` | **VERIFIED.** Git `0bf9fd0`, `dirty: False`, `matches_frozen` all true; `final_pt_sha256` and `fit_pt_sha256` equal the files on disk. |
| The test suite passes 61 tests | `results/phaseA_pytest.log` | **VERIFIED** from the log ("61 passed"). Not re-run in Phase 0. |
| The frozen hashes match | files on disk | **VERIFIED.** Re-hashed in Phase 0 (`results/final_execution_inventory.md`). The test file was not hashed; see item 2. |
| The dev pipeline regenerates byte-for-byte | `results/phaseA_regen_dev.log`, `git status` after the regeneration | **VERIFIED** from the Phase A record. Not repeated in Phase 0. |
| PE-A uses the joint E1d fit | plan line 88 ("E1d all-layer joint fit"); `scripts/run_qa.py:105` (`E1d_optimal_const` ← `fit["c_joint"]`); `scripts/aggregate_qa.py:136` | **VERIFIED.** |
| Convergence improvement 0.0011 / 0.0011 / 0.0009 | `results/convergence_audit/e1d_moa_s*.json` (`G`) | **VERIFIED:** 0.001099, 0.001072, 0.000855. |
| N1 is confined to the exploratory E4 E1d rows | `scripts/run_qa.py:127` (E4 uses `fit["c_layer"][l]`); `aggregate_qa.py:186-203` (E4 rows enter the exploratory family) | **VERIFIED.** The failed N1 record is kept unchanged in `results/phase4_pipeline_moa_s3.log` and `results/final_dev_validation_report.md`. |
| The test split was not accessed during Phase A | `data_files_opened` in every Phase A record; the guard logs | **VERIFIED for Phase A.** The wider claim needs qualifying: see item 2. |

## 2. Discrepancies and how they are resolved

### Item 1 — "Aggregate PE-A" is not a preregistered estimand

- **Sources:**
  - master prompt §9 / §8 ("Aggregate estimate", "Aggregate PE-A");
  - plan §6: "each seed analysed separately; claims require agreement across all three seeds"; PE-A is Holm
    across 3 seeds.
- **Resolution:** the plan governs. The confirmatory decision is the per-seed rule (Supported / Redundant /
  Inconclusive). Any cross-seed mean is **DESCRIPTIVE** only, with no CI presented as inferential. Three seeds are
  three training replicates, not a sample for a pooled test.

### Item 2 — what "the test split has not been accessed" covers

- **Finding:** `scripts/contamination.py` read the test split's **token ids** to compute the 13-gram overlap with
  train. The output is `results/data_checks/contamination.json`: test-vs-train 6.899%, dev-vs-train 4.760%. It was
  committed in `08b875d` at 2026-12-05 08:05:46 +0530, four minutes after `frozen_at` (08:01:28).
  - This is disclosed in `prereg/deviations.md` D1 and `results/qa_validation_report.md` §6.
  - No model was involved, and nothing was fitted or tuned on it.
- **Finding:** data preparation (`scripts/prepare_data.py`) necessarily read the raw test parquet to produce
  `test.u16` before the freeze. The tokenizer was trained on train only (plan §3).
- **NOT VERIFIED:** plan §9 states "Measured evaluation cost ≈78 s per condition on the full test split". No log,
  output, manifest or committed artifact in the repository records any model evaluation on the test split. The
  only pre-freeze evaluation outputs are dev smoke runs (`results/qa/smoke_moa/smoke_dev`). How that figure was
  obtained cannot be established from the artifacts.
- **Resolution:** the accurate statement is: "No trained Q-A model (moa_s1–s3) has been evaluated on the test split,
  and no test-derived model output exists. The test token ids were read before evaluation for data preparation and
  for the D1 n-gram overlap statistic." The plan §9 timing claim is recorded as NOT VERIFIED.

### Item 3 — training-time identity of the data-loading module

- **Finding:**
  - The training manifests record git `2c3d62f`, `dirty: False`.
  - At that commit `src/moa_causal/data/wikitext.py` was untracked, ignored by an unanchored `data/` pattern, so the
    clean flag did not cover it.
  - Commit `f8e52ca` (2026-12-06 13:32) added it. Its message records sha `744909ad…` and an mtime of 2026-12-05
    07:33, before training.
- **Now:** the content hash is `744909ad627d03db07f62927aec75e96efe9fbe265f0db359f3ec1d648a84106`, equal to the hash
  recorded in `f8e52ca`. But the file's mtime is now 2026-12-07 01:02, reset by a later git checkout or merge, so the
  mtime evidence cannot be re-checked.
- **Mitigations:**
  - All other model and training code is identical between `2c3d62f` and `0bf9fd0`.
  - The split hashes recorded in the training manifests equal FROZEN.json.
  - Evaluation uses the committed version.
- **Resolution:** a disclosed, MINOR residual provenance limitation. The training-time byte identity of
  `wikitext.py` rests on an observation recorded in a commit message, not on a hash captured at training time.
  Already logged in `results/research_execution_log.md`.

### Item 4 — the E2 and E3 condition names in the master prompt differ from the plan

- **Master prompt §9 says:**
  - E2: "token-level, position-level, layer-level shuffling".
  - E3: "static composition, token-dependent composition, dominant activation swaps".
- **Plan §5 says:**
  - E2 = `across`, `within`, `position`, `token`, each `joint` (one permutation for all layers) or `indep`;
    permutation seeds 0–4 for all-layer, 0–2 for single-layer.
  - E3 = `gain`, `comp`, `dose`, `swap`.
  - There is no "layer-level shuffle" condition; `joint` vs `indep` is the cross-layer dimension.
- **Resolution:** the plan's condition set governs. Reports will use the plan's names and map the master prompt's
  terms onto them. No condition will be added.

### Item 5 — no N3 efficiency benchmark exists in the frozen specification

- **Finding:**
  - The plan contains no efficiency endpoint.
  - The only throughput figures are pre-freeze planning measurements in §9: 40-step smoke runs, MoA ≈1,830 tok/s,
    SwiGLU ≈2,540 tok/s, used to resize the compute budget.
  - "N3" is a note label introduced in `results/final_execution_state.md` and `results/final_dev_validation_report.md`
    (throughput evidence is inconsistent: the sweep logs show 1,920 vs 2,177 / 2,688). It is not an experiment
    definition.
  - **Label collision:** in `results/qa_validation_report.md`, "N3" means something else (E5 categories with fewer
    than 50 tokens, e.g. EOS on test).
- **Resolution:**
  - Under master prompt §11, a confirmatory N3 benchmark cannot be run because no frozen protocol exists.
  - Any benchmark would be a new **EXPLORATORY** measurement. Its protocol must be written and approved by the
    researcher before execution. It does not touch the test split or the model weights.
  - The §9 figures remain planning measurements, not results.
  - In later documents the throughput note will be called "N3 (throughput)" and the E5 note "QV-N3 (E5 small
    categories)".

### Item 6 — H, OOD and Q-B are preregistered in different senses, and none was run

- **H (healing test):** **preregistered as exploratory** in the plan §5 table, with a full definition. It is not
  scheduled in the §4 execution order. It is not implemented: no code in `src/` or `scripts/`. D4 (2026-12-06)
  records "H … not performed". It may be described as preregistered-but-not-run. It must not be described as run.
- **OOD:** named only in the §6 exploratory list. No dataset, split or procedure is specified anywhere, and it is
  not implemented. Status: **underspecified in the plan, NOT RUN**.
- **Q-B pilot:** preregistered (plan §1, §4, §6 PE-B), descriptive only, single seed, no hypothesis test. The plan's
  §4 order puts it **after** Q-A on test: `la`, `swiglu`, `gain`, `comp`, seed 1, 30M tokens each.
  - The queue `configs/train/pilot_qb.queue` and `scripts/eval_qb.py` exist; no arm has been trained.
  - The 3M-token LR-sweep runs (`sweep_{la,swiglu,moa}_lr*`) are **not** Q-B: they are LR-selection runs evaluated
    on 128 dev windows.
  - Consequence: precondition P1 (plan §8, "does `moa` beat `swiglu`") is **unanswered**. Until Q-B is run, no
    statement about MoA vs SwiGLU quality is possible, and none would be confirmatory in any case.

### Item 7 — D1 status

- D1 (contamination robustness) was added on 2026-12-05 as a deviation, after the freeze timestamp and before any
  model training. It is **EXPLORATORY** by its own definition. It is not part of the preregistered plan.
- It must be reported as an exploratory robustness table, never as a confirmatory endpoint. Its frozen
  implementation is in `scripts/analyze_e5.py` and `scripts/contamination.py`, identical to `0bf9fd0`.

### Item 8 — commit policy differs between the two master prompts

- The earlier master prompt asked for commits. The current one says "Do not create Git commits automatically unless
  explicitly requested".
- Phase 0/1 documents are therefore left **uncommitted**. This does not affect the test pre-launch check
  (`git status --porcelain --untracked-files=no`).
- If they are to be committed, that must happen **before** the first test run: all three runs must record one HEAD,
  with no commit between them.

### Item 9 — the evaluation thread count is not in the plan

- The plan fixes 8 threads for **training** only. The training manifests record 8.
- Evaluation uses `--threads 4` (freeze record §3). Bit-level determinism was verified at that setting in Phase 4
  (moa_s2 re-run, 416 arrays identical).
- This is a fixed operational setting, not a deviation.

## 3. Conflicts resolved toward the less favourable reading

- **Item 1:** no pooled inference.
- **Item 2:** the "no test access" claim is narrowed, and the timing claim is marked NOT VERIFIED.
- **Item 3:** the training-time identity of the data loader is not claimed as cryptographically verified.
- **Item 5:** no confirmatory efficiency claim is possible.

No discrepancy found in Phase 0 invalidates a frozen input or the readiness for the test evaluation.
