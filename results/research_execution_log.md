# Research execution log

This log is append-only and records each completed phase. Times are IST.

## Earlier stages (summary; the details are in the cited reports)
- **2026-12-05 08:01:** preregistration frozen (`prereg/FROZEN.json`; plan sha256 `317bdbd9…3679d41`, commit `32d2051`).
- **2026-12-05 21:05:** LR sweep and selection complete, 0.002 for all arms (`results/lr_audit.md`, commit `2c3d62f`).
- **2026-12-05 21:06:** main Q-A training queue started (`moa_s1`→`s2`→`s3`, 30M tokens each).
- **2026-12-05 23:00:** Q-A pipeline validated on dev with the stand-in checkpoint `sweep_moa_lr0.002`: CONDITIONAL GO (`results/qa_validation_report.md`). Open items C1–C5.

## Phase 1: repository and process audit (2026-12-05 23:46)
- **Output:** `results/final_execution_state.md`.
- **Findings:**
  - The frozen plan, tokenizer and the train, calibration and dev hashes match `FROZEN.json`. The test hash was not recomputed, to avoid reading it.
  - One training queue is running, with no duplicates. `moa_s1` is at step 875 of 1,831 and healthy; `moa_s2` and `moa_s3` are queued.
  - No main checkpoint exists or is validated yet.
- **New items:**
  - **N1:** check that the E1d fit improves on its start point.
  - **N2:** OOD is undefined in the plan and H has no code.
  - **N3:** the throughput evidence is inconsistent.
- **Changes:** none to tracked files or experimental artifacts.
- **Commits:** none, deferred until the queue ends to keep the seeds' recorded git SHA identical.
- **Next:** Phase 2, the C3–C5 decision report, then Gate A.

## Phase 2: pre-test decision report (2026-12-05 23:52)
- **Output:** `results/pretest_decision_report.md`.
- **Content:** C3–C5, each with the exact plan wording, the code's current behaviour, the options and a recommendation:
  - **C3:** Option B, window-level average over permutation seeds.
  - **C4:** total, direct and gate-propagated contrasts, plus a bootstrap Wald heterogeneity test; all exploratory.
  - **C5:** one global exploratory BH family, with separate families reported as a sensitivity analysis.
- **Design information used:** dev smoke outputs of the stand-in sweep checkpoint only. No test data.
- **New invariant:** E4 layer 3 total equals direct bit-for-bit, observed on the stand-in for all 5 interventions. It will be asserted in final dev validation.
- **Changes:** none to tracked files. Nothing implemented.
- **Status:** **STOPPED at Gate A**, awaiting the researcher's approval of C3, C4 and C5.

## Incident: training interrupted by system shutdown (detected 2026-12-06 13:13)
- **What happened:** at 01:10:52 on Dec 6 a power-off was initiated interactively (Windows event 1074, User32 via Explorer.EXE, reason "Other (Unplanned)", preceded by power-source changes 01:06–01:07). The OS shut down at 01:11:07 and booted at 11:58:41. The training queue (PID 14752), the trainer and the monitor died with it. There was no software crash and no non-finite loss.
- **State at interruption:**
  - `moa_s1` had logged steps 1–1434, contiguous.
  - The last atomic checkpoint `checkpoint.pt` (sha256 `b9da19e1…14aaf9`) is at step 1413. It loads cleanly, all 34 tensors are finite, and the optimizer and RNG states are present.
  - `moa_s2` and `moa_s3` had not started.
- **Action:** resumed per the standing instruction ("On a crash, resume from the checkpoint").
  - Relaunched at 13:20 with the same queue, config and code: `run_queue.py configs/train/main_qa.queue`, git `2c3d62f`, tracked tree clean.
  - New logs: `results/main_qa_queue_resume1.{log,err}` and `results/main_qa_monitor_resume1.csv`. The original logs are preserved unchanged.
  - The trainer appended `{"event":"resume","step":1413}` to the append-only log, so the 21 pre-shutdown records for steps 1414–1434 are superseded but kept.
- **Verification:** the recomputed steps 1414–1423 are **bit-identical** to the superseded records (loss, gradient norm and lr). The resume is exact, so the interruption has no effect on the model.
- **Effect:** about 12 h of wall time lost. New ETA for the queue end: about 01:00–02:00 on Dec 7.

## Gate A: approved (2026-12-06)
The researcher approved all three recommendations in `results/pretest_decision_report.md` ("Approved").
- **C3:** Option B. A window-level average over permutation seeds: 5 seeds for S3, E5, D1 and the all-layer E2 tests; 3 seeds for E4 E2-across. Per-seed values are descriptive, and S3 on seed 0 is a labelled sensitivity analysis.
- **C4:** total, direct and gate-propagated (total − direct) contrasts for layers 0–2; a cluster-bootstrap Wald χ²(3) layer-heterogeneity test per (seed, intervention, mode); pairwise layer differences descriptive only; all exploratory; no mediation language.
- **C5:** one global exploratory BH family, with separate-family q-values reported as a sensitivity analysis. Q-B, OOD and H contribute no tests.
- **Implementation plan:** the work goes on a separate git worktree and branch, so the main working tree, HEAD and the manifests of the running training stay untouched. The branch merges after the queue ends. D2–D4 are logged in `prereg/deviations.md` on that branch.

## Phase 3a: C1–C5 implemented on branch `qa-pretest-fixes` (2026-12-06, about 14:00)
- **Where:** the work was done in worktree `D:\tmp\cfamoa-qafix`, on a branch started at `2c3d62f`. The main tree, its HEAD and the running queue's provenance were not touched. The merge into `master` waits for the queue to end.
- **Commit `f8e52ca` (reproducibility defect found while implementing):**
  - `.gitignore`'s unanchored `data/` also matched `src/moa_causal/data/`, so the data-loading module `wikitext.py` (used by training, data preparation and evaluation) had never been committed. No recorded git SHA covered it.
  - The pattern is now anchored (`/data/`) and the module is committed.
  - The working copy all runs used has sha256 `744909ad…a84106` and mtime 2026-12-05 07:33:51, which is before data preparation, the freeze and all training. The committed file is byte-identical.
  - To be disclosed in the reproducibility audit.
- **Commit `336deeb`: C1–C5:**
  - **New `qa_conditions.py`:** the canonical condition set and the seed schedule.
  - **New `provenance.py`:** hashes, prov_id, refusals.
  - **`run_qa.py`:** C1 schedule, C2 manifest, cached-fit check, no mixing of outputs across provenance, a built-equals-expected condition check, and the N1 "fit improves on its start point" flag, recorded and not used for selection.
  - **`aggregate_qa.py`:** verification, the D2 averages, the D3 contrasts and heterogeneity test, the layer-3 identity assertion, the seed-0 sensitivity row, and `analysis_scope.json`.
  - **`analyze_e5.py`:** verified inputs, D2 averages, excluded categories recorded, separate-family q.
  - **New `exploratory_bh.py`:** the D4 global family.
  - **`deviations.md`:** D2–D4 with approval date and rationale.
- **Bug caught by the new tests before use:** the cross-seed consistency check compared the full evaluation config, which legitimately differs in `stages` under C1. It now compares everything except `stages`, which is checked per run against the schedule.
- **Tests:** 61 passed (44 existing + 17 new).
- **Plan hash:** `analysis_plan.md` is still `317bdbd9…`.
- **Pending:**
  - Merge after the queue ends.
  - Update `scripts/validate_qa_pipeline.py` to the new provenance-checked outputs.
  - Then Phase 4, final dev validation on the main checkpoints.

## Phase 3b: moa_s1 complete and validated (2026-12-06 15:20–15:35)

- moa_s1 finished at 15:19 (queue log: `end moa_s1 rc=0`); moa_s2 started immediately.
- `validate_qa_pipeline.py ckpt --runs moa_s1`: 11 pass, 0 fail (dev data and tokenizer only). Report: `results/checkpoint_validation_moa_s1.md`.
- Resume check extended to the full overlap: steps 1414–1434 are bit-identical before and after the resume (21/21).
- Training provenance: git 2c3d62f, dirty false; final.pt sha256 40cb6c46…537c; final dev loss 4.044254.
- New watcher started for moa_s2. No test data accessed.

## Phase 3c: validation harness for Phase 4; moa_s2 complete and validated (2026-12-06 15:35–20:30)

- Harness extended for full-dev validation on branch `qa-pretest-fixes` (worktree): commits `9fd0d4f` (`pipeline --full`, `stats` on real dev outputs) and `e7b245c` (E5 CR1 check fails cleanly on a window-count mismatch).
- Self-tested on a throwaway root (`D:\tmp\h3test`, since deleted) against a 40-window smoke run of moa_s1 on dev:
  - `pipeline --full`: 59 pass; the 2 failures are the intended guards (smoke/limit outputs; dirty worktree and smoke fit).
  - `stats`: 15 pass; the 3 failures are the intended guards (1 seed instead of 3; 40 windows instead of N_dev = 1099). Reaching E5 required relaxing the aggregator's dirty-tree guard and limiting E5 to 40 windows, in the throwaway copies only. One real bug found and fixed (`e7b245c`).
  - Numbers printed by these trials come from 40 smoke windows with a stubbed contamination mask: not results.
  - Data files opened: tokenizer, calibration, dev. The moa_s1 final.pt hash was unchanged afterwards.
- moa_s2 finished at 20:13 (`end moa_s2 rc=0 292.6 min`); moa_s3 started immediately.
- `validate_qa_pipeline.py ckpt --runs moa_s2`: 11 pass, 0 fail. Report: `results/checkpoint_validation_moa_s2.md`. Git 2c3d62f, dirty false; final.pt sha256 f7c93c04…87bd; final dev loss 4.022983; no resume.
- New watcher started for moa_s3. No test data accessed. Main tree HEAD unchanged (2c3d62f, no tracked modifications).

## Phase 3d: moa_s3 complete; branch merged (2026-12-06 late to 2026-12-07 01:02)

- moa_s3 training finished. `validate_qa_pipeline.py ckpt --runs moa_s3`: 11 pass, 0 fail; report in `results/checkpoint_validation_moa_s3.md`.
- Commit `c186f37` holds the completed training (moa_s1–s3) and the checkpoint validations.
- Commit `0bf9fd0` merges `qa-pretest-fixes`: C1–C5 (Gate A, D2–D4) and the Phase 4 harness. This is the evaluated code.

## Phase 4: final dev evaluation and validation (2026-12-07 01:04 to 2026-12-08 ~05:00)

Full report: `results/final_dev_validation_report.md`. All numbers are dev-split validation values, not study results.

### Drivers

Each run used `validate_qa_pipeline.py drive --tag <run>_dev -- --run <run> --split dev --threads 4`.

- moa_s1: 01:04–05:35, rc 0, 296 conditions.
- moa_s2, first attempt: started 05:35. The machine shut down at 06:48, during the E1d fit, before any outputs were written. Resumed at 14:49 and finished at 18:53 with rc 0.
- moa_s3: 18:53–23:07, rc 0, 104 conditions, git clean.
- Checkpoint hash before = after for every run. Data opened: tokenizer, calibration and dev only.

### Incident: moa_s2 dev provenance recorded `git.dirty: True` (caused by validation)

1. At 15:29 the moa_s1 `pipeline --full` negative control rewrote the tracked file `results/qa_validation/drive_refusal.json`.
2. At about 16:36, moa_s2 read its git state after the fit, so it recorded `dirty: True`. No code changed.
3. At 18:55 the file was preserved as `drive_refusal_moa_s1_pipeline.json` and the tracked copy restored. moa_s3 then recorded `dirty: False`.
4. The researcher chose option (b): a clean re-run.
   - The original moa_s2 dev outputs, fit and drive record were moved unchanged to `results/qa_archive/moa_s2_gitdirty_20261207/`, with a SHA-256 list of 215 files.
   - moa_s2 was re-run from 23:07 to 03:24, rc 0, prov_id `8bbad47d…`.
5. `scripts/compare_rerun_determinism.py` shows bit-identical outputs: all 416 condition arrays, native NLL and gates, and the fit constants. Only `git.dirty`, `created` and prov_id differ.

### Validation

| Check | moa_s1 | moa_s2 (re-run) | moa_s3 |
|---|---|---|---|
| `pipeline --full` | 61 pass, 0 fail | 61 pass, 0 fail | 60 pass, 1 fail (N1) |
| `independent_dev_check.py forward` | 5 pass, 0 fail | 5 pass, 0 fail | 5 pass, 0 fail |

- The moa_s1 forward check first failed on my own over-strict KL tolerance. The stored KL was shown to equal fp16(float32 KL) bit for bit; the criterion was fixed and the first result kept.
- `independent_dev_check.py inventory --runs moa_s1 moa_s2 moa_s3`: 45 pass, 1 fail (N1).
- `validate_qa_pipeline.py stats --runs moa_s1 moa_s2 moa_s3 --limit 1099`: 18 pass, 0 fail. `--limit` only sizes the D1 mask spot check; all statistics use 1,099 windows.
- `independent_dev_check.py stats`: 29 pass, 0 fail. It covers PE-A, S1–S3, Holm, C3, C4, the heterogeneity Wald tests, and C5: one BH family of 630 tests.

### N1 (open, for the researcher)

- The moa_s3 layer-2 per-layer E1d constant is +4.8e-6 nats worse than its layer-mean start on the calibration probe.
- The joint fit improves in every seed. On dev, that same layer-2 constant beats the layer-mean (E4_L2_total 0.01056 vs 0.01130).

### Status

- No test file was opened by any process: 27 records scanned, and every refusal control was refused before loading data.
- Pre-test freeze record: `results/pretest_freeze_record.md`.
- **Stopped at Gate B.**

## Phase A: final pre-test audit (2026-12-08)

The researcher issued a master prompt with Phases A–J. Phase A, the pre-test audit, is complete. Full report:
`results/final_pretest_audit.md`.

- **Hashes:** the plan, FROZEN.json, tokenizer, calibration, dev, and all 3 final.pt and fit.pt files were
  re-hashed. All match. Code identity with `0bf9fd0` gives CODE_OK.
- **Tests:** `pytest` gives 61 passed (`results/phaseA_pytest.log`).
- **Dev regeneration under the test-refusing guard** (`scripts/run_guarded_dev.py`):
  - aggregate_qa, analyze_e5, exploratory_bh and describe_routing all rc 0
    (`results/phaseA_regen_dev.log`).
  - All committed `aggregate_dev` files are byte-identical.
  - New dev-only outputs include the real-mask D1 file (4.76% of windows excluded).
- **E1d convergence audit:**
  - The protocol `results/convergence_audit/PROTOCOL.md` was written before running.
  - Calibration only.
  - G = 0.00110 / 0.00107 / 0.00086 for s1 / s2 / s3, against a criterion of < 0.005. **Met for all seeds.**
  - The frozen fit attains about 99% of the improvement.
  - Checkpoint and fit hashes are unchanged.
  - The curve had not fully plateaued, so G is a lower bound (limitation L1).
- **N1:** it is restricted to the exploratory E4 E1d rows, and it does not replicate on the 1,209-window set S.
  Every per-layer constant beats the layer-mean there; moa_s3 layer 2 has d = −6.3e-5. The check itself is unchanged.
- No test file was opened, and no test outputs exist.
- **Stopped at Gate B: explicit authorisation is required.**
