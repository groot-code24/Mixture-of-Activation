# Final execution state: Phase 1 audit

**Audit time:** 2026-12-05, 23:46 IST.
**Method:** read-only. No experimental artifact was modified, no process was started or stopped, the test split was not read, and `prereg/analysis_plan.md` was not touched.

## 1. Repository
- **Commit:** `2c3d62f19309fb8f201fac3e0d643ce898a0a124` on `master`, "LR sweep complete + one-time edge extension; LR selection (0.002 all arms); audit".
- **Tracked files:** no modifications (`git status` shows none).
- **Untracked files:**

| Path | What it is |
|---|---|
| `configs/train/resolved/moa_s1.yaml` | Resolved config written by the queue |
| `results/runs/moa_s1/` | Running training run (`checkpoint.pt`, `manifest.json`, `train_log.jsonl`) |
| `results/main_qa_queue.{log,err}`, `results/main_qa_monitor.csv` | Queue log and resource monitor |
| `scripts/monitor_training.ps1` | Resource monitor (not part of the experiment) |
| `scripts/validate_qa_pipeline.py` | Q-A validation harness (PROMPT 3) |
| `results/qa_validation_report.md`, `results/qa_validation/`, `results/qa_validation_*.log` | Q-A validation outputs |
| `results/qa/sweep_moa_lr0.002/`, `results/qa/aggregate_smoke_dev/`, `results/qa/aggregate_dev_limit16/` | **Validation-only** outputs: 3M-token sweep checkpoint, 16 dev windows. Not results. |

- **Commits deferred until the training queue ends.** A commit now would change the git SHA that `moa_s2` and `moa_s3` record, so the three seeds would no longer share one recorded commit. The manifest's dirty flag ignores untracked files, so leaving these files untracked is safe.
- **Earlier tracked artifacts:** `results/qa/smoke_moa/` (902 files) is an earlier pipeline smoke output on dev. It is validation-only.

## 2. Environment
- **Software:** Python 3.10.11 (venv `.venv`), torch 2.11.0+cpu, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3, tokenizers 0.23.3. These are recorded in the `moa_s1` manifest and confirmed again here.
- **Hardware:** AMD Ryzen 3 7320U (4 cores, 8 threads), 7.3 GB RAM, CPU only, fp32. Free space on D: was 103.8 GB.
- **Determinism:** training uses 8 threads and deterministic algorithms.

## 3. Frozen preregistration and data
| Item | Recorded (`prereg/FROZEN.json`) | Recomputed now | Status |
|---|---|---|---|
| `prereg/analysis_plan.md` | `317bdbd9…3679d41` | `317bdbd9…3679d41` | ✅ unchanged; last commit is the freeze `32d2051` |
| Tokenizer `bpe8192.json` | `fa6dbdb3…bf6a00` | `fa6dbdb3…bf6a00` | ✅ |
| train.u16 (132,262,726 tokens) | `4e69e24d…2b21a5` | `4e69e24d…2b21a5` | ✅ |
| calibration.u16 (2,476,069 tokens) | `323ba9d8…eac58c` | `323ba9d8…eac58c` | ✅ |
| dev.u16 (281,390 tokens) | `714a492c…1fca` | `714a492c…1fca` | ✅ |
| test.u16 (321,623 tokens) | `7bcb996a…b358` | **not recomputed** | Its contents were deliberately not read. File size of 643,246 bytes = 2 × 321,623 (metadata only); mtime 07:38 is before the freeze at 08:01. `run_qa.py` `check_frozen` verifies this hash at test time, before evaluation. |

- **Data revision:** `Salesforce/wikitext` `b08601e0…`.
- **Deviations logged:** one, D1 (exploratory contamination-robustness analysis).
- **Earlier access to test data:** `scripts/contamination.py` read test **token ids** to compute 13-gram overlap: 6.9% of test 13-grams and 4.8% of dev 13-grams occur in train. No model was evaluated on test, and no loss or metric was computed. No Q-A test output exists.

## 4. Training runs
### Processes
Inspected with `Win32_Process`. There are no duplicates and no orphans.

| PID | Role | Started |
|---|---|---|
| 14752 → 17536 | `run_queue.py configs/train/main_qa.queue` (venv launcher → interpreter); holds the keep-awake request | 21:06:16 |
| 19340 → 17764 | `train.py configs/train/resolved/moa_s1.yaml`; 1.4 GB resident, 1.73 GB peak | 21:06:16 |
| 10188 | `monitor_training.ps1` (5-minute samples → `results/main_qa_monitor.csv`) | 21:06:18 |
| 5300/1864 | Claude-session watcher: reports when a `DONE` appears, the queue exits or the log stalls for 20 min | 21:06:33 |

### Main Q-A runs (`configs/train/main_qa.queue`)
| Run | Status | Progress | Last train loss | Last dev loss (128 windows) | Resumes | Notes |
|---|---|---|---|---|---|---|
| `moa_s1` | **running** | step 875 / 1,831 (47.8%) at 23:46 | 4.447 | 4.396 (step 800) | 0 | Healthy: gradient norm about 0.5, monotone dev loss. Throughput 1,450–1,775 tok/s; it fell while validation jobs were sharing the CPU. |
| `moa_s2` | queued | — | — | — | — | Starts automatically after s1 |
| `moa_s3` | queued | — | — | — | — | |

**Configuration check (`moa_s1`):**
- The resolved config and the manifest match the frozen plan: d=192, L=4, 4 heads, d_ff=512, vocab 8192, ctx 256, `ffn=moa`.
- Training settings also match: lr 0.002, 30M tokens, seed 1, 16 × 4 × 256 = 16,384 tokens/step, warmup 2%, cosine to 5%, weight decay 0.1, clip 1.0, 8 threads.
- Provenance: config hash `582da042db737f1f`, git `2c3d62f` with `dirty=false`.
- Compared with the selected sweep run `sweep_moa_lr0.002`, only `seed`, `run_id` and `total_tokens` differ.
- Activation dictionary in `src/moa_causal/models/ffn.py`: GELU (exact), SiLU, ReLU², LeakyReLU (0.01), tanh, ReLU, as in plan §4.

**ETA:** this is an estimate from the recent rate of about 5.7 steps/min.
- `moa_s1` finishes around 02:30 on Dec 6.
- `moa_s2` and `moa_s3` take about 5–5.5 h each, so the whole queue ends around 12:30–13:30 on Dec 6.

### Other runs
- **Sweep:** 12 runs completed; they were validated in `results/lr_audit.md` and used only for LR selection.
- **Smoke:** `smoke_moa` and `smoke_swiglu` (40 steps).
- **Q-B pilot** (`configs/train/pilot_qb.queue`: `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1`): **not started**. By plan §4 it runs after Q-A on test.
- **Failed runs:** none. `sweep_la_lr0.004` was slowed by Modern Standby but completed intact.

## 5. Checkpoints
| Checkpoint | Status |
|---|---|
| `moa_s1/final.pt` | **does not exist yet**. Only the rolling `checkpoint.pt` exists, and it was deliberately not opened. |
| `moa_s2/final.pt`, `moa_s3/final.pt` | do not exist |
| `sweep_*/final.pt` (12) | complete, with finite weights and `DONE`. **Not** Q-A models. |
| `sweep_moa_lr0.002/final.pt` (`401bcc24…1aae9`) | Used **only** as a stand-in to validate the Q-A pipeline |

**Validated main checkpoints: none.** The validation command is `scripts/validate_qa_pipeline.py ckpt --runs moa_s1 moa_s2 moa_s3`. It is implemented and ready, and covers:
- config and seed;
- tokenizer and data hashes;
- steps against `DONE`, the log and the manifest;
- finite weights and a strict load;
- reproduced dev loss;
- deterministic native passes and gate shapes;
- seed independence.

## 6. Evaluation status
| Item | Status |
|---|---|
| Q-A pipeline validation on dev (stand-in checkpoint, 16 windows, 296 conditions) | ✅ 54/54 pipeline, 12/12 statistics and 44/44 pytest checks; `results/qa_validation_report.md` (CONDITIONAL GO) |
| Q-A on test | ❌ not run; no `results/qa/*/test*` exists |
| Full dev run on the main checkpoints | ❌ not run; checkpoints don't exist |
| E5, D1 robustness | ❌ code exists (`analyze_e5.py`); only smoke-validated |
| Q-B pilot training and evaluation | ❌ not started (`eval_qb.py` exists) |
| H (healing test, exploratory, plan §5) | ❌ **no code**. `docs/IMPLEMENTATION_STATUS.md` marks it optional. |
| OOD (named in the plan §6 exploratory list) | ❌ **not defined anywhere in the frozen plan**; no dataset and no code |
| Routing descriptives and figures | code exists (`describe_routing.py`, `make_figures.py`); nothing generated from main models |

## 7. Outstanding blockers
| # | Blocker | Type | Can proceed now? |
|---|---|---|---|
| B1 | `moa_s1`–`s3` training incomplete (ETA about 13:00 on Dec 6) | Compute | Wait |
| B2 | Step 1 checkpoint validation for all three seeds | Validation | After B1 |
| C1 | Dose stage must run on seed 1 only; aggregation must not expect dose for s2/s3 | Code (`run_qa.py`, `aggregate_qa.py`) + tests | **After the queue ends**: editing tracked files now would mark `moa_s2`/`s3` manifests dirty |
| C2 | Checkpoint, fit and config provenance hashes in Q-A manifests, linked per condition | Code + tests | After the queue ends |
| C3 | Combining E2 permutation seeds (S3, E5) | **Researcher decision (Gate A)** | Decision report can be written now |
| C4 | E4 layer and total-vs-direct contrast definitions | **Researcher decision (Gate A)** | Decision report can be written now |
| C5 | Exploratory BH family: §6 "all remaining tests" vs §7 "categories × interventions × seeds" | **Researcher decision (Gate A)** | Decision report can be written now |
| N1 | **New.** The E1d fit returns the final Adam iterate and never checks full-batch calibration NLL against its start point. On smoke it still beat E1b, so this is not a defect, but it is unverified on the main models. | Validation check | Add in final dev validation |
| N2 | **New.** OOD is listed in the exploratory family but undefined in the plan; H has no code. | Scope decision (Gate C if added) | Default: report both as not done |
| N3 | **New.** Throughput evidence is inconsistent: the plan's 40-step smoke runs give MoA 1,830 vs SwiGLU 2,540 tok/s; the sweep logs give MoA 1,920 vs SwiGLU 2,177 (lr 0.002) or 2,688 (lr 0.001). The machine state differed between runs. | Measurement | A controlled benchmark after all training, before the manuscript |

## 8. Recommended execution sequence
1. **Phase 2, now, while training runs; no tracked edits:**
   - Write `results/pretest_decision_report.md` (C3–C5) from the exact plan wording and the code behaviour.
   - Write the C1/C2 change design.
   - **STOP at Gate A.**
2. **Phase 3, after the queue ends and Gate A is approved:**
   - Run `ckpt` validation on `moa_s1`–`s3` and write a per-seed report and `results/training_summary.md`.
   - Commit the untracked validation work.
   - Implement C1, C2 and the approved C3–C5 with regression tests; log the decisions in `prereg/deviations.md`; commit.
3. **Phase 4: final dev validation** on the main checkpoints:
   - Run the full pipeline with the C1 seed schedule.
   - Independently reproduce results from saved per-token outputs, add the N1 check and run all tests.
   - Write `results/final_dev_validation_report.md`.
   - **Stop on any critical failure.**
   - Compute estimate from the plan's 78 s per condition on test, scaled to dev's 1,099 windows: about 2 h per seed for the 104 non-dose conditions, plus about 25 min of dose for seed 1.
4. **Phase 5: pre-test freeze record**, then **STOP at Gate B** for explicit test authorization.
5. **Phase 6, after Gate B:**
   - Q-A on test, exactly once per (model, intervention, seed); about 7–8 h total by the plan's cost figure.
   - Then aggregation, E5, and D1 robustness.
6. **Phase 7:** Q-B pilot training (4 × about 5 h), Q-B evaluation and a controlled throughput benchmark.
7. **Phase 8:**
   - Figures, `results/independent_analysis_audit.md` and `results/scientific_review.md`.
   - Manuscript and reproducibility audit.
   - `results/FINAL_RESEARCH_COMPLETION_REPORT.md`.

Gate C applies to any change to the design, the statistics or the test pipeline beyond the approved C1–C5, including adding OOD or H.
