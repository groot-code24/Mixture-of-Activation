# MoA-Causal: implementation status

## Current status: 2026-12-08, end of Phase 4 (supersedes the summary below)

| Stage | Status |
|---|---|
| LR sweep, main training (moa_s1–s3), checkpoint validation | ✅ |
| Pre-test fixes C1–C5 (Gate A, D2–D4) and Phase 4 validation harness | ✅ merged (`0bf9fd0`) |
| Q-A dev evaluation (moa_s1: 296 conditions; moa_s2 and moa_s3: 104 each; 1,099 windows) | ✅ moa_s2 re-run cleanly after a provenance incident |
| Full dev validation: pipeline, independent forward and statistics checks, determinism | ✅ with **one open item (N1, moa_s3 layer 2)** |
| Pre-test freeze record | ✅ `results/pretest_freeze_record.md` |
| Q-A on test, E5/D1 on test, global BH, routing descriptives | ⬜ **waiting for Gate B** (explicit researcher authorisation) |
| Q-B pilot, throughput benchmark (N3), figures, manuscript | ⬜ |
| H (healing test), OOD evaluation (N2) | ❌ not implemented; adding either needs Gate C |

Details:
- `results/final_dev_validation_report.md`: the validation report, incidents, open items and recommendation.
- `results/research_execution_log.md`, Phases 3d and 4.
- `docs/STATUS_2026-12-07.md`: the in-flight snapshot during Phase 4, kept as a historical record.

The rest of this file is the 2026-12-05 snapshot, kept unchanged for history.

---

Snapshot: 2026-12-05, about 10:00 IST. Repository head `08b875d`; the LR sweep is still running.
This file is a status record. It contains **no study results**: the only numbers below are
pipeline checks and partial LR-sweep losses, which are inputs to a preregistered selection rule.

Legend:
- ✅ **Done and verified**: implemented, covered by tests or checked on real data.
- 🟡 **Written, not yet run on real models**: code exists and runs, but only on smoke models so far.
- ⏳ **Running**: in progress now.
- ⬜ **Not started**: depends on earlier steps.
- ❌ **Not implemented**: no code exists. This is either deliberate (out of scope) or optional work deferred until compute allows.

---

## 1. Summary

| Stage | Status |
|---|---|
| Environment, repository, pinned dependencies | ✅ |
| Data pipeline (WikiText-103, tokenizer, splits, hashes) | ✅ |
| Models (MoA, LA, gain-only, comp-only, SwiGLU) | ✅ |
| Training loop (resumable, logged, deterministic) | ✅ |
| Intervention engine (E1–E4) | ✅ |
| Evaluation runner and statistics library | ✅ |
| Test suite (42 tests) | ✅ |
| Preregistration frozen, test-split guard | ✅ |
| Contamination check | ✅ |
| Q-A driver (`run_qa.py`) | 🟡 (smoke model only) |
| Aggregation, E5, routing descriptives, figures, Q-B evaluation | 🟡 (none run on a trained model yet) |
| LR sweep (9 runs) | ⏳ 4 of 9 finished |
| Main training: `moa` seeds 1–3 | ⬜ |
| Q-A on the test split | ⬜ |
| Q-B pilot arms (`la`, `swiglu`, `gain`, `comp`) | ⬜ |
| Final report | ⬜ |
| Healing test H, OOD evaluation | ❌ (optional exploratory) |

---

## 2. Implemented and verified ✅

### 2.1 Environment and repository
- Git repository with 5 commits; `.gitignore` excludes data, checkpoints and the venv.
- `.gitattributes` pins LF line endings so the frozen plan's hash cannot change on checkout.
- venv at `.venv` (Python 3.10.11, torch 2.11.0+cpu, numpy 2.2.6, scipy 1.15.3, pandas 2.3.3,
  tokenizers 0.23.3). Exact versions are in `requirements.lock.txt`. The package is installed editable.

### 2.2 Data: `src/moa_causal/data/wikitext.py`, `scripts/prepare_data.py`
- WikiText-103-raw-v1, pinned to HF revision `b08601e0…`.
- Splits are by article:
  - **calibration** holds out 2% of train articles by hash and is never trained on;
  - **dev** = official validation;
  - **test** = official test.
- Token counts:

  | Split | Tokens | Articles |
  |---|---|---|
  | Train | 132.26M | 27,929 |
  | Calibration | 2.48M | 543 |
  | Dev | 281k | 60 |
  | Test | 322k | 60 |

- Byte-level BPE with an 8,192-token vocabulary, trained on train only.
- Every output file is SHA-256 hashed in `manifest.json`, and the hashes are copied into `prereg/FROZEN.json`.
- **Bug found and fixed:** equation lines inside paragraphs were parsed as article headers, which
  gave 62 test "articles" instead of 60. A regression test now covers it (`tests/unit/test_data.py`).

### 2.3 Models: `src/moa_causal/models/`
- Llama-style decoder: RMSNorm, RoPE, pre-norm, tied embeddings. d=192, 4 layers, 4 heads,
  d_ff=512, context 256.
- FFN arms:

  | Arm | What it is |
  |---|---|
  | `moa` | bi-MoA with sigmoid gates over {GELU, SiLU, ReLU², LeakyReLU, tanh, ReLU} on both branches |
  | `la` | Static learned mixture (same dictionary, constant coefficients) |
  | `gain` | Static composition × per-token sigmoid gain per branch |
  | `comp` | Per-token softmax composition × static learned gain per branch |
  | `swiglu` | Standard baseline |

- Hooks let interventions replace gate tensors without modifying model weights.
- `decompose`/`recompose` split gates into per-branch gain and composition.
- Routing parameters are excluded from weight decay.
- Choices the paper leaves open are documented in `docs/architecture/reimplementation_decisions.md` (R1–R7).

### 2.4 Training: `src/moa_causal/train/trainer.py`, `scripts/train.py`, `scripts/run_queue.py`
- Optimiser and schedule: AdamW (0.9, 0.95), warmup 2%, cosine to lr/20, clip 1.0.
- Batch: 16,384 tokens per step (micro-batch 16 × accumulation 4).
- fp32 with deterministic algorithms.
- Checkpoints every 15 minutes, including RNG state, so runs resume after a crash.
- Each run writes `train_log.jsonl`, `manifest.json` (git SHA, versions, data hashes), `final.pt` and `DONE`.
- `run_queue.py` runs a queue file one subprocess per run and skips finished runs.
- Measured throughput: MoA ≈1,830 tok/s, SwiGLU ≈2,540 tok/s (8 CPU threads).

### 2.5 Interventions: `src/moa_causal/interventions/gates.py`
| ID | Implemented as |
|---|---|
| E1a–c | Global mean, per-layer mean, frequency-weighted constants (`const_spec`) |
| E1d | Optimal constants fitted on calibration (`fit_constants`): joint across layers and per layer |
| E1e | Token-ID-conditional table with empirical-Bayes shrinkage; λ chosen on dev (`table_spec`) |
| E2 | Permutations `across`, `within`, `position`, `token`, each joint or independent across layers (`shuffled_gates`) |
| E3 | Gain-fixed, composition-fixed, dose-response, swap-dominant |
| E4 | Any spec restricted to one layer; **total** effect, or **direct** effect with downstream layers clamped to native gates (`Binder`) |

### 2.6 Evaluation and statistics
- `evaluation/runner.py`:
  - one shared NLL definition;
  - one native pass shared by all conditions in a batch;
  - per-token ΔNLL, KL, top-1 flip, top-5 overlap and residual-norm ratio;
  - streaming calibration statistics.
- `statistics/inference.py`:
  - window-cluster bootstrap and sign-flip test;
  - TOST against ±SESOI (0.005 nats/token) and d_z;
  - Holm and BH corrections;
  - CR1 cluster-robust OLS.
- `analysis/categories.py`: the E5 target-token categories and frequency quintiles.

### 2.7 Tests: `tests/` (42 pass, about 66 s)
- **Models**:
  - shapes and activation definitions;
  - MoA with constant gates equals LA;
  - the identity hook reproduces outputs bit-exactly (precondition P2);
  - causality, gradcheck, and no weight decay on routing parameters.
- **Interventions**:
  - patching native gates back in is exact;
  - permutations preserve the gate multiset and respect their constraints;
  - a single-layer patch leaves earlier layers untouched;
  - total and direct effects differ as expected;
  - decomposition round-trips;
  - the constant fit reduces loss.
- **Statistics**:
  - bootstrap coverage on synthetic data;
  - uniform p-values under the null;
  - TOST behaviour, Holm/BH, cluster OLS, reproducibility.

### 2.8 Preregistration: `prereg/`
- `analysis_plan.md` v1.0 is frozen (sha256 `317bdbd9…`). It fixes the hypotheses, the primary
  endpoint PE-A, the secondary family S1–S3, the exploratory set, the E5 categories and the LR rule.
- `run_qa.py` refuses to evaluate on test if the plan's hash differs from `FROZEN.json`.
- §9 records the budget cuts made before freezing, all decided before any model results existed:
  - main runs 50M → 30M tokens;
  - sweep 5M → 3M tokens;
  - fewer permutation seeds;
  - a smaller dose grid.
- `deviations.md` lists one deviation, D1: an added exploratory analysis that excludes contaminated tokens.

### 2.9 Data checks: `scripts/contamination.py`
- 6.9% of test 13-grams and 4.8% of dev 13-grams also occur in train. The splits are
  article-disjoint, so this is shared Wikipedia phrasing. It is handled by deviation D1.
- Output: `results/data_checks/contamination.json`.

---

## 3. Written, not yet run on real models 🟡

All of these ran end to end on the 40-step smoke models, or are simple enough to check by reading.
None has produced a result yet.

| Script | Purpose | Run so far |
|---|---|---|
| `scripts/run_qa.py` | Fit stage (calibration statistics, λ on dev, optimal constants) plus all E1–E4 conditions, one file per condition | Smoke model on dev only |
| `scripts/select_lr.py` | Applies the prereg LR rule and writes the main and pilot queues; exits 3 when an edge extension is needed | Not yet |
| `scripts/aggregate_qa.py` | PE-A verdict per seed with Holm; S1–S3; exploratory BH | Not yet |
| `scripts/analyze_e5.py` | E5 category OLS and the D1 contamination robustness table | Not yet |
| `scripts/describe_routing.py` | Gain quantiles, composition entropy, R² of gates from token identity and from position | Not yet |
| `scripts/eval_qb.py` | Q-B pilot losses against `moa_s1` on dev and test (evaluation-noise CIs only); also answers P1 | Not yet |
| `scripts/make_figures.py` | Fig. 1 intervention hierarchy, Fig. 2 per-layer effects, Fig. 3 dose slopes, Fig. 4 composition | Not yet |

Planned check before touching test: run the analysis scripts on a `--limit` dev subset of `moa_s1`.

---

## 4. Running now ⏳: LR sweep

The queue is `configs/train/lr_sweep.queue`: 3 arms × LR {2e-3, 4e-3, 8e-3}, 3M tokens, seed 0, 183 steps each.

| Run | Final dev loss (128 fixed dev windows) |
|---|---|
| `sweep_moa_lr0.002` | 5.705 |
| `sweep_moa_lr0.004` | 6.358 |
| `sweep_moa_lr0.008` | 6.371 |
| `sweep_la_lr0.002` | 5.769 |
| `sweep_la_lr0.004` | running |
| `sweep_la_lr0.008`, `sweep_swiglu_*` (3 runs) | queued |

These numbers are inputs to the selection rule, not findings. They come from very short runs and
must not be compared across arms. One consequence already follows from the rule: MoA's best LR is
at the **lower edge** of the grid, so the plan adds one extension run at 1e-3 before main training.

---

## 5. Not started ⬜ (planned, in preregistered order)

1. Finish the sweep, run `select_lr.py`, and run the LR-edge extension(s) if the rule requires them.
2. Train `moa` seeds 1, 2, 3 at 30M tokens (about 4.6 h each).
3. Run the analysis scripts on a dev subset to check them.
4. Q-A on test, run once per model:
   - stages `all,single,dose` for seed 1;
   - stages `all,single` for seeds 2 and 3;
   - then aggregation, E5, routing descriptives and figures.
5. Q-B pilot: train `la`, `swiglu`, `gain`, `comp` for one seed each, as compute allows, then
   `eval_qb.py`. This includes P1: does MoA beat SwiGLU at this scale?
6. Write the final report (`docs/final_report`) from real outputs only. Q-A and Q-B are reported separately.

---

## 6. Not implemented ❌

| Item | Reason |
|---|---|
| **H: healing test** (freeze gates at c*, fine-tune the rest) | Listed as exploratory in the prereg; no code yet. It will be written only if compute remains after step 5. |
| **OOD evaluation** (mentioned in the prereg's exploratory list) | No OOD dataset was selected or downloaded, and no code exists. It will be reported as not done unless added later as a logged deviation. |
| GPU training or larger models | Machine is CPU-only. Q-B therefore stays a single-seed pilot with no inferential claim. |
| Multi-seed Q-B | Same compute limit. |
| Softmax-gated MoA, one-sided MoA, other dictionaries | Only the primary variant (bi-MoA, sigmoid gates) was chosen. The paper's softmax result is used only to motivate H-A3. |
| Comparison against the paper's own checkpoints or code | No official checkpoint or code was available, so this is a from-scratch reimplementation. Fidelity is argued in R1–R7, not checked against the original. |
| Downstream benchmarks (beyond WikiText-103 perplexity) | Out of scope for this plan. |
| Fused or optimised mixing kernel | Tried; 2.8× slower than the reference implementation, so not adopted. |
| Contact with the paper's authors | The researcher's decision; not done. |

---

## 7. Known limitations to state in the report
- Small scale: 4 layers, about 30M training tokens. Conclusions may not transfer to the paper's scale.
- Reimplementation risk: any mismatch with the paper's MoA is documented in R1–R7 but cannot be verified.
- Q-B is descriptive: one seed per arm, and its CIs reflect evaluation noise only.
- Test contamination is 6.9% by 13-gram overlap; the D1 robustness check is exploratory.
