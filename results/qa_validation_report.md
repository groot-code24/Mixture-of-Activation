# Q-A pipeline validation and test-safety audit

**Date:** 2026-12-05, completed 23:00 IST.

**Repository:**
- Git commit is `2c3d62f` on `master`.
- No tracked file was modified during this audit (`git status`: untracked files only).
- `prereg/analysis_plan.md` is unchanged (sha256 `317bdbd9…3679d41`, the same value as `prereg/FROZEN.json`).

**Data used:** the calibration and dev splits only. The audit never opened the test split; §6 gives the evidence.

**Decision:** CONDITIONAL GO. See §8. Test evaluation is **not** permitted yet.

## 0. Scope and stand-in checkpoint
- **Main checkpoints:** `moa_s1`, `moa_s2` and `moa_s3` do not exist yet. The training queue is running.
  - `moa_s1` is at step 593 of 1,831.
  - `moa_s2` and `moa_s3` have not started.
- **Stand-in:** Steps 2–5 were therefore run on `sweep_moa_lr0.002`, the 3M-token LR-sweep checkpoint.
  - It has the same architecture, code path and tokenizer.
  - Its sha256 is `401bcc24…1aae9`.
- **What remains:**
  - Step 1 (checkpoint verification) is **pending**. Its checks are implemented, but they can run only on finished checkpoints (§1).
  - Everything else in this report is specific to the pipeline, not to the checkpoint.
- **Why the main checkpoints were not touched:** reading `moa_s1/checkpoint.pt` while the trainer runs could make the trainer's atomic `os.replace` fail on Windows, so it was deliberately left alone.

**Harness:** `scripts/validate_qa_pipeline.py` (new, untracked).
- At import it installs a Python audit hook. The hook:
  - records every file opened under `data/…/wikitext103/`;
  - raises `PermissionError` on any `test.*` file.
- Every check below ran under this hook.
- Machine-readable outputs are in `results/qa_validation/*.json`. Logs are in `results/qa_validation_{drive,pipeline,stats,pytest}.log`.

## 1. Step 1: checkpoint verification (moa_s1–s3): PENDING
The harness command is `validate_qa_pipeline.py ckpt --runs moa_s1 moa_s2 moa_s3`. It is implemented and will run once all three `DONE` markers exist.

It checks:
- **Tokenizer:** sha256 equals `FROZEN.json`.
- **Config:** the resolved config equals the frozen architecture:
  - d=192, L=4, 4 heads, d_ff=512, vocab 8192, ctx 256, MoA K=6;
  - lr 0.002, 30M tokens, seed equal to the run's seed digit, 16,384 tokens per step.
- **Data:** the manifest's data hashes equal `FROZEN.json`.
- **Completion:** the checkpoint step equals the step in `DONE`, the manifest and the last log line (1,831). Resume events are counted.
- **Health:** finite log and finite weights; strict `load_state_dict` succeeds with the expected parameter count.
- **Dev loss:** recomputed on the trainer's 128 dev windows, it reproduces `DONE`'s final dev loss within 1e-5.
- **Determinism:** two native passes are bit-identical, and the gates are `[L,N,T,12]` in (0, 1).
- **Seed independence:** the seeds produce different weights.

The deterministic-evaluation and gate-shape parts of Step 1 already passed on the stand-in checkpoint (§3, row "native evaluation deterministic").

**Required before test:** run `ckpt` mode on all three seeds and record their `final.pt` sha256 (§7, C2).

## 2. Step 2: what `scripts/run_qa.py` builds
The real driver was run on dev (`--split dev --limit 16 --smoke --threads 2`, about 25 min). It built exactly the expected 296 conditions: 0 missing, 0 extra.

| Stage | Conditions | Content |
|---|---|---|
| all-layer | 48 | **E1a** global static, **E1b** layer-specific, **E1c** frequency-weighted, **E1d** calibration-fitted constants, **E1e** token-conditional table; **E2** shuffled routing: 4 permutation kinds (across / within / position / token) × joint/indep × seeds 0–4 = 40; **E3** gain-fixed, comp-fixed, swap |
| single-layer | 56 | **E4** layer-specific interventions, layers 0–3, total effect and direct effect (downstream gates clamped to native) |
| dose | 192 | **E3dose**: 4 δ × 12 gate coordinates × 4 layers |

The native MoA forward is the reference for every condition. The native NLL and native fp16 gates are saved once per run.

## 3. Step 3: dev smoke results. 54 / 54 PASS
Mode `pipeline`, 16 dev windows (4,096 target tokens) and all 296 conditions. Each result was checked against an independent recomputation, not against the driver's own code path.

| Area | Check | Result |
|---|---|---|
| Inputs | Windows are consecutive non-overlapping 257-token dev slices from the start of the split; ids < 8192 | PASS |
| Inputs | Driver native NLL is bit-identical to an independent forward | PASS (0.0) |
| **Identical inputs across conditions** | (independent intervened NLL − saved native NLL) equals the saved dNLL **bitwise**, for 14 conditions spanning every family | PASS, 14/14 bit-exact |
| Attention mask | Changing future tokens leaves past logits unchanged | PASS (past Δ 0.0; future Δ 13.75) |
| Attention mask | SDPA(`is_causal`) equals explicit lower-triangular attention in every layer | PASS (9.5e-7) |
| Shifted labels | Targets are `stream[n·256+t+1]`; NLL equals CE against the next token | PASS (0.0) |
| Shifted labels | Negative control: unshifted labels give much higher NLL | PASS (5.68 vs 8.11) |
| Token NLL | float32 vs a float64 reference | PASS (1.9e-6) |
| dNLL | Per-token dNLL vs float64 recomputation | PASS (4.1e-6) |
| Sequence aggregation | JSON statistics reproduce exactly from per-token dNLL, for all 296; mean equals the token mean | PASS 296/296 |
| Sequence aggregation | Unit of analysis: `n_windows = N`, `n_tokens = N·T` everywhere | PASS |
| KL | Direction is KL(native ‖ intervention); stored fp16 values vs float64 | PASS (8.7e-4, the fp16 rounding) |
| KL | Summary mean vs float64; KL ≥ 0 | PASS (2.1e-8; min −1.3e-6, rounding) |
| Prediction flips | Top-1 flip and top-5 overlap vs recomputation (excluding exact near-ties); summaries equal the arrays | PASS (0 mismatches) |
| Routing statistics | Calibration statistics for E1a/E1b/E1c, mean gain, mean composition and dominant frequency, recomputed from raw gates | PASS (≤ 9e-8) |
| Routing statistics | Calibration tokens only (64 smoke windows × 256) | PASS |
| Routing statistics | Compositions sum to 1 per branch; frequencies sum to 1 | PASS |
| E1e | Table = (Σ_v + λ·layer mean) / (n_v + λ); unseen ids → layer mean | PASS |
| E1e | λ = argmin of dev NLL over {1, 10, 100, 1000} | PASS (λ=1) |
| E1d | Constants are `[L, 2K]`, finite, inside (0, 1) | PASS |
| Gates | Saved native gates `[4,16,256,12]` equal a fresh recording, inside (0.065, 0.874) | PASS |
| **Layer-specific interventions** | All 296 conditions hit the intended layers and mode | PASS 296/296 |
| Layer-specific interventions | Intervened layers receive exactly the preregistered gate values | PASS |
| Layer-specific interventions | Layers before the intervention are bit-identical to native | PASS |
| Layer-specific interventions | Direct effect: downstream gates equal native, bit-exact. Total effect: downstream gates are recomputed | PASS |
| Serialization | One JSON and one NPZ per condition | PASS |
| Serialization | NPZ arrays `[N,T]` with the documented dtypes: dnll f32, kl f16, flip u8, overlap u8 | PASS |
| Serialization | `summary.csv` has 296 unique rows | PASS |
| Serialization | Manifest has git `2c3d62f`, `dirty=False`, split and λ | PASS |

## 4. Step 4: statistics. 12 / 12 PASS
Mode `stats`. The test suite also passed: `pytest tests`, **44 passed**.

| Method | Check | Result |
|---|---|---|
| Window-cluster bootstrap | Synthetic design with a window effect: bootstrap SE = window-cluster SE (0.00257 vs 0.00257), near the theoretical cluster SE (0.00276) and clearly above the token-iid SE (0.00179) | PASS |
| Window-cluster bootstrap | 95% percentile CI width ≈ 2·1.96·cluster SE | PASS (ratio 0.99) |
| Window-cluster bootstrap | Real E1d smoke data: bootstrap SE 0.00584 = cluster SE 0.00585 ≠ iid SE 0.00515 (design effect 1.3) | PASS (§3) |
| Sign-flip | Monte Carlo p vs exact enumeration: 5 synthetic cases, n=12 | PASS (worst 0.4 of tolerance) |
| Sign-flip | Same comparison on real E1d smoke data, 2^16 vectors | PASS |
| TOST | 90% CI within ±SESOI (0.005) → equivalent; 95% CI beyond → exceeds. Tested at effects 0, ±0.004, ±0.006, 0.02 | PASS |
| Holm, BH | Equal independent reference implementations on 300 random p-vectors with ties | PASS (0 mismatches) |
| Cluster-robust OLS | `cluster_ols` equals lstsq coefficients and a loop-built CR1 sandwich, G/(G−1)·(n−1)/(n−k) | PASS |
| `aggregate_qa` | Receives **windows** as units (PE-A `n_windows = N`) | PASS |
| `aggregate_qa` | Exploratory family = every condition except PE-A and the secondary tests (291 rows); BH q present | PASS |
| PE-A decision rule | Holm across 3 seeds + mean > SESOI + all-seed TOST, on 6 synthetic 3-seed scenarios: 0.03×3 → SUPPORTED; 0×3 → REDUNDANT; mixed → INCONCLUSIVE; 0.004 → REDUNDANT; 0.006 → SUPPORTED; sign conflict → INCONCLUSIVE | PASS 6/6 |
| E5 OLS | Script coefficient and CR1 SE reproduced independently, with clusters = windows (G = N = 16) | PASS |
| E5 BH | Applied across categories × interventions × seeds as one family (65 tests on smoke) | PASS |
| D1 contamination mask | Aligns with the 13-gram ending at the target token. Checked by brute-force byte search on 4 flagged and 10 unflagged positions, with calibration as the reference corpus | PASS |

**Units:** in every place inference happens, the unit is the **window**, not the token:
- the bootstrap resamples windows;
- the sign-flip test uses window means;
- d_z is computed on window means;
- the OLS clusters are windows.

## 5. Step 5: failure conditions
| Condition | Result |
|---|---|
| NaN / inf | None in any per-token array or `summary.csv` numeric column |
| Unexpected zero effects | No condition has dNLL ≡ 0 or KL ≡ 0 |
| Missing conditions | None (296 built = 296 expected; 296 JSON + 296 NPZ) |
| Gate shapes | `[L, N, T, 2K] = [4, 16, 256, 12]`; E1d constants `[4, 12]` |
| Layer indexing | Correct for every condition (§3) |
| Checkpoint changes | `final.pt` sha256 is identical before and after the driver run. Weights are unchanged and have no gradients after an E1d fit |
| Determinism | Two native passes are bit-identical. E1d fits and E2 permutations are seeded: same seed → identical, different seed → different |
| Missing seeds | Cannot be tested until training ends; covered by `ckpt` mode (§1) and by C1/C2 (§7) |
| Aggregation | PE-A rule correct on all 6 scenarios. Units correct. Exploratory family as coded (see C5) |
| Accidental test access | None (§6) |

## 6. Test-split access verification
- **Driver run:** the audit hook logged the opened data files as `calibration.u16`, `dev.u16` and `manifest.json`. No `test.*` file was opened.
- **Validation processes:** the `pipeline` and `stats` runs opened `calibration.u16` and `dev.u16` only.
- **Positive control:** the hook blocks a dummy `test.u16` in a temporary directory, so the guard really fires.
- **Refusal check:** run as a subprocess, `run_qa.py --split test --smoke` exits with "--smoke is not allowed on test" **before loading any data**, with 0 files opened.
- **Outputs:** no `results/qa/*/test*` output exists anywhere.
- **`check_frozen`:** runs only for `--split test` and checks the plan, tokenizer and split hashes against `FROZEN.json` before any evaluation.
- **Disclosed, earlier and outside this audit:**
  - `scripts/contamination.py` read the *token ids* of the test split, to compute the 13-gram overlap rate for the D1 robustness analysis (`prereg/deviations.md`, D1).
  - It reads data only: no model was evaluated on test, and no loss or metric was computed.
- **Not usable as evidence:** file last-access timestamps. A directory listing updated them during this audit, even for files that were never read. The audit hook is the evidence instead.

## 7. Errors found and fixes required
**Pipeline code:** no critical defect was found. Every computed quantity reproduced independently.

**Harness bugs (my code, all fixed and rerun):**
- `REMAINDER` argument parsing.
- The guard blocked writing its own dummy file.
- A wrong threshold in the bootstrap check: it required more than 2× the iid SE, where the design gives about 1.5×.
- An `inspect.getsource` call read the stub I had substituted, not the real `contamination_mask`.

None of these indicated a pipeline problem.

**Corrections and decisions required before test evaluation:**

| # | Issue | Severity | Required action |
|---|---|---|---|
| C1 | **Dose stage scope.** `run_qa.py` defaults to `--stages all,single,dose` for every run, but the plan specifies dose for **MoA seed 1 only**. `aggregate_qa` does not filter dose rows, so dose rows from s2 and s3 would enter the exploratory BH family. | Must fix | Run s2 and s3 with `--stages all,single`, or add a seed-1 guard in code after the queue ends. |
| C2 | The Q-A manifest records git SHA and λ, but **not** the sha256 of `final.pt` and `fit.pt`. | Must fix | Record them, either by a code change after the queue or in a pre-test provenance note, before any test run. |
| C3 | **E2 permutation seeds.** S3 (`E2_token_joint_s0`) and the E5 inputs use permutation seed 0 only. The plan does not say how to combine the 5 seeds (0–4). | Researcher decision | Fix the rule (s0 only, or the mean over seeds) and log it in `deviations.md` before test. |
| C4 | **E4 contrasts.** The layer-wise and total-vs-direct contrasts are not computed in `aggregate_qa`. The per-token NPZ files allow them to be computed afterwards without re-running test. | Researcher decision | Write the contrast definitions down before test; implement after the queue. |
| C5 | **Exploratory BH family.** §6 of the plan describes one exploratory family (including E5, OOD, H and Q-B). §7 defines E5 as its own family. The code uses separate families (Q-A exploratory: 291 rows; E5: categories × interventions × seeds). | Researcher decision | Choose one reading and log it in `deviations.md`. The frozen plan stays unchanged. |
| N1 | KL is stored per token as fp16 (rounding error about 9e-4 per token); summary means are float32. | Note | Descriptive only; no action. |
| N2 | No document masking across EOS inside windows. | Note | By design, matches training. |
| N3 | The E5 rule skips categories with fewer than 50 tokens. The test split has about 60 EOS targets, which is borderline. | Note | Report which categories were skipped. |
| N4 | E2-token cannot permute positions whose input id is unique in the split (0.12% of dev). | Note | Report. |
| N5 | The S1 ratio is unstable if Δ_adapt ≈ 0. | Note | Report the CI and interpret with care. |

## 8. Decision: CONDITIONAL GO
- **What passed:**
  - The Q-A evaluation pipeline, statistics and test-safety controls: 54 + 12 + 44 checks, 0 failures.
  - The checks cover every intervention condition, the routing statistics, the layer-specific behaviour, serialization, and inference on windows as units.
- **What is incomplete:**
  - The critical Step 1 checkpoint verification is still to run, because `moa_s1`–`s3` are still training.
  - Corrections C1 and C2, and decisions C3–C5, remain open.
- **Test evaluation is not permitted until:**
  1. the training queue has finished;
  2. `ckpt` mode passes for all three seeds;
  3. C1 and C2 are applied;
  4. C3–C5 are decided and logged in `deviations.md`.
- The frozen hypotheses, the primary endpoint (PE-A) and `analysis_plan.md` were not changed.

**Validation-only outputs (not results):**
- `results/qa/sweep_moa_lr0.002/{smoke_dev,dev_limit16,fit_smoke}`
- `results/qa/aggregate_smoke_dev`
- `results/qa/aggregate_dev_limit16`

They come from the 3M-token sweep checkpoint on 16 dev windows. They exist only to test the code and must not be cited as findings.
