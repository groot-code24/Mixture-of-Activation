# Final independent scientific audit (Phase 2)

**Date:** 2026-12-10. **HEAD:** `3fa3808`, clean tracked tree.

**Scope:** the whole study after Q-B. Analysis only: no model was trained or evaluated, and no frozen file, output or
checkpoint was changed.

**Result: PASS.** No discrepancy changes the primary result.
- **Q-A: PE-A is SUPPORTED** in all three seeds. This confirmatory verdict is reproduced by three independent
  implementations.
- **Q-B:** descriptive only. moa does **not** beat swiglu at this scale (P1). By the plan's §8 rule, confirmed by the
  researcher (ledger L16), Q-A is framed as the gate dependence of a model that does not benefit from its gates
  relative to SwiGLU.

## 1. Method

The plan asks for an independent implementation of every critical check where practical. Three layers of
independent verification now exist:

| Layer | Code | Algorithms and random streams | Covers |
|---|---|---|---|
| Frozen pipeline | `scripts/aggregate_qa.py`, `analyze_e5.py`, `exploratory_bh.py` and others | multinomial-weight window bootstrap, PCG64 seed 0 | everything (the reported record) |
| Stage 2 (2026-12-09) | `results/phase6_stage2/stage2_verify.py`, `stage2_compare.py`; imports nothing from the project | window-index resampling, Philox seed 20261209, own Holm, BH and CR1 (QR), own category rules | PE-A, S1–S3, all 420 exploratory Q-A tests, E5 regressions (210), global BH (630) |
| Stage 3 (2026-12-09) | `results/phase6_stage3/stage3_d1_verify.py`; own 13-gram mask built with 128-bit hashing | Philox seed 20261210 | D1 mask and clean-token PE-A and secondaries |
| **Phase 2 (this audit)** | `results/final_audit/phase2_independent_checks.py`; numpy and scipy only, no project imports | **Dirichlet (Bayesian) window bootstrap**, t intervals and TOST, own sign-flip (seed 31337), own Holm and BH | PE-A, S1–S3, verdict rule, denominators, BH family, D1 clean PE-A, run identities, chronology, Q-B |

**Phase 2 outputs:**
- `results/final_audit/out/phase2_independent_checks.json` (status PASS, 0 failures);
- `phase2_independent_checks.log` (28 s);
- `checksum_reverification.log`.

**Statistical unit.** Throughout, it is the evaluation window: 1,256 per seed on test, 128 for E3-dose and 1,099 on
dev. Seeds are analysed separately. The permutation seeds of E2 and S3 are averaged per token (D2) and never counted
as replicates.

## 2. What was independently reproduced

### 2.1 Primary endpoint PE-A (ΔNLL, E1d joint constant, all layers; test)

| Seed | Mean (frozen = independent) | Frozen 95% CI | Phase 2 Dirichlet 95% CI | t-based 95% CI | d_z | window t | sign-flip p | Holm p |
|---|---|---|---|---|---|---|---|---|
| moa_s1 | 0.168009 | [0.16527, 0.17071] | [0.16524, 0.17080] | [0.16524, 0.17077] | 3.365 | 119.2 | 1/10,001 | 3/10,001 |
| moa_s2 | 0.128775 | [0.12641, 0.13111] | [0.12650, 0.13108] | [0.12645, 0.13110] | 3.063 | 108.5 | 1/10,001 | 3/10,001 |
| moa_s3 | 0.122097 | [0.11983, 0.12434] | [0.11982, 0.12434] | [0.11982, 0.12437] | 2.972 | 105.3 | 1/10,001 | 3/10,001 |

- **Means and d_z:** identical to the frozen record (differences under 1e-9).
- **Interval endpoints:** within 9e-5 of the frozen values, which is Monte Carlo error. Three bootstrap families and a
  t interval agree.
- **Permutation resolution:** 0 of 10,000 sign flips reached the observed statistic, in every seed and every
  implementation. So p = 1/10,001, the randomisation floor, and the Holm p is 3/10,001.
  - Report these as bounds set by the number of flips, not as estimates.
  - "p < 1e-4" is correct for the raw p only.
- **SESOI:** the smallest mean is 24.4 × SESOI (0.005). No seed is TOST-equivalent.
- **Verdict under plan §6** (every seed Holm p < 0.05 and mean > SESOI): **SUPPORTED**, the same as the frozen record.

### 2.2 Secondary family S1–S3 (Holm within family, per seed)

The Phase 2 means match the frozen `secondary.csv` exactly. Each of the 9 tests has p at the floor, Holm p 3/10,001,
and is positive in all seeds.

| Test | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| S1 ΔNLL(E1e) | 0.01614 [0.01544, 0.01687] | 0.01667 [0.01593, 0.01745] | 0.01631 [0.01555, 0.01708] |
| S2 L(E3-gain) − L(E3-comp) | 0.24728 [0.24278, 0.25164] | 0.19271 [0.18900, 0.19658] | 0.16575 [0.16231, 0.16927] |
| S3 token-matched shuffle (5-perm avg) | 0.02851 [0.02774, 0.02930] | 0.02951 [0.02874, 0.03030] | 0.02916 [0.02833, 0.03001] |

The S1 ratio E1e / E1d (interval only) was reproduced in Stage 2: 0.096, 0.130 and 0.134.

### 2.3 Exploratory evidence (reproduced in Stage 2; family size re-checked here)

- **E1–E4** (420 Q-A exploratory tests):
  - point estimates and d_z are identical;
  - interval endpoints differ by ≤ 3.2% of the width (Monte Carlo);
  - sign-flip classifications at 0.05 agree in all 116 non-floor rows;
  - E4 layer-3 total = direct holds bit for bit (D3).
- **E5** (210 OLS regressions, CR1 window-clustered): β agrees to 1e-12 and SEs to 1e-11 relative.
  - The category counts agree.
  - The quintile boundary rule is plan-compatible but **boundary-sensitive** (§4).
- **Global BH family (D4):**
  - 630 tests.
  - Phase 2's own BH on the frozen p-values gives 551 discoveries (max |Δq| = 0).
  - Stage 2's BH on independently recomputed p-values gives 550.
  - Six discoveries have q in [0.040, 0.050).
- **E2 and E3 permutation and intervention results:** reproduced as part of the 420 rows above.
- **E3-dose:** moa_s1 only, the first 128 windows, 192 conditions; 154 of 192 are global-BH discoveries.

### 2.4 D1 contamination sensitivity (exploratory)

- **Mask:** rebuilt independently in Stage 3. 22,102 of 321,536 targets are excluded (6.874%), the same element for
  element as the frozen function. 19 windows are fully excluded.
- **Phase 2:** recomputed the clean-token PE-A from that mask with the Dirichlet bootstrap:

  | Seed | Clean PE-A | Interval |
  |---|---|---|
  | moa_s1 | 0.16791 | [0.16513, 0.17077] |
  | moa_s2 | 0.12829 | [0.12589, 0.13068] |
  | moa_s3 | 0.12216 | [0.11976, 0.12452] |

  These are consistent with the Stage 3 and frozen D1 intervals. |Δ| vs all tokens is ≤ 0.00048 nats.
- **Conclusion:** unchanged. PE-A does not depend on test text that also appears in train.

### 2.5 Q-B descriptive results

- **Recomputation:** the Phase 2 Dirichlet recomputation from the saved arrays, whose hashes match the evaluation
  manifest, reproduces all 8 differences (to < 5e-6) and the window intervals (to Monte Carlo error).
- **Test differences vs moa_s1:**

  | Arm | Δ (nats) |
  |---|---|
  | la | +0.0399 |
  | swiglu | −0.0722 |
  | gain | −0.0013 (interval includes 0) |
  | comp | +0.0090 |

- **P1:** moa beats swiglu on dev = **False**, and on test = **False**.

### 2.6 Sample counts, denominators, missing and excluded observations

| Item | Value | Check |
|---|---|---|
| Test split | 321,623 tokens, giving 1,256 non-overlapping windows of 256 targets (321,536) | windows follow from the split length |
| Condition files (test) | moa_s1 296 (104 + 192 dose); moa_s2 104; moa_s3 104 | dose is moa_s1 only, by plan §5 |
| Array shapes | [1256, 256]; dose [128, 256] | all files |
| Non-finite values | 0, in every condition and native array | |
| Calibration fit | 2,476,032 tokens = 9,672 windows × 256, from `calibration.u16` (2,476,069 tokens) | the fit's recorded `n_tokens` |
| Dev (Q-B) | 1,099 windows, 281,344 targets | |
| Excluded observations | D1 only (exploratory): 22,102 targets. E5 categories with < 50 tokens: none excluded (smallest, eos, has 59) | |
| Missing observations | none. No condition was skipped; the n_conditions in the manifests equal the files present | |

### 2.7 Run identities: accepted and archived

- **Accepted Q-A test runs (moa_s1–s3):**
  - every manifest has git `11ba4c7`, `dirty: false`, and `prereg_sha256` = `317bdbd9…`;
  - each manifest's `final.pt` and `fit.pt` hashes match the files on disk;
  - each fit's provenance points to the same `final.pt`;
  - training commit `2c3d62f`, clean; fits at `0bf9fd0`, clean.
- **Archived runs** (`results/qa_archive/`; all `dirty: true`; not used for any result):
  - moa_s2 dev (2026-12-07);
  - moa_s2 test and moa_s3 test (2026-12-09).

  All archive checksum files verify. The two `.logs` checksum files list pre-move paths; the moved copies match their
  listed hashes (audit F1). The accepted s2/s3 test reruns were byte-identical to the archived originals (104 `.npz`
  each, native NLL and gates).
- **Q-B arms:**
  - trained at `8410bfe` (clean);
  - postflight records with no failures;
  - evaluated at `ebc0050` (clean).
- **Integrity:** every checksum set (Stage 1 inputs, 1,026 files; Stage 2; Stage 3; archives; phase7_qb_prep) verifies
  in `results/final_audit/checksum_reverification.log`. The frozen and reference hashes are unchanged.

### 2.8 No test output used for selection or calibration

| Decision | Data used | When | Before first test access? |
|---|---|---|---|
| LR selection (moa, la, swiglu = 0.002) | 3M-token sweep, 128 dev windows | commit `2c3d62f`, 2026-12-05 21:05 IST | yes |
| E1d constants c* | calibration split (2,476,032 tokens) | fits created 2026-12-07 02:42 (s1), 2026-12-08 00:51 (s2), 2026-12-07 20:36 (s3) | yes |
| E1e λ | dev (λ = 1 chosen from {1, 10, 100, 1000} on dev NLL, in all three seeds) | inside fit.pt | yes |
| D1–D4 deviations | plan text and code | dated 2026-12-05 / 2026-12-06 | yes |
| Q-B settings (arms, seed, tokens, LR, queue) | fixed in `2c3d62f` | 2026-12-05 | yes |
| D5 (Q-B interval method) | plan text plus a dev-only illustration | 2026-12-09 | **no**: after Q-A test, before any Q-B arm was trained or evaluated; changes no point estimate |

- **First model evaluation on test:** moa_s1, 2026-12-08 19:14 IST (Gate B).
- **Test token ids, not model outputs,** were read earlier, for data preparation and the 13-gram overlap count
  (disclosure X9).

## 3. What was not independently reproduced

- **Model training.** moa_s1–s3 and the four Q-B arms were not retrained by independent code. Training determinism
  is supported by:
  - the trainer's resume-equivalence test;
  - two bit-identical resume overlaps (moa_s1 at step 1,413; swiglu_s1, steps 958–1,068).
- **The interventions themselves.** The per-token ΔNLL arrays come from the project's Q-A harness: native patching,
  gate replacement, permutation and clamping. All audits recomputed the *statistics* from those arrays, not the
  arrays. The supporting evidence is:
  - P2 (native patch reproduces native outputs bit-exactly, in the test suite);
  - the byte-identical s2/s3 reruns. These are the same code, so they show reproducibility, not independence.
- **The E1d fit** (the c* optimisation) was not rerun. Its convergence gap G is a lower bound (disclosure X1). So PE-A
  is measured against the preregistered fitted constants, not proven-optimal ones.
- **Data preparation and tokenisation** were not re-executed. Their identity rests on frozen hashes (tokenizer,
  splits, data manifest), and the `wikitext.py` identity on commit `f8e52ca` (X5).
- **The E4 heterogeneity Wald statistics** reproduce only to within 4.4% (bootstrap covariance noise). Every p is 0 to
  machine precision in both implementations.

## 4. Discrepancies and their impact

| # | Discrepancy | Impact |
|---|---|---|
| A | Interval endpoints differ across implementations by ≤ 1.7e-4 (PE-A) and ≤ 3.2% of the width (exploratory) | none: Monte Carlo |
| B | BH discoveries: 551 (frozen p) vs 550 (independent p). `moa_s1 E3dose_L1_k5_d+0.1` sits at the boundary | exploratory only. Report 551 and flag 6 borderline discoveries |
| C | E5 quintile boundary rule: an alternative reading moves 4 tokens and changes 8 of 75 quintile coefficients | exploratory only. Describe quintile results as boundary-sensitive |
| D | `primary.json` carries `strongly_supported: true`, which is not a preregistered label (X3) | none. Report "Supported" only |
| E | Archive `.logs` checksum files list pre-move paths (F1) | none. The files verify by content |
| F | The Q-B execution report initially omitted the prior-exposure disclosure (P4) and the deviations and limitations | corrected by a dated addendum (§7 of that report) |
| G | The s2/s3 provenance reruns (X4) still lack a `deviations.md` entry (decision R6, open) | none on results (byte-identical). A disclosure gap to close before the manuscript |
| H | `base.yaml` defaults (50M tokens, LR 0.004) and older text saying 50M are stale. Every run used 30M and 0.002 via the queue, which postflight checks (F9 / P5) | none. Documentation only (R9) |

**No discrepancy changes PE-A, S1–S3, the verdict or the Q-B numbers.**

## 5. Final confirmatory verdict (Q-A)

**PE-A: SUPPORTED** (plan §6), in all three training seeds:
- means 0.168, 0.129 and 0.122 nats/token;
- each Holm p is at the randomisation floor (3/10,001);
- each mean is at least 24 × SESOI.

Replacing the native token-adaptive gates with the best preregistered fitted *constant* gates worsens test NLL. These
models therefore functionally depend on the token-adaptivity of their gates at inference time, relative to those
constants.

**Framing (plan §8, P1, confirmed by the researcher):** this is the dependence of a model that does **not** beat
SwiGLU at this scale. It shows what the trained MoA models use. It does not show that token-adaptive gating is
beneficial.

**Secondary family:** S1, S2 and S3 are all positive and Holm-significant in every seed.
- **S1:** the token-ID table recovers only part of the gap. ΔNLL(E1e) is about 0.016, roughly 10–13% of Δ_adapt.
- **S2:** fixing the gain hurts more than fixing the composition.
- **S3:** token-matched shuffling still costs about 0.029 nats, so some context information beyond token identity
  matters.

## 6. Exploratory conclusions (separate; not confirmatory)

- **Global BH:** 551 of 630 tests are discoveries at FDR 0.05 (E1a–c, E2, E3, E4 effects, contrasts and
  heterogeneity, E3-dose and E5). Six have q in [0.040, 0.050).
- **E3-dose:** moa_s1 only, 128 windows.
- **E5 categories:** descriptive strata. Quintile rows are boundary-sensitive, and eos rows are unreliable (59 tokens).
- **D1:** PE-A is robust to excluding train-overlapping 13-grams.
- **Q-B** (descriptive; one seed; evaluation-noise intervals): on test, relative to moa_s1:
  - swiglu −0.072 (better);
  - la +0.040 (worse);
  - gain −0.001 (indistinguishable);
  - comp +0.009 (slightly worse).

  This gives no evidence that MoA gating provides a training-time benefit at this scale, and no causal attribution
  between gain and composition at training time.

## 7. Remaining threats to validity

1. **E1d optimality.** The constants are fitted, not proven optimal (the G lower bound). PE-A could be smaller against
   better constants. The conclusion holds relative to c*.
2. **Scale and domain.** The models are about 3.3M parameters, trained on 30M tokens of WikiText-103 on CPU. There is
   no OOD evaluation, and no claim of generalisation.
3. **Three training seeds for Q-A, one for Q-B.** Between-seed variance in PE-A is visible (0.122–0.168). For Q-B it is
   unknown.
4. **Inference-time interventions only.** Q-A establishes functional dependence at inference. It says nothing about
   what training with constant gates would produce (H was not run).
5. **Interventions move the model off-distribution.** Replacing gates changes downstream activations. E4's "direct"
   clamps downstream gates, not downstream states, so total − direct is not a mediation effect (D3).
6. **Permutation p-values are bounded by resolution.** They show that the effects exceed every sampled null
   realisation. They do not quantify how far.
7. **Post-hoc elements:** D5 (decided after the Q-A test results) and this audit's framing decisions. Neither changes a
   point estimate or a confirmatory procedure.
8. **Disclosure gaps still open:** the R6 deviation entry for the provenance reruns, and the stale-document cleanup R9.
