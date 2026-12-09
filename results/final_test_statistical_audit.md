# Stage 2: independent statistical verification of the test aggregation

Date: 2026-12-09. Scope: analysis only. No model was evaluated; no frozen file, checkpoint, fit or command was
changed; the 12 Stage 1 outputs in `results/qa/aggregate_test/` are unchanged. All 1,026 Stage 1 input files
still match `results/phase6_stage1_inputs.SHA256SUMS` after this stage (checked before and after).

**Result: PASSED.** Every confirmatory number and verdict, and every exploratory point estimate, reproduces from
an independent code path. Differences that remain are Monte Carlo (bootstrap / sign-flip) noise or one
plan-compatible definitional choice, each explained below. One exploratory test sits on the BH boundary and is
Monte-Carlo fragile (§5). Five implementation choices are not written in the plan or in `prereg/deviations.md`
(§6); none changes a confirmatory result.

## 1. Method

* Independent code: `results/phase6_stage2/stage2_verify.py` and `stage2_compare.py`, written from
  `prereg/analysis_plan.md` §6–7. They import nothing from `moa_causal` or `scripts/`.
* Different algorithms and random streams from the frozen code: window-index resampling (frozen: multinomial
  weights), Philox generator with seed 20261209 (frozen: PCG64, seed 0), own Holm, BH, CR1 (QR-based, contiguous
  window clusters), own byte-level token decoding and category rules.
* Inputs: per-condition `dnll` arrays and `native_nll.npy` for the three accepted runs, `test.u16`,
  `calibration.u16`, the tokenizer JSON. Reading the test token IDs (for E5 categories) re-reads the same input
  the frozen `analyze_e5.py` read; it reveals no outcome not already computed.
* Outputs and logs: `results/phase6_stage2/` (15 files, hashes in `results/phase6_stage2.SHA256SUMS`).
  Untracked; not committed.

Statistical unit throughout: the evaluation window (1,256 per seed; 128 for E3-dose). Seeds analysed separately.
Permutation seeds are averaged per token (D2), never counted as replicates.

## 2. Input checks

* All 3 × 296/104/104 condition arrays are finite and shaped [1256, 256] (dose [128, 256], moa_s1 only; no dose
  files exist for s2/s3).
* Every window contributes 256 scored tokens, so the token-weighted mean equals the mean of window means.
* E4 layer 3: total and direct arrays are bit-identical for all 5 interventions × 3 seeds (D3 assertion holds).

## 3. Confirmatory results

### PE-A, ΔNLL(E1d joint constant, all layers), nats/token

| Seed | Mean (both) | 95% CI frozen | 95% CI independent | t-based 95% CI | d_z | sign-flip p | Holm p |
|---|---|---|---|---|---|---|---|
| moa_s1 | 0.168009 | [0.16527, 0.17071] | [0.16527, 0.17079] | [0.16524, 0.17077] | 3.365 | 1/10,001 | 3.0e-4 |
| moa_s2 | 0.128775 | [0.12641, 0.13111] | [0.12648, 0.13110] | [0.12645, 0.13110] | 3.063 | 1/10,001 | 3.0e-4 |
| moa_s3 | 0.122097 | [0.11983, 0.12434] | [0.11979, 0.12439] | [0.11982, 0.12437] | 2.972 | 1/10,001 | 3.0e-4 |

* Means and d_z agree exactly (max absolute difference 0.0). CI endpoints differ by at most 1.7e-4, which is
  bootstrap Monte Carlo error; three independent constructions (two bootstraps, t interval) agree.
* In both implementations no sign-flipped statistic reached the observed one (0 of 10,000), so p is the floor
  1/10,001 and Holm p = 3 × floor. The floor is set by the number of flips, not by the data: the window-level
  t statistics are 119, 109 and 105. Report p as "< 1e-4 (randomisation floor)", not as an exact value.
* TOST: 90% CIs lie entirely above +SESOI; not equivalent for any seed (t-based TOST p = 1.0).
* **Verdict under plan §6: Supported.** Every seed has Holm p < 0.05 and mean > SESOI (0.005); the smallest mean
  is 24× the SESOI.
* PE-A is measured against the preregistered fitted constants c*, not against proven-optimal constants (Gate B
  condition, E1d disclosure).

### Secondary family (Holm within family, per seed)

| Test | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| S1 ΔNLL(E1e token table) | 0.01614 [0.01543, 0.01687] | 0.01667 [0.01592, 0.01745] | 0.01631 [0.01555, 0.01708] |
| S2 L(E3-gain) − L(E3-comp) | 0.24728 [0.24294, 0.25183] | 0.19271 [0.18906, 0.19651] | 0.16576 [0.16229, 0.16924] |
| S3 token-matched shuffle (5-seed avg, D2) | 0.02851 [0.02774, 0.02931] | 0.02951 [0.02874, 0.03032] | 0.02916 [0.02832, 0.03001] |
| S1 ratio E1e / E1d (CI only) | 0.0961 [0.0920, 0.1003] | 0.1295 [0.1237, 0.1351] | 0.1336 [0.1277, 0.1395] |

(Independent CIs shown; means are identical to the frozen output.)

* All nine family tests: sign-flip p at the floor in both implementations, Holm p = 3.0e-4, every one positive in
  all three seeds. None is TOST-equivalent.
* S3 sensitivity (seed 0 only, outside the family) reproduces. The five S3 permutation realizations per seed span
  0.02834–0.02865 (s1), 0.02909–0.02991 (s2), 0.02876–0.02950 (s3); descriptive only.

## 4. Exploratory Q-A family (420 tests, all recomputed)

* Row sets match exactly (420 = 3 × [3 E1 + 1 E3-swap + 7 E2 + 40 E4 effects + 15 E4 contrasts + 10 E4
  heterogeneity] + 192 dose).
* Point estimates and d_z: max absolute difference 0.0 and 4e-16.
* CI endpoints: max difference 2.5e-4, at most 3.2% of the CI width (Monte Carlo).
* Sign-flip p: 274 rows at the floor in both; for the other 116 rows max |Δp| = 0.023, and the p < 0.05
  classification agrees in all 116. Effect signs and "CI excludes ±SESOI" agree in all 390 non-Wald rows.
* E4 heterogeneity Wald (30 rows): statistics differ by up to 4.4% (bootstrap covariance noise at B = 10,000);
  all statistics are in the thousands and every p is 0 to machine precision in both.

## 5. E5 categories and the global BH family

### Categories

* eos, number, punct, word_initial, continuation, cap_mid and the three position bins: counts identical
  (written independently from plan §7, including the "previous token not '.', '!', '?', EOS or a '=' header"
  rule for cap_mid).
* **Frequency quintiles differ by a boundary rule, not an error.** The plan says "calibration-frequency
  quintiles by token mass" without a boundary rule. The frozen code assigns a token by the cumulative mass up to
  and including it; the independent code first assigned it by the mass before it. Four boundary tokens move one
  quintile (ids 306, 376, 632, 3157; 2,349 / 313 / 144 / 26 test tokens). Both rules fit the plan text. The
  frozen rule was fixed before test evaluation and is the one reported. Under the before-mass rule, 8 of 75
  quintile coefficients change sign (3) or significance at 0.05 (7) (max |Δβ| = 0.013); quintile results should
  be described as boundary-sensitive.

### Regressions (210 = 14 categories × 5 interventions × 3 seeds)

* Non-quintile rows (135): β max |Δ| 2.4e-12, SE max relative difference 3.3e-12.
* Quintile rows (75), using the frozen boundary rule in the independent code: β max |Δ| 2.2e-13, SE max relative
  difference 2.6e-12.
* p-values: the frozen code uses the normal reference; a t(G − 1 = 1255) reference changes no classification at
  0.05 (largest p ratio 1.42 among p > 1e-10).

### Global BH (D4, 630 tests)

* Recomputing BH on the frozen p-values: identical q-values (max |Δq| 1e-16) and the same **551** discoveries.
* Recomputing BH on the independent p-values: **550** discoveries. The only difference is
  `moa_s1 E3dose_L1_k5_d+0.1` (frozen p 0.0426, q 0.0487; independent p 0.0449, q 0.0513). The Monte Carlo
  standard error of a sign-flip p near 0.04 with 10,000 flips is about 0.002, so this test's classification is
  not stable. Six frozen discoveries have q in [0.040, 0.050) (four dose tests at δ = +0.1, one E4 contrast, one
  E5 row). The frozen, seeded result stands as the reported one; these six should be described as borderline.
* Dose tests: 154 of 192 are global-BH discoveries; they use 128 windows and moa_s1 only (exploratory by design).

## 6. Implementation choices not stated in the plan or deviations record

None affects PE-A or S1–S3. Each should be disclosed in the paper's methods or deviations section.

| # | Choice in frozen code | Plan text | Effect |
|---|---|---|---|
| 1 | `strongly_supported` = Supported and every 95% CI low > SESOI (`aggregate_qa.py:143`) | Plan defines only Supported / Redundant / Inconclusive | Extra, non-preregistered label. Report the verdict as **Supported**; mention the CI criterion only as a descriptive fact |
| 2 | E5 categories with < 50 target tokens excluded (`analyze_e5.py:28`) | No exclusion rule | None in practice: smallest category is eos with 59 tokens, nothing excluded |
| 3 | E5 p-values from the normal distribution | "CR1 SEs", reference distribution unstated | No classification change vs t(1255) |
| 4 | Position categories are fitted without position-bin dummies | Model lists position dummies for every category | Necessary: the dummies are collinear with a position category |
| 5 | log calibration frequency with add-one smoothing, (count + 1) / (total + V) | Smoothing unstated | Needed for zero-count tokens; not varied |
| 6 | Quintile boundary: cumulative mass including the token | "by token mass" | See §5; boundary-sensitive |

Note on the eos category: 59 target tokens spread over at most 59 windows. Its CR1 standard errors rest on few
non-zero clusters and its coefficients vary widely across seeds (e.g. E3-comp: −0.14, +0.07, −0.07). Treat eos
rows as unreliable descriptive strata.

## 7. Conclusions for later stages

1. PE-A: **Supported** in all three seeds, independently confirmed. Means 0.168 / 0.129 / 0.122 nats/token,
   relative to the preregistered fitted constants.
2. S1–S3 hold in all three seeds (Holm p at the randomisation floor).
3. The exploratory family reproduces; 551 global-BH discoveries, six of them borderline and one Monte-Carlo
   unstable.
4. Do not quote `strongly_supported` as a preregistered outcome.
5. Report sign-flip p-values as bounded by 1/10,001; Holm-adjusted 3 × 10⁻⁴ is a floor, not an estimate.
6. Quintile E5 results are boundary-sensitive; eos rows are unreliable.
