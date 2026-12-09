# Stage 3: D1 contamination-sensitivity report (EXPLORATORY)

Date: 2026-12-09. HEAD `11ba4c7`. Authorised by the researcher for Stage 3 on 2026-12-09, using existing test
outputs only.

**D1 is an exploratory robustness analysis added after preregistration (`prereg/deviations.md` D1, dated
2026-12-05, before any test evaluation). It reports confidence intervals only. It declares no test, enters no
multiplicity family, and is not confirmatory evidence.** The confirmatory result is PE-A on the full test split
(Stage 2: Supported in all three seeds). D1 asks only whether that estimate depends on test text that also
appears in train.

**Finding.** Excluding contaminated target tokens leaves PE-A unchanged in direction, essentially unchanged in
magnitude (|Δ| ≤ 0.00048 nats/token, ≤ 0.37% of the estimate) and in uncertainty. The paired change is
indistinguishable from zero in every seed. The preregistered interpretation of PE-A is unaffected.

## 1. What was done

* No model was loaded or run; no evaluation job was started. The frozen evaluation code, plan, deviations
  record, data, checkpoints, fits and the 12 Stage 1 outputs were not modified.
* **No stored mask existed.** The frozen `analyze_e5.py` builds the mask in memory from the token streams on
  each run (`contamination_mask`, lines 39–50) and does not save it. The mask was therefore rebuilt twice from
  the frozen `train.u16` / `test.u16`:
  1. independently (own code, two different 64-bit hashes jointly matched, i.e. 128 bits);
  2. with the frozen function `scripts/contamination.py: overlap`, called exactly as `analyze_e5.py` calls it.
* PE-A and the secondary quantities were recomputed on all tokens and on clean tokens with an own
  window-cluster bootstrap (Philox seed 20261210, B = 10,000, window = resampling unit) and compared with the
  frozen `d1_contamination_robustness.csv`.

### Commands (repository root, `.venv/Scripts/python.exe`)

```
python -I results/phase6_stage3/stage3_d1_verify.py results/phase6_stage3/out   # rc 0, 168 s
python -I results/phase6_stage3/stage3_s2_derived.py                            # rc 0 (rerun byte-identical)
sha256sum -c --quiet results/phase6_stage1_inputs.SHA256SUMS                    # OK, before and after
```

Log: `results/phase6_stage3/stage3_run.log`. Outputs and scripts: `results/phase6_stage3/` (8 files, hashes in
`results/phase6_stage3.SHA256SUMS`). All untracked, not committed.

### Input hashes (SHA-256), all equal to the freeze record / FROZEN.json

| Input | SHA-256 |
|---|---|
| `data/processed/wikitext103/train.u16` | `4e69e24da1b5e26018eabf474f103f720d57db92e1b80ac45e806d554c2b21a5` |
| `data/processed/wikitext103/test.u16` | `7bcb996a3a18c795dd9c020e4461c415a3f338adde259b458360aeed63fbb358` |
| `scripts/contamination.py` | `8befa33f278904feccb5bcbbfb0d4a98c69bce9a1d60cf3b37c0d77ae1ebecf9` |
| `scripts/analyze_e5.py` | `11e9f5b2a63d6c0ab74ed97d1b654d428a5087bed28336a272702da4d97e34cf` |
| `src/moa_causal/statistics/inference.py` | `12744541952f9ab57617c04ec2859bbcd970900787a914ae0d39111a5355549a` |
| `prereg/analysis_plan.md` | `317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41` |
| `prereg/deviations.md` | `205ded89ae67730d57517650afcdb98761fc720dc270b3aa6ec2e5abbe360970` |
| `results/qa/aggregate_test/d1_contamination_robustness.csv` (frozen D1 output) | `e11ed6864120228fcfddfa0dfb41c3fe01093b127c75e1ab069f3bfa73c8cd6e` |
| `results/data_checks/contamination.json` (pre-test record) | `7e28fba4aee4a5a980efef6eff8a026831859b17dc4d84140ce0e3bd76c357de` |
| per-condition `dnll` arrays, 3 runs | covered by `results/phase6_stage1_inputs.SHA256SUMS` (`ac843efb…`), verified unchanged |

## 2. Methodology and its verification

**Definition (D1).** Exclude a target token if the 13-gram ending at and including it occurs anywhere in train.
Implementation: for the target at test-stream index i (i ≥ 12), the key is `test[i−12 … i]`; the test stream is
cut into 1,256 non-overlapping windows of 256 inputs, and target t of window n is stream index 256·n + t + 1.

| Check | Result |
|---|---|
| Implementation vs D1 text | Matches: target-ending 13-gram, train as reference, token-level exclusion, estimates recomputed on remaining tokens with the same window-cluster bootstrap |
| Independent mask vs frozen mask | **Identical at all 321,536 target positions (0 disagreements)** |
| Hash collisions | None affect the result: the frozen single 64-bit hash and the independent 128-bit match give the same mask |
| Test 13-grams seen in train | 6.8990% of 321,611, equal to the pre-test record `contamination.json` (`test_vs_train.frac_seen`) |
| Frozen `frac_excluded` | 0.068738803742038, identical in all 15 rows, equal to the independent value |
| Same mask for every seed | Yes. The mask depends only on the data; the frozen code computes it once and applies it to all runs; all three runs score the same 1,256 windows (Stage 0/1 consistency checks) |

Notes on the definition (not errors; disclose in the paper):
* The 13-gram may reach back across a window boundary into tokens the model did not see as context. The
  definition is about the text, not the model's context.
* The first 11 targets of window 0 have no complete 13-gram and are never excluded.
* Overlap is with train only. Calibration overlap (0.25% of test 13-grams) is not part of D1.
* Earlier record wording: `results/final_pretest_audit.md` says the dev D1 run "excludes 4.76% of dev windows".
  It excludes **target tokens**, not windows. The record is left unedited; this note corrects it.

## 3. Exclusion count and structure

* Scored targets: 321,536 (1,256 × 256). **Excluded: 22,102 (6.8739%).** Retained: 299,434.
* Exclusions are clustered: 501 of 1,256 windows contain any; median per window 0; **19 windows are fully
  excluded** (256 of 256) and therefore drop out of the clean estimate. The clean estimate is the token-weighted
  mean over retained tokens, resampled by window.
* By position: 7.17% of targets at t < 16, 6.84% at 16–63, 6.86% at 64–255.

## 4. PE-A: original and contamination-excluded, per seed

ΔNLL(E1d joint constant, all layers), nats/token, relative to the preregistered fitted constants c* (not proven
optimal). Δ = clean − all, paired by window (same bootstrap draws).

| Seed | All tokens (confirmatory) | Clean tokens (D1) | Δ clean − all [95% CI] | Contaminated tokens only |
|---|---|---|---|---|
| moa_s1 | 0.16801 [0.16524, 0.17081] | 0.16791 [0.16509, 0.17075] | −0.00010 [−0.00082, +0.00063] | 0.16930 [0.15920, 0.17993] |
| moa_s2 | 0.12877 [0.12647, 0.13109] | 0.12829 [0.12590, 0.13069] | −0.00048 [−0.00103, +0.00008] | 0.13528 [0.12721, 0.14332] |
| moa_s3 | 0.12210 [0.11983, 0.12442] | 0.12216 [0.11979, 0.12456] | +0.00006 [−0.00043, +0.00054] | 0.12129 [0.11474, 0.12827] |

(Independent bootstrap CIs. The frozen clean CIs are [0.16509, 0.17072], [0.12587, 0.13072],
[0.11976, 0.12451]; the largest endpoint difference from the independent ones is 8.9e-5, Monte Carlo error.
Clean means are identical to the frozen output to 9e-17.)

**Assessment against condition 6:**

| Aspect | Effect of exclusion |
|---|---|
| Direction | Unchanged: positive in all three seeds |
| Magnitude | Changes of −0.00010, −0.00048, +0.00006 (at most 0.37% of the estimate); every Δ CI contains 0 |
| Uncertainty | CI width 0.00566 / 0.00479 / 0.00477 clean vs 0.00557 / 0.00462 / 0.00459 all: about 2–4% wider, as expected from 6.9% fewer tokens |
| SESOI | Every clean lower bound (≥ 0.1198) is far above 0.005 |
| Preregistered interpretation | Unchanged. The PE-A verdict ("Supported", plan §6) is defined on the full test split and is not re-decided by D1; D1 shows that verdict does not rest on contaminated text |

Contaminated tokens alone give PE-A estimates within the clean CIs or close to them (wide CIs: 22,102 tokens,
clustered in 501 windows), so there is no sign that the adaptive-gate effect is driven by memorised text.

## 5. Secondary quantities (descriptive)

Frozen D1 reports E1e (S1), E2 token-matched shuffle 5-seed average (S3, D2) and the two S2 components. S2
itself (gain − comp) is derived here and labelled as such.

| Quantity | Seed | All | Clean [95% CI] | Δ clean − all [95% CI] |
|---|---|---|---|---|
| S1 E1e token table | s1 | 0.01614 | 0.01587 [0.01513, 0.01661] | −0.00027 [−0.00047, −0.00008] |
| | s2 | 0.01667 | 0.01648 [0.01570, 0.01726] | −0.00019 [−0.00041, +0.00001] |
| | s3 | 0.01631 | 0.01599 [0.01520, 0.01679] | −0.00032 [−0.00054, −0.00011] |
| S2 gain − comp (derived) | s1 | 0.24728 | 0.24696 [0.24251, 0.25137] | −0.00033 [−0.00162, +0.00089] |
| | s2 | 0.19271 | 0.19192 [0.18802, 0.19588] | −0.00079 [−0.00166, +0.00007] |
| | s3 | 0.16575 | 0.16472 [0.16119, 0.16826] | −0.00103 [−0.00187, −0.00021] |
| S3 token-matched shuffle | s1 | 0.02851 | 0.02807 [0.02728, 0.02889] | −0.00044 [−0.00067, −0.00021] |
| | s2 | 0.02951 | 0.02922 [0.02841, 0.03003] | −0.00030 [−0.00052, −0.00008] |
| | s3 | 0.02916 | 0.02879 [0.02793, 0.02967] | −0.00037 [−0.00060, −0.00015] |
| E3-gain fixed | s1 / s2 / s3 | 0.28131 / 0.21989 / 0.19219 | 0.28063 / 0.21876 / 0.19113 | −0.00068 / −0.00113 / −0.00106 |
| E3-comp fixed | s1 / s2 / s3 | 0.03402 / 0.02718 / 0.02644 | 0.03367 / 0.02684 / 0.02641 | −0.00035 / −0.00034 / −0.00003 |

* Every clean estimate keeps its sign and stays above the SESOI.
* Excluding contaminated tokens lowers the secondary quantities slightly and consistently (by 1–2% for S1 and
  S3, under 1% for S2); several paired Δ CIs exclude 0. Contaminated tokens show somewhat larger ΔNLL under the
  token-table, shuffle and composition interventions. This is a descriptive pattern: the Δ intervals are not
  tests, are unadjusted for multiplicity, and must not be read as findings.
* The Stage 2 S1–S3 results (Holm per seed, full test split) are unchanged by this analysis.

## 6. Relation to Stage 2 disclosures

* Confirmatory: PE-A (Holm across seeds) and S1–S3 (Holm per seed) on the full test split only. D1 adds no test
  and changes no confirmatory quantity.
* Exploratory: D1 (CIs only), the 630-test global BH family (551 discoveries, six borderline, one Monte-Carlo
  fragile), E5 categories (quintiles boundary-sensitive; eos rows unreliable).
* The script label `strongly_supported` is not preregistered; the verdict is "Supported".
* p-values for PE-A and S1–S3 are at the randomisation floor 1/10,001; report as < 1e-4.

## 7. Conclusion

D1 is verified: the frozen implementation matches its deviation-record definition, the mask reproduces exactly,
exclusions are the same 22,102 target tokens (6.87%) for all three seeds, and every frozen D1 estimate
reproduces. Contamination exclusion does not change the direction, magnitude, uncertainty or preregistered
interpretation of PE-A. This remains an exploratory robustness check and not confirmatory evidence.
