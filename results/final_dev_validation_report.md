# Final development-set validation report: Q-A evaluation, moa_s1–moa_s3

Date: 2026-12-08. Phase 4 (pre-test). Status: **stopped at Gate B**. No test data was evaluated, opened or hashed
for this report.

> **Scope warning.** Every number below comes from the **development split** and is a *validation* quantity. The dev PE-A
> "verdict" exists only to check that the frozen decision rule runs correctly on real outputs. It is **not a study result**
> and must not be cited as one. The preregistered confirmatory analysis is on the test split, after Gate B.

Code evaluated: commit `0bf9fd0` (merge of the pre-test fixes C1–C5). Plan: `prereg/analysis_plan.md`
sha256 `317bdbd9…3679d41` (= `FROZEN.json`; never modified).

---

## 0. Summary

| Item | Result |
|---|---|
| A. Inventory / provenance (independent script, 3 runs) | **45 pass, 1 fail** (the fail is N1 on moa_s3, see §6) |
| B. Full output validation (`pipeline --full`) | moa_s1 **61/61**; moa_s2 **61/61**; moa_s3 **60/61** (N1) |
| C. Cross-seed statistics validation (`stats`) | **18/18** |
| D. `--limit` semantics | Only sizes the D1 mask spot check; every statistic uses all 1,099 windows (§4) |
| E. Independent recomputation | forward pass 5/5 per run (3 runs); statistics **29/29** |
| Determinism (moa_s2 clean re-run vs archived run) | 416/416 condition arrays, native NLL, gates, fit constants **bit-identical** |
| F. N1 / C1 / C2 / C3 / C4 / C5 / checkpoint hashes / test access | N1 **1 open item**; C1–C5 pass; hashes unchanged; no test file opened |

Two incidents occurred and are disclosed in §7. One was a provenance error caused by the validation process itself, and
it was remedied by a re-run that the researcher approved. The other was a self-inflicted tolerance bug in a check script.

Outstanding issues needing a researcher decision are listed in §8. The recommendation is in §9.

---

## 1. Runs evaluated

| Run | Seed | final.pt sha256 | fit.pt sha256 | λ | Stages (C1) | Conditions | prov_id | Driver wall time |
|---|---|---|---|---|---|---|---|---|
| moa_s1 | 1 | `40cb6c46…2505537c` | `836c7df0…840dc02a` | 1.0 | all, single, dose | 296 | `19665900c83267711199c018` | 4.5 h (01:04–05:35, 2026-12-07) |
| moa_s2 | 2 | `f7c93c04…765687bd` | `220a0a5e…b04d12d5` | 1.0 | all, single | 104 | `8bbad47da4384c629db57185` | 4.3 h (clean re-run 23:07–03:24) |
| moa_s3 | 3 | `b3567ef7…aabdc305` | `b39f3ad4…2aa728db` | 1.0 | all, single | 104 | `119d3cc86e08e3a8b7173a03` | 4.2 h (18:53–23:07) |

The full hashes are in `results/pretest_freeze_record.md`.

- **Dev split:** 1,099 windows of 257 tokens, so T = 256 and 281,344 scored tokens per run. E3-dose ran on the
  first 128 windows, for moa_s1 only.
- **Calibration:** 9,672 windows, 2,476,032 tokens.
- **Git and the frozen plan:** all three runs record git `0bf9fd0`, `dirty: False`, and prereg sha256 = frozen.
- **Shared hashes:**
  - tokenizer `fa6dbdb3…` (= frozen);
  - data manifest `b24d6237…`;
  - eval_config except stages `b00400a2…`, the same for all three runs.

---

## 2. A — inventory and provenance

Each check comes from two independent sources:
- `scripts/validate_qa_pipeline.py pipeline --full`, the harness committed in `9fd0d4f`/`e7b245c`;
- `scripts/independent_dev_check.py inventory`, written separately for Phase 4. It has its own copy of the condition
  list, builds the windows itself, and has its own audit hook.

| Requirement | Evidence | Result |
|---|---|---|
| Correct checkpoint | final.pt on disk = provenance = `ckpt_<run>.json`; train metadata: moa, seed, lr 0.002, 30M tokens, training tree clean | pass, all runs |
| Correct fitting artifact | fit.pt sha = provenance; fit made from this checkpoint (C2 `check_fit`); not smoke; 300 steps | pass, all runs |
| Correct tokenizer and dataset | Hashes of the tokenizer, calibration and dev files = `FROZEN.json`; N_dev = 1,099 | pass |
| Correct code and plan hashes | Eval git sha = HEAD `0bf9fd0`, clean then and now; prereg sha = frozen | pass (moa_s2: after the clean re-run, §7.1) |
| All 1,099 dev windows | every condition npz has shape (1099, 256), or (128, 256) for dose; native_nll is (1099, 256) | pass |
| Expected condition schedule (C1) | npz and json condition sets = the plan list. moa_s1 = 296 (all + single + dose); moa_s2/s3 = 104 (no dose) | pass |
| Consistent provenance (C2) | one prov_id per run across every condition json and the manifest; across seeds: same git and eval_config except stages; distinct final.pt, fit, prov_id and seed | pass |
| N1 fit diagnostics | stored flags = own recomputation; all True required | **fail for moa_s3 layer 2** (§6) |

Logs: `results/phase4_independent_inventory.log`, `results/qa_validation/independent_inventory.json`;
the moa_s1-only inventory run is kept as `independent_inventory_moa_s1_only.json`.

## 3. B — full output validation

`validate_qa_pipeline.py pipeline --run <run> --full --threads 2` was run on each run. It checks the following
against the saved outputs on the whole dev split:

- float64 recomputation of NLL, KL, flips and top-5 on a full driver batch;
- the array-level checks on all windows;
- E4 layer-3 identity, the C1 schedule, C2 provenance and N1;
- the audit log of opened files;
- a negative control: the driver must refuse `--split test --smoke` before loading any data.

| Run | Result | Log |
|---|---|---|
| moa_s1 | 61 pass, 0 fail | `results/phase4_pipeline_moa_s1.log`, `qa_validation/pipeline_moa_s1_dev.json` |
| moa_s2 (clean re-run) | 61 pass, 0 fail | `results/phase4_pipeline_moa_s2.log` |
| moa_s3 | 60 pass, **1 fail (N1)** | `results/phase4_pipeline_moa_s3.log` |

Each validation process opened only `calibration.u16` and `dev.u16`.

## 4. D — what `stats --limit` does

I read the source; the line numbers below are in `scripts/validate_qa_pipeline.py`.
- `mode_stats` aggregates with `agg.aggregate(runs, "dev", None, ROOT)` (line 738). `limit=None` means the full dev
  split. PE-A, S1–S3, the exploratory tests, E5 and the BH families all use **all 1,099 windows**. The window count is
  checked in the output.
- `--limit` is used in only one place: the **D1 contamination-mask alignment spot check** (lines 893–909).
  - It takes the first `limit` windows and verifies 10 flagged and 10 unflagged target positions by brute-force
    13-gram byte search against calibration.
  - It is a correctness test of the mask's indexing, not a statistic.
- So `--limit 16`, the value in the old STATUS plan, would have been only a smaller sample for that spot check. It
  would never have been a 16-window analysis.
- The Phase 4 run used `--limit 1099`, so the spot check samples from the whole dev split.
- No 16-window subset is used anywhere in this report.

The tracked `results/qa/aggregate_dev_limit16/` comes from the earlier PROMPT 3 smoke validation and is not used here.

The dev aggregate is in `results/qa/aggregate_dev/`, which is untracked; it is a validation artifact.
- Its D1 output is deliberately renamed `d1_contamination_robustness_STUBBED_MASK_not_a_result.csv`. The contamination
  mask is stubbed in stats mode, because the real mask needs a scan of 132M training tokens.
- So **no D1 result exists yet**.

## 5. C and E — statistics and independent recomputation

### 5.1 Cross-seed harness validation (C)

`validate_qa_pipeline.py stats --runs moa_s1 moa_s2 moa_s3 --limit 1099` gave **18 pass, 0 fail**
(`results/phase4_stats_dev.log`). It covers:
- the bootstrap unit and SE: window clusters, not tokens;
- sign-flip p against exact enumeration; TOST and SESOI decisions;
- the PE-A decision rule on 6 synthetic scenarios;
- E5 OLS with CR1 SEs clustered on windows (G = 1,099);
- C3 averaging inside E5; C5 BH families; D1 mask alignment.

### 5.2 Independent forward-pass recomputation (E)

`independent_dev_check.py forward` runs its own window construction, which equals `runner.all_windows`
(1099 × 257). It recomputes native plus 9 conditions on the driver batches starting at windows 544 and 1088:
E1d, E1e, E3 gain/comp, E2 joint s0/s4, an E4 L1 direct E2across, E4 L2 total E1d and E4 L0 direct E3comp.

| Run | float32 bit-identical arrays | max abs dNLL diff vs float64 | stored KL = fp16(float32 driver KL), bit for bit | KL vs float64 |
|---|---|---|---|---|
| moa_s1 | 20/20 | 9.68e-6 | 18/18 | within 2e-3·KL + 5e-5 (max abs 1.90e-3) |
| moa_s2 | 20/20 | 9.63e-6 | 18/18 | within (max abs 1.80e-3) |
| moa_s3 | 20/20 | 1.01e-5 | 18/18 | within (max abs 1.91e-3) |

Each opened only `dev.u16`. The first moa_s1 attempt failed because of my own over-strict KL tolerance (§7.2).

### 5.3 Independent statistics re-derivation (E)

`independent_dev_check.py stats` gave **29 pass, 0 fail** (`results/phase4_independent_stats.log`). It recomputes
from the saved `conds/*.npz` with its own code:
- window means;
- the documented multinomial cluster bootstrap, re-implemented exactly (seed 0, B = 10,000);
- a *different* index bootstrap (seed 2027, B = 20,000) and a normal-approximation CI;
- its own sign-flip test (100,000 draws), its own Holm and BH, and its own Wald heterogeneity test.

| Quantity | Reproduced |
|---|---|
| PE-A per seed: mean, d_z, CI, sign-flip p, TOST | exact re-implementation equal; independent CIs agree within 0.1 SE |
| Holm across the 3 seeds | equal (`p_holm` = 3.0e-4 each) |
| Dev decision rule | the own re-application gives the stored dev verdict, "SUPPORTED" (validation only) |
| S1, S2, S3 (avg5) per seed + Holm per seed | equal |
| C3: S3 averages permutation seeds 0–4; the seed-0 row is a separate sensitivity row | pass, all seeds |
| C4: 40 E4 effects, 15 total-minus-direct contrasts (layers 0–2 only), 10 heterogeneity tests per seed | pass |
| C4: two D3 contrasts and two Wald heterogeneity tests (statistic, df, p, per-layer estimates) | equal; the independent bootstrap reaches the same decision |
| C5: one global exploratory BH family = 420 Q-A (76 × 3 + 192 dose) + 210 E5 = 630 tests; own BH q = stored; no PE-A or S1–S3 inside | pass |

Dev validation quantities, for orientation only; **not results**:

| Run | PE-A mean dNLL (95% CI) | d_z | S1 | S2 | S3 avg5 |
|---|---|---|---|---|---|
| moa_s1 | 0.1771 (0.1743, 0.1801) | 3.61 | 0.0168 | 0.2634 | 0.0286 |
| moa_s2 | 0.1330 (0.1306, 0.1354) | 3.31 | 0.0171 | 0.2061 | 0.0302 |
| moa_s3 | 0.1268 (0.1244, 0.1292) | 3.07 | 0.0177 | 0.1764 | 0.0304 |

The p-values sit at the Monte-Carlo floor (1/(10,000 + 1)); the inference unit is the window (n = 1,099), never the
token.

### 5.4 Determinism

The clean moa_s2 re-run was compared with the archived dirty-flag run using
`scripts/compare_rerun_determinism.py` (output in `qa_validation/rerun_determinism_moa_s2.json`):

- **fit.pt:** 39 of 41 fields are bit-identical. The two that differ are `provenance.git.dirty` and `provenance.created`.
- **Native outputs:** NLL and gates are bit-identical.
- **Conditions:** all 104 condition files, 416 arrays, are bit-identical; the per-condition JSONs and `summary.csv`
  differ only in prov_id.

The independent forward check gives identical figures on both copies. So the dev evaluation is fully deterministic
on this machine for a fixed thread count of 4.

## 6. F — specific verifications

| Check | Result |
|---|---|
| **N1** fit-improvement diagnostics | **Open, 1 failure.** Details below. |
| **C1** seed-specific dose schedule | pass: dose only for moa_s1 (192 dose rows, 128 windows); the default schedule was used; no stage override |
| **C2** provenance consistency | pass for all three runs after the moa_s2 clean re-run (§7.1) |
| **C3** permutation averaging | pass (E2 avg5 and avg3 variants; S3 avg5; E5 uses the avg5 E2-across-joint) |
| **C4** layer-3 total = direct identity | pass: on all 4 arrays for 7 conditions, per run; no L3 total-minus-direct contrast is emitted |
| **C5** global exploratory BH family | pass: 630 tests |
| Checkpoint hashes before and after evaluation | unchanged for every driver run (`drive_<run>_dev.json`: before = after = `ckpt_<run>.json` = disk now) |
| No test-file access | 27 validation records scanned: no `test.*` file was opened by any driver, validation or check process. No `results/qa/*/test*` output exists. The negative control was refused before loading data in all 3 pipeline runs, with `data_files_opened: []`. |

**N1 detail.** On the calibration probe `cal[:256]`, every fitted E1d constant should be at least as good as its
layer-mean starting point. Probe NLL in nats; negative = the fit improves:

| Run | joint | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| moa_s1 | −0.1366 | −0.1286 | −5.1e-5 | −1.8e-4 | −7.6e-5 |
| moa_s2 | −0.1238 | −0.1111 | −4.9e-4 | −2.7e-4 | −9.6e-5 |
| moa_s3 | −0.0957 | −0.0852 | −1.2e-3 | **+4.8e-6** | −2.3e-4 |

What this means:
- **The joint fit is clearly better in every seed.** That is the constant PE-A uses.
- **Per-layer constants (`c_layer`) only feed the exploratory `E4_L{l}_{total,direct}_E1d` conditions.** For moa_s3
  layer 2 the fitted constant is 4.8e-6 nats worse on the probe: effectively a tie, about 1,000× below the SESOI of
  0.005.
- **On dev, the same constant does beat the layer-mean:**

  | moa_s3 condition | E1d (fitted) | E1b (layer-mean) |
  |---|---|---|
  | E4_L2_total | 0.01056 | 0.01130 |
  | E4_L2_direct | 0.01043 | 0.01126 |

- In `run_qa.py`, N1 is recorded for reporting only and selects nothing.
- **Convergence cannot be demonstrated from the saved artifacts.** The fit histories are single-minibatch losses
  logged every 50 steps. So under-optimisation of E1d cannot be ruled out. If E1d were under-optimised, PE-A would be
  biased *upward*, because a better constant would lose less.

## 7. Incidents (full disclosure)

### 7.1 moa_s2 provenance recorded `git.dirty: True` (caused by the validation process; remedied by a re-run)

1. **15:29, 2026-12-07.** The moa_s1 `pipeline --full` validation ran its negative-control subprocess. That rewrote
   the **tracked** file `results/qa_validation/drive_refusal.json`. The only differences were the run name, the
   final.pt sha and the elapsed seconds.
2. **About 16:36.** The concurrently running moa_s2 driver read `git status` after its fit stage. Its fit.pt, prov_id
   and manifest therefore recorded `dirty: True`. No code was modified.
3. `aggregate_qa.check_consistency` (correctly) refuses a dirty run.
4. **Remedy before moa_s3 read its git state.**
   - The modified file was preserved as `drive_refusal_moa_s1_pipeline.json`, and the tracked file was restored
     with `git restore`. moa_s3 then recorded `dirty: False`.
   - Pipeline validations were deferred until no driver was running. Each later run's refusal record was preserved
     as `drive_refusal_<run>_pipeline.json`, and the tracked file restored each time.
5. **The researcher chose option (b).** The original moa_s2 dev and fit outputs and its drive record were moved,
   unchanged, to `results/qa_archive/moa_s2_gitdirty_20261207/`, with a SHA-256 list of all 215 files.
   moa_s2 was re-run from a clean tree, 23:07–03:24, with the identical command.
6. **Result:** bit-identical outputs (§5.4). The earlier moa_s2 forward check is kept as
   `independent_forward_moa_s2_archived_gitdirty.json`.

Lesson recorded: `validate_qa_pipeline.py pipeline` must never run while a driver runs.

### 7.2 Forward-check KL tolerance (bug in my check script, not in the pipeline)

- **What failed.** The first moa_s1 run of `independent_dev_check.py forward` failed: KL max relative difference
  2.2e-2 against a 3e-3 relative limit. The output is kept as `independent_forward_moa_s1_run1_strict_kl_tol.json`.
- **Diagnosis.** The stored KL equals fp16(float32 driver KL) bit for bit, on all 18 condition × batch pairs. The
  discrepancy was float32 log-softmax rounding at tiny KL values, compared with a fully float64 reference.
- **Fix.** The criterion became (i) that exact bit-level match, and (ii) agreement within 2e-3·KL + 5e-5, the same
  tolerance the harness uses.
- **Order.** The fix was made before any other run was checked, and the same criterion was applied to all runs.

### 7.3 Earlier, already logged

The machine shut down at 06:48 on 2026-12-07 during the first moa_s2 E1d fit. No outputs had been written. The queue
was resumed at 14:49 (`results/phase4_drive_queue.log`).

## 8. Outstanding issues

1. **N1, moa_s3 layer 2: needs a researcher decision.**
   - **Options:** accept and disclose it, as a reported diagnostic with no effect on PE-A or S1–S3; or authorise a
     calibration-only diagnostic of E1d convergence.
   - **Gate C:** the diagnostic would be extra analysis, so it needs Gate C. If it led to changing the fit, that
     would change the design and need Gate C as well.
   - I have changed nothing.
2. **E1d convergence is not demonstrable from saved artifacts:** a direction-of-bias note for PE-A, as in §6.
3. **D1:** no contamination-robustness result exists yet; the dev run used a stubbed mask. The real D1 runs on test.
   The standing disclosure remains: `contamination.py` read test token ids, for 13-gram overlap hashing only.
4. **N2:** OOD evaluation and H, the healing test, are not implemented. Adding either needs Gate C. **N3:** throughput
   evidence is still pending.
5. **Code identity at test time.** Test runs will record the HEAD at launch. The post-validation commit adds only
   docs, logs and two check scripts. The freeze record gives the command to verify that the executed code is
   unchanged from `0bf9fd0`.

## 9. Recommendation

**Validation verdict:**
- The three dev evaluations are complete and correctly provenanced.
- They are reproducible bit for bit, and they are independently re-derived at both the forward-pass and the
  statistics level.
- One diagnostic, N1 on moa_s3 layer 2, failed with a negligible effect size that does not carry over to dev.
- It does not touch the confirmatory endpoint.

**I recommend proceeding to the Gate B decision** with N1 disclosed as in §6. The test runs would use
`results/pretest_freeze_record.md`.

**I will not run anything on the test split until you explicitly authorise it.**

---

### Artifact index

All of these are under `results/`.

| Kind | Files |
|---|---|
| Driver logs | `phase4_drive_*.log`, `phase4_drive_queue.log` |
| Validation logs | `phase4_pipeline_moa_s{1,2,3}.log`, `phase4_stats_dev.log`, `phase4_independent_*.log` |
| Records | `qa_validation/*.json`, including `drive_refusal_<run>_pipeline.json` and `rerun_determinism_moa_s2.json` |
| Archive | `qa_archive/` (archived moa_s2 run with SHA-256 list) |
| Dev aggregate (validation only) | `qa/aggregate_dev/` |
