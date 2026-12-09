# Stage 7 / Phase 0: repository finalization audit

- **Date:** 2026-12-09, about 22:20 +0530.
- **HEAD:** `11ba4c729e9eaa1e8e4325a03b9decfb4cf25132` on `master`.
- **Authorisation:** the master execution prompt "Complete MoA-Causal Research Project", Phase 0 only. That covers
  inspection, hash checks, documentation and unit tests that do not read the test split.
- **Executed:** nothing was trained, evaluated or benchmarked, and no test-split data was read or rerun.
- **Computation:** hashing; file-by-file comparison of already-written archive and accepted outputs; reading the
  shapes of two existing arrays; and the unit and statistical test suite, which uses synthetic data only.

Labels used: **VERIFIED** means checked by a command in this phase. **RECORDED** means taken from an existing
record and not re-derived here. **UNVERIFIED** means it could not be checked.

## 0. Verdict

**PASS for the confirmatory record. BLOCKED for Q-B until the researcher decides.**

- The frozen protocol, data, tokenizer, checkpoints, fitted constants and accepted test outputs all match their
  recorded hashes.
- The figures stated in the master prompt agree with the artifacts, except for the p-value wording (F2).
- The flagged original s2/s3 test runs and the accepted clean reruns hold identical data.
- Nothing found changes the confirmatory result.
- Q-B cannot start yet for three reasons:
  - The tracked tree is not clean (F3).
  - Training does not record or enforce several provenance fields the master prompt requires (F4).
  - The Q-B evaluator and its interval method need decisions (F5, F6).

## 1. Git state (VERIFIED)

| Item | Value |
|---|---|
| HEAD | `11ba4c7` "Phase 0/1 (master audit protocol): execution inventory, source-of-truth audit, Gate B status and ledger" |
| Branches | `master` (current), `qa-pretest-fixes` |
| Staged | nothing; the index is empty |
| Stash | empty |
| Tracked modifications | `results/EXECUTION_LEDGER.md` only: entries L4–L9, plus L10 from this phase |
| Untracked | 47 `git status` entries, all under `results/` (§9) |

## 2. Frozen artifacts (VERIFIED; unchanged before and after this phase)

| Artifact | SHA-256 | Reference | Match |
|---|---|---|---|
| `prereg/analysis_plan.md` | `317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41` | `FROZEN.json` `analysis_plan_sha256` | yes |
| `prereg/FROZEN.json` | `b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b` | earlier audits | yes |
| `prereg/deviations.md` | `205ded89ae67730d57517650afcdb98761fc720dc270b3aa6ec2e5abbe360970` | ledger L7–L9 | yes |
| tokenizer `bpe8192.json` | `fa6dbdb3…bf6a00` | `FROZEN.json` | yes |
| `train.u16` | `4e69e24d…21a5` | `FROZEN.json` | yes |
| `calibration.u16` | `323ba9d8…c58c` | `FROZEN.json` | yes |
| `dev.u16` | `714a492c…1fca` | `FROZEN.json` | yes |
| `test.u16` | `7bcb996a…b358` | `FROZEN.json` | yes |
| data `manifest.json` | `b24d6237…6ac6` | every test manifest, `provenance.static.data_manifest_sha256` | yes |
| `results/qa/aggregate_test/primary.json` | `da02c6e59a1b55fd1ac3ecf985f2ef0e6719c7d86d75f90305a39d39d056412e` | ledger L7 | yes |
| Stage 1 inputs (1,026 files) | `results/phase6_stage1_inputs.SHA256SUMS` | — | all OK |
| Stage 2 outputs (15 files) | `results/phase6_stage2.SHA256SUMS`, checked from `results/phase6_stage2/` | — | all OK |
| Stage 3 outputs (8 files) | `results/phase6_stage3.SHA256SUMS`, checked from `results/phase6_stage3/` | — | all OK |

The Stage 2 and Stage 3 checksum files use paths relative to their own folders (`./out/...`). Run from the
repository root they report "No such file". This is a usage note, not a defect.

## 3. Confirmatory runs: checkpoints, fits and test manifests (VERIFIED)

| Seed | `final.pt` SHA-256 | `fit.pt` SHA-256 | Train commit, dirty | Test commit, dirty | Test started | Conditions |
|---|---|---|---|---|---|---|
| moa_s1 | `40cb6c46…537c` | `836c7df0…c02a` | `2c3d62f`, False | `11ba4c7`, False | 2026-12-08 19:14:43 +0530 | 296 (592 files) |
| moa_s2 | `f7c93c04…87bd` | `220a0a5e…12d5` | `2c3d62f`, False | `11ba4c7`, False | 2026-12-09 06:04:51 +0530 | 104 (208 files) |
| moa_s3 | `b3567ef7…c305` | `b39f3ad4…28db` | `2c3d62f`, False | `11ba4c7`, False | 2026-12-09 08:34:22 +0530 | 104 (208 files) |

- In every test manifest the file hashes match `provenance.train.final_pt_sha256` and `provenance.fit_pt_sha256`.
- Each test manifest records:
  - `prereg_sha256 = 317bdbd9…`;
  - the tokenizer hash;
  - `matches_frozen.split_{calibration,dev,test} = True`;
  - Python 3.10.11, torch 2.11.0+cpu, 4 torch threads.
- moa_s1 has more conditions because the plan gives seed 1 the E3-dose conditions. RECORDED in earlier audits; not
  re-derived here.

## 4. Original (flagged) runs and accepted clean reruns (VERIFIED)

Three archives exist in `results/qa_archive/`, each with a checksum file. All three verify when checked from their
own folders.

| Archive | What it holds | Checksum |
|---|---|---|
| `moa_s2_gitdirty_20261207/` | the s2 dev run and fit flagged dirty on 2026-12-07 | `moa_s2_gitdirty_20261207.SHA256SUMS`: OK |
| `moa_s2_test_gitdirty_20261209/` | the original s2 test run, flagged dirty; produced 2026-12-08, archived 2026-12-09 | `.SHA256SUMS`: OK |
| `moa_s3_test_gitdirty_20261209/` | the original s3 test run, flagged dirty | `.SHA256SUMS`: OK |

File-by-file comparison of each archived test run with the accepted rerun in `results/qa/moa_s{2,3}/test/`:

- **Data files:** all 104 per-condition `.npz` files are byte-identical for each seed, as are `native_nll.npy` and
  `native_gates_fp16.pt`.
- **JSON sidecars:** all 104 per seed differ, and only in the `prov_id` key. That key encodes the run's provenance,
  which changed between the dirty and the clean run. No numeric field differs.
- **Other files:** `summary.csv`, `manifest.json` and `log.txt` differ, as expected, because they record
  provenance and timing.

The master prompt's statement "clean reruns reproduced all 104 per-condition data files byte-for-byte" is
therefore accurate for the data files. The JSON sidecars are identical except for the provenance key.

**F1 (new, minor): the log checksum files carry misleading path labels.**

- `moa_s{2,3}_test_gitdirty_20261209.logs.SHA256SUMS` list their entries as `results/phase5_drive_moa_s{2,3}_test.log`
  and `results/phase5_hashes_{before,after}_moa_s{2,3}.txt`.
- The clean reruns have since rewritten the drive logs at those paths. The live s2 log starts `[06:04:51]` on
  2026-12-09; the archived one starts `[22:33:26]` on 2026-12-08.
- Checked from the repository root, the two drive-log lines therefore FAIL.
- The archived copies inside each archive folder match the recorded hashes exactly (s2 `f11f974e…`, s3 `15b6f292…`).
  Nothing is lost or altered; only the labels are misleading.
- **Smallest correction:** do not edit the checksum files. Add a note to the ledger, and to the reproducibility
  README when it exists, saying these files must be checked against the archived copies.

## 5. Results stated in the master prompt, checked against the artifacts

| Master-prompt statement | Artifact | Status |
|---|---|---|
| PE-A s1 0.168 [0.165, 0.171] | `primary.json`: 0.168009 [0.165268, 0.170712] | VERIFIED |
| PE-A s2 0.129 [0.126, 0.131] | 0.128775 [0.126412, 0.131107] | VERIFIED |
| PE-A s3 0.122 [0.120, 0.124] | 0.122097 [0.119827, 0.124338] | VERIFIED |
| Same direction; all exceed SESOI 0.005; verdict Supported | `exceeds_sesoi: true` ×3, `verdict: "SUPPORTED"` | VERIFIED |
| "Report p as p < 1e-4, not 0.0003" | raw `p_signflip` = 9.999e-5 = 1/10,001; `p_holm` = 2.9997e-4 = 3/10,001 | **WORDING NEEDS CORRECTION (F2)** |
| Stage 2 reproduced the primary means and the conclusion | `results/final_test_statistical_audit.md`; Stage 2 checksums OK | VERIFIED (RECORDED result, checksums re-verified) |
| Do not use `strongly_supported` | `primary.json` contains `"strongly_supported": true`, which is not preregistered | VERIFIED; the field exists and must not be reported (F8) |
| D1 excludes 6.8739% of targets | `d1_summary.json` `frac_excluded` 0.0687388 (22,102 of 321,536) | VERIFIED |
| Every clean CI above SESOI | clean PE-A CIs: s1 [0.16509, 0.17072], s2 [0.12587, 0.13072], s3 [0.11976, 0.12451] | VERIFIED |
| Every full-vs-clean difference CI contains 0 | Stage 3 report and `d1_compare.csv`; checksums OK | VERIFIED (RECORDED result, checksums re-verified) |
| BH 551/630 frozen, 550/630 independent; 6 borderline | `exploratory_family.json`: `n_tests` 630, `n_discoveries_global` 551; Stage 2 output | VERIFIED |
| Quintile boundary: 8 of 75 change sign or significance | Stage 2 audit: 3 sign changes and 7 significance changes, overlapping, 8 coefficients in total | VERIFIED (RECORDED) |
| eos category 59 observations | Stage 2 audit | RECORDED |
| N1 failed for s3 layer 2; larger set S does not replicate it | `results/final_pretest_audit.md` §6: +4.8e-6 nats on `cal[:256]`; on S d₂(s3) = −6.29e-5 | RECORDED; consistent |
| E1d convergence limitation | `results/gate_b_status.md` items 3 and 5; G = 0.00110 / 0.00107 / 0.00086 (lower bound) | RECORDED; consistent |
| s2/s3 clean reruns reproduced the data byte for byte | §4 above | VERIFIED |
| "4.76% dev overlap described as windows" | `final_pretest_audit.md` wording; `deviations.md` D1 says 4.8% of dev 13-grams | RECORDED; consistent (F11) |
| Q-B arms untrained | `results/runs/` has no `la_s1`, `swiglu_s1`, `gain_s1` or `comp_s1`; `results/qb/` does not exist | VERIFIED |
| Q-B protocol: AdamW (0.9, 0.95); wd 0.1 on 2-D non-routing weights; clip 1.0; warm-up 2%; cosine to LR/20; 16,384 tokens per step; deterministic FP32; 8 threads | `trainer.py` lines 65–70 and 95–96; `base.yaml`: micro_batch 16 × grad_accum 4 × 256 = 16,384, `final_lr_frac` 0.05, `warmup_frac` 0.02, `threads` 8; moa_s1's last LR is 1.0e-4 = 0.002/20 at step 1,831, which × 16,384 = 30.0M tokens | VERIFIED |
| Run order LA, SwiGLU, Gain, Comp | `configs/train/pilot_qb.queue` (`eabcc704…`) | VERIFIED |

**F2: correct the p-value wording.** The sign-flip test uses add-one counting, so with 10,000 flips the smallest
possible p is 1/10,001 ≈ 9.999×10⁻⁵, and every seed sits at that floor. The Holm-adjusted value is 3/10,001 ≈
3.0×10⁻⁴; it cannot be reported as "p < 1e-4". Writing "p < 1e-4" for the raw value is also slightly misleading:
the test cannot resolve values below its floor. Proposed wording for all reporting:

> sign-flip p = 1/10,001 (the minimum attainable with 10,000 sign flips) for every seed; Holm-adjusted p = 3/10,001
> ≈ 3.0×10⁻⁴.

This changes the wording only, not any statistical procedure. Researcher decision R2.

## 6. Earlier reports present (VERIFIED as present; content RECORDED)

| Stage | Report |
|---|---|
| Stage 1 | test aggregation; `results/final_test_aggregation_audit.md` and the `phase6_stage1_*` logs |
| Stage 2 | `results/final_test_statistical_audit.md` and `results/phase6_stage2/` |
| Stage 3 | `results/final_D1_sensitivity_report.md` and `results/phase6_stage3/` |
| Stage 4 | `results/final_QB_feasibility_report.md` |
| Stage 5 | `results/final_H_OOD_status_report.md` |
| Stage 6 | `results/efficiency_benchmark_proposal.md` |
| Gate B and test execution | `results/gate_b_status.md`, `results/phase5_gate_b_execution.md`, `results/phase5_test_postrun_audit.md`, `results/phase6_resume_integrity_audit.md` |
| Pre-test | `results/final_pretest_audit.md`, `results/pretest_freeze_record.md`, `results/pretest_decision_report.md` |
| Ledger and history | `results/EXECUTION_LEDGER.md` (L1–L10), `results/research_execution_log.md` |

There is no manuscript, literature review, figure or reproducibility package yet: `paper/`, `research/` and
`reproducibility/` do not exist. `pyproject.toml` and `requirements.lock.txt` (`804187f4…`) exist.

## 7. Scripts and tests

- **Test suite:** `.venv/Scripts/python.exe -m pytest -q -p no:cacheprovider` gives **61 passed in 65.9 s**.
  - Before running it, I checked that no test reads the real test split.
  - `test_qa_pretest_fixes.py` builds a synthetic tree in `tmp_path`, with three-byte split files.
  - `test_trainer.py` uses a temporary data folder.
  - The model and intervention tests use tiny random models.
- **Training code:** unchanged since the training commit. `git diff 2c3d62f HEAD` over the model, trainer, train
  and queue scripts, configs, `pyproject` and lock file shows only:
  - the three `configs/train/resolved/moa_s*.yaml` records;
  - the data module, added in `f8e52ca`; its current hash `744909ad…` matches the commit message's record (F10).
- **Training never reads test:** `trainer.py` lines 104–105 load only `train` and `dev`.
- **Not executed:** `scripts/eval_qb.py`, because it reads the test split. Its static review is in the Q-B checklist.
- **Not exercised:** analysis scripts other than those the tests cover were not re-run in this phase. Stages 1–3 had
  already exercised the aggregation and statistics scripts. I make no claim that every script runs.

## 8. Findings

| ID | Severity | Finding | Smallest defensible correction |
|---|---|---|---|
| F1 | minor, new | Log checksum files label paths the clean reruns later rewrote (§4) | Ledger and README note; do not edit the checksum files |
| F2 | reporting | The master prompt's p-value wording conflates raw and Holm p (§5) | Use the wording in §5 in every new document |
| F3 | blocks Q-B | Tracked tree dirty (ledger). Any training or evaluation manifest made now records `dirty: true` | One commit holding only the ledger, and any reports the researcher chooses (R1) |
| F4 | blocks Q-B | The training manifest lacks fields master prompt §2.4 requires: command, start and end times, exit status, output hashes, source hashes beyond the git SHA. The trainer records a dirty tree but does not refuse it. The same was true for the accepted moa runs. | A separate pre-flight and post-flight provenance wrapper, leaving `trainer.py` untouched so the Q-B arms run the same code as moa_s1 (R4) |
| F5 | blocks Q-B evaluation | `eval_qb.py` skips a missing arm without error (line 43), verifies no hashes, recomputes moa_s1 at 8 threads (Q-A used 4), overwrites `pilot_losses.csv` without asking, and records one interval method | Code change reviewed before any result exists, with tests (R5) |
| F6 | protocol | PE-B says "token-bootstrap CIs" (plan lines 101–103); `eval_qb.py` uses window-cluster `paired_summary` | D5 proposal (Phase 1) and the researcher's decision (R3) |
| F7 | minor, disclosure | The s2 dev rerun (2026-12-07) and the s2/s3 test reruns (2026-12-09) were provenance reruns, not crashes. Plan §10 says "reruns only for crashes, logged". They are logged in ledger L4 and the resume audit, but not in `deviations.md` | Optional new D-entry worded as a disclosure (R6) |
| F8 | reporting | `primary.json` carries the unregistered key `strongly_supported` | Never report it; note it in the manuscript's deviations table. Do not edit `primary.json` |
| F9 | low | `base.yaml` defaults are `total_tokens: 50000000`, `lr: 0.004`; R7 in `docs/architecture/reimplementation_decisions.md` says 50M. The Q-B queue overrides both (30M, 0.002) | The pre-flight check should assert 30M and 0.002 from the resolved config. Doc fix optional (R9) |
| F10 | disclosed | `src/moa_causal/data/wikitext.py` was untracked when moa s1–s3 were trained; its identity rests on the commit-message record in `f8e52ca` | Already disclosed. Q-B arms will be trained with it tracked |
| F11 | disclosed | `final_pretest_audit.md` says D1 excludes "4.76% of dev windows"; it is target positions or 13-grams | Correct it in new documents only (Stage 3 report, ledger L8). Do not edit the historical file |
| F12 | info | Q-A evaluation used 4 torch threads; `eval_qb.py` sets 8. A recomputed moa_s1 reference can differ from Q-A's `native_nll.npy` in the last floating-point bits | Reuse the hash-checked `native_nll.npy` (see checklist C7) |
| F13 | info | Every Phase 5/6 output is untracked (47 entries; `results/qa/` 1.3 GB, `results/qa_archive/` 616 MB). Repository practice is to commit reports, logs and aggregate CSV/JSON (for example `results/qa/aggregate_dev/`) but not per-condition arrays or checkpoints (`.gitignore`: `results/runs/*/checkpoints/`, `results/runs/*/*.pt`) | Researcher decides the commit set (R1); propose the same policy for test outputs |
| F14 | info | 1.62 GB of 7.28 GB RAM free at check time, with other applications open. Earlier 30M-token runs completed on this machine | Close other applications before training (checklist) |

No frozen-hash failure, missing confirmatory file, dataset or tokenizer mismatch, or discrepancy affecting the
primary result was found.

## 9. Untracked and uncommitted inventory (VERIFIED)

- **Tracked, modified:** `results/EXECUTION_LEDGER.md`.
- **Untracked reports:**
  - `results/final_test_aggregation_audit.md`
  - `results/final_test_statistical_audit.md`
  - `results/final_D1_sensitivity_report.md`
  - `results/final_QB_feasibility_report.md`
  - `results/final_H_OOD_status_report.md`
  - `results/efficiency_benchmark_proposal.md`
  - `results/phase5_gate_b_execution.md`
  - `results/phase5_test_postrun_audit.md`
  - `results/phase6_resume_integrity_audit.md`
  - the four `stage7_*` and `research_completion_gap_analysis.md` documents created by this phase
- **Untracked logs and records:**
  - `results/phase5_drive_moa_s{1,2,3}_test.log`
  - `results/phase5_hashes_{before,after}_moa_s{1,2,3}.txt`
  - `results/phase5_staged_index_20261208.txt`
  - `results/phase5_test_queue.log`
  - `results/phase6_stage1_*.log` and `.log.time`
  - the `phase6_stage{1,2,3}` checksum files
- **Untracked analysis folders:** `results/phase6_stage2/` and `results/phase6_stage3/`, holding scripts, logs and
  outputs.
- **Untracked test outputs:** `results/qa/aggregate_test/` (small CSV and JSON) and `results/qa/moa_s{1,2,3}/`
  (dev, fit and test, including the large arrays).
- **Untracked archives:** the parts of `results/qa_archive/` listed by `git status`.

## 10. Not checked in this phase

- The 1,026 Stage 1 input files were checked by hash only, not opened.
- Checkpoint contents were not loaded.
- Earlier records were taken as written:
  - the moa_s1 test run's clean status (single run, never flagged);
  - the Stage 2 statistical recomputations, which were not repeated here;
  - the WikiText-103 licence, which was not checked (UNVERIFIED; needed for the reproducibility package).
