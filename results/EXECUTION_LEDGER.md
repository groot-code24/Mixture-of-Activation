# Execution ledger

Started 2026-12-08 under the master prompt "MOA-CAUSAL: Master Research Completion and Scientific Audit Protocol".
One entry per phase or step, appended in order.

Earlier history is in `results/research_execution_log.md`: training, Phase 4 dev validation, and the Phase A
pre-test audit. A new session must resume from this ledger and the actual artifacts, not from memory.

---

## L1 — Phase 0: repository and artifact audit

- **Date and time:** 2026-12-08, about 18:50–19:10 +0530.
- **Git HEAD:** `bc8fcda93471d2c0df18db56aca7129e148953f6`. The tracked tree was clean.
- **Commands (all read-only):**
  - `git status`, `git log`, `git ls-files`, `git diff --quiet 0bf9fd0 HEAD -- <canonical paths>`,
    `git diff 2c3d62f 0bf9fd0 -- src scripts …`;
  - SHA-256 of 105 files, by a scratchpad script with an audit hook refusing `test.*`; the test files were checked
    by `stat` only;
  - JSON cross-checks: the data manifest against FROZEN.json; the training and dev manifests against the files on
    disk;
  - greps of the plan, deviations, reports and code.
- **Inputs:** the repository, `data/processed/wikitext103/` (excluding test), `results/runs/moa_s*`,
  `results/qa/moa_s*/{fit,dev}`.
- **Outputs (new, uncommitted):** `results/final_execution_inventory.md`, `results/final_source_of_truth_audit.md`.
- **Exit codes:** 0, apart from one intentional `git diff --quiet` that returned 1. That diff showed
  `src/moa_causal/data/wikitext.py` was added after the training commit; this is already disclosed (`f8e52ca`).
- **Validation:**
  - All frozen hashes match.
  - CODE_OK.
  - No file that existed at `0bf9fd0` has changed.
  - No test outputs exist.
- **Deviations:** none.
- **Findings:** source-of-truth items 1–9. None blocks the test evaluation.
- **Next permitted action:** Phase 1 (Gate B status).

## L2 — Phase 1: Gate B status

- **Date and time:** 2026-12-08, about 19:15 +0530.
- **Git HEAD:** `bc8fcda`.
- **Command:** none executed. The freeze record was read.
- **Output (new, uncommitted):** `results/gate_b_status.md`.
- **Validation:** no explicit Gate B authorisation is present in the conversation. The master prompt states that it
  is not authorisation.
- **Deviations:** none.
- **Status:** **BLOCKED (Gate B).**
- **Next permitted action:** none involving test data. Wait for the researcher's explicit authorisation, covering
  items 1–7 in `results/gate_b_status.md` §2.

## L3 — Gate B authorisation received; documentation commit

- **Date and time:** 2026-12-08, about 19:40 +0530.
- **Authorisation:** explicit, from the researcher. It covers:
  - test runs for moa_s1, moa_s2 and moa_s3 with the freeze record §3 commands;
  - N1 accepted as exploratory-only;
  - the E1d convergence limitation accepted as a disclosure;
  - committing the Phase 0/1 documents first.

  The terms and execution controls are recorded in `results/gate_b_status.md` §0.
- **Scope limit:**
  - Gate B only.
  - No N3, H, OOD or other unplanned experiment.
  - Stop for an audit before aggregation.
- **Action:** commit exactly the four Phase 0/1 documents:
  - this ledger;
  - `final_execution_inventory.md`;
  - `final_source_of_truth_audit.md`;
  - `gate_b_status.md`.
- **Run-time records:** the commit hash, the pre-launch checks and the driver status are recorded in the
  **untracked** `results/phase5_gate_b_execution.md`. A tracked file must not change while the drivers run. That
  record is merged into this ledger after the three runs finish.

## L4 — Gate B test execution, provenance failure, and clean re-run

The full record is in `results/phase5_gate_b_execution.md` (entries E1–E8) and `results/phase5_test_postrun_audit.md`.

- **2026-12-08:**
  - **19:12:** documentation commit `11ba4c7` (4 files), which is the launch HEAD.
  - **19:12:34:** all pre-launch checks passed.
  - **19:13 to 2026-12-09 03:51:** the frozen driver loop ran s1 → s2 → s3. All exit codes were 0 and all hashes
    were unchanged.
- **Post-run audit FAILED:** the moa_s2 and moa_s3 manifests had `dirty: True`. The cause was 1,436 untracked
  `results/` files staged by a non-agent action between 21:47 and 22:02 on 2026-12-08. No code changed. The agent
  stopped and reported.
- **2026-12-09, about 06:00:** the researcher approved option 1.
  - The index was unstaged; the staged list is saved in `results/phase5_staged_index_20261208.txt`.
  - The dirty s2/s3 runs were moved to `results/qa_archive/moa_s{2,3}_test_gitdirty_20261209/`, with SHA256SUMS.
  - The pre-launch checks were repeated and passed.
  - The identical per-seed command was re-run: s2 06:03–08:33 and s3 08:33–12:30, both with exit code 0.
- **Post-run audit (repeat): PASSED.**
  - All three runs are clean at `11ba4c7`, with 1,256 windows and 296/104/104 conditions.
  - The re-runs are bit-identical to the archived runs; only provenance fields and timestamps differ.
  - Deviation to disclose: a provenance-only re-run of moa_s2 and moa_s3.
- **Exposure:** the driver-printed native test NLLs and the last three moa_s1 log lines (E3-dose means) were seen
  incidentally. Neither has been analysed.

## L5 — Stage 0 (third master prompt): resume and integrity audit

- **Date and time:** 2026-12-09, about 17:15–17:25 +0530.
- **HEAD:** `11ba4c7`. The tree and the index are clean.
- **Commands:** read-only.
  - `git status`, `git diff`, branch and stash checks;
  - SHA-256 of the plan, FROZEN.json, the freeze record, the tokenizer, all four splits (test hashed for the first
    time, post-Gate-B), and 3 × final.pt and 3 × fit.pt;
  - `sha256sum -c` of the two test archives;
  - a manifest inventory;
  - timing-only extraction from the driver logs.
- **Output:** `results/phase6_resume_integrity_audit.md`.
- **Validation:**
  - All frozen hashes match.
  - CODE_OK for both the committed code and the working tree.
  - The accepted runs are clean; the archives verify and are excluded by the code path.
- **Exit codes:** all 0.
- **Discrepancies:** naming only, governance (fixed by this entry and L4), the measured evaluation cost (84–109 s
  per condition, against the unsupported 78 s), and Q-B having no hypothesis test in the plan.
- **Deviations:** none new.
- **Next:** Stage 1 is **blocked pending explicit authorisation** of the four frozen aggregation commands.

## L6 — Stage 1: frozen test aggregation

- **Date and time:** 2026-12-09, 17:19–17:28 +0530.
- **HEAD:** `11ba4c7`; CODE_OK.
- **Authorisation:** the researcher replied "yes" on 2026-12-09.
- **Commands:** the four freeze record §3 analysis commands, run sequentially with `--split test`. All exited 0.
  Logs are in `results/phase6_stage1_*.log`.
- **Inputs:** the 1,026 input files were hashed before the commands and verified unchanged afterwards
  (`results/phase6_stage1_inputs.SHA256SUMS`).
- **Outputs:** 12 files in `results/qa/aggregate_test/`, untracked; hashes are in the audit.
- **Validation:**
  - 3 seeds × 1,256 windows;
  - Q-A exploratory 420 (268/76/76), E5 210, global BH family 630;
  - D1 15 rows; routing 24 rows.
- **Report:** `results/final_test_aggregation_audit.md`.
- **Script verdict (independent verification pending):** PE-A `SUPPORTED`, with all three seeds Holm-p = 3e-4
  and means of 0.168, 0.129 and 0.122, all above the SESOI.
- **Deviations:** none new.
- **Next:** Stage 2, independent statistical verification.

## L7 — Stage 2: independent statistical verification

- **Date:** 2026-12-09. **HEAD:** `11ba4c7`. Analysis only; no evaluation, no change to frozen files or Stage 1
  outputs. Stage 1 inputs re-verified unchanged before and after.
- **Authorisation:** the researcher replied "yes" to proceeding with Stage 2 on 2026-12-09.
- **Code and outputs:** `results/phase6_stage2/` (independent scripts written from plan §6–7; imports nothing
  from `moa_causal` or `scripts/`), hashes in `results/phase6_stage2.SHA256SUMS`. Untracked.
- **Result:** PASSED. PE-A verdict **Supported** independently confirmed (means identical; CIs within bootstrap
  noise; p at the 1/10,001 randomisation floor). S1–S3 confirmed in all seeds. All 420 Q-A exploratory and 210
  E5 rows reproduce.
- **Findings:**
  - `strongly_supported` is a non-preregistered label; report the verdict as Supported.
  - Frequency-quintile boundary rule is plan-compatible but unstated; 4 boundary tokens; results boundary-sensitive.
  - Global BH: 551 discoveries from frozen p; 550 with independent p (one Monte-Carlo-fragile dose test); six
    frozen discoveries borderline (q 0.040–0.050).
  - Five further unstated implementation choices listed in the audit §6; none affects confirmatory results.
- **Report:** `results/final_test_statistical_audit.md`.
- **Deviations:** none new (disclosures only).
- **Next:** Stage 3, D1 sensitivity report.

## L8 — Stage 3: D1 contamination-sensitivity report (exploratory)

- **Date:** 2026-12-09. **HEAD:** `11ba4c7`. **Authorisation:** researcher, 2026-12-09, Stage 3 only, existing
  test outputs only.
- **Commands:** `stage3_d1_verify.py` (rc 0, 168 s) and `stage3_s2_derived.py` (rc 0) in
  `results/phase6_stage3/`; Stage 1 input checksums verified before and after. No model run, no evaluation job,
  no frozen file modified. Outputs hashed in `results/phase6_stage3.SHA256SUMS`. Untracked.
- **Mask:** no stored mask existed (built in memory by `analyze_e5.py`). Rebuilt independently (128-bit match)
  and with the frozen function: identical at all 321,536 targets. Excluded 22,102 (6.8739%), same for all seeds;
  19 windows fully excluded.
- **Result:** frozen D1 output reproduces (means to 9e-17, CIs within 8.9e-5). PE-A clean − all: −0.00010,
  −0.00048, +0.00006; all paired CIs contain 0. Direction, magnitude, uncertainty and interpretation of PE-A
  unchanged. Secondary quantities fall slightly (1–2%) on clean tokens; descriptive only.
- **Report:** `results/final_D1_sensitivity_report.md`.
- **Deviations:** none new. Wording note: `final_pretest_audit.md` says "dev windows" for D1; it is target tokens.
- **Next:** STOP for the researcher. Q-B, H, OOD and efficiency work need separate proposals and authorisation.

## L9 — Stages 4–6: Q-B feasibility, H/OOD status, efficiency benchmark proposal (documentation only)

- **Date:** 2026-12-09. **HEAD:** `11ba4c7`. **Authorisation:** researcher's "Stages 4–6 Completion Instructions",
  documentation only.
- **Executed:** nothing trained, evaluated or benchmarked. Only computation: building the five untrained model
  skeletons in memory to count parameters.
- **Reports:** `results/final_QB_feasibility_report.md`, `results/final_H_OOD_status_report.md`,
  `results/efficiency_benchmark_proposal.md` (untracked).
- **Findings:** Q-B arms untrained; queue, arms, tests and LR selection exist; ESTIMATE ≈ 17–20 h training.
  Plan/implementation differences: PE-B "token-bootstrap" vs window-cluster in `eval_qb.py`; `eval_qb.py`
  silently skips missing arms and has no provenance checks; the tracked ledger edit would make any new training
  manifest dirty; R7 doc says 50M tokens (plan: 30M). H: definition only, undefined outcome/split/statistics, no
  code. OOD: one word in plan §6. All existing throughput numbers preliminary; fused-kernel figure and 78 s
  evaluation cost unverified.
- **Deviations:** none new. **Next:** STOP; all experiments and benchmarks await explicit authorisation.

## L10 — Stage 7 / Phase 0: repository finalization audit (master execution prompt, Phase 0 only)

- **Date:** 2026-12-09, about 22:20 +0530. **HEAD:** `11ba4c7`. **Authorisation:** the master execution prompt
  "Complete MoA-Causal Research Project", Phase 0 only: inspection, hashing, documentation and tests that do not
  read the test split.
- **Executed:** hash checks (frozen files, tokenizer, the 4 splits, data manifest, 3 × `final.pt`, 3 × `fit.pt`,
  Stage 1/2/3 checksum files, the 3 archive checksum files); a file-by-file comparison of the archived s2/s3 test runs
  with the accepted reruns; `pytest -q -p no:cacheprovider` (61 passed, 65.9 s; synthetic data only). Nothing
  trained, evaluated or benchmarked; no test-split data read.
- **Reports (untracked):** `results/stage7_repository_finalization_audit.md`, `results/stage7_QB_preexecution_checklist.md`,
  `results/stage7_deviation_disclosure_matrix.md`, `results/research_completion_gap_analysis.md`.
- **Findings:**
  - All frozen and confirmatory hashes match.
  - Archived and accepted s2/s3 test runs: 104/104 `.npz` identical per seed, as are `native_nll.npy` and
    `native_gates_fp16.pt`; JSON sidecars differ only in `prov_id`.
  - F1: `moa_s{2,3}_test_gitdirty_20261209.logs.SHA256SUMS` label `results/phase5_drive_moa_s{2,3}_test.log`, which
    the clean reruns rewrote. The archived copies match (s2 `f11f974e…`, s3 `15b6f292…`). Check those files against
    the archived copies.
  - F2: the p-value wording must be raw 1/10,001 and Holm 3/10,001.
  - Q-B blockers: dirty tracked tree (F3), training provenance gaps (F4), `eval_qb.py` safeguards (F5), D5 (F6).
- **Deviations:** none new; D5 and a provenance-rerun disclosure entry are proposed, not adopted.
- **Next:** STOP. Report Phase 0; await decisions R1–R11 (`results/research_completion_gap_analysis.md` §5).

## L11 — R1: commit to clean the tracked tree (researcher-approved)

- **Date:** 2026-12-09. **Parent HEAD:** `11ba4c7`. **Authorisation:** the researcher replied "Yes" to "commit the
  ledger, the reports, the small logs and the summary tables from the test results, leaving out the large arrays and
  checkpoints". This approves R1 only; R2–R11 remain open.
- **Included:**
  - this ledger;
  - every untracked report under `results/` (Gate B, Stages 0–6, Phase 0);
  - the phase5 and phase6 logs and hash records;
  - the Stage 1/2/3 checksum lists;
  - `results/qa/aggregate_test/` (12 CSV and JSON files);
  - the Stage 2/3 verification scripts, logs and small CSV/JSON outputs;
  - the archive checksum lists `results/qa_archive/*.SHA256SUMS`.
- **Excluded** (kept on disk, unchanged):
  - `results/qa/moa_s{1,2,3}/`: per-condition arrays, fits and per-run manifests;
  - `results/phase6_stage3/out/d1_mask_independent.npy`;
  - the archive contents under `results/qa_archive/*/`;
  - checkpoints, which `.gitignore` already excludes.
  This follows the earlier practice: `results/qa/aggregate_dev/` is committed and per-run folders are not.
- **Line endings:** `.gitattributes` (`* text=auto eol=lf`) stores text files LF-normalised, as for every earlier
  committed result. Many of these files are CRLF on disk. Every SHA-256 in the audits refers to the on-disk bytes;
  a fresh clone's copies differ by line endings only. Checksum verification must use the on-disk originals.
- **No frozen file and no result changed.**

## L12 — Phase 1 preparation: D5 draft, provenance launcher, Q-B evaluator safeguards (R3 draft, R4, R5)

- **Date:** 2026-12-09. **HEAD:** `08584b6`. **Authorisation:** researcher "yes" to three things: drafting D5 (not
  finalising it), writing the provenance check script, and adding safeguards and tests to the Q-B evaluation script.
  Not authorised: committing this code, finalising D5, training, test evaluation.
- **Code:**
  - new: `src/moa_causal/utils/qb_checks.py`, `scripts/qb_launch.py`, `tests/unit/test_qb_safeguards.py` (26 tests);
  - modified: `scripts/eval_qb.py`;
  - unchanged: trainer, train/queue scripts, models, configs, frozen files.
  - Review: `results/phase7_qb_prep/CODE_REVIEW.md`. Hashes: `results/phase7_qb_prep/SHA256SUMS` (repository-root
    paths).
- **Validation:**
  - pytest: 87 passed (61 + 26).
  - Real-repository pre-flight: the only failure is the dirty tree from the uncommitted `eval_qb.py`.
  - `eval_qb.py --splits dev` on the real repository: STOP, with the dirty tree and 4 missing arms named; nothing
    written.
  - Dev-only reference check: the new harness reproduces `results/qa/moa_s1/dev/native_nll.npy` bit for bit (1,099
    windows, 4 threads).
  - No test-split evaluation; test.u16 was only hashed.
- **D5:** `results/D5_proposal_PE-B_intervals_DRAFT.md`, a draft and not adopted; `deviations.md` unchanged.
  - Plan §6 states the window-cluster bootstrap within a model (lines 82–83) but a token bootstrap for PE-B
    (lines 101–103).
  - Dev illustration: window-cluster intervals are 1.17–1.28× wider than token-bootstrap intervals.
  - Recommendation: window-cluster primary, token bootstrap as sensitivity.
- **State:** the tracked tree is dirty (`scripts/eval_qb.py`, this ledger) until a commit is approved. Q-B cannot
  launch before that commit; the pre-flight check enforces it.
- **Next:** STOP for the researcher. Decisions: the D5 decision (R3), the commit of this code, and the Q-B training
  approval (R7).

## L13 — D5 adopted; Phase 1 code commit; Q-B training approved (R3, R7)

- **Date:** 2026-12-09. **HEAD before commit:** `08584b6`. **Authorisation:** researcher "yes" to "recording D5 as
  recommended, committing the Phase 1 code, and starting the Q-B training queue". Not authorised: Q-B test
  evaluation (R8), H, OOD, the benchmark, publication.
- **D5:** the §7 entry of `results/D5_proposal_PE-B_intervals_DRAFT.md` was appended to `prereg/deviations.md` with
  the dates filled in. `deviations.md` SHA-256 `205ded89…` → `40b32d2e…` (append only; D1–D4 unchanged). The draft
  is kept exactly as drafted (its hash in `results/phase7_qb_prep/SHA256SUMS` still verifies). `analysis_plan.md` and `FROZEN.json` unchanged.
- **Pre-launch model check (in memory, nothing written):** la, swiglu, gain and comp (and moa) each built at the
  frozen shape and ran 3 AdamW steps on random tokens with finite gradients. gain and comp had never been trained
  before. This is not a throughput measurement.
- **Commit:** the Phase 1 code, tests, D5 files, `results/phase7_qb_prep/` and this ledger, in one commit. Q-B
  launches from that commit with `scripts/qb_launch.py run`; all four arms must train at that HEAD.
- **During training:** no tracked file is edited, this ledger included. The outcome is recorded in the next entry
  after the queue ends.

## L14 — Q-B training complete: four arms trained and verified at `8410bfe` (R7)

- **Dates:** 2026-12-09 23:13 IST to 2026-12-10 16:54 IST. **HEAD throughout:** `8410bfe`. The tracked tree was clean
  at every gate and after every arm.
- **Launch 1:** `launch_20261209T231350_064998500.json`.
  - la_s1 attempt 1: exit 0 in 309.24 min; postflight recorded with no failures.
  - swiglu_s1 attempt 1 started at 04:23. A Windows critical-battery shutdown killed it at 06:03:58 (Kernel-Power
    524 at 06:03:51, then User32 1074 and Kernel-Power 109). The machine was running on battery.
  - So launch 1 has no `.end.json`, and swiglu attempt 1 has no end record. The last logged step was 1,068; the last
    checkpoint was step 957. Evidence: `results/qb/INCIDENT_20261210_battery_shutdown.md`.
- **Launch 2:** `launch_20261210T063808_567086500.json`, at the same HEAD on AC power. It ended with
  `.end.json` status "complete".
  - la_s1: re-verified against its postflight record (unchanged).
  - swiglu_s1 attempt 2: resumed from the step-957 checkpoint (`{"event":"resume","step":957}`); exit 0 in 84.58 min.
  - gain_s1 attempt 1: exit 0 in 252.38 min.
  - comp_s1 attempt 1: exit 0 in 279.66 min.
- **Resume check:** all 111 recomputed swiglu steps (958–1,068) are bit-identical to the superseded pre-shutdown
  records in lr, loss and gnorm, as is the step-1,000 dev loss. The interruption has no effect on the trained model,
  as with moa_s1's resume at step 1,413. The pre-shutdown records are kept in the append-only log.
- **Postflight:** all four arms have no failures. Each record lists 1,831 steps, the launch SHA `8410bfe` and the
  data hashes. The full SHA-256 of every output is in `results/qb/provenance/<arm>.postflight.json`.

  | arm | final.pt | n_params | trainer dev loss (128 windows) |
  |---|---|---|---|
  | la_s1 | `8c1f14c8…` | 3,344,112 | 4.0856 |
  | swiglu_s1 | `a36c5024…` | 3,344,064 | 3.9723 |
  | gain_s1 | `4f9552dd…` | 3,345,648 | 4.0397 |
  | comp_s1 | `e3392cc3…` | 3,353,288 | 4.0524 |

  The dev losses are the trainer's monitoring values on 128 dev windows. They are not PE-B, and no conclusion is
  drawn from them. PE-B comes only from `scripts/eval_qb.py` under D5. The 128-window value for moa_s1 (DONE) is
  4.0443.
- **Frozen and reference hashes after training (unchanged):**
  - `analysis_plan.md` `317bdbd9…`, `FROZEN.json` `b4769be3…`, `deviations.md` `40b32d2e…` (D5);
  - `aggregate_test/primary.json` `da02c6e5…`;
  - moa_s1 test/dev `native_nll.npy` `23f6dabf…` / `c7d265fd…`;
  - moa_s1–s3 `final.pt` `40cb6c46…` / `f7c93c04…` / `b3567ef7…`.

  The launcher's gates also checked the tokenizer and split hashes.
- **Wall time:** the throughput is incidental (8 threads, the laptop also in use) and is not efficiency evidence.
- **Not yet done:** Q-B evaluation (R8). No arm has been evaluated on dev or test.
- **To commit (pending approval):** this entry, following the tracked precedent of the moa runs:
  - `configs/train/resolved/{la,swiglu,gain,comp}_s1.yaml`;
  - `results/runs/<arm>/{DONE,manifest.json,train_log.jsonl}`;
  - `results/qb/provenance/` (JSON and logs, 78 KB);
  - the incident note.

  The `.pt` files stay ignored. `eval_qb.py` refuses a dirty tree, so this commit must precede R8.

## L15 — Q-B evaluation (R8): dev and test, all four arms

- **Date:** 2026-12-10, 19:03–19:20 IST. **HEAD:** `ebc0050`, clean tree. **Authorisation:** researcher "yes" to
  committing the Q-B training records and then running the Q-B evaluation on dev and test.
- **Command:** `scripts/eval_qb.py --splits dev test` (B 10,000, 4 threads, full arm set).
- **Outputs (untracked until a commit is approved):**
  - `results/qb/pilot_losses.csv` `98e15afa…`;
  - `pilot_losses.manifest.json` `29ceec51…`;
  - `pilot_losses_arrays/` (8 arrays, hashes in the manifest);
  - console log `results/qb/eval_console/eval_qb_dev_test.log` `1b2172d3…`.
- **Checks:**
  - Frozen, tokenizer and split hashes were recorded.
  - Each arm's postflight record and final.pt were verified.
  - The moa_s1 dev reference was recomputed bit-identical (max |Δ| 0.0).
  - moa_s1 was not re-run on test; the accepted `native_nll.npy` was reused.
  - No hypothesis tests.
  - An independent recomputation matched all 8 means exactly, and the window intervals agree to within Monte Carlo
    error.
  - Frozen hashes after the run are unchanged.
- **Test, Δ vs moa_s1 with D5 primary window-cluster 95% intervals:**

  | arm | Δ | interval |
  |---|---|---|
  | la | +0.0399 | [+0.0366, +0.0432] |
  | swiglu | −0.0722 | [−0.0784, −0.0661] |
  | gain | −0.0013 | [−0.0045, +0.0020] |
  | comp | +0.0090 | [+0.0061, +0.0121] |

  Single seed; descriptive only; the intervals cover evaluation noise only.
- **P1 (plan §8): moa does NOT beat swiglu** on dev (−0.0556) or test (−0.0722). The plan's pre-specified
  consequence applies: Q-A is reported but framed as "dependence of a model that does not benefit". PE-A itself is
  unchanged.
- **Report:** `results/final_QB_execution_report.md`.
- **Next:** STOP for the researcher: a commit of the evaluation outputs (excluding the .npy arrays, by precedent)
  and confirmation of the P1 framing for the later phases.

## L16 — Q-B results committed; P1 framing confirmed

- **Date:** 2026-12-10. **Authorisation:** researcher "yes" to committing the Q-B evaluation results and report, and
  confirming that the manuscript uses the plan §8 framing.
- **Decision:** later phases and the manuscript present Q-A as the gate dependence of a model that does not benefit
  from its gates relative to SwiGLU at this scale (single seed, descriptive Q-B). PE-A is unchanged. Q-A and Q-B
  remain separate conclusions.
- **Commit contents:**
  - `results/final_QB_execution_report.md`;
  - `results/qb/pilot_losses.csv`;
  - `results/qb/pilot_losses.manifest.json`;
  - `results/qb/eval_console/eval_qb_dev_test.log`;
  - ledger entries L15 and L16.

  `results/qb/pilot_losses_arrays/*.npy` is not committed, by precedent; its hashes are in the manifest.

## L17 — Phase 2: final independent scientific audit (PASS)

- **Date:** 2026-12-10. **HEAD:** `3fa3808`, clean. Analysis only: no model run, and no frozen file or output
  changed.
- **New independent code:** `results/final_audit/phase2_independent_checks.py`. It imports numpy and scipy only. It
  uses a Dirichlet window bootstrap, t intervals and TOST, its own sign-flip, Holm and BH. Status PASS, 0 failures,
  28 s.
- **Reproduced:**
  - PE-A and S1–S3: means and d_z identical; intervals within 9e-5; p at the floor; verdict SUPPORTED;
  - the denominators;
  - BH on frozen p: 551 of 630;
  - the D1 clean PE-A;
  - run identities, and the timeline showing no test output fed into any selection or fit;
  - the Q-B differences.

  Every checksum set re-verifies (`results/final_audit/checksum_reverification.log`).
- **Report:** `results/final_independent_scientific_audit.md`. Discrepancies A–H; none affects PE-A, S1–S3 or Q-B.
- **Correction:** `results/final_QB_execution_report.md` gained a dated §7 addendum covering prior exposure (P4),
  deviations and limitations. Sections 1–6 are unchanged.
- **Hashes:** `results/final_audit/SHA256SUMS` (repository-root paths).
- **Open disclosure items before the manuscript:** R6 (a deviations entry for the s2/s3 provenance reruns) and R9
  (stale documents).

## L18 — Phase 3: optional-experiments decision memo

- **Date:** 2026-12-10. **HEAD:** `3fa3808`. A document only; nothing run.
- **Memo:** `results/optional_experiments_decision_memo.md`. Classifications:
  - H: future work;
  - OOD: future work;
  - efficiency benchmark: not justified for this paper;
  - Q-B swiglu seeds 2–3 (outside the master list): useful but optional, as the only extension bearing on a reported
    finding (P1).
- **Descriptive context computed from accepted outputs:** moa test NLL is 4.1006 / 4.0783 / 4.0981 for s1–s3
  (range 0.022); swiglu_s1 is 4.0284.
- **Next:** STOP for the researcher. Decisions: the commit of Phase 2 and 3 documents; agreement with the
  classifications; whether to run the swiglu seed replication; R6 and R9 before the manuscript.

## L19 — Researcher decisions on Phases 2–3; R6 and R9 closed

- **Date:** 2026-12-10. **Approval:** researcher, "Yes", in reply to the Phase 2/3 report, approving:
  - the commit of the Phase 2 audit and Phase 3 memo, made as `2faa728`;
  - the Phase 3 classifications as the plan of record: H future work, OOD future work, efficiency
    benchmark not justified, all three not performed and reported as such;
  - R6 and R9 as proposed;
  - training swiglu seeds 2 and 3, preceded by a written protocol recorded as a post-hoc exploratory
    extension.
- **R6:** `prereg/deviations.md` D6 appended as a disclosure of the provenance-only reruns. Append only; D1–D5 unchanged.
  SHA-256 `40b32d2e…` → `cdf200cc…`.
- **R9:** new `docs/errata_2026-12-10_scale_defaults.md`. `docs/architecture/reimplementation_decisions.md`
  and `configs/train/base.yaml` are not edited; the `base.yaml` hash is recorded in completed-run provenance.
- **Frozen files unchanged:** `analysis_plan.md` `317bdbd9…`, `FROZEN.json` `b4769be3…`.

## L20 — SwiGLU seed replication: protocol, D7, launcher profile (before training)

- **Date:** 2026-12-10. **Base HEAD:** `9b318fc`.
- **Protocol:** `results/qb_swiglu_rep/PROTOCOL.md`, written before either arm was trained. Its analysis and
  reporting rule are fixed.
- **Deviation:** `prereg/deviations.md` D7 appended, append only. SHA-256 `cdf200cc…` → `1533c2f8…`.
- **Code:**
  - `qb_checks.py`: per-arm expected values, a per-arm reference run, extra reference checkpoint hashes, a
    configurable provenance directory and `swiglu_rep_spec()`. The pilot `Spec()` defaults are unchanged; a test
    asserts this.
  - `qb_launch.py`: a `--profile {pilot,swiglu_rep}` option.
  - New queue `configs/train/swiglu_rep.queue`, `a166fd2f…`.
- **Tests:** six new tests, covering:
  - pass, and pairing with the moa seed;
  - a wrong seed;
  - a changed paired checkpoint;
  - a separate provenance directory;
  - unchanged pilot defaults;
  - the real queue resolving to the moa_s2 and moa_s3 settings.

  The full suite gives 93 passed.
- **Power at writing:** AC, battery 100%.
- **Next:** pre-flight at the new HEAD, then `qb_launch.py --profile swiglu_rep run`. Nothing tracked changes
  and no commit is made until both arms finish.

## L21 — SwiGLU seed replication trained and verified at `57d4c0f` (exploratory, post hoc; D7)

- **Dates:** 2026-12-10 19:49 IST to 2026-12-11 02:47 IST. **HEAD throughout:** `57d4c0f`. The tracked tree was clean
  at every gate and after every arm.
- **Launch 1:** `launch_20261210T194929_378438300.json`.
  - swiglu_s2 attempt 1: exit 0 in 192.48 min, ending 23:02 IST; postflight recorded with no failures.
  - swiglu_s3 attempt 1 started at 23:02. A manual, user-initiated power-off and restart at 01:56 IST killed it
    (User32 1074 from Explorer.EXE, reason "Other (Unplanned)"; Kernel-Power 109). It was not a battery event: the
    power line was online. The last logged step was 1,587; the last checkpoint was step 1,500.
  - So launch 1 has no `.end.json`, and s3 attempt 1 has no end record. The background shell exited 4.
    Evidence: `results/qb_swiglu_rep/INCIDENT_20261211_user_shutdown.md`, written before the resume.
- **Launch 2:** `launch_20261211T021550_825519200.json`, at the same HEAD on AC power, following the swiglu_s1
  precedent (L14). It ended with `.end.json` status "complete".
  - swiglu_s2: re-verified against its postflight record (unchanged).
  - swiglu_s3 attempt 2: resumed from the step-1,500 checkpoint (`{"event":"resume","step":1500}`); exit 0 in
    31.53 min.
- **Resume check:** all 87 recomputed s3 steps (1,501–1,587) are bit-identical to the superseded pre-shutdown records
  in lr, loss and gnorm. The interruption has no effect on the trained model. The pre-shutdown records are kept in
  the append-only log.
- **Postflight:** both arms have no failures. Each record lists 1,831 steps, the launch SHA `57d4c0f` and the data
  hashes. Full SHA-256 values are in `results/qb_swiglu_rep/provenance/<arm>.postflight.json`.

  | arm | paired with | final.pt | n_params | trainer dev loss (128 windows) |
  |---|---|---|---|---|
  | swiglu_s2 | moa_s2 | `81c11b79…` | 3,344,064 | 3.9403 |
  | swiglu_s3 | moa_s3 | `7bcf33bb…` | 3,344,064 | 3.9583 |

  The dev losses are the trainer's monitoring values on 128 dev windows. They are not the PROTOCOL's comparison
  and no conclusion is drawn from them. The comparison comes only from `scripts/eval_qb.py --profile swiglu_rep`.
- **Frozen and reference hashes after training (unchanged):** `analysis_plan.md` `317bdbd9…`, `FROZEN.json`
  `b4769be3…`, `deviations.md` `1533c2f8…`, moa_s1–s3 `final.pt` `40cb6c46…` / `f7c93c04…` / `b3567ef7…`.
- **Power:** this is the third power loss during training: moa_s1 at step 1,434 (resumed from 1,413), swiglu_s1 at
  step 1,068 (L14, battery) and this manual power-off. Each resume was verified bit-identical.
- **Wall time** is incidental and is not efficiency evidence.
- **Not yet done:** evaluation. Neither arm has been evaluated on dev or test. Per the approval given before
  training: commit these records, commit the evaluator change (per-arm moa reference), then run the dev split only.
  The test split needs separate approval.
- **Committed with this entry:** `configs/train/resolved/swiglu_s{2,3}.yaml`; `results/runs/swiglu_s{2,3}/{DONE,
  manifest.json,train_log.jsonl}`; `results/qb_swiglu_rep/{provenance,console}/`; the incident note. The `.pt` files
  stay ignored.

## L22 — SwiGLU replication: evaluator committed; dev comparison (exploratory, post hoc; D7)

- **Commits (approved before training):** `77f99d9` training records and L21; `bf69642` Phase 4 literature review;
  `97a1ac4` `eval_qb.py --profile swiglu_rep` (per-arm moa reference) with eight new tests. Full suite: 101 passed.
- **Run:** `scripts/eval_qb.py --profile swiglu_rep --splits dev` at `97a1ac4`, clean tree, 4 threads,
  2026-12-11 02:52–02:58 IST, exit 0. Console log `results/qb_swiglu_rep/eval_console/eval_rep_dev_20261211T025226.log`.
- **Provenance (manifest `results/qb_swiglu_rep/rep_losses.manifest.json`):** frozen `FROZEN.json`, `analysis_plan.md`,
  tokenizer and dev split hashes recorded; each arm's postflight record and final.pt hash checked; the moa_s2 and
  moa_s3 dev reference arrays match the PROTOCOL hashes (`1e6027f1…`, `2be5f6b7…`), and the recomputed moa dev NLL is
  bit-identical to them (max |diff| 0.0). The test split was not read.
- **Result (dev, 1,099 windows, 281,344 tokens; Δ = swiglu_s<k> − moa_s<k>, mean per-token NLL):**

  | k | swiglu NLL | moa NLL | Δ_k | window 95% CI (primary) | token 95% CI |
  |---|---|---|---|---|---|
  | 1 (pilot, reused) | 4.0379 | 4.0934 | −0.0555 | [−0.0616, −0.0496] | [−0.0593, −0.0518] |
  | 2 | 4.0223 | 4.0836 | −0.0614 | [−0.0669, −0.0557] | [−0.0649, −0.0577] |
  | 3 | 4.0290 | 4.0893 | −0.0603 | [−0.0662, −0.0545] | [−0.0641, −0.0565] |

  Cross-seed (descriptive only): mean Δ −0.0591, range −0.0614 to −0.0555; 3 of 3 seeds Δ < 0, every window interval
  excludes 0. swiglu NLL range 4.0223–4.0379; moa range 4.0836–4.0934.
- **Interpretation limits:** dev only. The PROTOCOL's reporting rule applies to test, not dev. The intervals cover
  evaluation noise for fixed model pairs, not training-seed variance; no test across seeds is run. Exploratory and
  post hoc; it changes neither PE-A nor the P1 framing, and is not a superiority claim.
- **Frozen hashes after the run (unchanged):** `analysis_plan.md` `317bdbd9…`, `FROZEN.json` `b4769be3…`,
  `deviations.md` `1533c2f8…`.
- **Next (needs separate approval):** commit this entry with `rep_losses.csv`, its manifest and the console log
  (`rep_losses_arrays/` stays untracked, as for the pilot); then `eval_qb.py --profile swiglu_rep --splits dev test
  --out results/qb_swiglu_rep/rep_losses_devtest` at the new clean HEAD. The evaluator refuses to overwrite, so the
  dev outputs above stay as they are; the recomputed dev values must match them exactly.

## L23 — SwiGLU replication: test comparison (approved; exploratory, post hoc; D7)

- **Approval:** the researcher approved ("yes", 2026-12-11) committing L22 with the dev outputs (`ec896c5`) and running
  the test comparison.
- **Run:** `scripts/eval_qb.py --profile swiglu_rep --splits dev test --out results/qb_swiglu_rep/rep_losses_devtest`
  at `ec896c5`, clean tree, exit 0. Console log `results/qb_swiglu_rep/eval_console/eval_rep_devtest_20261211T030028.log`.
- **Checks:** reference test arrays match the PROTOCOL hashes (`5a104c33…`, `3680a84b…`); moa dev recompute
  bit-identical; dev rows and arrays bit-identical to the L22 run. Frozen hashes after the run unchanged
  (`317bdbd9…`, `b4769be3…`, `1533c2f8…`).
- **Test Δ (swiglu − moa, window 95% CI):** seed 1 −0.0722 [−0.0784, −0.0661] (pilot, reused); seed 2 −0.0757
  [−0.0818, −0.0696]; seed 3 −0.0819 [−0.0882, −0.0757]. Mean −0.0766; 3 of 3 below zero, every interval excludes 0.
- **Reporting rule (fixed before training):** first row applies: "swiglu had lower test NLL than moa in each of three
  paired training seeds at this scale". Exploratory and scale-specific; not a superiority claim; PE-A and the P1
  framing unchanged. Report: `results/qb_swiglu_rep/REPLICATION_RESULTS.md`.
- **To commit (pending approval):** this entry, the report, `rep_losses_devtest.csv`, its manifest and the console log.
  `rep_losses_devtest_arrays/` stays untracked.

## L24 — Final-release initial audit (Part 2 of the 2026-12-11 master prompt); decisions R2, D-b, D-c

- **Date:** 2026-12-11. **HEAD:** `be46859`, tracked tree clean. Frozen hashes unchanged (`317bdbd9…`, `b4769be3…`,
  `1533c2f8…`). `pytest -q`: 101 passed.
- **Report:** `results/final_release_initial_audit.md` (status PASS; manuscript issues M1–M8; integrity findings I1–I5).
- **Decisions (researcher, 2026-12-11):**
  - R2 closed: PE-A reported as raw p = 1/10,001 < 1e-4 and Holm p = 3/10,001 ≈ 3.0e-4; no p stated as 0.
  - Manuscript v0.2 committed unchanged as the baseline; later versions committed to the same file.
  - The 18 small per-run Q-A files (`summary.csv`, `manifest.json`, `log.txt` for moa_s1–s3 dev and test) are
    committed so that the confirmatory provenance can be inspected. Arrays and checkpoints stay excluded.
- **Disclosure:** manuscript v0.1 was revised in place into v0.2 while untracked; no copy of v0.1 exists. It differed
  from v0.2 only in the `[PENDING]` markers and the D7 text.
- **Next:** manuscript v0.3 (M1–M6), then Phases 6–9 and the external audit. Each commit needs the researcher's approval
  of its staged file list.

## L25 — Manuscript v0.3 (Part 3 of the 2026-12-11 master prompt)

- **Date:** 2026-12-11. **Base:** v0.2 committed as `745c68b`; L24 and the evidence files as `20ebfe4`. Frozen hashes
  unchanged.
- **Changes:** p-value wording per decision D-a; M2–M6 resolved; D7 made its own section (§13); limitations 16–25
  added; §19 rewritten; Appendices E (figure sources) and F (change log) added. Full list in Appendix F.
- **Corrections found by the new number check** (`paper/scripts/check_manuscript_numbers.py`, 80 checks, all pass):
  Table 2 moa_s3 S2/S3 interval endpoints (copied in v0.2 from the independent recomputation; now from the frozen
  `secondary.csv`; ≤ 4e-5); §12.1 dev swiglu Δ −0.0556 → −0.0555; §7 LR grid now states the preregistered 1e-3 edge
  extension; Appendix D and the D1 source now cite the files that hold the values. No verdict or interpretation changed.
- **Not verified:** the two † references (publisher hosts refused connections); the dataset licence (the card at
  revision `b08601e0…` lists CC BY-SA 3.0 and GFDL in its metadata and CC BY-SA 4.0 in its text).
- **QC report:** `paper/manuscript_v0.3_qc.md`. No experiment run; no test data read.

## L26 — Phase 6: figures and tables (Part 4 of the 2026-12-11 master prompt)

- **Date:** 2026-12-11. **Base:** `b8cd50a`. Frozen hashes unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **Outputs:** 9 figures (`paper/figures/`, 300 dpi PNG; Figures 1–2 are schematics with no data; 7 data CSVs) and
  9 tables (`paper/tables/`, Markdown and CSV, with `INDEX.md`), each with a MANIFEST of source sha256 hashes.
  Generated by `paper/scripts/make_figures.py` and `make_tables.py` from committed aggregate result files only; no
  arrays, checkpoints or raw test data read; byte-identical on regeneration.
- **Validation:** `paper/scripts/validate_figures_tables.py`, 284 checks, 0 failed (`paper/figures_tables_checks.md`);
  manuscript number check 80/80. All figures visually inspected; layout defects in Figures 1, 2, 6, 7, 8 and 9 fixed
  before the final render. Report: `paper/figures_tables_validation.md`.
- **Manuscript v0.3.1:** Appendix E source lists for Figures 1, 6 and 9 completed (Figure 6 panel B reads
  `exploratory_all.csv`, not `secondary.csv`); Appendix F note. No result or interpretation changed.
- No experiment run; no test data read for new analysis.

## L27 — Phase 7: reproducibility package (Part 5 of the 2026-12-11 master prompt)

- **Date:** 2026-12-11. **Base:** `1574e1d`. Frozen hashes unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **New:** `reproducibility/` with sections A–H (`01_`–`08_*.md`), the quick-start README (I),
  `requirements-portable.txt` (the lock file without its machine path), `artifact_inventory.csv` (614 rows, 5,322
  files) and two scripts: `verify_hashes.py` (recorded hashes vs files, allowing for CRLF/LF) and
  `build_inventory.py`.
- **Fresh-clone test** (local `git clone` of `1574e1d`, no data or untracked files): pytest 100 passed, 1 failed
  (`test_real_qb_queue_resolves_to_moa_s1_settings`: `qb_checks.py` pins the CRLF hash of `pilot_qb.queue`; the test
  file passes 40/40 after CRLF conversion of that file and `FROZEN.json` in the clone); manuscript numbers 80/80;
  figures and tables regenerate identically except manifest source hashes; `verify_hashes.py` 0 mismatches.
- **Fix:** `paper/scripts/validate_figures_tables.py` check group 1 failed 26/60 in the clone (CRLF source hashes); it
  now accepts the CRLF or LF form and says which matched. 284/284 in both trees. No value changed.
- **Disclosure:** `verify_hashes.py` hashed the 1,008 stored test-output arrays listed in
  `results/phase6_stage1_inputs.SHA256SUMS` once (bytes only; all matched; no values read). Its default now skips them.
- **New finding for disclosure:** a code comment in `src/moa_causal/data/wikitext.py` shows the article-header rule
  was written with reference to a raw test-split line ("Constant k filter"), during data preparation before the
  freeze. Not in the manuscript or `deviations.md`; recorded in `reproducibility/03_dataset.md` and `08_*.md`.
- No experiment run; no test data read for analysis; no historical file edited.

## L28 — Phase 8: simulated peer review (Part 6 of the 2026-12-11 master prompt)

- **Date:** 2026-12-11. **Base:** `d3c44df`. Frozen hashes unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **New:** `paper/review/` — `simulated_reviews.md` (three reviewer perspectives, nine sections each),
  `consolidated_report.md` (themes, disagreements, classification of all 41 concerns), `revision_checklist.md`
  (priorities 1–3, optional analyses, future work), `response_to_reviewers.md` (point-by-point, with a draft
  AI-assistance statement for the researcher to edit) and `unresolved_concerns.md`.
- **Labelling:** every file states that this is a simulated internal review written by the AI assistant that helped
  carry out the study, not external or independent peer review.
- **Recommendations (simulated):** reviewer 1 potentially suitable for a workshop after revision; reviewer 2 minor
  revision; reviewer 3 major revision; consolidated major revision.
- **Facts checked for the reviews (read-only):** layer 0 is the largest single-layer effect in all 30 E4 contrasts
  (`exploratory_all.csv`); λ = 1 in all three dev manifests (lower edge of the grid; the plan has no λ edge rule);
  the D1 masks use the full train split; 38 of 38 commits carry an AI co-author trailer; no software licence file;
  §19 overstates the recomputation scope (D7 and routing descriptives not recomputed) and the per-array hash record
  (dev arrays have no per-file list). Seed-level t-intervals were computed from the published Table 1 and Table 6
  means only: PE-A [0.078, 0.201], D7 Δ [−0.0888, −0.0644]; not reported in the manuscript.
- No manuscript change yet; no experiment run; no per-token test output or test-split data read (only existing aggregate result files and manifests); no result changed.

## L29 — Manuscript v0.4: revision after the simulated review

- **Date:** 2026-12-11. **Base:** `5a5c272`. Frozen hashes unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **Researcher decisions (2026-12-11):** apply the proposed title; report the post hoc seed-level t-intervals,
  labelled; disclose the article-header test-line reference in the manuscript only, with no `deviations.md` entry;
  leave bracketed placeholders for the AI-assistance sentence, the software licence and artifact availability.
  Class-B analyses (article-cluster bootstrap, Benjamini–Yekutieli recount) not approved and not run.
- **Changed:** `paper/manuscript.md` (v0.3.1 → v0.4; changes listed in its Appendix F); Table T9 regenerated by
  `paper/scripts/make_tables.py` because §15 gained items 26–28 (32 → 35 rows; only T9, `INDEX.md` and
  `MANIFEST.json` changed); `paper/figures_tables_checks.md` (validator rerun: only the manuscript hash line changed).
- **New:** `paper/manuscript_v0.4_qc.md`; `paper/scripts/check_v04_additions.py` (checks the 23 numbers and
  statements new in v0.4 against their sources).
- **Checks:** `check_manuscript_numbers.py` 80/80; `check_v04_additions.py` 23/23; `validate_figures_tables.py` 284
  checks, 0 failed.
- **New numbers:** only the seed-level t-intervals (PE-A [0.078, 0.201]; D7 Δ [−0.0888, −0.0644]), computed from
  `primary.json`, `pilot_losses.csv` and `rep_losses_devtest.csv`, and ratios of existing values.
- No experiment run; no per-token output or test-split data read; no result, interval, p-value or verdict changed.
  `reproducibility/artifact_inventory.csv` is now stale; it is refreshed once in the final cross-document QA.

## L30 — Phase 9: final research completion report

- **Date:** 2026-12-11. **Base:** `6177509` (manuscript v0.4, committed with the researcher's approval). Frozen hashes
  unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **New:** `reports/FINAL_RESEARCH_COMPLETION_REPORT.md` (Part 7 of the 2026-12-11 master prompt): 23 sections,
  answers to the eight required questions, venue assessment and a conservative recommendation (focused workshop paper
  after the open pre-submission items; larger-scale follow-up before any full conference submission; not
  publication-ready now).
- **Sources:** every number transcribed from manuscript v0.4 or the result files named in its Appendix C; inventory
  counts from `reproducibility/artifact_inventory.csv` as built in Phase 7.
- **Checks at base:** `pytest` 101 passed; `check_manuscript_numbers.py` 80/80; `check_v04_additions.py` 23/23.
- **Also new:** `reports/PROJECT_ANALYSIS.md`, a project analysis for outside readers (implemented / not
  implemented; what needs fixing and what does not). Its checks found three overstated phrases in manuscript v0.4
  ("by construction" for layer-0 lexicality; "nearly coincide" for the dictionary; "gain-only matched MoA" without
  "on test") and a stale sentence in `reproducibility/08_reproduction_limitations.md` §5; listed as fixes F1–F4, not
  yet applied. The two phrases were corrected in the uncommitted completion report. The dictionary comparison
  (r >= 0.998 on [-4, 4]; max |GELU - ReLU| = 0.17, max |SiLU - ReLU| = 0.28 for x > 0) is computed on a fixed input
  grid, not on model data.
- No experiment run; no per-token output or test-split data read; no result changed. The artifact inventory remains
  stale until the cross-document QA.

## L31 — Final research paper, industry brief and paper validation

- **Date:** 2026-12-11. **Base:** `6177509`, with the Phase 9 files (L30) staged but not yet committed. Frozen hashes
  unchanged (317bdbd9 / b4769be3 / 1533c2f8).
- **Instruction:** the 2026-12-11 master prompt "Prepare the Final MoA-Causal Research Paper for External Researchers
  and Industry R&D".
- **New:** `paper/manuscript_final.md` (restructured final draft; preregistered expectations vs observed outcomes in
  §3 and §8; dependence-vs-benefit framing from plan §8 P1; changes from v0.4 in its Appendix H);
  `paper/industry_research_brief.md`; `paper/scripts/check_manuscript_final.py`; `paper/manuscript_final_claims.csv`
  (claim-to-source matrix, 305 rows); `paper/manuscript_final_validation.md`.
- **Changed:** `reproducibility/08_reproduction_limitations.md` §5 (dated update note appended for F4; the original
  sentence kept). `paper/manuscript.md` (v0.4) unchanged.
- **Corrections in the final paper:** F1–F3 (wording); F5, F6 (v0.4 rounded the S1 and S3 seed values to one
  number; seed 2 rounds to 0.017 and 0.030); F7 (Adlam et al. sentence aligned with the matrix).
- **References:** RoFormer and RMSNorm checked against ScienceDirect and NeurIPS 2019 records by web search (queries
  contained paper titles only).
- **Checks:** `check_manuscript_final.py` 305 checks, 0 failed (1 superseded, 1 open: author placeholders);
  `check_manuscript_numbers.py` 80/80 and `check_v04_additions.py` 23/23 on v0.4; `validate_figures_tables.py`
  43/43, 107/107, 30/30; `pytest` 101 passed.
- No experiment run; no per-token output or test-split data read; no result, interval, p-value or verdict changed.
  No PDF produced (no converter installed). The artifact inventory remains stale until the cross-document QA.
