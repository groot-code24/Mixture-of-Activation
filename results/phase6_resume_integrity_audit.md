# Phase 6 / Stage 0 — Resume and repository integrity audit

- **Date:** 2026-12-09, about 17:20 +0530.
- **Protocol:** "MoA-Causal: Master Research Completion, Validation and Publication Protocol" (third master prompt),
  Stage 0.
- **Method:** read-only. No test metric was computed, aggregated or analysed.
- **Status:** **PASSED. No frozen invariant fails.**
- **Next boundary:** Stage 1, the frozen test aggregation. It is **blocked until explicit authorisation** (§8).

## 1. Current repository state

| Item | Observed |
|---|---|
| HEAD | `11ba4c729e9eaa1e8e4325a03b9decfb4cf25132` (master). This is the test-execution commit. |
| Branches | `master` (current); `qa-pretest-fixes` (merged in `0bf9fd0`) |
| Index (staging area) | empty (`git diff --cached` = 0 entries) |
| Tracked working tree | clean (`git status --porcelain --untracked-files=no` = 0 lines) |
| Stash | empty |
| Running jobs | none. The only python processes are VS Code's Black-formatter LSP. |
| Untracked files | test outputs `results/qa/moa_s{1,2,3}/`; archives under `results/qa_archive/`; `results/phase5_*` logs, hash files and records |

The untracked files are generated outputs. Under this protocol (§19) they are **not** staged or committed.

## 2. Frozen artifact verification

All SHA-256 values were computed on 2026-12-09. The test split was hashed for the first time **after** Gate B.

| Artifact | Expected (source) | Observed | Result |
|---|---|---|---|
| `prereg/analysis_plan.md` | `317bdbd9…3679d41` (FROZEN.json) | `317bdbd9…3679d41` | PASS |
| `prereg/FROZEN.json` | unchanged since its commit | `b4769be3…1d6d68b`; no git diff | PASS |
| `results/pretest_freeze_record.md` | unchanged since `1b1ba65` | `64dd9162…6e87`; no git diff | PASS |
| Tokenizer `bpe8192.json` | `fa6dbdb3…bf6a00` | same | PASS |
| `train.u16` | `4e69e24d…2b21a5` | same | PASS |
| `calibration.u16` | `323ba9d8…ac58c` | same | PASS |
| `dev.u16` | `714a492c…61fca` | same | PASS |
| `test.u16` | `7bcb996a…bb358` | same | PASS (first post-Gate-B hash) |
| `moa_s1/final.pt`, `fit.pt` | `40cb6c46…537c`, `836c7df0…c02a` (freeze record §1) | same | PASS |
| `moa_s2/final.pt`, `fit.pt` | `f7c93c04…87bd`, `220a0a5e…12d5` | same | PASS |
| `moa_s3/final.pt`, `fit.pt` | `b3567ef7…c305`, `b39f3ad4…28db` | same | PASS |

Discrepancy: the protocol refers to `FROZEN.json`, but the file is `prereg/FROZEN.json`. There is no root-level copy.
This is a naming difference only.

## 3. Code identity

- `git diff --quiet 0bf9fd0 HEAD -- src scripts/{run_qa,aggregate_qa,analyze_e5,exploratory_bh,describe_routing,contamination}.py prereg`
  gives **CODE_OK** (committed code).
- The same diff against the working tree gives **CODE_OK**.
- The analysis code that Stage 1 would run is therefore byte-identical to the validated commit `0bf9fd0`.

## 4. Accepted test-run inventory (the inputs to aggregation)

| Run | Output dir | git sha / dirty | prov_id | Conditions (json/npz) | n_windows / n_tokens | Exit code and time |
|---|---|---|---|---|---|---|
| moa_s1 (original) | `results/qa/moa_s1/test` | `11ba4c7` / False | `cb6141abb671cba1d11eb1cc` | 296/296 | 1,256 / 321,536 (192 dose: 128 / 32,768) | 0; 2026-12-08 19:13–22:31 |
| moa_s2 (clean re-run) | `results/qa/moa_s2/test` | `11ba4c7` / False | `74721fcb7ed439808af00428` | 104/104 | 1,256 / 321,536 | 0; 2026-12-09 06:03–08:33 |
| moa_s3 (clean re-run) | `results/qa/moa_s3/test` | `11ba4c7` / False | `945d9b181f51e9a050a34102` | 104/104 | 1,256 / 321,536 | 0; 2026-12-09 08:33–12:30 |

- Checkpoint and fit hashes before and after each run are identical (`results/phase5_hashes_{before,after}_*.txt`).
- Every condition file carries its run's single prov_id.
- Source: `results/phase5_test_postrun_audit.md` §6, re-verified here.

## 5. Archived run inventory (excluded from analysis)

| Archive | Contents | Checksums | Used in analysis? |
|---|---|---|---|
| `results/qa_archive/moa_s2_test_gitdirty_20261209/` | dirty moa_s2 test run (prov `95043f4e…`), its driver log, before/after hashes | `….SHA256SUMS` re-verified 2026-12-09 (`sha256sum -c`): OK | **No** |
| `results/qa_archive/moa_s3_test_gitdirty_20261209/` | dirty moa_s3 test run (prov `220b76b4…`), its driver log, before/after hashes | re-verified: OK | **No** |
| `results/qa_archive/moa_s2_gitdirty_20261207/` | the earlier dirty **dev** run (Phase 4) | earlier SHA256SUMS | No |

**How exclusion is enforced:**

- `aggregate_qa.RunData` reads only `results/qa/<run>/<split>` (`scripts/aggregate_qa.py:53`).
- `analyze_e5.py` and `describe_routing.py` reuse that same path logic.
- `exploratory_bh.py` reads only `results/qa/aggregate_test/`.
- No script reads `results/qa_archive/`.

The re-runs are bit-identical to the archived runs: all 104 `.npz` files per seed, `native_nll.npy` and the gates.
The JSON and CSV files differ only in `prov_id` and timestamps.

## 6. Provenance status and deviations to carry forward

1. **Provenance re-runs (disclose in all final reports).**
   - Cause: 1,436 untracked `results/` files were staged by a non-agent action between 2026-12-08 21:47 and 22:02.
     The moa_s2 and moa_s3 manifests therefore recorded `dirty: True`.
   - Remedy, approved by the researcher (option 1): unstage the files, archive the dirty runs, and re-run with the
     identical command, code and HEAD.
   - Outcome: bit-identical results, and no selection on outcomes.
2. **N1:** a failed exploratory diagnostic (moa_s3 layer-2 per-layer E1d fit, +4.8e-6 nats on the probe). It is
   preserved as failed.
3. **E1d convergence:**
   - G = 0.00110, 0.00107 and 0.00086, a lower bound.
   - PE-A is reported relative to the preregistered fitted constants, not relative to proven-optimal constants.
4. **D1:** the test token ids were read before evaluation, for data preparation and the 13-gram overlap (6.899%).
   No model saw test data before Gate B.
5. **Training-time provenance of `src/moa_causal/data/wikitext.py`:** this is a documented limitation (MINOR;
   `final_source_of_truth_audit.md` item 3).
6. **Exposure log:** while monitoring, the agent saw these driver-printed values. Neither has been analysed, and no
   decision depends on them.
   - The native test NLL lines.
   - The last three moa_s1 log lines, which printed E3-dose per-condition means.

## 7. Evaluation-cost statement (plan §9, "≈78 s per condition on the full test split")

- No pre-test record supports the 78 s figure, so it **remains NOT VERIFIED** as a pre-freeze measurement.
- The Gate B driver logs now give **actual measured test-evaluation timings**. These are descriptive run-control
  data, not a throughput benchmark. At `--threads 4` on this machine:

  | Run | Full-window conditions (1,256 windows), s per condition | E3-dose (128 windows), s per condition |
  |---|---|---|
  | moa_s1 | 84–109 (batch totals: 1,004–1,287 s per 12 conditions; 872 s for the final 8) | 8.0–10.5 |
  | moa_s2 | 84–89 | — |
  | moa_s3 | 85–105 | — |

  One moa_s3 batch took 5,879 s (08:51–10:29). That is consistent with the machine sleeping or being heavily
  loaded at the time; the cause is NOT VERIFIED. That batch is excluded from the range above.
- These timings include the driver's per-condition statistics. They are **not** comparable across architectures
  and are not an N3 measurement.

## 8. Existing analysis outputs and authorisation state

| Step | Status | Authorisation |
|---|---|---|
| Gate B test evaluation (3 seeds) | DONE; post-run audit PASSED | authorised 2026-12-08 |
| Provenance re-run moa_s2/s3 | DONE; bit-identical | authorised 2026-12-09 (option 1) |
| `results/qa/aggregate_test/` | **does not exist.** No test aggregation has run. | — |
| Stage 1: `aggregate_qa.py`, `analyze_e5.py`, `exploratory_bh.py`, `describe_routing.py` with `--split test` | **NOT RUN** | **NOT AUTHORISED.** It was proposed in the conversation on 2026-12-09. The protocol text says the commands "have been proposed for authorization" and that it is not itself authorisation (§19). |

## 9. Pending work and its prerequisites (verified against the plan)

- **Stages 1–3 (aggregation, statistical audit, D1):** these depend on Stage 1 authorisation.
  - D1 is implemented inside `analyze_e5.py` ("E5 + D1 (real mask: train scan)", freeze record §3).
  - D1 is an exploratory deviation, added after the freeze.
- **Q-B (plan §1, §3, §6 PE-B, §8 P1): NOT RUN.**
  - Preregistered as a **pilot**: arms `la`, `swiglu`, `gain`, `comp`, seed 1 only. The plan's execution order is
    "sweep → moa s1–s3 → Q-A on test → la, swiglu, gain, comp".
  - PE-B is "final test loss differences between arms, single seed … token-bootstrap CIs that capture evaluation
    noise only … **No hypothesis test is declared for Q-B**."
  - None of the four arms is trained. `results/runs/` holds only the 3M-token LR-sweep runs (`la`, `moa`, `swiglu`;
    seed 0) and smoke runs; these are **not** Q-B models.
  - Q-B needs four new 30M-token training runs. From the training records this is about 5 h each; that figure is an
    estimate. The runs need explicit authorisation.
  - Any MoA-versus-SwiGLU statement stays unresolved until then. Even after Q-B it is single-seed and descriptive.
- **H:** preregistered as exploratory (plan §4 table: freeze gates at c*, fine-tune the other weights on 1M train
  tokens at lr = 0.1 × peak, constant; control = the native model fine-tuned identically). **Not implemented.** Its
  reconstructability will be assessed in Stage 5.
- **OOD:** named in the plan's exploratory family (§6) with no dataset, split or metric. It is expected to be NOT
  OPERATIONALIZED; Stage 5 will confirm.
- **N3:** there is no frozen protocol. Stage 6 produces a proposal only.
- **Ledger:** the committed `results/EXECUTION_LEDGER.md` did not yet record the Gate B execution or the re-runs;
  those were in the untracked `results/phase5_gate_b_execution.md`. This audit's ledger update (L4, L5) records
  them, as required by the Stage 1 precondition.

## 10. Discrepancies

| # | Item | Severity | Action |
|---|---|---|---|
| 1 | `FROZEN.json` is at `prereg/FROZEN.json` | naming | none |
| 2 | The committed ledger lacked the Gate B and re-run records | governance | fixed by ledger entries L4 and L5 (tracked file modified; not committed) |
| 3 | The 78 s/condition statement is unsupported; the measured cost is 84–109 s/condition | disclosure | report both; keep 78 s NOT VERIFIED |
| 4 | The protocol (Stage 4) asks whether Q-B differences are "statistically supported", but the plan declares **no hypothesis test** for Q-B | method | the plan governs; Q-B can only be descriptive (evaluation-noise CIs) |
| 5 | Values seen incidentally during monitoring (§6.6) | disclosure | logged; none analysed |

No discrepancy blocks Stage 1 once it is authorised.
