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
