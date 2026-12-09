# Phase 5: Gate B test execution record (untracked during the runs)

This file stays untracked until all three drivers finish, so no tracked file changes mid-run. It will be merged
into `results/EXECUTION_LEDGER.md` after the runs.

## E1 — Documentation commit

- **Commit:** `11ba4c729e9eaa1e8e4325a03b9decfb4cf25132`, made 2026-12-08 19:12:25 +0530.
- **Contents:** exactly 4 files added:
  - `results/EXECUTION_LEDGER.md`;
  - `results/final_execution_inventory.md`;
  - `results/final_source_of_truth_audit.md`;
  - `results/gate_b_status.md`.

  There are no modifications and no other paths (`git diff --name-status bc8fcda HEAD`).
- **Time correction:** `gate_b_status.md` §0 and ledger L3 say the authorisation was received at "about 19:40
  +0530". That was an estimate written before the commit, and it is wrong. The authorisation arrived shortly
  before the commit at 19:12. The committed text is left unchanged, so the error is recorded here instead.
- **Launch HEAD:** `11ba4c729e9eaa1e8e4325a03b9decfb4cf25132`. All three test runs must record this git SHA.

## E2 — Pre-launch checks (freeze record §2), 2026-12-08 19:12:34 +0530

| Check | Result |
|---|---|
| CODE_OK (`git diff --quiet 0bf9fd0 HEAD -- src scripts/... prereg`) | PASS |
| `prereg/analysis_plan.md` sha256 `317bdbd9c1eb…3679d41` (equal to FROZEN.json and freeze record §1) | PASS |
| TREE_CLEAN (`git status --porcelain --untracked-files=no` is empty) | PASS |
| moa_s1 final.pt `40cb6c46…5537c`, fit.pt `836c7df0…dc02a` | PASS (equal to freeze record §1) |
| moa_s2 final.pt `f7c93c04…687bd`, fit.pt `220a0a5e…2d5` | PASS |
| moa_s3 final.pt `b3567ef7…dc305`, fit.pt `b39f3ad4…28db` | PASS |
| Existing `results/qa/moa_s*/test` directories | 0, PASS |
| Other evaluation jobs | none (the only python processes are VS Code's Black-formatter LSP) |

## E3 — Driver loop (freeze record §3, verbatim)

- Launched in the background at the time recorded in `results/phase5_test_queue.log`.
- Per-seed logs: `results/phase5_drive_moa_s{1,2,3}_test.log`.
- Hashes: `results/phase5_hashes_{before,after}_moa_s{1,2,3}.txt`.
- **Launch:** background shell task. moa_s1 started at 2026-12-08 19:13:11, according to `phase5_test_queue.log`.
- **moa_s1 startup (19:14:43):**
  - The driver reports 1,256 test windows, as expected.
  - Provenance `cb6141abb671cba1d11eb1cc` was accepted. final.pt `40cb6c46abc6` and fit.pt `836c7df06f4e` are the
    frozen values. The stages are `['all', 'dose', 'single']`.
  - The fit was reused: there was no re-fitting.
- **moa_s1 manifest:**
  - `git.sha = 11ba4c729e9e…` (the launch HEAD), `git.dirty = False`.
  - `train_git.sha = 2c3d62f…`, `dirty = False`; `split = test`.
- **Note:** the driver's startup line prints the native test NLL. It is recorded in the log as emitted and is not
  analysed before all three runs finish and the post-run audit is done.

## E4 — moa_s1 finished

- **Driver status:** `end moa_s1 rc=0 2026-12-08 22:31:57`; the driver printed `done: 296 conditions`. There are
  296 condition JSON files.
- **Hashes:** `phase5_hashes_before_moa_s1.txt` and `phase5_hashes_after_moa_s1.txt` are identical.
- **Next seed:** moa_s2 started 22:31:58.
- **Full audit:** the §5 post-run audit (manifests etc.) is deferred until all three runs finish.
- **Exposure note:** the per-condition values that the driver prints in its log were seen incidentally in the last 3
  log lines while checking completion. No analysis was done, and no decision depends on them. From now on,
  completion checks use the queue log, file counts and hashes only.

## E5 — moa_s2 finished

- **Driver status:** `end moa_s2 rc=0 2026-12-09 01:21:50`. There are 104 condition JSON files.
- **Hashes:** the before and after hash files are identical.
- **Next seed:** moa_s3 started 01:21:50.
- **How completion was checked:** from the queue log, the file count and the hashes only. The driver log was not
  read.

## E6 — moa_s3 finished; post-run audit FAILED (provenance)

- **Driver status:** `end moa_s3 rc=0 2026-12-09 03:51:22`. There are 104 conditions, and the before and after
  hashes are identical.
- **Audit result:** the moa_s2 and moa_s3 manifests record `git.dirty = True`. The cause is 1,436 `results/` files
  staged into the git index between 21:47 and 22:02 on 2026-12-08, not by the agent.
- **Code:** no code changed.
- **Status:** stopped. See `results/phase5_test_postrun_audit.md`.

## E7 — Researcher decision: option 1 (clean re-run of moa_s2 and moa_s3); remediation steps

- **Decision:** at 2026-12-09, about 06:00, the researcher approved option 1. The options are listed in the
  conversation, and the audit is `phase5_test_postrun_audit.md`.
- **Index snapshot:** the 1,441 staged entries were saved to `results/phase5_staged_index_20261208.txt` (all `A`,
  all under `results/`).
- **Unstaging:** `git reset -q -- results/` changed the index only; no working-tree file changed.
  - Afterwards `git status --porcelain --untracked-files=no` is empty.
  - HEAD is still `11ba4c7`.
- **Archive (move, not delete):**
  - `results/qa/moa_s{2,3}/test` was moved to `results/qa_archive/moa_s{2,3}_test_gitdirty_20261209/test`.
  - The per-seed driver log and before and after hash files were moved into the same directories.
  - SHA-256 lists were taken before and after the move (213 files per seed); they are identical. They are saved in
    `moa_s{2,3}_test_gitdirty_20261209.SHA256SUMS`, and the logs' sums are in `….logs.SHA256SUMS`.
- **moa_s1:** kept as is. Its `dirty` was False when recorded, and no code changed.
- **Pre-launch checks repeated at 06:03:19:**
  - CODE_OK, plan hash and TREE_CLEAN all pass.
  - The six hashes are identical to the first check.
  - No moa_s2 or moa_s3 test directory exists.
- **Re-run:** the freeze record §3 per-seed body is run verbatim, with the seed list restricted to `2 3`. A marker
  line is added to the queue log first.
- **Planned check:** the re-run's condition `.npz` files will be compared with the archived ones; they should be
  bit-identical, since the evaluation is deterministic at 4 threads.
- **Deviation:** this is a re-run for provenance only, not a change of method. It will be disclosed as a deviation.
- **Guard:** for the duration, the agent polls the index using the read-only `GIT_OPTIONAL_LOCKS=0`, and reports at
  once if anything is staged.

## E8 — Clean re-run finished; post-run audit PASSED

- **Exit codes:** moa_s2 rc = 0 (08:33:11); moa_s3 rc = 0 (12:30:45).
- **Hashes:** unchanged.
- **Manifests:** all three record `git.dirty = False` at `11ba4c7`.
- **Comparison with the archive:** the results are bit-identical; only provenance fields and timestamps differ.
  Details are in `phase5_test_postrun_audit.md` §6.
- **Index guard:** saw no change.
- **Status:** stopped before aggregation, awaiting the researcher.
- **Pending:** merge this file into the tracked `EXECUTION_LEDGER.md`. That is now safe, because no driver is
  running.
