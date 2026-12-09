# Phase 5: post-run audit of the three Gate B test runs (freeze record §5)

- **Date:** 2026-12-09, about 03:55 +0530.
- **HEAD:** `11ba4c7`. HEAD has not moved since the launch.
- **Method:** only run-control metadata was inspected: exit codes, hashes, manifest git/provenance fields, condition
  file counts, and window and token counts. No metric value was read, aggregated or analysed.
- **Status:** **FAILED: provenance invariant (dirty flag) for moa_s2 and moa_s3.** Stopped. Aggregation is not
  run. No repair has been attempted.

## 1. Results of the §5 checks

| Check | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| Exit code | 0 (end 2026-12-08 22:31:57) | 0 (end 2026-12-09 01:21:50) | 0 (end 2026-12-09 03:51:22) |
| final.pt and fit.pt hashes, before = after = freeze record §1 | PASS | PASS | PASS |
| Manifest `git.sha` = launch HEAD `11ba4c7` | PASS | PASS | PASS |
| Manifest `git.dirty` = False | **PASS** (recorded 19:14:43) | **FAIL: True** (recorded 22:33:26) | **FAIL: True** (recorded 01:23:01) |
| Single prov_id across all condition files | PASS `cb6141ab…` | PASS `95043f4e…` | PASS `220b76b4…` |
| Condition count | 296 json + 296 npz (PASS) | 104 + 104 (PASS) | 104 + 104 (PASS) |
| n_windows | 1,256 (all and single); 128 (dose) | 1,256 | 1,256 |
| n_tokens | 321,536; 32,768 (dose) | 321,536 | 321,536 |

## 2. Cause of `dirty: True`

- **What the index contains.** Between **2026-12-08 21:47:44 and 22:02:01**, 1,436 previously untracked files
  under `results/` were added to the git index (status `A`). These include:
  - `results/qa/moa_s{1,2,3}/…`, including the moa_s1 test outputs written up to that point;
  - `results/qa_archive/…`;
  - the `results/phase5_*` files.
- **How the time is bracketed:**
  - The index holds the first 96 moa_s1 condition JSON files. The 96th was written at 21:47:44 and the 97th at
    22:02:01.
  - The staged `phase5_test_queue.log` holds only the moa_s1 start line.
- **Origin:**
  - No command run by Claude in this session staged these files. Claude's only `git add` named the four Phase 0/1
    documents, at 19:12. Between about 20:10 and 22:32 Claude ran no command at all.
  - The origin is therefore outside the agent: for example VS Code's Source Control "Stage All", or a manual
    `git add`. That is NOT VERIFIED.
- **Why it sets the flag.** `utils/manifest.py` runs `git status --porcelain --untracked-files=no`. Staged new
  files appear in that output, so every driver that started after about 22:00 recorded `dirty: True`.

## 3. What did not change (evidence that the executed code is the frozen code)

- `git diff HEAD --name-status` shows **0** entries other than `A`. No file tracked at HEAD is modified, in the
  index or in the working tree.
- No staged path lies outside `results/`.
- `git diff --quiet 0bf9fd0 -- src scripts/run_qa.py scripts/aggregate_qa.py scripts/analyze_e5.py
  scripts/exploratory_bh.py scripts/describe_routing.py scripts/contamination.py prereg` gives WORKTREE_CODE_OK:
  the working-tree code equals the validated commit.
- Checkpoints and fits are unchanged (§1).

The dirty flag therefore reflects index entries for output files, not a change to the code, plan, data or weights.
It is still a failed frozen provenance invariant:

- freeze record §5 requires `dirty: False`;
- `aggregate_qa.py:124` refuses dirty runs by design.

## 4. Consequence

- `aggregate_qa.py --split test` would raise `AggregationError` for moa_s2 and moa_s3.
- No aggregation, statistic or interpretation has been produced.
- The test outputs are kept unchanged.

## 5. Decision required from the researcher (not taken)

See the conversation for the options. Doing nothing changes nothing; every option needs explicit approval. The
staged index entries have been left exactly as found.

## 6. Remediation (option 1, approved by the researcher on 2026-12-09) and the repeated audit: **PASSED**

**Steps taken:**

- The 1,441 staged entries were saved to `results/phase5_staged_index_20261208.txt` and then unstaged with
  `git reset -q -- results/`. Only the index changed.
- The dirty moa_s2 and moa_s3 outputs and logs were moved to `results/qa_archive/moa_s{2,3}_test_gitdirty_20261209/`.
  Nothing was deleted, and the SHA-256 lists taken before and after the move are identical.
- The pre-launch checks were repeated at 06:03:19 and all passed. The hashes are identical to the first check.
- The re-run used the freeze record §3 per-seed body verbatim, with seeds `2 3`:

  | Seed | Start | End | Exit code |
  |---|---|---|---|
  | moa_s2 | 06:03:35 | 08:33:11 | 0 |
  | moa_s3 | 08:33:11 | 12:30:45 | 0 |

- An index guard polled every 60 s (`GIT_OPTIONAL_LOCKS=0 git status`). It saw no staged or tracked change during
  the re-run.

**Repeated §5 checks:**

| Check | moa_s1 (original run, kept) | moa_s2 (re-run) | moa_s3 (re-run) |
|---|---|---|---|
| Exit code | 0 | 0 | 0 |
| final.pt and fit.pt hashes, before = after = freeze record §1 | PASS | PASS | PASS |
| `git.sha` = `11ba4c7` | PASS | PASS | PASS |
| `git.dirty` = False | PASS | PASS | PASS |
| Single prov_id | `cb6141ab…` | `74721fcb…` | `945d9b18…` |
| Conditions (json/npz) | 296/296 | 104/104 | 104/104 |
| n_windows / n_tokens | 1,256 / 321,536 (dose: 128 / 32,768) | 1,256 / 321,536 | 1,256 / 321,536 |

**Re-run against the archived dirty run** (this compares equality only; no value was inspected):

- 106 of 213 files per seed are **byte-identical**, including all 104 condition `.npz` files, `native_nll.npy` and
  the native gates.
- 104 of 104 condition JSON files per seed are equal once `prov_id` is removed.
- `summary.csv` differs only in the `prov_id` column.
- The manifest differs only in `git`, `provenance.{git,prov_id}`, `started` and `finished`.
- `log.txt` differs only in its timestamps and run metadata.

**Conclusion:** the evaluation is deterministic, and the dirty flag had no effect on any result. The archived run is
kept as evidence and is not used in the analysis.

**Deviation to disclose:** moa_s2 and moa_s3 test evaluations were re-run once, for provenance only, with an
identical command, code and HEAD. The results are bit-identical. Nothing was selected on the basis of outcomes.

**Status:** all three test runs are valid inputs for the frozen aggregation commands. **Stopped before aggregation**,
as the researcher instructed.
