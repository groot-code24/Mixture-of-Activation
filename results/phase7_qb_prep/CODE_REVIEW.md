# Code review: Q-B safeguards (R4, R5)

- **Date:** 2026-12-09.
- **Base:** `08584b6`.
- **Authorisation:** researcher "yes", 2026-12-09, covering three things: drafting D5; writing the provenance check
  script; adding safeguards and tests to the Q-B evaluation script. Not authorised: committing this code, finalising
  D5, training, and evaluation on test.

## Files

| File | Status | SHA-256 |
|---|---|---|
| `src/moa_causal/utils/qb_checks.py` | new | see `SHA256SUMS` |
| `scripts/qb_launch.py` | new | see `SHA256SUMS` |
| `scripts/eval_qb.py` | modified (was `3e5cbc3f…`) | see `SHA256SUMS` |
| `tests/unit/test_qb_safeguards.py` | new, 26 tests | see `SHA256SUMS` |

**Unchanged:** `src/moa_causal/train/trainer.py`, `scripts/train.py`, `scripts/run_queue.py`, the models,
`configs/train/*`, every frozen file and every result.

## Requirements and how each is met

| Master prompt §5.2 / checklist | Where | Test |
|---|---|---|
| Missing expected arm: hard failure | `qb_checks.verify_arm_for_eval`; `eval_qb.evaluate` requires the full arm set unless `--partial-reason` | `test_eval_fails_on_missing_arm`, `test_eval_subset_requires_reason` |
| Valid checkpoint and config provenance for every arm | `qb_checks.postflight` (launcher) and `verify_arm_for_eval` (evaluator): DONE and steps, `final.pt` step and ffn, manifest clean and launch HEAD, config equal to resolved, final train-log record, hashes; the evaluator requires a passing postflight record and no change since | `test_run_stops_when_postflight_fails`, `test_postflight_detects_wrong_step_count`, `test_eval_fails_when_arm_changed_after_postflight`, `test_eval_fails_without_postflight_record`, `test_eval_fails_on_wrong_arm_config` |
| Correct tokenizer and data | `check_frozen` (file hashes against FROZEN.json, whose own hash is pinned); `check_manifest_data` (hashes recorded in each arm's manifest) | `test_preflight_fails_on_frozen_mismatch`, `test_preflight_fails_on_split_mismatch` |
| Reject dirty or mismatched provenance | `check_git` at pre-flight, before and after every arm, and at evaluation; a partial run only from the launch HEAD | `test_preflight_fails_on_dirty_tree`, `test_run_refuses_to_start_on_dirty_tree`, `test_eval_fails_on_dirty_tree`, `test_preflight_blocks_partial_run_from_other_commit` |
| Verify model, code, config, data and tokenizer hashes | source hashes (30 files) at launch, compared before and after each arm; queue hash pinned; resolved config must equal moa_s1's in every setting except `model.ffn` | `test_preflight_fails_on_queue_change`, `test_preflight_fails_when_config_differs_from_reference`, `test_real_qb_queue_resolves_to_moa_s1_settings` |
| MoA reuses the accepted Q-A result | `qb_checks.verify_reference` (hash, shape, Q-A manifest); moa_s1 recomputed only on dev, as a consistency check | `test_eval_happy_path_reuses_reference_and_reports_both_intervals` (asserts moa_s1 is evaluated once, on dev only), `test_eval_fails_on_reference_hash_mismatch` |
| All arms present before aggregation | the arm checks run before any forward pass | as above |
| Interval methods recorded separately | `ci95_window_*` and `ci95_token_*` columns; the manifest says the primary is the D5 decision | happy-path test; `test_window_interval_wider_than_token_interval_under_within_window_correlation` |
| No hypothesis test or p-value | no p is computed (`paired_summary` replaced by `window_sums` plus `cluster_bootstrap`) | happy-path test asserts no p-value column |
| No overwrite of Q-A or earlier outputs | `write_once` (open with `x`); output existence checked first; Q-B writes only `results/qb/` and `results/runs/{arm}_s1` | `test_write_once_refuses_overwrite`, `test_eval_refuses_to_overwrite_outputs` |
| §2.4 fields: command, times, exit status, output hashes, environment, threads | `launch_*.json`, `<arm>.attempt<k>.{start,end}.json`, `<arm>.postflight.json`, the evaluator manifest | `test_run_trains_all_arms_and_records_provenance` |
| Stop on failure; do not continue to later arms | `run` returns 1 at the first failure and writes `launch_*.end.json` with status `stopped` | `test_run_stops_at_failed_arm_and_skips_later_arms` |

## Design choices to note

1. **`trainer.py` is not modified.** The Q-B arms train with byte-identical training code to moa_s1. The launcher
   wraps it.
   - The trainer still writes its own manifest on a fresh start only.
   - The launcher records every attempt, including resumes.
   - The launcher refuses to resume a partial run that began at another HEAD or from a dirty tree.
2. **Thread counts.** The evaluator defaults to 4 threads, the Q-A setting. Training uses 8, from the config, as
   moa_s1 did.
3. **Dev consistency tolerance.** It is 1e-5 per token. On the real moa_s1 the harness is bit-identical (max |diff|
   0.0 over 1,099 dev windows; `dev_reference_check.log`).
4. **Bootstrap seeds.** The token bootstrap uses seed 1 and the window bootstrap seed 0, so the two never share a
   random stream. Both are recorded.
5. **Order of runs.** All arms must be trained at one launch HEAD. A commit between arms stops the queue, by
   design, the same rule as the Q-A test runs. Do not edit tracked files, the ledger included, while training runs.
6. **Exit status.** The evaluator cannot record its own exit status. Its manifest is written last, so its existence
   means completion; the console log records the exit status.
7. **Resolved config files.** `configs/train/resolved/<arm>.yaml` is written once, with LF line endings, and must
   match on any rerun. These are new, untracked files, so they do not make the tree dirty.

## Limits

- The launcher's `run` path was tested with a fake trainer subprocess. The real trainer's resume and determinism
  are covered by the existing `tests/unit/test_trainer.py`. No real Q-B training has run.
- The evaluator was smoke-tested on the real repository with dev only: it stopped on the dirty tree and the 4
  missing arms, wrote nothing, and its harness reproduced the moa_s1 dev reference bit for bit. It has never been
  run on test.
- Because `scripts/eval_qb.py` is a tracked file now modified, the tree is dirty until these changes are committed.
  Q-B cannot launch before that commit; the pre-flight check enforces this (`smoke_preflight.log`).

## Validation

- `pytest -q -p no:cacheprovider`: **87 passed** (61 earlier plus 26 new), 138.8 s.
- `scripts/qb_launch.py preflight` on the real repository: the only failure is "tracked tree is dirty:
  'M scripts/eval_qb.py'". Frozen inputs, queue, the four resolved configs against moa_s1, the reference checkpoint
  and disk space all pass (`smoke_preflight.log`).
- `scripts/eval_qb.py --splits dev` on the real repository: STOP (dirty tree, 4 missing arms); no output written
  (`smoke_eval_qb_no_arms.log`).
- `dev_reference_check.py`: bit-identical moa_s1 dev NLL (`dev_reference_check.log`).

Checksums: `results/phase7_qb_prep/SHA256SUMS` uses paths relative to the repository root, so run
`sha256sum -c results/phase7_qb_prep/SHA256SUMS` from `D:\cfamoa`. It does not list this file, which was
edited after the checksums were taken.
