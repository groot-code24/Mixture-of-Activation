# Stage 7 / Phase 0: Q-B pre-execution checklist

- **Date:** 2026-12-09.
- **HEAD:** `11ba4c7`.
- **Executed:** nothing for Q-B. This is a readiness record.
- **Background:** the evidence for each item is in `results/stage7_repository_finalization_audit.md` (findings F#)
  and `results/final_QB_feasibility_report.md`.

Status values: **READY**; **NOT READY** (needs a change before launch); **DECISION** (needs the researcher);
**AT LAUNCH** (checked immediately before starting).

**Overall: NOT READY.** Training needs R1, R4 and the approval R7; evaluation also needs R3 and R5.

## A. What Q-B is (from the frozen plan, VERIFIED)

- **Question.** Plan §1, lines 12–14: "Do MoA, the static mixture (LA), a gain-only control, a composition-only
  control and SwiGLU differ in terminal loss at matched data/steps? Single seed per arm on CPU: descriptive only, no
  inferential claim."
- **Arms and order.** Plan §4, lines 55–57: `la`, `swiglu`, `gain`, `comp`, seed 1, "as compute allows, in that
  order". Q-B comes after Q-A on test, which is done.
- **Endpoint.** PE-B, lines 101–103: final test-loss differences, "token-bootstrap CIs that capture evaluation noise
  only… No hypothesis test is declared for Q-B."
- **Fidelity check.** P1, line 120: "does `moa` beat `swiglu` on dev/test at our scale? If not, Q-A is still
  reported but framed as 'dependence of a model that does not benefit'."
- **Never combined.** Line 16: Q-A and Q-B are never combined into one conclusion.

## B. Inputs and configuration

| # | Item | Evidence | Status |
|---|---|---|---|
| B1 | Plan, tokenizer and splits match `FROZEN.json` | audit §2 | READY; re-check AT LAUNCH |
| B2 | Queue `configs/train/pilot_qb.queue` (`eabcc704…`), committed in `2c3d62f`: `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1`; each with `lr=0.002`, `total_tokens=30000000`, `seed=1` | file read | READY |
| B3 | LR rule: `gain` and `comp` use the moa LR (plan §4); the sweep chose 0.002 for all three swept arms (`results/lr_selection.json`) | file read | READY |
| B4 | `base.yaml` (`124fd6bb…`) defaults to 50M tokens and LR 0.004; the queue overrides them | F9 | READY if the pre-flight asserts the resolved 30M and 0.002 |
| B5 | Optimiser, schedule, batch, threads and determinism match the stated protocol | audit §5 | READY |
| B6 | Arms registered: `FFN_REGISTRY` in `src/moa_causal/models/ffn.py:185` holds swiglu, la, moa, gain, comp. Parameters (Stage 4): moa 3,353,280; comp 3,353,288; gain 3,345,648; la 3,344,112; swiglu 3,344,064 (spread ≤ 0.28%) | Stage 4 | READY. Parameters are matched approximately; FLOPs are not |
| B7 | `gain` and `comp` have never been trained, not even as smoke runs. Earlier smoke runs covered only moa and swiglu (`results/runs/smoke_*`) | `results/runs/` listing | DECISION: optionally a short smoke run of each (a few hundred thousand tokens, written outside `results/runs/la_s1` and similar) before the full queue, so a crash does not cost hours |

## C. Code and provenance

| # | Item | Evidence | Status |
|---|---|---|---|
| C1 | Training code unchanged since moa_s1 was trained (`2c3d62f`), apart from the newly tracked, byte-identical data module | audit §7 | READY |
| C2 | Unit and statistical tests pass (61), with no test-split access | audit §7 | READY |
| C3 | Tracked tree clean at launch | the ledger is modified (F3) | NOT READY; needs the commit approval R1 |
| C4 | Training provenance per master prompt §2.4: git SHA, dirty flag, config hash, package versions, host, thread count and data hashes are recorded by `build_manifest`. Missing: exact command, start and end times, exit status, `final.pt` hash, source-file hashes, and refusal on a dirty tree | `trainer.py` lines 126–128; `results/runs/moa_s1/manifest.json` keys | NOT READY: R4 |
| C5 | Resume and recovery: checkpoint every 15 minutes (`ckpt_minutes`); `run_queue.py` skips runs with a `DONE` marker and resumes from `checkpoint.pt`; resume is bit-exact (`tests/unit/test_trainer.py::test_resume_is_bit_exact`, passing) | file read and test | READY |
| C6 | No overwrite of Q-A artifacts: the Q-B runs write to `results/runs/{la,swiglu,gain,comp}_s1`, none of which exists; `run_queue.py` never touches `moa_s*` | listing | READY |
| C7 | MoA reference: `eval_qb.py` recomputes the moa_s1 per-token NLL on dev and test at 8 threads. The accepted Q-A arrays `results/qa/moa_s1/test/native_nll.npy` (`23f6dabf…`, 1,256 × 256, float32) and `results/qa/moa_s1/dev/native_nll.npy` (`c7d265fd…`, 1,099 × 256) cover exactly the window sets `all_windows(split, 256)` produces. Plan §10 says test evaluation "runs exactly once per (model, intervention, seed)"; recomputing native moa_s1 on test is a second native test pass | file read | DECISION R5: reuse the hash-checked arrays (recommended) |
| C8 | `eval_qb.py` safeguards. Missing: hard failure on an absent arm (line 43 skips it); provenance checks on each arm's `manifest.json` and `final.pt` (clean, expected commit, config, seed 1, 30M tokens, LR 0.002, tokenizer and split hashes equal to `FROZEN.json`); refusal to overwrite `results/qb/pilot_losses.csv`; its own provenance manifest; separate columns for each interval method | static review | NOT READY: R5 |
| C9 | Resolved Q-B configs, like `configs/train/resolved/moa_s*.yaml`, written before launch | none exist yet | AT LAUNCH |

## D. Statistics and reporting

| # | Item | Status |
|---|---|---|
| D1 | Interval method: plan says token bootstrap; code uses window-cluster. Recommendation for the Phase 1 D5 proposal: window-cluster primary, token bootstrap as a protocol-fidelity sensitivity, disclosed as a post-Q-A clarification. Must be decided and logged before any Q-B arm is evaluated | DECISION R3 |
| D2 | No hypothesis test and no p-value. `paired_summary` computes `p_signflip` internally; `eval_qb.py` does not write it, and the revised script must keep it out of the output | READY, keep as is |
| D3 | Report every arm and both splits, including results unfavourable to MoA. P1 is answered on dev and test as written | AT REPORTING |
| D4 | Q-B is outside the 630-test exploratory BH family (D4 says Q-B declares no test) | READY |
| D5 | Prior exposure: before any Q-B training the researcher has seen (a) moa_s1's native test NLL (logged in L4) and (b) the 3M-token, seed-0 LR-sweep dev losses for moa, la and swiglu (`results/lr_selection.json`). The sweep is not Q-B evidence. No Q-B setting is chosen from these numbers; the settings were fixed in `2c3d62f` | Disclose in the Q-B report |

## E. Resources and environment (checked 2026-12-09)

| # | Item | Value | Status |
|---|---|---|---|
| E1 | Disk | D: 122 GB free. Each run writes ≈ 40 MB `checkpoint.pt` and ≈ 13 MB `final.pt` (moa_s1 sizes) | READY |
| E2 | Memory | 7.28 GB total; 1.62 GB free with other applications open. Earlier 30M-token runs completed here | AT LAUNCH: close other applications |
| E3 | Runtime | ESTIMATE ≈ 17–20 h for the four arms in sequence (Stage 4; scaled from earlier logs, not measured); evaluation ≈ 15–30 min | ESTIMATE |
| E4 | Standby | Earlier standby throttling cut a sweep to ≈ 55 tok/s. Use `scripts/keep_awake.py` or equivalent power settings | AT LAUNCH |
| E5 | Concurrency | No other experiment, benchmark or test job may run during Q-B. None is running now | AT LAUNCH |

## F. Launch-day sequence, once approved (proposal)

1. Re-verify the frozen hashes (audit §2), confirm `git status --porcelain --untracked-files=no` is empty, and record
   HEAD.
2. Run the pre-flight check (R4). It stops on any mismatch.
3. Start `scripts/run_queue.py configs/train/pilot_qb.queue` with `keep_awake`, logging to a new file. Record the
   exact command, start time and process ID.
4. After each arm:
   - Run the post-flight check: `DONE` present, `final.pt` hash, manifest fields, step count 1,831, the same as moa_s1
     (30,000,000 ÷ 16,384 = 1,831.05), `dirty: false`.
   - Stop the queue if any invariant fails. Never continue past an unresolved integrity failure.
5. Do not evaluate on test until all four arms pass, D5 is logged and evaluation is approved (R8).

## G. Approvals needed (summary)

| ID | Decision |
|---|---|
| R1 | Commit that cleans the tracked tree: which files |
| R3 | D5 interval method |
| R4 | Provenance wrapper: write it and commit it before launch |
| R5 | `eval_qb.py` safeguards, and reusing moa_s1's accepted arrays |
| R7 | Start the full Q-B training queue |
| R8 | Run the Q-B test evaluation |
| optional | Gain and comp smoke runs (B7) |
