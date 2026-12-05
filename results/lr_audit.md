# LR sweep audit and selection (prereg §4)

Date: 2026-12-05, completed 21:05 IST. Selection ran on dev-split windows only; the test split was not used.

## 1. Repository state
- Branch: `master`. HEAD before this stage: `838a3f9`. This stage is committed together with this report.
- The frozen plan is unchanged: sha256 of `prereg/analysis_plan.md` is `317bdbd9c1eb…3679d41`, the same
  value as in `prereg/FROZEN.json`. The file has not been modified since freeze commit `32d2051`.
- Data and tokenizer were re-hashed against `FROZEN.json`: all 4 splits and the tokenizer match (sha256 and token counts).
- Tests: 44 pass. Two are new, covering trainer resume equivalence and seed independence.

## 2. Sweep completion
Common settings for every run:
- 3,000,000 tokens (183 steps × 16,384), seed 0, 8 threads.
- Same base config as the main runs (d=192, L=4, d_ff=512, ctx 256).

Every run ended with `rc=0`, 183 logged steps, a `DONE` marker and finite weights in `final.pt`.

| Arm | LR | Final train loss | Final dev loss | Max grad norm | Wall time (min) |
|---|---|---|---|---|---|
| moa | 0.001 * | 5.878 | 5.8198 | 1.47 | 26.9 |
| moa | **0.002** | 5.766 | **5.7052** | 1.47 | 26.5 |
| moa | 0.004 | 6.422 | 6.3577 | 3.01 | 27.2 |
| moa | 0.008 | 6.434 | 6.3711 | 6.05 | 28.3 |
| la | 0.001 * | 5.886 | 5.8169 | 1.74 | 28.3 |
| la | **0.002** | 5.836 | **5.7689** | 3.61 | 24.5 |
| la | 0.004 | 6.308 | 6.2439 | 9.13 | 511.7 † |
| la | 0.008 | 6.469 | 6.4049 | 3.95 | 29.8 |
| swiglu | 0.001 * | 6.036 | 5.9688 | 1.84 | 18.6 |
| swiglu | **0.002** | 5.952 | **5.8960** | 3.08 | 23.6 |
| swiglu | 0.004 | 6.252 | 6.1707 | 2.83 | 18.1 |
| swiglu | 0.008 | 6.370 | 6.3014 | 4.25 | 18.2 |

\* One-time grid-edge extension, required by the rule because all three arms were best at 0.002, the
lower edge of {0.002, 0.004, 0.008}.


These losses are LR-selection inputs from very short runs. They are **not** evidence about the relative
performance of the architectures.

## 3. Failed or incomplete runs
None failed. † `sweep_la_lr0.004` took 512 min instead of about 25:
- **Cause:** the machine entered Modern Standby repeatedly from 09:57 to 17:56 (Kernel-Power events 506/507).
- **Evidence of an intact run:** one process throughout, no resume, no duplicate steps, 183/183 steps.
- **Effect on results:** none. Throttling changes wall time, not the computation.
- **Fix:** `scripts/keep_awake.py` holds a Windows execution-state request. `run_queue.py` now uses it
  for every queue.

## 4. Selection output (`scripts/select_lr.py`; record in `results/lr_selection.json`)
```
moa    {0.001: 5.8198, 0.002: 5.7052, 0.004: 6.3577, 0.008: 6.3711} -> 0.002
la     {0.001: 5.8169, 0.002: 5.7689, 0.004: 6.2439, 0.008: 6.4049} -> 0.002
swiglu {0.001: 5.9688, 0.002: 5.8960, 0.004: 6.1707, 0.008: 6.3014} -> 0.002
```
After the extension, 0.002 is an interior minimum for every arm. Its margin over the next LR (0.048 to
0.115 nats) exceeds the 0.005 tie tolerance, so no further extension is allowed or needed.

## 5. Implementation changes in this stage
None of these changes affects the model, the optimiser, the data or any endpoint.
- **`select_lr.py`:**
  - The code now enforces the plan's "add one point **once**". Previously it would have asked for a
    second extension if the extension point had also been at the edge.
  - It writes the extension queue itself, so no LR is entered by hand.
  - It refuses to run on an incomplete grid.
  - The rule was checked on synthetic inputs.
- **`trainer.py`:** on resume, the trainer appends `{"event":"resume","step":N}` to the append-only log.
- **`run_queue.py`:** holds a keep-awake request while the queue runs.

## 6. Generated queues
- `configs/train/main_qa.queue`: `moa_s1`, `moa_s2`, `moa_s3`; lr 0.002; 30M tokens; seeds 1, 2, 3.
- `configs/train/pilot_qb.queue`: `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1`; lr 0.002 and 30M tokens.
  - `gain_s1` and `comp_s1` use the MoA LR, as the plan specifies.

## 7. Provenance note
- `sweep_moa_lr0.002` records git `b0ae9e2` (clean).
- The later sweep runs record `08b875d` or `838a3f9` (dirty), because commits and edits happened while the sweep ran.
- `git diff b0ae9e2 08b875d` and `git diff b0ae9e2 838a3f9` show no change to `src/`, `scripts/train.py`, `scripts/run_queue.py` or `base.yaml`.
- The "dirty" flag comes from tracked sweep logs being modified mid-run.
- The extension runs started after the trainer edit in §5, which only adds a line on resume; none resumed.

## 8. Limitation (methodological, not an inconsistency)
- **What happened:** at every arm, LRs of 0.004 and above stall early (loss about 7.0–7.2 at steps 30–60), then recover, so they end worse after 183 steps.
- **Likely cause:** with the frozen 2% warmup, a 183-step run warms up for only 3 steps, against 36 in a 1,831-step main run.
- **Consequence:**
  - The 3M-token proxy may favour lower LRs than would be optimal at 30M tokens.
  - The selected LR is the frozen rule's answer and may not be each arm's true optimum.
  - Q-B, the single-seed pilot comparing architectures, uses the same rule for every arm.
- **Disposition:** reported as a limitation, with no deviation made.

## 9. Recommendation
**GO** for main MoA training (`moa_s1`–`moa_s3`, lr 0.002, 30M tokens).
