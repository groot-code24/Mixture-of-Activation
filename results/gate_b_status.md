# Gate B status

- **Date:** 2026-12-08, about 19:15 +0530.
- **HEAD:** `bc8fcda`.
- **Status:** **AUTHORISED (2026-12-08, about 19:40 +0530).** The record is in §0. Sections 1–6 below are kept
  as written at the time the status was BLOCKED.
- **Test split:** not opened when this document was committed. No test command had been executed, and no
  test-derived output existed.

## 0. Authorisation record (added 2026-12-08)

The researcher gave explicit Gate B authorisation in the conversation. Summary of its terms:

1. **Test evaluations:**
   - Authorised for moa_s1, moa_s2 and moa_s3, using exactly the commands in `results/pretest_freeze_record.md` §3.
   - No change to the frozen evaluation code, analysis plan, data, checkpoints, fits or commands.
2. **N1:**
   - Accepted as a disclosed, exploratory-only diagnostic.
   - The failed check and its limitations are preserved in all relevant reports, and it is never reclassified as
     passed.
3. **E1d convergence limitation:**
   - Accepted as a reporting disclosure.
   - PE-A is reported relative to the preregistered fitted constants, not as an effect relative to proven-optimal
     constants.
4. **Phase 0/1 documents:**
   - Commit the four documents before the first test run.
   - The commit must contain only those four, and must not modify any frozen artifact or evaluation code.

**Execution controls:**

- Record the final HEAD after the documentation commit.
- Run all three seeds against that HEAD, with no commits or evaluation-code changes between runs.
- `validate_qa_pipeline.py` must not run at the same time as the drivers.
- Keep complete logs, hashes, provenance and failure reports.
- If a frozen hash, provenance check or execution invariant fails, stop immediately. No repair or re-run that
  changes the frozen protocol without explicit approval.

**Scope:**

- The authorisation covers Gate B only.
- It does not extend to N3 throughput experiments, H, OOD or any other unplanned experiment.
- After the three test runs, stop for an audit **before** aggregation.

**Where in-run records go:**

- Once the documentation commit is made, no tracked file may change until the three drivers finish.
- Execution records made during the runs therefore go in the **untracked**
  `results/phase5_gate_b_execution.md`, together with the driver's own untracked logs and hash files. The driver's
  `dirty` flag uses `git status --porcelain --untracked-files=no`, so untracked files do not affect it.
- That file is merged into this ledger only after the runs finish.

The text below is kept as written while the status was BLOCKED.

## 1. Phase A status

**PASSED.** See `results/final_pretest_audit.md` (commits `800f722`, `bc8fcda`). Phase 0 re-verified it on
2026-12-08 (`results/final_execution_inventory.md`, `results/final_source_of_truth_audit.md`):

- All frozen hashes match: plan, FROZEN.json, tokenizer, train, calibration and dev, 3 × `final.pt`, 3 × `fit.pt`.
- The canonical evaluation code is identical to `0bf9fd0` (CODE_OK). The tracked tree is clean.
- No test outputs exist (`results/qa/moa_s*/test` is absent).
- The E1d convergence audit met its pre-specified criterion for all seeds: G = 0.00110 / 0.00107 / 0.00086, each
  under 0.005.
- The Phase 0 discrepancies (source-of-truth items 1–9) are all disclosures or naming issues. None invalidates a
  frozen input or blocks the test evaluation.

One note on the freeze record: `results/pretest_freeze_record.md` §6 says "E1d convergence is not demonstrable from
the saved artifacts". The calibration-only audit in `results/convergence_audit/` has since superseded that. The freeze
record is left unedited; this note records the supersession.

## 2. Authorisation needed

Each item must be stated explicitly. A partial answer authorises only what it names.

1. Run the test evaluation for **moa_s1**.
2. Run the test evaluation for **moa_s2**.
3. Run the test evaluation for **moa_s3**.
4. Accept **N1** as a disclosed, exploratory-only diagnostic: the moa_s3 layer-2 per-layer E1d fit was +4.8e-6 nats
   on the probe. It does not replicate on the 1,209-window calibration set, and its failed record stays unchanged.
5. Accept the **E1d convergence limitation** as a reporting disclosure. PE-A "measures the effect relative to
   constants fitted by the preregistered E1d procedure", not relative to exactly optimal constants.
6. Use **exactly** the commands in `results/pretest_freeze_record.md` §3, reproduced below.
7. Decide whether the Phase 0/1 documents should be committed **before** the runs. This is optional; the master
   prompt says no automatic commits. If yes, the commit must precede the first run, because all three runs must
   record one HEAD.

## 3. Commands that will run after authorisation

These are copied from `results/pretest_freeze_record.md` §3 without change.

**Pre-launch checks (freeze record §2)** — all must pass, otherwise stop:

```bash
cd /d/cfamoa
git diff --quiet 0bf9fd0 HEAD -- src scripts/run_qa.py scripts/aggregate_qa.py scripts/analyze_e5.py \
    scripts/exploratory_bh.py scripts/describe_routing.py scripts/contamination.py prereg && echo CODE_OK
sha256sum prereg/analysis_plan.md   # 317bdbd9...3679d41
test -z "$(git status --porcelain --untracked-files=no)" && echo TREE_CLEAN
sha256sum results/runs/moa_s{1,2,3}/final.pt results/qa/moa_s{1,2,3}/fit/fit.pt
ls -d results/qa/moa_s*/test 2>/dev/null | wc -l   # must be 0
```

**Test drivers (sequential, one HEAD, no commit in between):**

```bash
for s in 1 2 3; do
  test ! -e results/phase5_drive_moa_s${s}_test.log || { echo "log exists s$s"; exit 1; }
  sha256sum results/runs/moa_s$s/final.pt results/qa/moa_s$s/fit/fit.pt > results/phase5_hashes_before_moa_s${s}.txt
  echo "start moa_s$s $(date '+%F %T')" >> results/phase5_test_queue.log
  .venv/Scripts/python.exe scripts/run_qa.py --run moa_s$s --split test --threads 4 \
      > results/phase5_drive_moa_s${s}_test.log 2>&1
  echo "end moa_s$s rc=$? $(date '+%F %T')" >> results/phase5_test_queue.log
  sha256sum results/runs/moa_s$s/final.pt results/qa/moa_s$s/fit/fit.pt > results/phase5_hashes_after_moa_s${s}.txt
done
```

**Aggregation:** freeze record §3, run only after all three runs pass the §5 post-run checks:

- `aggregate_qa.py`
- `analyze_e5.py` (E5 and the real D1 mask)
- `exploratory_bh.py`
- `describe_routing.py`

Each is run with `--split test`.

**Expected outputs (freeze record §4):**

| Run | Windows | Conditions |
|---|---|---|
| moa_s1 | 1,256 | 296 (including 192 dose rows on the first 128 windows) |
| moa_s2 | 1,256 | 104 |
| moa_s3 | 1,256 | 104 |

**Estimated duration:** about 3.5–4.5 h per seed, about 11–14 h for all three.

- This is an estimate, not a measurement. It is scaled from the dev runs (4.3–4.5 h per seed, of which about 1 h
  was the fit stage, which test runs re-use) by the window ratio 1,256 / 1,099.
- The machine must stay awake. A shutdown is recovered by re-running the identical command: `check_resume` skips
  completed conditions.

**While the drivers run:**

- No tracked file may change.
- `validate_qa_pipeline.py` must not run (it rewrites a tracked file).
- No other evaluation job runs.

## 4. Known limitations carried into the test phase

- **N1:** a failed diagnostic, exploratory E4 E1d rows only (above).
- **E1d convergence:** G is a lower bound, since the curve was still falling slowly at step 400. It biases PE-A
  upward by about 0.001 nats/token, which cannot change the PE-A decision on the dev-scale effects.
- **The test token ids were read before evaluation**, for data preparation and the D1 13-gram overlap (6.9%; D1
  deviation). No model has been evaluated on test.
- **Training-time identity of `src/moa_causal/data/wikitext.py`** rests on a commit-message record, not a hash taken
  at training time (source-of-truth item 3). MINOR.
- **Q-B, H and OOD were not run.** There is no frozen efficiency (N3) protocol. P1 (MoA vs SwiGLU) is unanswered.
- **Three training seeds only.** Every claim requires agreement across all three. There is no pooled inferential
  estimate.

## 5. Phases that do not need the test split

These could proceed while Gate B is pending, but each needs its own go-ahead:

- **N3 throughput.** No frozen protocol exists. An exploratory protocol would have to be written and approved
  before any measurement. It touches no weights and no test data, but it must **not** run at the same time as the
  test drivers: shared CPU would distort both its timings and the drivers' runtime.
- **Remaining-experiments audit.** Read-only.
- **Verified related-work review.** Read-only.
- **Q-B pilot training** (`la`, `swiglu`, `gain`, `comp`, about 5 h each). The plan orders it **after** Q-A on
  test, so starting it earlier would be a deviation and would need Gate C.

## 6. Exact next human action

Reply with an explicit statement covering items 1–7 of §2. For example:

> "Gate B: I authorise test runs for moa_s1, moa_s2 and moa_s3 using exactly the commands in
> pretest_freeze_record.md §3. I accept N1 as an exploratory-only disclosed diagnostic and the E1d convergence
> limitation as a reporting disclosure. Commit the Phase 0/1 documents first: yes/no."

Until then nothing touches the test split.
