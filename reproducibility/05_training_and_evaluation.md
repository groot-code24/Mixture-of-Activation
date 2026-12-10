# E. Training and evaluation

All commands run from the repository root with the environment of `02_environment.md` and the data of
`03_dataset.md` in `data/`. The order below is the order the study used. Steps marked **test split** read the test
split; in the study they ran only after the plan freeze and Gate B (`results/pretest_freeze_record.md`).

## 1. Training

```bash
python scripts/run_queue.py configs/train/lr_sweep.queue      # 9 runs, 3M tokens, seed 0
python scripts/select_lr.py                                   # exits 3 and writes lr_extension.queue if best is at an edge
python scripts/run_queue.py configs/train/lr_extension.queue  # the one-time 1e-3 extension (3 runs)
python scripts/select_lr.py                                   # applies the rule to the extended grid
python scripts/run_queue.py configs/train/main_qa.queue       # moa_s1, moa_s2, moa_s3 (30M tokens)
python scripts/qb_launch.py preflight                         # read-only checks; exit 1 on any failure
python scripts/qb_launch.py run                               # la_s1, swiglu_s1, gain_s1, comp_s1
python scripts/qb_launch.py --profile swiglu_rep run          # swiglu_s2, swiglu_s3 (D7)
```

`run_queue.py` writes `configs/train/resolved/<run>.yaml` (base config plus the queue's overrides) and runs
`scripts/train.py` on it in a separate process. `qb_launch.py` does the same with pre-flight checks (clean tree,
frozen hashes, queue hash, the moa reference's settings) and post-flight records
(`results/qb*/provenance/<arm>.postflight.json`). **In a fresh LF clone the Q-B pre-flight fails on two hash checks
unless `prereg/FROZEN.json` and `configs/train/pilot_qb.queue` are given CRLF line endings; see
`07_hashes_and_line_endings.md`.**

**LR selection rule (preregistered):** lowest final loss on 128 fixed dev windows; within 0.005 nats the lower LR
wins; if the best LR is at a grid edge, add one point once. 2e-3 was best at the lower edge, so 1e-3 was added once;
0.002 was then selected for `moa`, `la` and `swiglu`, and `gain` and `comp` inherit `moa`'s LR
(`results/lr_selection.json`, `results/lr_audit.md`).

### Seeds

- `seed` sets `torch.manual_seed` (initialisation) and a NumPy generator `default_rng(seed + 1,000,003)` that draws
  the training windows (uniform random starts in the train stream). Seed k therefore gives the same data order for
  every arm, which is what pairs `swiglu_s<k>` with `moa_s<k>` in D7.
- Interventions use their own fixed seeds: E1d fit seed 0; E2 permutation seeds 0–4 (all-layer) or 0–2 (single
  layer); bootstrap and sign-flip streams as set in `src/moa_causal/statistics/inference.py` and the aggregation
  scripts.

### Resume behaviour

A run that finds `results/runs/<run>/checkpoint.pt` resumes from it: model, optimiser, NumPy and torch RNG states and
the step are restored, and a `{"event": "resume", "step": …}` line is appended to `train_log.jsonl`. Log records after
that step from the interrupted attempt are superseded, not deleted. A run with a `DONE` file is skipped by
`run_queue.py`. Three runs were interrupted and resumed (moa_s1, swiglu_s1 and swiglu_s3); for each, the recomputed
overlapping steps were bit-identical to the superseded records (manuscript §7; incident reports in
`results/qb/` and `results/qb_swiglu_rep/`).

### Checkpoint provenance

Checkpoints are not in git. Their SHA-256 values are recorded at the time they were produced or used:

| Checkpoint | Recorded in |
|---|---|
| `results/runs/moa_s{1,2,3}/final.pt` | `results/qa/moa_s<k>/{dev,test}/manifest.json` (`provenance.train.final_pt_sha256`); `results/final_execution_inventory.md`; `results/phase5_hashes_{before,after}_moa_s<k>.txt` |
| `results/qa/moa_s{1,2,3}/fit/fit.pt` (E1d constants, E1e tables) | the same manifests (`provenance.fit_pt_sha256`) and lists |
| Q-B and D7 `final.pt`, `checkpoint.pt` | `results/qb/provenance/<arm>.postflight.json`, `results/qb_swiglu_rep/provenance/<arm>.postflight.json`; `results/qb/pilot_losses.manifest.json` |

Each training manifest records the git commit and tree state, the configuration hash, data and tokenizer hashes, the
environment and the parameter count. `artifact_inventory.csv` lists every checkpoint with its recorded hash.

## 2. Q-A evaluation (interventions)

```bash
python scripts/run_qa.py --run moa_s1 --split dev     # fit stage + all, single-layer and dose stages
python scripts/run_qa.py --run moa_s2 --split dev     # fit + all + single (dose is preregistered for seed 1 only)
python scripts/run_qa.py --run moa_s3 --split dev
# After the freeze and Gate B (test split):
python scripts/run_qa.py --run moa_s<k> --split test --threads 4
```

The **fit** stage uses only the calibration split (and dev for choosing λ): calibration gate statistics, E1d constants
c* = σ(θ) fitted with the model frozen (Adam, lr 0.05, 300 steps × 16 windows, seed 0; jointly for all layers and
separately per layer for E4), E1e token tables with λ ∈ {1, 10, 100, 1000} chosen on dev. Test runs reuse the frozen
`fit.pt`; they never refit.

Interventions (manuscript §8): E1a–E1e constant and token-table gates; E2 gate shuffling (across, within, position,
token; joint or independent across layers); E3-gain, E3-comp, E3-swap, E3-dose; E4 single-layer total and direct
effects. Every intervention changes the gate tensors only; weights are frozen. ΔNLL = NLL(intervened) − NLL(native)
per target token.

## 3. Statistical analysis

```bash
python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test      # PE-A, S1-S3, exploratory Q-A tests
python scripts/analyze_e5.py   --runs moa_s1 moa_s2 moa_s3 --split test      # E5 token categories, D1 mask
python scripts/exploratory_bh.py --split test                                # one global BH family (630 tests)
python scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test  # descriptive routing statistics
```

`aggregate_qa.py` refuses to run unless every run's provenance verifies (checkpoint and fit hashes on disk, condition
files, shared configuration and frozen hashes, the preregistered condition set).

| Element | Procedure |
|---|---|
| Unit of analysis | the evaluation window (1,256 per seed on test; 128 for E3-dose); tokens are never independent units |
| Interval | window-cluster bootstrap, B = 10,000, 95% percentile |
| Test | two-sided sign-flip test on window means, 10,000 flips, p = (b + 1)/10,001 |
| Effect size | d_z on window means |
| Equivalence | TOST, 90% CI inside ±SESOI; SESOI = 0.005 nats/token |
| PE-A | Holm across the 3 seeds; verdict Supported / Redundant / Inconclusive by the preregistered rule |
| Secondary S1–S3 | Holm within the family, per seed |
| Exploratory | one Benjamini–Hochberg family at FDR 0.05 over 630 tests (D4) |
| E5 | OLS with window-clustered (CR1) standard errors; categories fixed before test evaluation |
| Q-B (PE-B) | difference in mean test NLL vs the moa reference; window-cluster bootstrap interval, token bootstrap as sensitivity (D5); no hypothesis test |

`primary.json` contains a field `strongly_supported`. It is not a preregistered label and is not reported; the verdict
is "Supported".

## 4. Q-B and D7 evaluation

```bash
python scripts/eval_qb.py --splits dev test                                  # pilot: each arm vs moa_s1
python scripts/eval_qb.py --profile swiglu_rep --splits dev test \
       --out results/qb_swiglu_rep/rep_losses_devtest                        # D7: swiglu_s<k> vs moa_s<k>
```

## 5. Independent recomputation and validation scripts

| Script | What it does | Note |
|---|---|---|
| `results/phase6_stage2/stage2_verify.py`, `stage2_compare.py` | recompute the reported statistics from the stored per-token outputs with a different bootstrap implementation (index resampling, Philox stream); imports nothing from the pipeline | needs the untracked arrays and the tokenised calibration and test splits; hard-codes the original absolute path |
| `results/phase6_stage3/stage3_d1_verify.py`, `stage3_s2_derived.py` | independent D1 mask (128-bit hashing) and D1 statistics | needs the untracked arrays and the train split; hard-codes the original absolute path |
| `results/final_audit/phase2_independent_checks.py` | third implementation, imports nothing from the pipeline: Dirichlet-weight bootstrap, t-based CI and TOST, own sign-flip test, Holm and BH | needs the untracked arrays |
| `scripts/independent_dev_check.py` | Phase 4 dev-split checks | dev only; test files blocked by an audit hook |
| `scripts/validate_qa_pipeline.py` | pipeline validation on dev | **do not run the `pipeline` mode: it rewrites the tracked `results/qa_validation/drive_refusal.json`** |
| `paper/scripts/check_manuscript_numbers.py` | 80 manuscript numbers vs source files | runs from a clone |
| `paper/scripts/validate_figures_tables.py` | 284 figure and table checks | runs from a clone |
| `reproducibility/scripts/verify_hashes.py` | recorded hashes vs files, allowing for line endings | runs from a clone |

## 6. Expected output structure

```
data/processed/wikitext103/   bpe8192.json, {train,calibration,dev,test}.u16, *.starts.npy, manifest.json
results/runs/<run>/            manifest.json, train_log.jsonl, DONE (tracked); checkpoint.pt, final.pt (not tracked)
results/qa/<run>/fit/          fit.pt (not tracked)
results/qa/<run>/<split>/      manifest.json, summary.csv, log.txt (tracked for moa_s1-3);
                               native_nll.npy, native_gates_fp16.pt, conds/*.npz|json (not tracked)
results/qa/aggregate_<split>/  primary.json, secondary.csv, exploratory_qa.csv, exploratory_all.csv,
                               exploratory_family.json, e2_seed_realizations.csv, e5_categories.csv,
                               e5_category_counts.json, routing_descriptives.csv, routing_composition.csv,
                               d1_contamination_robustness.csv, analysis_scope.json (tracked)
results/qb/                    pilot_losses.csv, pilot_losses.manifest.json, provenance/ (tracked);
                               pilot_losses_arrays/ (not tracked)
results/qb_swiglu_rep/         rep_losses*.csv, *.manifest.json, provenance/, PROTOCOL.md, REPLICATION_RESULTS.md
```
