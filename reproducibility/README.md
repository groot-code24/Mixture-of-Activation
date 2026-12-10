# MoA-Causal: reproducibility package

This folder explains how the MoA-Causal study was run, what is in the repository and what is not, and how far its
results can be checked or repeated. Read **What has and has not been reproduced** before relying on anything here.

**Status (2026-12-11).** The reported statistics have been independently recomputed from the stored per-token outputs.
Same-code reruns on the original machine were byte-identical. **No end-to-end reproduction has been demonstrated:**
data preparation, training and the interventions have not been re-executed by another party or on another machine.

## Contents

| File | Section |
|---|---|
| `01_research_overview.md` | A. Research question, hypotheses, contribution, arms, scope |
| `02_environment.md` | B. Python and library versions, hardware, installation, the exact commands used |
| `03_dataset.md` | C. Dataset, revision, preparation, splits, tokenizer, contamination, licence |
| `04_model.md` | D. Architecture, FFN variants, parameter counts, training configuration, runs |
| `05_training_and_evaluation.md` | E. Training, evaluation, seeds, resume, checkpoint provenance, statistics, outputs |
| `06_artifact_inventory.md`, `artifact_inventory.csv` | F. Every artifact: path, purpose, type, provenance, hash, committed, required, excluded |
| `07_hashes_and_line_endings.md` | G. Why recorded hashes differ in a fresh clone, and how to verify them |
| `08_reproduction_limitations.md` | H. What has and has not been reproduced; obstacles |
| `requirements-portable.txt` | pinned dependencies without the original machine's path |
| `scripts/verify_hashes.py` | checks recorded hashes, allowing for line endings |
| `scripts/build_inventory.py` | regenerates or checks `artifact_inventory.csv` |

The manuscript is `paper/manuscript.md`; the frozen plan is `prereg/analysis_plan.md`; deviations are in
`prereg/deviations.md`; the full execution record is `results/EXECUTION_LEDGER.md`.

## Quick start

### 1. Environment

Python 3.10, CPU only. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate                     # Windows: .venv\Scripts\activate
pip install -r reproducibility/requirements-portable.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
```

The original runs used Python 3.10.11 and torch 2.11.0+cpu on Windows 11 (`02_environment.md`).

### 2. Dataset access

The data are not in the repository. `python scripts/prepare_data.py` downloads WikiText-103 (raw) from Hugging Face
at revision `b08601e04326c79dfdd32d625aee71d232d685c3`, builds the article-disjoint splits and trains the tokenizer
into `data/`. Check that the tokenizer and split hashes in `data/processed/wikitext103/manifest.json` equal
`prereg/FROZEN.json`. If they differ, later numbers are not comparable. The dataset's licence terms are unresolved;
check them for your use (`03_dataset.md`).

### 3. Configuration

- Architecture and training defaults: `configs/train/base.yaml`. **Its `lr` (0.004) and `total_tokens` (50M) are
  stale defaults; every run overrode them.**
- What each run actually used: the queue files `configs/train/*.queue` and the resolved specs
  `configs/train/resolved/<run>.yaml`, plus `config` in `results/runs/<run>/manifest.json`.
- Preregistered analysis: `prereg/analysis_plan.md` and `prereg/FROZEN.json`.

### 4. Validation commands (run from a fresh clone; no data or checkpoints needed)

```bash
python -m pytest -q                                                    # 101 tests; see note below
python paper/scripts/check_manuscript_numbers.py                       # 80 manuscript numbers vs result files
python paper/scripts/validate_figures_tables.py                        # 284 figure and table checks
python reproducibility/scripts/verify_hashes.py --frozen --all-tracked --summary
```

`python reproducibility/scripts/build_inventory.py --check` is meaningful only in the original working tree: the
inventory also lists local untracked artifacts (data, checkpoints, arrays), which a clone does not have.

In a fresh clone one test (`test_real_qb_queue_resolves_to_moa_s1_settings`) fails, because of line endings, until
`prereg/FROZEN.json` and `configs/train/pilot_qb.queue` are given CRLF endings in the clone. The remedy is in
`07_hashes_and_line_endings.md`.

### 5. Evaluation commands (need the data and trained checkpoints)

```bash
python scripts/run_qa.py --run moa_s1 --split dev
python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split dev
python scripts/eval_qb.py --splits dev
```

The test-split commands, training commands and their order are in `05_training_and_evaluation.md`. The checkpoints
and fitted constants are not distributed, so evaluation requires retraining first (several hours per run on a
4-core CPU).

### 6. Expected outputs

- Training: `results/runs/<run>/{manifest.json, train_log.jsonl, DONE, checkpoint.pt, final.pt}`.
- Q-A: `results/qa/<run>/fit/fit.pt`; `results/qa/<run>/<split>/{manifest.json, summary.csv, log.txt,
  native_nll.npy, native_gates_fp16.pt, conds/}`.
- Aggregates: `results/qa/aggregate_<split>/` (`primary.json`, `secondary.csv`, `exploratory_*.csv`, `e5_*`,
  `routing_*`, `d1_contamination_robustness.csv`).
- Q-B and D7: `results/qb/pilot_losses.csv`, `results/qb_swiglu_rep/rep_losses_devtest.csv`.

The committed results to compare against are listed in `artifact_inventory.csv` (rows with `required` = `evidence`).

### 7. Known limitations

- No end-to-end reproduction; training bit-identity across machines and library versions is untested.
- Checkpoints, fits and per-token arrays (about 3.8 GB) are not distributed.
- The dataset licence is unresolved; the data are not redistributed.
- Recorded hashes of CRLF text files differ in a clone; 6 logs mixed CRLF and LF and only match the original tree.
- Four historical verification scripts hard-code the original absolute path.
- Inference-time interventions measure functional dependence of fixed trained models; they are not evidence of a
  training-time benefit. Q-B is descriptive and single-seed per arm; D7 is exploratory and post hoc.

Full list: `08_reproduction_limitations.md` and manuscript §15.

## What was validated for this package (2026-12-11)

| Check | Result |
|---|---|
| Fresh local clone of commit `1574e1d`: `pytest` | 100 passed, 1 failed (line endings; passes after the remedy) |
| Fresh clone: `check_manuscript_numbers.py` | 80/80 |
| Fresh clone: `validate_figures_tables.py` (after the line-ending fix made in this phase) | 284/284 |
| Fresh clone: regenerate figures and tables | every PNG, figure-data CSV and table identical to the committed files; only manifest source hashes differ (line endings) |
| `verify_hashes.py --frozen --all-tracked`, original tree / fresh clone | 0 mismatches in both (details in `07_hashes_and_line_endings.md`) |
| `build_inventory.py --check` (original working tree) | inventory current |
| Frozen files (`analysis_plan.md`, `FROZEN.json`, `deviations.md`) | unchanged: `317bdbd9…`, `b4769be3…`, `1533c2f8…` |

The clone was made with `git clone` on the original machine. This shows what the repository alone contains; it is
not a reproduction on independent hardware.
