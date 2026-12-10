# B. Environment

## What the original runs used

Every training manifest (`results/runs/<run>/manifest.json`, fields `versions` and `host`) records the environment.
All nine analysis runs record the same versions.

| Item | Value |
|---|---|
| Python | 3.10.11 |
| torch | 2.11.0+cpu |
| numpy / scipy / pandas | 2.2.6 / 1.15.3 / 2.3.3 |
| pyarrow / tokenizers / huggingface_hub | 25.0.1 / 0.23.3 / 2.6.0 |
| matplotlib | 3.10.9 (figures only) |
| Operating system | Windows 11 (the manifests record the platform string `Windows-10-10.0.26300-SP0`) |
| CPU | AMD64 Family 23 Model 160 (4 cores, 8 threads); no GPU |
| Memory | 7.3 GB RAM was sufficient for every step |
| Threads | 8 for training; 4 for the Q-A test runs and for Q-B evaluation |
| Precision | fp32; `torch.use_deterministic_algorithms(True)` |

The complete pinned list is `requirements.lock.txt` (a `pip freeze`). It contains one machine-specific line, the
editable install of the original checkout. `reproducibility/requirements-portable.txt` is the same list without that
line.

## Hardware requirements (as observed; not a tested minimum)

- **CPU only.** No step needs a GPU. Bit-identity of training was only verified on the original machine (§H).
- **Disk.** Raw parquet files about 300 MB; tokenised splits about 260 MB. Per trained run: `final.pt` about 13 MB and
  `checkpoint.pt` about 40 MB. Per-token Q-A outputs: about 170–225 MB per run and split.
- **Time (original laptop).** Logged throughput gives roughly 3–5 hours per 30M-token training run (SwiGLU fastest,
  MoA slowest). Q-A evaluation took 84–109 s per intervention condition; moa seed 1 has 296 test conditions and
  seeds 2 and 3 have 104 each. These are observations on one machine, not benchmarks.

## Installation

From the repository root:

```bash
python3.10 -m venv .venv
# Windows: .venv\Scripts\activate      Linux/macOS: source .venv/bin/activate
pip install -r reproducibility/requirements-portable.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest -q          # expected result in a fresh clone: see 07_hashes_and_line_endings.md
```

Other Python, torch or numpy versions may run, but results were produced only with the versions above; bit-identical
outputs on other versions or hardware have not been tested.

## Exact commands used

The commands below are the ones recorded in the ledger (`results/EXECUTION_LEDGER.md`), the run logs and the
pre-test freeze record. The original runs used `.venv/Scripts/python.exe` on Windows; `python` stands for it here.

| Step | Command | Record |
|---|---|---|
| Data preparation | `python scripts/prepare_data.py` (default vocabulary 8192) | `data/processed/wikitext103/manifest.json` (gitignored); hashes in `prereg/FROZEN.json` |
| Contamination | `python scripts/contamination.py` | `results/data_checks/contamination.json` |
| LR sweep | `python scripts/run_queue.py configs/train/lr_sweep.queue`, then `python scripts/select_lr.py` (exit 3 → `configs/train/lr_extension.queue`, run once, then `select_lr.py` again) | `results/lr_selection.json`, `results/lr_audit.md` |
| Main MoA training | `python scripts/run_queue.py configs/train/main_qa.queue` | `results/runs/moa_s{1,2,3}/`, `results/research_execution_log.md` |
| Q-A, dev | `python scripts/run_qa.py --run moa_s<k> --split dev` | `results/qa/moa_s<k>/dev/manifest.json` |
| Q-A, test (after Gate B) | `python scripts/run_qa.py --run moa_s<k> --split test --threads 4` | `results/pretest_freeze_record.md`, `results/gate_b_status.md` |
| Aggregation | `python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test` | `results/qa/aggregate_test/` |
| E5 and D1 | `python scripts/analyze_e5.py --runs moa_s1 moa_s2 moa_s3 --split test` | same folder |
| Exploratory BH family | `python scripts/exploratory_bh.py --split test` | same folder |
| Routing descriptives | `python scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test` | same folder |
| Q-B training | `python scripts/qb_launch.py run` | `results/qb/provenance/` |
| Q-B evaluation | `python scripts/eval_qb.py --splits dev test` | `results/qb/pilot_losses.csv`, `results/qb/eval_console/` |
| D7 training | `python scripts/qb_launch.py --profile swiglu_rep run` | `results/qb_swiglu_rep/provenance/` |
| D7 evaluation | `python scripts/eval_qb.py --profile swiglu_rep --splits dev test --out results/qb_swiglu_rep/rep_losses_devtest` | `results/qb_swiglu_rep/rep_losses_devtest.csv` |
| Figures and tables | `python paper/scripts/make_figures.py`; `python paper/scripts/make_tables.py` | `paper/figures/`, `paper/tables/` |

On a Windows console with a non-UTF-8 code page, set `PYTHONIOENCODING=utf-8` for scripts that print non-ASCII
text (`make_tables.py`).
