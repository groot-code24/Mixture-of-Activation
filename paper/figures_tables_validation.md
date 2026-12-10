# Phase 6: figures and tables — validation and inventory report

Date: 2026-12-11. Manuscript version validated: Draft v0.3.1 (`paper/manuscript.md`).
Repository HEAD at generation time: `b8cd50a` (outputs untracked until committed).

This report covers the 9 figures and 9 tables produced for Phase 6. Every plotted or
tabulated value is read from a committed result file. No value was typed by hand, no
synthetic or placeholder data was used, and no test-split data was re-accessed: the
scripts read only the aggregate result files already produced by the preregistered and
logged analyses. No raw arrays (`.npy`, `.npz`, `.pt`) or checkpoints are read.

## 1. Generators and automated checks

| Script | Role | Reads | Writes |
|---|---|---|---|
| `paper/scripts/make_figures.py` | figures | result CSV/JSON files listed in §2 | `paper/figures/figNN_*.png` (300 dpi), `paper/figures/data/figNN_*.csv`, `paper/figures/MANIFEST.json` |
| `paper/scripts/make_tables.py` | tables | result CSV/JSON files, two source files for constants, `prereg/deviations.md` (read-only), manuscript §15 | `paper/tables/tabNN_*.md` and `.csv`, `paper/tables/INDEX.md`, `paper/tables/MANIFEST.json` |
| `paper/scripts/validate_figures_tables.py` | validation | all of the above | `paper/figures_tables_checks.md` |

Commands (from the repository root):

```
.venv/Scripts/python.exe paper/scripts/make_figures.py
PYTHONIOENCODING=utf-8 .venv/Scripts/python.exe paper/scripts/make_tables.py
.venv/Scripts/python.exe paper/scripts/validate_figures_tables.py --out paper/figures_tables_checks.md
.venv/Scripts/python.exe paper/scripts/check_manuscript_numbers.py
```

Automated result: **284 checks, 0 failed** (full list in `paper/figures_tables_checks.md`).

| Group | What is checked | Result |
|---|---|---|
| 1 sources | every source file's sha256 equals the hash recorded in the manifests, and no source is a dataset, array or checkpoint | 60/60 |
| 2 files | every figure PNG exists and is over 10 kB; each data CSV has exactly the number of rows recorded in the manifest; every figure named in manuscript Appendix E exists; every table has `.md` and `.csv`; the manuscript cites `paper/tables/INDEX.md` and it exists | 44/44 |
| 3 figure vs manuscript | each plotted headline value appears in the manuscript as printed | 43/43 |
| 4 figure vs source | each plotted value equals the value re-read from its source (absolute tolerance 1e-12; JSON floats vs CSV parse) | 107/107 |
| 5 tables vs manuscript | each table row reproduces the corresponding manuscript table or section | 30/30 |

`check_manuscript_numbers.py` (manuscript vs source, unchanged from v0.3): 80/80 PASS after v0.3.1.

**Change made in Phase 7 (2026-12-11).** A test in a fresh clone showed that check group 1 failed for 26 sources:
the manifests record the SHA-256 of the source bytes on the generating machine, where those files were CRLF, while a
clone has LF (`reproducibility/07_hashes_and_line_endings.md`). Group 1 now accepts a source whose bytes match as
they are, or in CRLF or LF form, and reports which form matched. All values are unchanged. Result after the change:
284/284 in the original tree and in a fresh clone.

Determinism: both generators were run twice; all 37 generated files compared by sha256
were byte-identical between runs.

## 2. Figure inventory

All figures: PNG, 300 dpi, white background. Each data figure has a companion CSV listing
every plotted value with its source file and field.

| Fig. | File | Size (px) | sha256 (12) | Content | Evidence status | Sources |
|---|---|---|---|---|---|---|
| 1 | `fig01_design.png` | 2200×1122 | `817ba6a4be96` | Study design: training lane (Q-B, D7) and intervention lane (Q-A) | schematic, no data plotted | labels from `prereg/FROZEN.json`, `results/qa/aggregate_test/primary.json`, `exploratory_family.json`, `results/runs/moa_s1/manifest.json` |
| 2 | `fig02_moa_ffn.png` | 2234×937 | `92c1e3e22849` | MoA FFN block (manuscript §5.2) | schematic, no data | none |
| 3 | `fig03_pea.png` | 1964×741 | `8ecbec48d8cb` | PE-A per seed with 95% window-cluster CIs, SESOI line | confirmatory | `results/qa/aggregate_test/primary.json` |
| 4 | `fig04_static_gates.png` | 2076×926 | `1db73d396b40` | E1a–E1e static-gate ΔNLL per seed | E1d = PE-A (confirmatory); E1e = S1 (secondary); others exploratory | `results/qa/moa_s{1,2,3}/test/summary.csv` |
| 5 | `fig05_shuffling.png` | 2542×1088 | `b9fca5dc8453` | E2 gate shuffling (joint vs independent) and token-matched shuffle | S3 secondary; rest exploratory | `results/qa/aggregate_test/exploratory_qa.csv`, `secondary.csv` |
| 6 | `fig06_gain_comp.png` | 2450×1336 | `f434fc88f23c` | A: E3-gain, E3-comp, E1d; B: E4 total by layer | A: S2 = paired difference (secondary); B exploratory | `results/qa/moa_s{1,2,3}/test/summary.csv` (A), `results/qa/aggregate_test/exploratory_all.csv` (B) |
| 7 | `fig07_d1.png` | 2032×834 | `f34e5229e625` | D1: PE-A on all vs clean targets, and clean − all with ±SESOI band | exploratory robustness | `results/phase6_stage3/out/d1_independent.csv` |
| 8 | `fig08_qb.png` | 2312×941 | `15ad64b1b9f1` | A: Q-B pilot test Δ by arm; B: D7 swiglu − moa test (filled) and dev (hollow) | A descriptive; B exploratory, post hoc | `results/qb/pilot_losses.csv`, `results/qb_swiglu_rep/rep_losses_devtest.csv` |
| 9 | `fig09_routing.png` | 2427×1617 | `ed6b96e01a0a` | Routing descriptives (gate r², gain CV, composition entropy) and E5 raw E1d by frequency quintile | descriptive, no inference | `results/qa/aggregate_test/routing_descriptives.csv` (A–C), `e5_categories.csv` (D) |

Notes:

- Figure 7 uses the Stage 3 recomputation (`d1_independent.csv`), the same source as
  manuscript Table 7. Its intervals are those of that recomputation.
- Figure 8 panel B plots dev values only for context; the D7 comparison itself is the test
  difference, as in manuscript §13. Neither panel carries an inferential claim.
- No figure was declared unsupported: every planned figure has a committed source.

### Visual inspection

Every figure was opened and inspected after generation. Defects found and fixed before
the final render:

| Fig. | Defect found | Fix |
|---|---|---|
| 1 | overlapping lane headers, text overflowing boxes, crossing arrows | redrawn as a two-lane layout, 9 × 4.6 in |
| 2 | label overflow | widened boxes and canvas |
| 6 | legend overlapped points; panel-B heading collided with panel A | legend moved to centre right; vertical spacing increased; heading placed from the axes position |
| 7 | tick labels and the ±SESOI label overlapped; panels misaligned | fixed ticks, moved the label, shared y-limits (2.4, −0.6) |
| 8 | legend covered a data point | legend moved to lower right |
| 9 | panel titles collided | titles shortened, horizontal spacing increased |

After the fixes, all nine figures were re-inspected: no clipped text, overlapping labels
or hidden marks remain.

### Colour and accessibility

Seeds use a fixed categorical order: s1 #257de0 (circle), s2 #f47230 (square),
s3 #00b894 (triangle). The palette was checked with the dataviz palette validator:
all checks pass (worst colour-vision-deficiency ΔE 12.6; normal-vision separation 28.1).
The validator reports a contrast warning for these hues on white. It is addressed by
secondary encoding: each seed also has its own marker shape, every multi-series panel
has a legend, and every plotted value is available as text in the data CSVs and tables.
Text, axes and gridlines use neutral greys, not series colours.

## 3. Table inventory

Each table is written as Markdown and CSV. `paper/tables/INDEX.md` lists them with titles,
what they reproduce and their sources.

| Table | File | sha256 (12, .md) | Reproduces | Rows | Sources |
|---|---|---|---|---|---|
| T1 | `tab01_model_config` | `38becffa4399` | §5.1 and §5.3 (config, parameter counts) | 9 | `results/runs/<9 runs>/manifest.json` (shape asserted identical across runs) |
| T2 | `tab02_splits` | `e6802227ba91` | §6 split table and evaluation windows | 4 | `prereg/FROZEN.json`, `primary.json`, `results/qb/pilot_losses.csv`, `results/convergence_audit/e1d_moa_s1.json` |
| T3 | `tab03_training` | `23361541d694` | §7 training settings and LR selection | 9 | 9 run manifests (settings asserted identical), `src/moa_causal/train/trainer.py` (betas, eps), `results/lr_selection.json` |
| T4 | `tab04_pea` | `96b1d5cd5b2d` | Table 1 (PE-A) | 3 | `primary.json`, `pilot_losses.csv`, `rep_losses_devtest.csv` |
| T5 | `tab05_secondary` | `9ab1237a5a66` | Table 2 (S1–S3) | 4 | `results/qa/aggregate_test/secondary.csv` |
| T6 | `tab06_d1` | `7acb038a7da6` | Table 7 (D1) | 3 | `d1_independent.csv`, `d1_summary.json` |
| T7 | `tab07_qb` | `98097e739b1c` | Tables 5 and 6 (Q-B, D7) | 13 | `pilot_losses.csv`, `rep_losses_devtest.csv` |
| T8 | `tab08_statistics` | `c0ee547681a3` | §9 procedures and multiplicity | 6 | `exploratory_family.json`, `primary.json`, `secondary.csv`, `src/moa_causal/statistics/inference.py` (B, n_perm, SESOI) |
| T9 | `tab09_deviations_limitations` | `e4e62b4a6b8f` | Appendix A and §15 | 32 | `prereg/deviations.md` (7 deviation headings, read-only), manuscript §15 (25 limitations) |

Notes:

- T8's verdict column is computed by the preregistered decision rule from the source
  values, not copied from text.
- T9 parses `prereg/deviations.md` read-only; its sha256 (`1533c2f8…`) is unchanged.
- T4's note states that the source's `strongly_supported` verdict field is not a preregistered
  label and is not reported. The PE-A verdict ("Supported") appears in T8, computed by the
  preregistered rule.
- p-values in T4, T5 and T8 use the agreed wording: raw p = 1/10,001 (< 1e-4) and Holm
  p = 3/10,001 (≈ 3.0e-4); E4 Wald p-values are reported as p < 1e-300 (they underflow to 0
  in double precision).

## 4. Manuscript change made during Phase 6 (v0.3.1)

Validation found that manuscript Appendix E listed incomplete sources for two figures.
The manuscript was updated to Draft v0.3.1 (+7/−4 lines; no result, interpretation or
deviation changed):

- Figure 1 row: states that no data is plotted and that the labels are read from
  `prereg/FROZEN.json` and result files.
- Figure 6 row: panel A `summary.csv`, panel B `exploratory_all.csv` (it had listed
  `secondary.csv`).
- Figure 9 row: panels A–C `routing_descriptives.csv`, panel D `e5_categories.csv`.
- Appendix F: a v0.3.1 note recording the above.

## 5. Integrity checks

| Check | Result |
|---|---|
| `prereg/analysis_plan.md` sha256 `317bdbd9…` | unchanged |
| `prereg/FROZEN.json` sha256 `b4769be3…` | unchanged |
| `prereg/deviations.md` sha256 `1533c2f8…` | unchanged |
| Historical result files, arrays, checkpoints | not modified (sources are hash-checked in group 1) |
| Test split | not re-accessed; only existing aggregate outputs read |
| New experiments or training | none |

## 6. Limitations of this validation

- The checks confirm that figures and tables reproduce the committed result files and
  the manuscript. They do not re-derive those result files from raw data; that is outside
  Phase 6.
- Visual inspection was done by the author of the figures, not by an independent reader.
- Figures 1 and 2 are schematics: their correctness against the code is checked by reading
  the manuscript and configuration, not by an automated test.
- The contrast warning for the seed colours is mitigated, not removed; greyscale printing
  relies on marker shapes.
