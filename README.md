<div align="center">

# MoA-Causal

**Token-Adaptive Activation Gating in Transformer Feed-Forward Networks:<br>An Inference-Time Intervention Analysis**

Mani Pal, Kiran Pandey

<a href="LICENSE.md"><img alt="Code License" src="https://img.shields.io/badge/Code_License-MIT-f5de53?&color=f5de53"/></a>
<img alt="Preregistered" src="https://img.shields.io/badge/Analysis_plan-preregistered-4c8bf5"/>
<img alt="Status" src="https://img.shields.io/badge/Status-preprint,_not_peer_reviewed-lightgrey"/>

[Paper (PDF)](paper/MOA_Research_Paper.pdf) | [Paper (Markdown)](paper/manuscript_final.md) | [Industry brief](paper/industry_research_brief.md) | [Quick Start](#4-quick-start) | [License](#7-license) | [Citation](#8-citation)

</div>

## Table of Contents

1. [Introduction](#1-introduction)
2. [Main Results](#2-main-results)
3. [Artifacts](#3-artifacts)
4. [Quick Start](#4-quick-start)
5. [Repository Structure](#5-repository-structure)
6. [Reproducibility and Limitations](#6-reproducibility-and-limitations)
7. [License](#7-license)
8. [Citation](#8-citation)
9. [Contact](#9-contact)

## 1. Introduction

Mixture of Activations (MoA) replaces the fixed nonlinearity of a transformer feed-forward network (FFN) with a
token-dependent, sigmoid-gated mixture over a dictionary of activation functions. Prior work asks whether this improves
model quality. This study asks a different question: **once an MoA model is trained, does it actually depend on the
token-by-token variation of its gates, and is that the same as the gates making the model better?**

We trained three small bi-MoA language models (4 layers, d = 192, 3.35M parameters, 30M tokens of WikiText-103 each,
on CPU). Under an analysis plan frozen before any test evaluation, we replaced the native gates on the held-out test
split with fitted constant gates, a token-identity lookup table, permuted gates, and gates whose per-token gain or
per-token composition was fixed. Separately, as a preregistered descriptive pilot, we compared MoA's terminal loss with
four other FFN variants, including SwiGLU.

The central finding is that **dependence is not benefit**. The trained models depend strongly on their token-adaptive
gates, but the architecture gives no training-time advantage over SwiGLU at this scale.

## 2. Main Results

**Primary endpoint (confirmatory).** Replacing the native gates with the best fitted constant gates raises test NLL in
every seed. The intervals are window-cluster bootstrap 95% CIs over 1,256 test windows, and the Holm-adjusted p is
3/10,001 in each seed. The preregistered verdict is **Supported**.

| Seed | PE-A (nats/token) | 95% CI |
|---|---|---|
| moa_s1 | 0.16801 | [0.16527, 0.17071] |
| moa_s2 | 0.12877 | [0.12641, 0.13111] |
| moa_s3 | 0.12210 | [0.11983, 0.12434] |

<div align="center">
<img src="paper/figures/fig03_pea.png" width="70%" alt="PE-A by seed with 95% intervals and the SESOI"/>
</div>

**Secondary results (preregistered).**
- **Token identity.** A token-identity gate table recovers 87–90% of the constant-to-native gap. This is a lower bound,
  and it is dominated by the first layer.
- **Beyond token identity.** Shuffling gates among positions that share the same input token still costs 0.029–0.030
  nats/token.
- **Gain versus composition.** Fixing the per-token gain, which is an output scale, costs 0.17–0.25 nats/token more
  than fixing the per-token composition. Both replacements are calibration means.

**Architecture comparison (descriptive and exploratory).** MoA did not reach lower test loss than SwiGLU.
- **Pilot.** In the single-seed preregistered pilot, SwiGLU was lower by 0.072 nats/token.
- **Replication.** In a post hoc, exploratory replication, SwiGLU was lower in each of three paired training seeds
  (Δ = −0.0722, −0.0757 and −0.0819). These intervals reflect evaluation-window uncertainty only.

<div align="center">
<img src="paper/figures/fig08_qb.png" width="80%" alt="Q-B differences and the paired SwiGLU replication"/>
</div>

**What these results do not show.** The results support none of the following:
- that MoA is better or worse than SwiGLU in general;
- any inference-efficiency or throughput claim;
- any training-time causal effect of the gates;
- any conclusion about larger models or other datasets.

The full results, the deviations from the plan and the limitations are in the [paper](paper/manuscript_final.md).

## 3. Artifacts

| Artifact | Availability |
|---|---|
| Code, configurations, tests | in this repository (MIT License) |
| Frozen analysis plan and deviation log | [`prereg/`](prereg/) |
| Aggregate results, provenance records, execution ledger | [`results/`](results/) |
| Paper, figures, tables, claim-to-source matrix | [`paper/`](paper/) |
| Dataset (WikiText-103, pinned revision) | not redistributed; downloaded by `scripts/prepare_data.py` |
| Model checkpoints and per-token outputs | **not yet deposited publicly** |

## 4. Quick Start

### Installation

All steps run on Python 3.10, CPU only. From the repository root:

```bash
python3.10 -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r reproducibility/requirements-portable.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install -e .
python -m pytest -q
```

The original runs used Python 3.10.11 and torch 2.11.0+cpu on Windows 11. In a fresh clone on that machine, 100 of 101
unit tests pass. The one failure is a line-ending hash check, explained in
[`reproducibility/07_hashes_and_line_endings.md`](reproducibility/07_hashes_and_line_endings.md).

### Checks that need no data or checkpoints

```bash
python paper/scripts/make_figures.py                     # regenerate the figures from tracked result files
python paper/scripts/make_tables.py                      # regenerate the tables
python paper/scripts/check_manuscript_final.py --claims paper/manuscript_final_claims.csv
python reproducibility/scripts/verify_hashes.py          # recorded hashes, allowing for line endings
```

### Full re-execution

A full re-execution needs days of CPU time. It covers data preparation, the learning-rate sweep, training and the
interventions. The exact commands, in order, are in
[`reproducibility/05_training_and_evaluation.md`](reproducibility/05_training_and_evaluation.md). For example:

```bash
python scripts/prepare_data.py                                 # download, split and tokenise WikiText-103
python scripts/run_queue.py configs/train/main_qa.queue        # train moa_s1, moa_s2, moa_s3
python scripts/run_qa.py --run moa_s1 --split dev              # interventions on dev
python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test
```

> **Do not run** `scripts/validate_qa_pipeline.py pipeline`. It rewrites a tracked result file.

### Building the PDF

```bash
python paper/scripts/build_manuscript_pdf.py --author "Mani Pal" --author "Kiran Pandey" --out paper/MOA_Research_Paper.pdf
```

The PDF build needs Google Chrome or Microsoft Edge, `markdown-it-py` and `pymupdf`.

## 5. Repository Structure

| Path | Contents |
|---|---|
| `prereg/` | frozen analysis plan, `FROZEN.json` (data revision, tokeniser and split hashes), append-only deviation log |
| `src/moa_causal/` | data pipeline, models (FFN variants), trainer, interventions, statistics |
| `scripts/` | data preparation, training queue, evaluation, aggregation, independent checks |
| `configs/` | training configurations and hash-checked queue files |
| `tests/` | unit and statistical tests |
| `results/` | per-run provenance, aggregate outputs, audits, execution ledger |
| `research/` | literature review and related-work matrix |
| `paper/` | paper, industry brief, figures, tables, generation and check scripts |
| `reproducibility/` | environment, dataset, model, training and evaluation guides; hash notes; artifact inventory |
| `docs/` | architecture decisions (R1–R7), errata, status notes |

## 6. Reproducibility and Limitations

- **Statistics recomputed, experiments not re-run.** The statistics were recomputed from the stored per-token outputs
  by separate implementations written within the project. Data preparation, training and the interventions have
  **not** been re-executed by another party or on another machine.
- **Scope.** The study covers small models, one corpus, one training recipe and three MoA training seeds. Every
  comparison arm except SwiGLU has one seed.
- **Narrow intervals.** The intervals ignore the nesting of test windows in 60 articles and the uncertainty of the
  calibration fits.
- **Simulated review only.** The only review so far is a simulated, internal one. It is not external peer review.
- **AI assistance.** An AI coding assistant (Claude, Anthropic) implemented and tested most of the code, ran the
  experiments and drafted text under the authors' direction (paper §13).

See [`reproducibility/08_reproduction_limitations.md`](reproducibility/08_reproduction_limitations.md) and paper §10 for
the full list.

## 7. License

This code repository is licensed under the [MIT License](LICENSE.md). The license does not cover the WikiText-103
dataset, which is not redistributed here and keeps its own terms.

## 8. Citation

```bibtex
@misc{pal2026moacausal,
  title  = {Token-Adaptive Activation Gating in Transformer Feed-Forward Networks:
            An Inference-Time Intervention Analysis},
  author = {Mani Pal and Kiran Pandey},
  year   = {2026},
  note   = {Preprint, not peer reviewed}
}
```

## 9. Contact

[Contact details: to be added by the authors.]
