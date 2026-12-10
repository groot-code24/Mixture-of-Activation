# Erratum note: stale token-budget and LR values (2026-12-10)

This note records two places where older project files give a token budget or learning rate that no run used.
The files themselves are left unchanged so the history stays as it was written. The values that govern are those
in `prereg/analysis_plan.md` and in each run's resolved config.

| File | Stale text | What governs |
|---|---|---|
| `docs/architecture/reimplementation_decisions.md`, row R7 | "50M tokens on CPU fp32" | `prereg/analysis_plan.md` l. 129 (§9) amends the main budget from 50M to 30M tokens as the planned fallback; l. 54 states 30M tokens for the main runs. |
| `configs/train/base.yaml` | `lr: 0.004`, `total_tokens: 50000000` | These are defaults only. Every main and Q-B run was launched from a queue file (`configs/train/main_qa.queue`, `configs/train/pilot_qb.queue`) that sets `lr=0.002 total_tokens=30000000`. The LR comes from the sweep (`results/lr_selection.json`). |

## What every reported run used

The resolved configs (`configs/train/resolved/<run>.yaml`) record `lr: 0.002` and `total_tokens: 30000000` for:

- moa_s1, moa_s2 and moa_s3;
- la_s1, swiglu_s1, gain_s1 and comp_s1.

For the Q-B arms, the postflight check also asserts these values. Sweep and smoke configs use their own budgets by
design.

## Why base.yaml is not edited

`base.yaml` is a source input whose hash is part of the provenance of completed runs. Changing it now would make
the current tree differ from the one those runs recorded. Any later run must set both values explicitly, as the
queue files do.

## Effect on results

None. This is a documentation correction only.
