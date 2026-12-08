# E1d convergence audit (calibration only): protocol

Written 2026-12-08, **before** the audit was run. Diagnostic only. It is not part of the frozen confirmatory analysis,
and it is not a deviation from it.

## Why

The plan (§5) defines E1d as "optimal constants c* = σ(θ) minimising calibration NLL". It fixes the procedure:
Adam, lr 0.05, 300 steps × 16 windows, seed 0. That is 4,800 sampled windows, under one pass over the 9,672
calibration windows. The saved fit histories are single-minibatch losses, so convergence cannot be judged from them
(Phase 4, N1).

If the procedure stops short of the calibration optimum, PE-A = ΔNLL(E1d joint) is biased **upward** as an estimate
of "native routing vs the best static constants". This audit measures how far short it stops.

## Data and access

- Calibration split only. An audit hook refuses any open of `dev.*` or `test.*`, and records every data file opened.
- Frozen artifacts are read-only: `results/runs/<run>/final.pt` and `results/qa/<run>/fit/fit.pt`. Their SHA-256 is
  recorded before and after each run.
- Nothing is written outside `results/convergence_audit/`.
- The constants produced here are **never** evaluated on dev or test, and never enter any reported analysis.

## Procedure (per seed: moa_s1, moa_s2, moa_s3)

- **Fixed evaluation set S:** calibration windows 0, 8, 16, … (every 8th): 1,209 windows, 309,504 scored tokens.
  The objective is mean token NLL on S.
- **Sanity check:** recompute the stored probe NLL (`cal[:256]`) for the frozen joint constants, and compare it with
  `fit.pt["probe_nll"]["optimal_joint"]`.
- **Reference points on S:**
  - native;
  - layer-mean constants on all layers (the E1d starting point);
  - frozen `c_joint` on all layers.
- **Continuation from the frozen joint constants:**
  - Adam, lr 0.01, 32 windows per step, sampled with replacement from all 9,672 calibration windows, generator
    seed 1, 400 steps.
  - S-NLL is evaluated at steps 100, 200, 300 and 400.
  - The lower lr and larger batch than the frozen fit reduce minibatch noise, which is the suspected cause of
    incomplete convergence.
- **Per-layer constants (N1):** for each layer l, S-NLL with the layer-mean constant at l only, against the frozen
  `c_layer[l]` at l only. Other layers stay native, as in `run_qa.fit_stage`.

## Pre-specified criterion

- **Primary audit quantity, per seed:** G = S-NLL(frozen c_joint) − min over the continuation checkpoints of S-NLL.
- **The frozen PE-A analysis is supported** if G < 0.005 nats/token (the preregistered SESOI) for **all three** seeds.
  Then further optimisation of the constants could change Δ_adapt by less than the smallest effect of interest.
- **If G ≥ 0.005 for any seed,** that is a material limitation of PE-A's interpretation as "optimal constants". It
  will be reported and the work will stop for a researcher decision. The frozen analysis is not altered either way:
  PE-A remains the preregistered procedure.

Reported descriptively, with no test:
- the fraction of the layer-mean → optimum improvement achieved by the frozen fit;
- the continuation curve;
- per-layer differences d_l = S-NLL(frozen c_layer[l]) − S-NLL(layer-mean at l). N1 "replicates on S" if d_2 > 0
  for moa_s3.

## Limits

- S is part of the calibration data the constants are fitted on. This audits **optimisation** of the calibration
  objective, not generalisation.
- A continuation from the frozen point finds a better nearby point if one exists. It cannot prove global
  optimality, but the objective is smooth with only 48 parameters.
- Continuation of the per-layer fits is not done. The per-layer fits only feed exploratory E4 rows.
