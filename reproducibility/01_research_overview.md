# A. Research overview

This package documents how the MoA-Causal study was run and what a reader needs to check or repeat it. The full
account, including every result and limitation, is the manuscript (`paper/manuscript.md`). The preregistered plan is
`prereg/analysis_plan.md` (frozen 2026-12-05; SHA-256 `317bdbd9…`).

## Research question

MoA ("mixture of activations") feed-forward blocks mix six activation functions with per-token sigmoid gates. The
study asks how much a trained MoA model **depends**, at inference time, on those gates varying from token to token,
and what kind of information the variation carries.

- **Q-A (confirmatory; inference-time dependence).** In three trained MoA models: how much does replacing the native
  gates with the best constant gates (fitted on held-out calibration data) increase test loss? How much of the
  dependence is explained by token identity alone? Is it carried by the per-token gain or by the per-token
  composition of the gates?
- **Q-B (descriptive pilot; training-time comparison).** At matched data and steps, how does MoA's terminal loss
  compare with a static mixture (LA), a gain-only control, a composition-only control and SwiGLU? One seed per arm;
  no inferential claim. A post hoc, exploratory replication (deviation D7) added SwiGLU seeds 2 and 3, paired with
  MoA seeds 2 and 3.

## Hypotheses (preregistered)

| ID | Statement | Status in the study |
|---|---|---|
| H-A1 (= PE-A) | Replacing native gates with fitted constant gates in all layers raises test NLL by more than the SESOI of 0.005 nats/token | confirmatory; **Supported** in all three seeds |
| H-A2 (S1) | A token-identity gate table recovers most, but not all, of the loss | secondary; see manuscript §10.2 |
| H-A3 (S2) | Fixing the gain hurts more than fixing the composition | secondary; see manuscript §10.2 |
| S3 | Gate information beyond token identity matters (token-matched shuffle) | secondary; see manuscript §10.2 |

PE-A per seed (test, nats/token, window-cluster 95% CI): s1 0.16801 [0.16527, 0.17071]; s2 0.12877
[0.12641, 0.13111]; s3 0.12210 [0.11983, 0.12434]. Raw sign-flip p = 1/10,001 (< 1e-4, the resolution floor of
10,000 flips); Holm-adjusted p = 3/10,001 ≈ 3.0e-4. Source: `results/qa/aggregate_test/primary.json`.

## Main contribution

A preregistered, inference-time intervention analysis of token-adaptive activation routing: fitted-constant
("optimal ablation") replacement of the gates as the primary endpoint, a lexical-share decomposition, a gain versus
composition decomposition, and exploratory shuffling, layer and token-category analyses, with window-level
inference and an independent recomputation of every reported statistic from the stored per-token outputs.

## Model and arms (summary; details in `04_model.md`)

A Llama-style decoder with 4 layers, width 192, 4 heads, FFN width 512, vocabulary 8,192 and context 256, trained on
30M tokens of WikiText-103 (1,831 steps). The arms differ only in the FFN: `moa` (3 seeds), and `la`, `gain`, `comp`
and `swiglu` (seed 1), plus `swiglu` seeds 2 and 3 (D7).

## Scope and limitations (summary; details in `08_reproduction_limitations.md` and manuscript §15)

- The confirmatory claims concern **functional dependence of fixed trained models at inference time**. They are not
  evidence that gating helps training. The preregistered fine-tuning ("healing") experiment H, the OOD evaluation and
  the efficiency benchmark were not run.
- Q-B is descriptive and single-seed per arm; D7 is exploratory and post hoc.
- Small models (about 3.35M parameters) trained on 30M tokens on one CPU machine.
- The test split's token IDs were read once before Gate B by the contamination script (13-gram overlap counts only).
- No independent party has re-executed data preparation, training or the interventions; the statistics were
  independently recomputed from the stored outputs.
- Seven deviations from the frozen plan are recorded in `prereg/deviations.md` (D1–D7).
