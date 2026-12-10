# SwiGLU seed replication: results (exploratory, post hoc; D7)

- **Date:** 2026-12-11. **Protocol:** `results/qb_swiglu_rep/PROTOCOL.md` (analysis and reporting rule fixed before
  training, commit `57d4c0f`).
- **Training:** swiglu_s2 and swiglu_s3 at `57d4c0f`, both postflight-verified (ledger L21).
- **Evaluation:**
  - dev only: `eval_qb.py --profile swiglu_rep --splits dev` at `97a1ac4` → `rep_losses.csv` (ledger L22);
  - dev and test, after separate approval: `eval_qb.py --profile swiglu_rep --splits dev test --out
    results/qb_swiglu_rep/rep_losses_devtest` at `ec896c5`, clean tree, exit 0 → `rep_losses_devtest.csv`,
    console log `results/qb_swiglu_rep/eval_console/eval_rep_devtest_20261211T030028.log`.
- **Checks:** reference arrays match the PROTOCOL hashes (moa_s2 dev/test `1e6027f1…`/`5a104c33…`, moa_s3 dev/test
  `2be5f6b7…`/`3680a84b…`); recomputed moa dev NLL bit-identical to the reference; the second run's dev rows and
  dev arrays are bit-identical to the dev-only run. Frozen hashes unchanged.
- **Seed 1** values are reused unchanged from `results/qb/pilot_losses.csv`, as the PROTOCOL requires.

## Test (1,256 windows, 321,536 tokens)

Δ_k = mean per-token NLL(swiglu_s<k>) − mean per-token NLL(moa_s<k>).

| k | swiglu NLL | moa NLL | Δ_k | window 95% CI (primary) | token 95% CI |
|---|---|---|---|---|---|
| 1 (pilot) | 4.0284 | 4.1006 | −0.0722 | [−0.0784, −0.0661] | [−0.0758, −0.0687] |
| 2 | 4.0026 | 4.0783 | −0.0757 | [−0.0818, −0.0696] | [−0.0791, −0.0722] |
| 3 | 4.0162 | 4.0981 | −0.0819 | [−0.0882, −0.0757] | [−0.0855, −0.0783] |

**Cross-seed (descriptive only):** mean Δ −0.0766, range −0.0819 to −0.0722; 3 of 3 seeds Δ < 0. swiglu NLL range
4.0026–4.0284; moa range 4.0783–4.1006. No test across seeds is run.

## Dev (1,099 windows, 281,344 tokens)

| k | Δ_k | window 95% CI |
|---|---|---|
| 1 (pilot) | −0.0555 | [−0.0616, −0.0496] |
| 2 | −0.0614 | [−0.0669, −0.0557] |
| 3 | −0.0603 | [−0.0662, −0.0545] |

## Reporting rule outcome

Δ_k < 0 and its window interval excludes 0 for all three k, so the PROTOCOL's first row applies:

> "swiglu had lower test NLL than moa in each of three paired training seeds at this scale"

- The seed-1 P1 statement ("moa does not beat swiglu") needs no qualification; the replication is consistent with it.
- Exploratory, post hoc, and specific to this scale and setting (L = 4, d = 192, 30M tokens, one LR from a
  3M-token seed-0 sweep, terminal loss only).
- Not a superiority claim either way. The intervals cover evaluation noise for fixed model pairs, not training-seed
  variance, and three pairs cannot estimate that variance with any precision.
- It changes neither PE-A nor the P1 framing of Q-A.
