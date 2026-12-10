# SwiGLU seed replication: protocol (post-hoc, exploratory)

- **Written:** 2026-12-10, at HEAD `9b318fc`, before either arm was trained. Committed before launch.
- **Status:** a post-hoc exploratory extension, recorded in `prereg/deviations.md` D7. It is not part of the
  preregistered plan. It tests no hypothesis and cannot change PE-A or any Q-A result.
- **Approval:** researcher, 2026-12-10 (ledger L19), on the recommendation in
  `results/optional_experiments_decision_memo.md`.

## 1. Prior exposure

Everything below was written after these results were known:

- all Q-A results;
- Q-B seed 1 on dev and test, which found swiglu_s1 lower than moa_s1 by 0.0722 nats on test and 0.0556 on dev
  (P1 false);
- moa test NLL by seed: 4.1006, 4.0783 and 4.0981.

The design copies the pilot so that nothing in it is chosen from those numbers.

## 2. Question

Does swiglu have lower NLL than moa in each training seed, or is the seed-1 result a seed artefact? The memo's reason
is that the one swiglu model is 0.050 nats below the best moa seed, while the moa seeds span 0.022 nats.

## 3. Arms

| Arm | Config | Paired with |
|---|---|---|
| swiglu_s2 | `model.ffn=swiglu lr=0.002 total_tokens=30000000 seed=2` | moa_s2 |
| swiglu_s3 | `model.ffn=swiglu lr=0.002 total_tokens=30000000 seed=3` | moa_s3 |

- **Pairing.** Every other setting must equal the paired moa run's manifest config, and the launcher checks this.
  The seed sets both initialisation and data order, so each pair shares its data order (`trainer.py`: data RNG
  `seed + 1_000_003`). Initialisations differ because the architectures differ.
- **LR.** 0.002 is swiglu's own choice from the preregistered sweep (`results/lr_selection.json`), and the same
  value moa uses.
- **Training.** 1,831 steps, 8 threads, deterministic algorithms, a checkpoint every 15 minutes. `trainer.py` is
  unchanged.
- **Queue.** `configs/train/swiglu_rep.queue`, SHA-256 `a166fd2f…0f8c`.

## 4. Execution and provenance

- **Command:** `python scripts/qb_launch.py --profile swiglu_rep run` at the commit that adds this protocol.
- **Inherited from the pilot launcher:** pre-flight, per-arm gates, attempt records and post-flight. The profile
  adds checks that moa_s1, moa_s2 and moa_s3 `final.pt` are unchanged:
  - moa_s1 `40cb6c46…`;
  - moa_s2 `f7c93c04…`;
  - moa_s3 `b3567ef7…`.
- **Records:** written once, to `results/qb_swiglu_rep/provenance/`.
- **Interruptions:** an interrupted arm resumes from its checkpoint at the same launch HEAD, as in the pilot. Any
  check failure stops the queue.
- **Tracked files:** nothing tracked changes while training runs, and no commit is made until both arms finish.

## 5. Analysis (fixed now, before training)

- **Order.** Dev is evaluated first. Test is evaluated only after separate researcher approval.

**Evaluator.**
- Before any evaluation, `scripts/eval_qb.py` is extended to take the reference per arm (moa_s<k> for swiglu_s<k>).
  It is committed with tests and run at a clean HEAD.
- The per-token NLL computation is unchanged.
- The reference arrays are the accepted Q-A native arrays, verified by hash:

| Array | SHA-256 | Also listed in |
|---|---|---|
| moa_s2 dev | `1e6027f1bf92f824ab49af37734f638b0cd4dcf899ca9934df6a8170f70bb376` | `qa_archive/moa_s2_gitdirty_20261207.SHA256SUMS` (byte-identical rerun) |
| moa_s2 test | `5a104c335da86157cd045071c590212771cb0d3f783142e9be54246665ab2097` | `phase6_stage1_inputs.SHA256SUMS` |
| moa_s3 dev | `2be5f6b7a5e7e64241f347569be47ceef82d765001dce7ca48d6243b6001c02a` | none; first recorded here (2026-12-10), checked also against its Q-A manifest |
| moa_s3 test | `3680a84b1890860dc4d73c425e34a855ec144ba948e34d32d03c39acbf5aabec` | `phase6_stage1_inputs.SHA256SUMS` |

**Quantities.**
- For each seed k in {1, 2, 3} and each split:
  Δ_k = mean per-token NLL(swiglu_s<k>) − mean per-token NLL(moa_s<k>).
- The mean is over all windows: dev has 1,099 windows and test has 1,256.
- For k = 1, the existing Q-B values are reused unchanged (`results/qb/pilot_losses.csv`).

**Intervals.**
- The primary interval is the window-cluster bootstrap 95% percentile interval (B = 10,000, seed 0), as in D5.
  The token bootstrap (B = 10,000, seed 1) is the sensitivity analysis.
- These intervals cover evaluation noise for a fixed pair of models only. They do not include training-seed
  variance.

**Cross-seed summary (descriptive only).**
- the three Δ_k values, their mean, minimum and maximum;
- the number of seeds with Δ_k < 0;
- the range of swiglu NLL across seeds, beside the moa range.

No test across seeds is run, since there are only three pairs.

**Reporting rule, set before training:**

| Outcome on test | Wording |
|---|---|
| Δ_k < 0 and its window interval excludes 0, for all three k | "swiglu had lower test NLL than moa in each of three paired training seeds at this scale" |
| Signs mixed, or any interval includes 0 | The comparison is reported as seed-dependent, and the seed-1 P1 statement is qualified to match |

Either way:
- the result stays exploratory and specific to this scale and setting;
- it is not described as a superiority claim either way;
- it changes neither the P1 framing of Q-A nor PE-A.

## 6. Limitations

- Three pairs cannot estimate training-seed variance of Δ with any precision.
- Both arms share one LR, chosen on a 3M-token sweep with seed 0.
- The scale is small: L = 4, d = 192, 30M tokens.
- Only terminal loss is compared.
- This design was written after the seed-1 outcome was known.

## 7. Compute

The estimate is about 3 hours per arm (pilot swiglu ran 874 steps in 84.6 min), so about 6–7 hours in total, run
in sequence. AC power is required at launch: it was on AC at 100% charge on 2026-12-10 when this was written.
