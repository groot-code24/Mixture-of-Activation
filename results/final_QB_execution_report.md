# Q-B pilot: execution report

**Date:** 2026-12-10.

**Status:** Q-B training and evaluation complete and verified. The results are descriptive only (plan §1, §6). This
report states what was run and what was measured. It does not interpret Q-B beyond the plan's own pre-specified rules.

**Scope (plan §1):** "Do MoA, the static mixture (LA), a gain-only control, a composition-only control and SwiGLU
differ in terminal loss at matched data/steps? Single seed per arm on CPU: **descriptive only, no inferential
claim.**" Q-A and Q-B are never combined into one conclusion.

## 1. What was run

**Training:**
- Arms: `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1`. Seed 1, 30M tokens, 1,831 steps, LR 0.002. The architecture and
  optimiser match `moa_s1` except for the FFN type.
- Launcher: `scripts/qb_launch.py` at commit `8410bfe`, with a clean tracked tree at every gate.
- Ledger: L13 (launch) and L14 (completion).
- Learning rates follow plan §4:
  - the 3M-token sweep at seed 0 chose 0.002 for `moa`, `la` and `swiglu` (`results/lr_selection.json`);
  - `gain` and `comp` use the `moa` LR, by rule.

**Interruption:** a Windows critical-battery shutdown at 06:03:58 IST on 2026-12-10 killed `swiglu_s1` at step 1,068.
- It resumed from its step-957 checkpoint, at the same commit.
- All 111 recomputed steps (958–1,068) are bit-identical to the superseded records.
- Evidence: `results/qb/INCIDENT_20261210_battery_shutdown.md`.

**Postflight:** all four arms have no failures (`results/qb/provenance/<arm>.postflight.json`).

**Evaluation:**
- Command: `scripts/eval_qb.py --splits dev test`.
- Run at commit `ebc0050` with a clean tree, 2026-12-10 19:03–19:20 IST, 4 threads.
- Console log: `results/qb/eval_console/eval_qb_dev_test.log`.
- Outputs: `results/qb/pilot_losses.csv`, `pilot_losses.manifest.json` and `pilot_losses_arrays/`. The array hashes
  are in the manifest.
- The full arm set was evaluated; no `--partial-reason`.
- Frozen, tokenizer and split hashes were checked and recorded. Each arm's postflight record and `final.pt` hash were
  checked.
- **Reference:** `moa_s1` was **not** re-evaluated on test.
  - Its accepted Q-A `native_nll.npy` was reused.
  - On dev, the evaluator recomputed `moa_s1` and reproduced the accepted array bit for bit (max |Δ| = 0.0).
- **Intervals (D5):**
  - Primary: the window-cluster bootstrap 95% percentile interval (B = 10,000, seed 0).
  - Sensitivity: the token bootstrap (B = 10,000, seed 1).
  - No hypothesis test.

## 2. Results (descriptive; per-token mean NLL in nats; difference = arm − moa_s1)

**Test** (1,256 windows, 321,536 targets):

| arm | NLL | PPL | Δ vs moa_s1 | 95% window-cluster interval (primary) | 95% token interval (sensitivity) |
|---|---|---|---|---|---|
| moa_s1 (reference) | 4.10064 | 60.38 | — | — | — |
| la_s1 | 4.14057 | 62.84 | +0.03993 | [+0.03659, +0.04323] | [+0.03716, +0.04273] |
| swiglu_s1 | 4.02843 | 56.17 | −0.07221 | [−0.07835, −0.06613] | [−0.07579, −0.06865] |
| gain_s1 | 4.09931 | 60.30 | −0.00132 | [−0.00449, +0.00195] | [−0.00410, +0.00145] |
| comp_s1 | 4.10966 | 60.93 | +0.00903 | [+0.00608, +0.01207] | [+0.00631, +0.01176] |

**Dev** (1,099 windows, 281,344 targets):

| arm | NLL | Δ vs moa_s1 | 95% window-cluster interval (primary) | 95% token interval (sensitivity) |
|---|---|---|---|---|
| moa_s1 (reference) | 4.09341 | — | — | — |
| la_s1 | 4.13223 | +0.03882 | [+0.03533, +0.04231] | [+0.03591, +0.04170] |
| swiglu_s1 | 4.03787 | −0.05555 | [−0.06155, −0.04958] | [−0.05930, −0.05181] |
| gain_s1 | 4.08673 | −0.00668 | [−0.01012, −0.00330] | [−0.00963, −0.00376] |
| comp_s1 | 4.10027 | +0.00686 | [+0.00361, +0.01006] | [+0.00403, +0.00965] |

**What the intervals mean.** They cover **evaluation noise only**: the resampling of evaluation windows for these
fixed trained models. They say nothing about training variance. Each arm is one training seed, so a different seed
could reorder arms whose differences are small. No difference here is a statistical claim of superiority.

**Independent check.** The differences were recomputed from the saved arrays with separate code: all 8 means match
the CSV exactly. Window-cluster intervals recomputed with a different seed and B = 4,000 agree to within Monte Carlo
error. The CSV and array hashes match the manifest.

## 3. Pre-specified rule triggered: P1 (plan §8)

The plan's §8 fidelity check reads: "P1: does `moa` beat `swiglu` on dev/test at our scale (Q-B pilot)? If not, Q-A is
still reported but framed as 'dependence of a model that does not benefit'."

**Answer: no.** On both dev and test, `swiglu_s1` has lower loss than `moa_s1`:
- dev: −0.0556 nats;
- test: −0.0722 nats.

Both evaluation-noise intervals exclude zero on both splits.

This is one seed per arm and descriptive only. The plan, however, attaches a pre-specified consequence to this check:
**Q-A must be framed as the gate dependence of a model that does not benefit from its gates relative to SwiGLU at this
scale.** The Q-A confirmatory result (PE-A, SUPPORTED) is unchanged. P1 affects only how it is framed, not what was
found.

**Context, not evidence.** In the 3M-token LR sweep (seed 0, 128 dev windows), `moa` had the lowest dev loss of the
three swept architectures:
- moa 5.705;
- la 5.769;
- swiglu 5.896.

The ordering at 30M tokens differs. Nothing here identifies why, and no explanation is offered.

## 4. Other descriptive observations (no inferential claim)

- `la_s1` (static mixture) has higher loss than `moa_s1` on both splits (+0.039 / +0.040).
- `gain_s1` is close to `moa_s1`:
  - test: −0.0013, interval includes 0;
  - dev: −0.0067, interval excludes 0.
- `comp_s1` is slightly above `moa_s1` on both splits (+0.007 / +0.009).
- These are single-seed differences between trained models. They are not evidence about which gate component causes
  a training-time benefit. The study claims no training-time causal benefit, and Q-B cannot provide one.

## 5. Claims this report does not make

- It does not claim that MoA is superior to SwiGLU; the pilot points the other way, descriptively.
- It does not claim any efficiency result. Training wall times are incidental: the laptop was in use, and the runs were
  interrupted once.
- It does not claim generalisation beyond this corpus, scale and seed.
- It does not claim any training-time causal effect of gain or composition.
- It does not combine Q-A and Q-B into one conclusion (plan §1).

## 6. Hashes (on-disk bytes)

| item | SHA-256 |
|---|---|
| `results/qb/pilot_losses.csv` | `98e15afa689c74977899591ac7f2352ff997bad179e8e82d7ffa33311177eb80` |
| `results/qb/pilot_losses.manifest.json` | recorded in ledger L15 |
| arm `final.pt` files | in `results/qb/provenance/<arm>.postflight.json` and the evaluation manifest |
| frozen files after evaluation | `analysis_plan.md` `317bdbd9…`, `FROZEN.json` `b4769be3…`, `deviations.md` `40b32d2e…`, `aggregate_test/primary.json` `da02c6e5…`, moa_s1 test `native_nll.npy` `23f6dabf…` (unchanged) |

## 7. Addendum (2026-12-10, Phase 2 audit): disclosures omitted above

The Phase 2 audit (`results/final_independent_scientific_audit.md`) found that this report left out three items
required by the master prompt (§5.4: "deviations, and limitations") and by the disclosure matrix
(`results/stage7_deviation_disclosure_matrix.md`, P4). They are added here. Sections 1–6 are unchanged.

- **Prior exposure (P4).** Before any Q-B arm was trained, the researcher and the agent had seen two things:
  - the moa_s1 test NLL (Q-A, 2026-12-08);
  - the 3M-token LR-sweep dev losses (2026-12-05).

  Every Q-B setting was fixed beforehand and not changed afterwards: arms, seed, token budget, LR (sweep commit
  `2c3d62f`), and the queue (`configs/train/pilot_qb.queue`, hash-checked by the launcher). The only Q-B decision
  made after Q-A results were known is D5, the interval method. It changes no point estimate.
- **Deviations affecting Q-B:**
  - D5 (`prereg/deviations.md`): the window-cluster interval is primary and the token bootstrap is the
    sensitivity analysis;
  - the swiglu_s1 resume after the battery shutdown, which was verified bit-identical over 111 steps and so is an
    operational event, not a deviation.
- **Limitations:**
  - One training seed per arm, so between-seed variance is unknown. The 3M-token sweep ordering (moa best) differs
    from the 30M ordering (swiglu best), a reminder that orderings at this scale may not be stable.
  - Single corpus (WikiText-103), small models (about 3.3M parameters) and a 30M-token budget on CPU.
  - All arms share one LR (0.002), which the sweep selected for each swept arm; gain and comp inherit it by rule.
    Each arm's optimum at 30M tokens is unknown.
  - Q-B measures terminal loss only. It says nothing about why any arm is better, and nothing about Q-A's
    mechanism.
