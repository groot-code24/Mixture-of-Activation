# D5 proposal (DRAFT, not adopted): interval method for PE-B (Q-B pilot)

- **Status:** a proposal for the researcher's decision (R3). Nothing is final. `prereg/deviations.md` has not been
  changed. If the proposal is approved, the entry in §7 is appended verbatim, before any Q-B arm is evaluated.
- **Date:** 2026-12-09.
- **HEAD at drafting:** `08584b6`.

## 1. The discrepancy

| Source | Text |
|---|---|
| Plan §6, lines 101–103 (frozen, `317bdbd9…`) | "**PE-B (Q-B pilot):** final test loss differences between arms, single seed: reported with token-bootstrap CIs that capture evaluation noise only; explicitly *not* evidence about training variance. No hypothesis test is declared for Q-B." |
| Plan §6, lines 82–83 (general statistics) | "Within a model: window-cluster bootstrap (B = 10,000, percentile 95% CI)…" The same unit appears in `src/moa_causal/statistics/inference.py`: "Unit of resampling within a trained model = evaluation window" |
| `scripts/eval_qb.py` before revision (`3e5cbc3f…`, committed in `2c3d62f`) | used `paired_summary`, a window-cluster bootstrap |

The plan's general rule (lines 82–83) is a window-cluster bootstrap within a model. Its PE-B sentence names a token
bootstrap. The two statements conflict for PE-B. The code written before any Q-B arm existed followed the general
rule.

## 2. The two methods

- **Token bootstrap:**
  - Resamples the 321,536 scored test tokens (281,344 on dev) independently with replacement.
  - It treats every token as an independent observation.
- **Window-cluster bootstrap:**
  - Resamples the 1,256 test windows (1,099 on dev) of 256 tokens with replacement.
  - Each resampled window brings all of its tokens.
  - The statistic is the same ratio estimator: the sum of per-token differences over the number of tokens.

The point estimate is identical under both methods: the mean per-token loss difference, arm − moa_s1. Only the
interval changes.

## 3. Why tokens within a window are not independent

The tokens in one window share:
- an article, so the same topic, vocabulary and named entities;
- a context prefix, because every prediction in the window conditions on the same earlier tokens;
- local difficulty, such as tables, lists or rare-word passages.

A model that is better or worse on a kind of text is better or worse on most tokens of a window of that text. Per-
token loss differences are therefore positively correlated within windows. A token bootstrap ignores that
correlation, so its intervals are too narrow.

## 4. Size of the effect on this corpus (dev illustration)

The script `results/phase7_qb_prep/d5_dev_illustration.py` (log `d5_dev_illustration.log`) uses existing dev
per-token differences (Q-A E1d `dnll`), with B = 2,000. It uses dev only, and these numbers are not Q-B results.

| Run | Window-cluster CI width | Token-bootstrap CI width | Ratio | Approx. within-window correlation |
|---|---|---|---|---|
| moa_s1 | 0.00581 | 0.00456 | 1.28 | 0.0026 |
| moa_s2 | 0.00470 | 0.00401 | 1.17 | 0.0017 |
| moa_s3 | 0.00494 | 0.00388 | 1.27 | 0.0027 |

A within-window correlation of about 0.002–0.003 looks negligible. Over 256 tokens it gives a design effect of
about 1 + 255 × 0.0025 ≈ 1.6 in variance, or about 1.27 in width. On this corpus, token-bootstrap intervals are
therefore about 15–25% too narrow. The size for Q-B arm differences is unknown until they exist; this only shows
the direction and rough scale.

## 5. Consequences

- **Point estimates and P1:** unchanged. P1 asks whether moa beats swiglu on dev and test; it compares point
  estimates and does not depend on the interval.
- **Interval width:** only width changes. A token-bootstrap interval could look as if it excludes 0 when a correctly
  clustered interval does not. Because PE-B declares no test, this matters for how the reader judges evaluation
  noise, not for any decision.
- **What neither interval captures:** variation between training seeds. With one seed per arm, the difference
  between arms may be dominated by seed variance. For comparison, PE-A varies from 0.122 to 0.168 across the three
  MoA seeds. The Q-B report must say this regardless of which interval is chosen.

## 6. Recommendation

1. **Primary: the window-cluster bootstrap.** B = 10,000, percentile 95%, seed 0, the same estimator as every Q-A
   quantity. It respects the dependence structure and keeps one unit of analysis across the study.
2. **Sensitivity: the token bootstrap.** B = 10,000, percentile 95%, seed 1, reported in full in its own column as the
   method the plan's text names.
3. **Disclosure:**
   - This is decided after the Q-A test results were seen and before any Q-B arm was trained or evaluated.
   - Neither interval is a test.
   - Both describe evaluation noise only.

The revised `scripts/eval_qb.py` already computes both intervals in separate columns and does not label either one
primary. Adopting D5 therefore needs no further code change; the decision is applied in the Q-B report.

**Alternative:** keep the plan's token bootstrap as primary and report the window-cluster interval as sensitivity.
This follows the plan's literal text. Its intervals are known to be too narrow (§4).

## 7. Proposed `deviations.md` entry (to be appended only after approval)

```
## D5 — <date of approval> — PE-B interval method (Q-B pilot)
* What: PE-B intervals are window-cluster bootstrap 95% percentile intervals (B = 10,000, seed 0), the
  resampling unit used for every Q-A quantity. Token-bootstrap intervals (B = 10,000, seed 1), the method
  named in §6, are reported alongside as a sensitivity analysis. Point estimates are unchanged.
* Why: §6 sets the window-cluster bootstrap as the within-model method (lines 82–83) but names a
  token bootstrap in the PE-B sentence (lines 101–103); the two conflict for PE-B. Tokens within a
  256-token window share article and context, so per-token loss differences are
  correlated within windows; a token bootstrap treats them as independent and gives intervals that are too
  narrow (dev illustration: about 15–25% narrower; results/D5_proposal_PE-B_intervals_DRAFT.md §4).
  `scripts/eval_qb.py` as committed before Q-B already used the window-cluster method.
* When: decided after the Q-A test results were known and before any Q-B arm was trained or evaluated.
* Approval: researcher, <date>.
* Affects: PE-B interval presentation only. No hypothesis test is declared for Q-B; no Q-A result changes.
```
