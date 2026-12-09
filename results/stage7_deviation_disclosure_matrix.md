# Stage 7 / Phase 0: deviation and disclosure matrix

- **Date:** 2026-12-09.
- **HEAD:** `11ba4c7`.
- **Status of this document:** a new, versioned summary. It does not modify `prereg/deviations.md`, which holds
  D1–D4, and it adds no deviation. Rows marked PROPOSED need the researcher's decision before they go into
  `deviations.md`.

## Column meanings

- **Type:**
  - REG: registered deviation in `deviations.md`.
  - DISC: disclosure of a limitation or a reading of the plan, not a deviation.
  - IMPL: an implementation choice the plan does not specify.
  - PEND: a pending decision.
  - REC: a correction to an earlier record.
- **Confirmatory impact:** whether PE-A or S1–S3 could change.
- **Manuscript:** where the item must appear.

## 1. Registered deviations

| ID | Item | Decided | Confirmatory impact | Evidence | Manuscript |
|---|---|---|---|---|---|
| D1 | Contamination-robustness analysis: exclude targets whose 13-gram ending at the target occurs in train. Exploratory | 2026-12-05, before test | none; adds a table | `deviations.md`; Stage 3 report: 22,102 of 321,536 targets (6.8739%) excluded, clean PE-A CIs all above SESOI, clean-minus-all CIs all contain 0 | Methods, Robustness |
| D2 | E2 permutation seeds averaged at window level (5 seeds; 3 for single-layer) | Gate A, 2026-12-06, before test | S3 definition fixed before test; PE-A unaffected | `deviations.md` | Methods, Deviations table |
| D3 | E4 total-vs-direct contrasts and layer-heterogeneity Wald test operationalised; "direct" means downstream gates clamped, which is not a mediation effect | Gate A | none (exploratory) | `deviations.md` | Methods, interpretation limit |
| D4 | One global exploratory BH family (630 tests = 420 Q-A + 210 E5) | Gate A | none (exploratory q-values only) | `deviations.md`; `exploratory_family.json` | Methods, Statistics |

## 2. Confirmatory-adjacent disclosures

| # | Type | Item | Confirmatory impact | Evidence | Required wording or action |
|---|---|---|---|---|---|
| X1 | DISC | E1d convergence: the fitted constants are not proven optimal. G = 0.00110 / 0.00107 / 0.00086 met the pre-specified criterion G < 0.005, but G is a lower bound because the fitting curve was still falling at step 400 | PE-A is relative to the preregistered fitting procedure, not to optimal constants; biased upward by about 0.001 nats/token or more | `results/gate_b_status.md` items 3 and 5; `results/convergence_audit/` | "relative to constants fitted by the preregistered E1d procedure" |
| X2 | DISC | p-value floor: every seed's sign-flip p equals 1/10,001; Holm gives 3/10,001 | none | `primary.json` | Report as such (audit F2); do not write "p < 1e-4" for Holm values |
| X3 | DISC | `strongly_supported: true` in `primary.json` is not a preregistered label | none | `primary.json` | Never report it; the verdict is "Supported" |
| X4 | DISC, PROPOSED D-entry | Provenance reruns, not crashes: s2 dev (2026-12-07) and s2/s3 test (2026-12-09) reran because result files were accidentally staged in VS Code, which marked the runs git-dirty. Originals archived; all 104 `.npz`, `native_nll.npy` and `native_gates_fp16.pt` byte-identical; sidecars differ only in `prov_id`. Plan §10: "reruns only for crashes, logged" | none: identical data | ledger L4; `results/phase6_resume_integrity_audit.md`; audit §4 | Disclose in the Reproducibility statement; researcher decides on a D-entry (R6) |
| X5 | DISC | `src/moa_causal/data/wikitext.py` was untracked when moa s1–s3 were trained. Identity (`744909ad…`) rests on the commit-message record in `f8e52ca` | none expected | `results/final_source_of_truth_audit.md` item 3 | Reproducibility statement |
| X6 | REC | `final_pretest_audit.md` says D1 removes "4.76% of dev windows"; it is target positions (13-grams), and windows are not removed | none | Stage 3 report; ledger L8 | Correct in new documents; the historical file stays unedited |
| X7 | REC | Log checksum files carry path labels the reruns later rewrote; the archived copies verify | none | audit F1 | Reproducibility README note |
| X8 | DISC | moa_s1 was the only seed that was never rerun; its single test run was clean | none | test manifest `git.dirty: False` | — |
| X9 | DISC | Test token ids (not model outputs) were read before evaluation, for data preparation and the D1 13-gram overlap count | none: no model was evaluated on test before Gate B | `results/gate_b_status.md` | Data section |

## 3. Exploratory analyses: implementation choices and fragility (from the Stage 2 audit)

| # | Type | Item | Impact | Evidence |
|---|---|---|---|---|
| E1 | IMPL | Frequency-quintile boundary rule: the frozen code uses cumulative mass up to and including the token. An alternative reasonable reading moves 4 tokens (ids 306, 376, 632, 3157) and changes 8 of 75 E5 coefficients: 3 change sign and 7 change significance, with overlap | exploratory E5 only | `results/final_test_statistical_audit.md` |
| E2 | DISC | eos category has 59 tokens: unreliable | E5 only | Stage 2 audit |
| E3 | IMPL | E5 categories with fewer than 50 tokens are excluded (rule not in the plan) | E5 only | Stage 2 audit |
| E4 | IMPL | E5 p-values use a normal approximation | E5 only | Stage 2 audit |
| E5 | IMPL | Position dummies are dropped for the position categories | E5 only | Stage 2 audit |
| E6 | IMPL | Log-frequency uses add-one smoothing | E5 only | Stage 2 audit |
| E7 | DISC | BH family: 551 of 630 discoveries from frozen p-values, 550 from independently recomputed ones. The difference is `moa_s1 E3dose_L1_k5_d+0.1` (p 0.0426 vs 0.0449); six frozen discoveries have q between 0.040 and 0.050 | exploratory only | Stage 2 audit |
| E8 | DISC | Layer-heterogeneity Wald statistics vary by up to 4.4% between bootstrap implementations | exploratory only | Stage 2 audit |
| E9 | DISC | N1: on `cal[:256]`, moa_s3 layer 2's per-layer E1d constant was 4.8e-6 nats worse than the layer mean. On the larger set S (1,209 windows) it is better (−6.29e-5). The check itself still reads failed | exploratory `E4_L2_*_E1d` rows only | `results/final_pretest_audit.md` §6 |
| E10 | DISC | D1 secondary quantities fall 1–2% on clean tokens: descriptive | exploratory | Stage 3 report |

## 4. Pending (before Q-B or any new analysis)

| # | Type | Item | Decision |
|---|---|---|---|
| P1 | PEND, PROPOSED D5 | PE-B "token-bootstrap CIs" vs the window-cluster method in `eval_qb.py`. The Phase 1 D5 proposal will recommend window-cluster primary and token bootstrap as sensitivity, disclosed as a clarification made after Q-A | R3 |
| P2 | PEND | `eval_qb.py` safeguards and the source of the moa_s1 reference (reuse the accepted arrays or recompute) | R5 |
| P3 | PEND | Training provenance wrapper (master prompt §2.4 fields) | R4 |
| P4 | DISC | Q-B prior exposure: moa_s1 test NLL and the 3M-token sweep dev losses were seen before Q-B; Q-B settings were fixed earlier, in `2c3d62f` | disclose in the Q-B report |
| P5 | PEND | Stale documents: R7 says 50M tokens; `base.yaml` defaults to 50M and LR 0.004, which the queue overrides | R9 (optional) |
| P6 | DISC | H, OOD and the efficiency benchmark were not performed. Any protocol written now is post hoc, because Q-A test results are known | Phase 3 memo |
| P7 | DISC | The "fused kernel 2.8×" figure and the 78 s evaluation cost are unverified; existing throughput numbers are uncontrolled | must not appear as evidence |

## 5. Items not found

No undocumented change to a confirmatory definition, statistical procedure, SESOI, unit of analysis or decision
rule was found. The analysis unit for PE-A and S1–S3 is the evaluation window, as frozen: 1,256 windows and 321,536
targets for each seed.
