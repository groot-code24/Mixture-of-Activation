# Unresolved concerns after the planned revisions (Phase 8)

> Derived from the **simulated, internal** review (`simulated_reviews.md`), not from external peer review.

These concerns will remain open even after every planned text revision for v0.4 is made (`revision_checklist.md`).
Some need an experiment that has not been authorised. Some need a decision or approval from the researcher. The
rest are permanent features of the record and can only be disclosed.

## 1. Need a new experiment (future work; not authorised)

| # | Concern | IDs | What would resolve it |
|---|---|---|---|
| U1 | Findings may be properties of a 3.35M-parameter, briefly trained model | R1-M1 | the same protocol at one or more larger scales and longer training |
| U2 | The lexical share is not measured per layer. It is a lower bound (mean table; λ at the grid edge) | R1-M2, R1-M5, R2-M6 | per-layer token-table interventions; loss-fitted tables; λ grid extended below 1 |
| U3 | S2 and E3-swap may reflect a redundant activation dictionary | R1-M3 | a similarity analysis of dictionary members on calibration activations; a non-redundant dictionary |
| U4 | S2 compares non-optimised replacements | R1-M5 | fitted gain-only and composition-only replacements |
| U5 | Three MoA seeds and single-seed Q-B arms (except SwiGLU) cannot characterise training variance | R2-M1 | more training seeds |
| U6 | Calibration-fitting uncertainty is not propagated | R2-M5 | a nested bootstrap that refits the replacements |
| U7 | No end-to-end or cross-machine reproduction | R3-M2 | re-execution of at least one training run and one Q-A evaluation on a second machine |
| U8 | Training-time causal role of the gates | manuscript §15 item 11 | the preregistered H experiment, which addresses only recoverability, or training-from-scratch ablations |
| U9 | No out-of-distribution evaluation | manuscript §15 item 12 | a validated shift set |

## 2. Need the researcher's approval (class B: analysis of stored test outputs)

| # | Concern | IDs | Analysis |
|---|---|---|---|
| U10 | Windows nested in 60 articles; intervals may be too narrow | R2-M2 | article-cluster bootstrap of PE-A and S1–S3 |
| U11 | BH validity under arbitrary dependence | R2-m3 | Benjamini–Yekutieli recount of the stored p-values |

## 3. Need the researcher's decision (class D)

| # | Decision | IDs |
|---|---|---|
| U12 | Wording of the AI-assistance statement (a draft is in `response_to_reviewers.md`) | R3-M7 |
| U13 | Software licence for the repository | R3-M6 |
| U14 | How the unresolved dataset licence is handled in any release | R3-M6 |
| U15 | Whether and where to deposit checkpoints and per-token outputs. This needs separate authorisation, because it is publication | R3-M1 |
| U16 | Whether to append a disclosure entry to `prereg/deviations.md` for the article-header test-line reference and the Phase 7 byte-hashing | R3-M3 |
| U17 | Whether to report the post hoc seed-level t-intervals | R2-M1 |
| U18 | Final title | R1-m1 |

## 4. Permanent features of the record (disclosure only)

- `src/moa_causal/data/wikitext.py` was untracked when moa_s1–s3 were trained. Its identity rests on a hash in the
  message of commit `f8e52ca`.
- The base configuration keeps stale defaults (50M tokens, LR 0.004), which an erratum documents.
- D6: test evaluations were re-run for provenance reasons, contrary to the plan's run-once rule. The outputs were
  byte-identical.
- Test token ids were read before Gate B for data preparation and the overlap count. The article-header rule
  referenced one raw test line (to be disclosed in v0.4).
- Audit hashes are of CRLF working-tree bytes, so several differ from a fresh clone. This is documented in
  `reproducibility/07_hashes_and_line_endings.md`.
- The preregistered verdict rule compares the mean, not an interval bound, with SESOI (R2-M3). The SESOI is borrowed
  from a training-time quantity (R2-M4).
- The frequency quintiles are boundary-sensitive, and the `eos` stratum has 59 tokens (manuscript §11.5).

## 5. Limits of the review itself

- **U19.** This review was simulated by the AI assistant that helped produce the work, so it is not independent.
  Resolving this requires review by people outside the project. Contacting external researchers needs the
  researcher's separate authorisation.
- **U20.** Two references (RoFormer and RMSNorm, marked †) remain unverified against publisher records. A check on
  2026-12-11 failed for network reasons.
- **U21.** No new literature search was done for this review. Novelty rests on the project's non-systematic review
  (`research/literature_review.md`).
