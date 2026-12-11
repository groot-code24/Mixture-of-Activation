# Prioritised revision checklist (Phase 8)

> Derived from the **simulated, internal** review in `simulated_reviews.md`. It is not external peer review.
> Concern IDs and classes (A–D, N) are defined in `consolidated_report.md` §4.

**Status key:**
- **open:** not yet done.
- **awaiting decision:** needs the researcher's decision before anything can be done.
- **awaiting approval:** a class-B analysis of stored test outputs, which needs explicit approval.
- **future work:** needs a new experiment, which is not authorised.

> **Status after v0.4 (2026-12-11):** items 1–3 and 6–28 are done, and item 31 is done by the researcher's
> decision. Items 4, 5 and 32 have placeholders that await the authors. Items 29 and 30 were not approved and were
> not run. The status column below is the plan as written before v0.4; the item-by-item record is
> `paper/manuscript_v0.4_qc.md` §2.

No item changes an experimental result. Every manuscript change goes into one revision (v0.4), recorded in a new
Appendix F entry.

## Priority 1: required before any submission

| # | Action | Concern IDs | Class | Where | Status |
|---|---|---|---|---|---|
| 1 | Disclose that the article-header rule was written with reference to a raw test-split line. List the Phase 7 byte-hashing of the test-output arrays with the other test contacts | R3-M3 | A + D | §15 item 19, §16, Appendix A | open; deviation-log entry awaiting decision |
| 2 | Correct the §19 overstatements. Not every statistic was independently recomputed (D7 and routing descriptives were not). Dev per-token arrays have no per-file hash list | R3-M4 | A | §19 | open |
| 3 | Qualify "independent" as "independent implementations written by the authors" | R3-M5 | A | §1.3, §9, §14.2, §19, App. C | open |
| 4 | Add an AI-assistance statement | R3-M7 | D → A | new section before References | awaiting decision (wording) |
| 5 | Add a software licence. Record a decision on how the dataset licence is handled | R3-M6 | D | repository root; §19 | awaiting decision |
| 6 | State that fixing the gain is exactly a per-token rescaling of the FFN output. Describe S2 as dependence on per-token output scale | R1-M4 | A | §5.2, §10.2, §17 | open |
| 7 | State that S1's residual is an upper bound and its lexical share a lower bound (mean table; λ at grid edge). Say S2 compares two non-optimised replacements that perturb different properties | R1-M5, R2-M6 | A | §10.2 | open |
| 8 | Qualify "mostly lexical": the lexical share is dominated by layer 0, where the gates are close to a function of the token by construction | R1-M2 | A | abstract, §10.2, §11.5, §17, §18 | open |
| 9 | State that every interval is conditional on one trained model. Give the across-seed range equal prominence | R2-M1 | A | abstract, Table 1 caption, §10.1 | open |
| 10 | Fix the unsupported claims: §8 "is adapted", §17 general sentence, §10.1 convergence sentence, §10.2 "context information", abstract "what carries" | R1 §5, R2 §5, R2-m4, R2-m7, R1-m6 | A | as listed | open |
| 11 | Remove "MoA-Causal" from the title | R1-m1 | A | title | open (final wording is the researcher's) |

## Priority 2: should be done in v0.4

| # | Action | Concern IDs | Class | Where | Status |
|---|---|---|---|---|---|
| 12 | Give the number of test articles (60) and explain that windows are nested in articles and can straddle boundaries | R2-M2 | A | §9, §16 | open |
| 13 | Report each PE-A lower bound against SESOI. Note that the preregistered rule compares the mean, not a bound, with SESOI; the verdict itself is unchanged | R2-M3 | A | §10.1, §16 | open |
| 14 | Describe SESOI as a conventional threshold borrowed from a different quantity. De-emphasise "24×" in the abstract | R2-M4 | A | abstract, §9 | open |
| 15 | State that calibration-fitting uncertainty (E1d, E1e, E3 means) is not propagated into the intervals | R2-M5 | A | §9, §16 | open |
| 16 | Discuss dictionary redundancy as an alternative explanation for S2 and E3-swap | R1-M3, R1-m4 | A | §11.3, §16 | open |
| 17 | Make the dependence-without-benefit argument explicit: seed-1 PE-A 0.168 vs `la` − `moa` 0.040. Label it single-seed and descriptive, and note that the two quantities differ in kind | R1-M6 | A | §17 | open |
| 18 | Add to §19: the fresh-clone results, compute time, untested cross-platform bit-identity, and the destructive validation mode | R3-M2, R3-m3, R3-m4, R3-m5 | A | §19 | open |
| 19 | Say which line-ending form each quoted hash is. Add the current deviation-log hash | R3-m1, R3-m2 | A | Appendix D | open |
| 20 | Name the findings most at risk from small scale (lexical share, layer-0 concentration) | R1-M1 | A | §15 item 1 | open |

## Priority 3: could be done in v0.4

| # | Action | Concern IDs | Class | Status |
|---|---|---|---|---|
| 21 | Q-B is token-matched, not FLOP-matched | R1-m2 | A | open |
| 22 | Appendix summarising reimplementation decisions R1–R7; v3 not compared | R1-m3 | A | open |
| 23 | Relate the gain finding to GLU gating, using existing references only; label any explanation of Q-B speculative | R1-m5 | A | open |
| 24 | Holm across seeds is conservative under an intersection–union rule | R2-m1 | A | open |
| 25 | Floor p-values make BH orderings among them uninformative | R2-m2 | A | open |
| 26 | H-A2 had no numeric threshold for "most" | R2-m5 | A | open |
| 27 | The D1 mask uses all 132M train tokens; each model saw 30M, so the mask is conservative | R2-m6 | A | open |
| 28 | d_z depends on window length; descriptive only | R2-m8 | A | open |

## Optional analyses: need approval or a decision

| # | Analysis | Concern IDs | Class | Status |
|---|---|---|---|---|
| 29 | Article-cluster bootstrap of PE-A and S1–S3, from the stored test outputs, labelled post hoc | R2-M2 | B | awaiting approval |
| 30 | Benjamini–Yekutieli recount of the 630 stored exploratory p-values | R2-m3 | B | awaiting approval |
| 31 | Report the seed-level t-interval computed from the published seed means (PE-A [0.078, 0.201]; D7 Δ [−0.0888, −0.0644]), labelled post hoc | R2-M1 | D | awaiting decision |

## Before any release (outside the manuscript)

| # | Action | Concern IDs | Class | Status |
|---|---|---|---|---|
| 32 | Deposit the checkpoints and per-token outputs in an archival repository with a persistent identifier, or state why not | R3-M1 | D | awaiting decision; needs separate authorisation (publication) and a licence decision |

## Future work: not authorised, not to be done in this project phase

- Per-layer token tables, loss-fitted lexical tables, fitted gain and composition replacements, and a wider λ grid
  (R1-M2, R1-M5, R2-M6).
- A similarity analysis of the activation dictionary, and a non-redundant dictionary (R1-M3).
- Larger scale and longer training (R1-M1).
- More training seeds for the Q-B arms (R2-M1).
- A nested bootstrap that refits the replacements, to propagate calibration-fitting uncertainty (R2-M5).
- Independent re-execution on a second machine (R3-M2).
- The preregistered H (frozen-gate fine-tuning) and OOD analyses (already listed in the manuscript).
