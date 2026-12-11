# Response to the simulated reviewers (Phase 8)

> **This responds to a simulated, internal review, not to external peer review** (see `simulated_reviews.md`).
> It sets out what the next manuscript revision (v0.4) will change, what needs the researcher's decision or approval,
> and what is left to future work.
>
> **No experimental result, statistic or verdict is changed in response to the reviewers.** Every planned change is a
> change of wording, scope or disclosure, made with numbers already in the verified result files.
>
> **Status on 2026-12-11 (updated after v0.4):** the changes marked "Planned" below were made in manuscript v0.4
> (Appendix F of `paper/manuscript.md`; QC in `paper/manuscript_v0.4_qc.md`; ledger L29). Decisions taken: the
> proposed title, the seed-level t-intervals (labelled post hoc) and disclosure of the header rule in the manuscript
> only. Still open: the authors' sentence in the AI-assistance statement (§20), the software licence and artifact
> availability (placeholders in §19). The two class-B analyses were not approved and were not run.

## Reviewer 1: machine-learning methodology

**R1-M1 (scale).** Agreed. We cannot test scale in this project.
- *Planned:* §15 item 1 will name the findings most exposed to the small-scale regime: the lexical share and the
  layer-0 concentration. It will say that the direction of any change with scale is unknown.
- Larger models are future work.

**R1-M2 (layer-0 lexicality is near-structural).** Agreed.
- *Planned:*
  - §11.5 will explain that, in a pre-norm decoder with rotary embeddings, the layer-0 FFN input is the token
    embedding plus one attention update.
  - The abstract, §10.2, §17 and §18 will say that the lexical share is dominated by layer 0.
- A per-layer token-table intervention would need new test evaluations. It is future work.

**R1-M3 (redundant dictionary).** Agreed that this is a plausible alternative explanation for S2 and E3-swap, and
that the manuscript does not consider it.
- *Planned:* a paragraph in §16 (construct validity) and a sentence in §11.3.
- A similarity analysis of the dictionary members would need new computation with the checkpoints. It is future
  work unless the researcher authorises it.

**R1-M4 (gain = per-token output rescaling).** Agreed. The identity follows directly from §5.2: with g = s·p and
linear W₃, the FFN output is s_ρ·s_π·W₃[(Σₖ pₖ φₖ(y)) ⊙ (Σₖ p′ₖ φₖ(z))].
- *Planned:*
  - state the identity in §5.2;
  - describe S2 in §10.2 and §17 as dependence on a per-token scale of the FFN output;
  - remove wording that attributes S2 to "activation selection".
- The `gain` arm comparison (Δ −0.0013 on test) will be cited as consistent with this, single-seed and descriptive.

**R1-M5 (replacements of unequal quality).** Agreed.
- *Planned:* §10.2 will state that:
  - the token table is a smoothed calibration mean, with λ at the edge of its grid (R2-M6), so the S1 residual is
    an upper bound on non-lexical dependence and the 87–90% lexical share a lower bound;
  - S2 compares two mean replacements, one changing the scale and one the mixture, which perturb the network
    differently.
- Fitted replacements are future work.

**R1-M6 (why the question matters).** Agreed.
- *Planned:* a paragraph in §17 using two values already in the paper:
  - seed-1 PE-A, 0.168 (Table 1);
  - the seed-1 `la` − `moa` test difference, +0.040 (Table 5).
- It will say that the two quantities differ in kind (an inference-time intervention versus a training-time
  comparison), that they are single-seed, and that the comparison is descriptive.

**R1-m1 (title).** Agreed.
- *Proposed title:* "Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time
  Intervention Analysis".
- The final title is the researcher's choice.

**R1-m2 (FLOPs).** Agreed. *Planned:* one sentence in §12.1 saying that the comparison is matched on tokens and
steps, not compute.

**R1-m3 (R1–R7).** Agreed.
- *Planned:* a new appendix summarising decisions R1–R7 from `docs/architecture/reimplementation_decisions.md`.
- It will state that the source paper's v3 was not compared with the reimplementation.
- R7 in that file still records 50M tokens. The appendix will note the erratum, and the file itself will not be
  edited.

**R1-m4 (E3-swap).** Agreed. *Planned:* one sentence in §11.3.

**R1-m5 (GLU).** Partly agreed.
- *Planned:* one sentence relating the gain result to GLU gating, citing only references already in the paper.
- No explanation of the Q-B ordering will be offered except as an explicitly labelled speculation.

**R1-m6 ("what carries").** Agreed. *Planned:* reword the abstract question.

## Reviewer 2: statistics and causal inference

**R2-M1 (conditional intervals; seed spread).** Agreed.
- *Planned:* the abstract, the Table 1 caption and §10.1 will say that each interval is conditional on one trained
  model and on the fitted replacements, and will give the across-seed range next to it.
- **Awaiting decision:** whether to add the post hoc seed-level t-intervals, computed from the published seed means
  only:
  - PE-A: mean 0.140, [0.078, 0.201];
  - D7 Δ: mean −0.0766, [−0.0888, −0.0644].
- We lean towards including them in §10.1 and §13, labelled post hoc and crude (n = 3), because they show the
  conclusion survives a much more conservative view of the uncertainty. They are not preregistered.

**R2-M2 (article nesting).** Agreed.
- *Planned:* §9 and §16 will give the 60 test articles and explain that windows can straddle article boundaries.
- **Awaiting approval:** an article-cluster bootstrap of PE-A and S1–S3 from the stored test outputs.
  - It evaluates no model, but it is a new analysis touching the test split.
  - If approved, it will be reported in §14.2 as a post hoc sensitivity analysis, whatever the outcome.
  - If not approved, the limitation stands as text.

**R2-M3 (verdict rule).** Agreed.
- *Planned:* §10.1 will report each lower bound against SESOI. The smallest is 0.11983, about 24 times SESOI.
- §16 will say that the preregistered rule compares the mean rather than a bound. The verdict stays as
  preregistered.

**R2-M4 (SESOI).** Agreed. *Planned:*
- §9 will describe SESOI as a conventional threshold, half the source paper's smallest reported training-time
  improvement, applied here to a different quantity;
- the abstract will drop the "24 times" phrasing in favour of the interval.

**R2-M5 (fitting uncertainty).** Agreed. *Planned:* one sentence each in §9 and §16. A nested bootstrap that refits
the replacements is future work.

**R2-M6 (λ at the grid edge).** Agreed. *Planned:* one sentence in §10.2. Extending the grid would need new
evaluations, so it is future work.

**R2-m1 (Holm and the intersection–union rule).** Agreed. *Planned:* one sentence in §9. The frozen plan is not
changed.

**R2-m2 (floor and ties).** Agreed. *Planned:* one sentence at the start of §11.

**R2-m3 (BH under dependence).**
- **Awaiting approval:** a Benjamini–Yekutieli recount of the stored exploratory p-values.
- If it is not approved, §16 will state that BH assumes positive dependence.

**R2-m4 (convergence sentence).** Agreed. *Planned:* the reviewer's wording.

**R2-m5 (H-A2 threshold).** Agreed. *Planned:* one sentence in §10.2.

**R2-m6 (D1 mask).** Agreed.
- Checked: both the pipeline mask and the independent mask use the full train split
  (`results/phase6_stage3/stage3_d1_verify.py` reads `train.u16`).
- *Planned:* one sentence in §14.1.

**R2-m7 (S3 wording).** Agreed. *Planned:* "dependence beyond token identity" replaces "context information" in the
abstract, §10.2 and §17.

**R2-m8 (d_z).** Agreed. *Planned:* one clause in §9.

## Reviewer 3: reproducibility and empirical rigour

**R3-M1 (artifacts not available).** Agreed that this is the largest practical obstacle to checking the work.
- Depositing artifacts is a form of publication, which needs the researcher's separate authorisation. It also
  depends on the licence question (R3-M6). Neither can be done in this phase.
- *Planned:* §19 will state how the artifacts can be obtained, as the researcher decides. **Awaiting decision.**

**R3-M2 (no re-execution; fresh-clone results).** Agreed.
- *Planned:* §19 will summarise the Phase 7 fresh-clone results:
  - 100 of 101 tests pass, and the single failure is a line-ending hash check;
  - figures and tables regenerate identically;
  - 80/80 manuscript numbers match;
  - there are no unexplained hash mismatches.
- Re-execution on a second machine is future work.

**R3-M3 (undisclosed test contact).** Agreed.
- *Planned:* §15 item 19, §16 and the Appendix A disclosure list will add:
  - (a) the article-header rule in `src/moa_causal/data/wikitext.py` was written with reference to one raw test-split
    line, during data preparation, before the plan freeze and before any model existed. It affects article
    boundaries only.
  - (b) during Phase 7, the bytes of the 1,008 stored test-output arrays were hashed once. No values were read and
    every hash matched (ledger L27).
- **Awaiting decision:** whether to append an entry to `prereg/deviations.md`. Our recommendation is not to: neither
  event departs from the frozen plan, and (a) predates it. The manuscript and the ledger are the disclosure record.
  The researcher may prefer an entry for completeness.

**R3-M4 (§19 overstatements).** Agreed. *Planned:*
- (a) §19 will match §9: the statistics listed there were recomputed, and the D7 comparison and the routing
  descriptives were not.
- (b) "Their hashes are recorded" will say that checkpoints and test per-token arrays have recorded hashes, and that
  dev per-token arrays have only provenance ids and one bit-for-bit rerun comparison.

**R3-M5 ("independent").** Agreed. *Planned:* "independent implementations written by the authors" in §1.3, §9,
§14.2, §19 and Appendix C.

**R3-M6 (licences).** **Awaiting decision.**
- (a) **Software licence.** Choosing one (for example MIT, Apache-2.0 or BSD-3-Clause) is the researcher's decision.
- (b) **Dataset licence.** It stays disclosed as unresolved. A legal reading is outside this project's scope.

**R3-M7 (AI assistance).** Agreed that a statement is required. **Awaiting the researcher's wording.**
- A draft for the researcher to edit follows. The bracketed parts must be filled in by the researcher, not by the
  assistant:

> *AI assistance.* An AI coding assistant (Claude, Anthropic) was used throughout this project under the authors'
> direction. It implemented and tested code, ran the training and evaluation jobs, recomputed the statistics,
> generated figures and tables, and drafted and revised text, including this manuscript and an internal simulated
> review used during revision. [State which parts the authors carried out or decided themselves, for example the
> research questions, the preregistered plan and the approval of each recorded decision.] The authors take
> responsibility for the content. Statements in this paper about independent verification refer to separate
> implementations written within the project, not to review by an independent party.

**R3-m1 (hash forms).** Agreed. *Planned:* Appendix D will say that quoted hashes are of the original working-tree
bytes and will point to `reproducibility/07_hashes_and_line_endings.md`.

**R3-m2 (deviation-log hash).** Agreed. *Planned:* Appendix D will give the hash current at submission.

**R3-m3, R3-m4, R3-m5 (destructive mode, compute time, platform).** Agreed. *Planned:* one line each in §19.

**R3-m6 (hard-coded paths).** No change. §19 already lists them, and `reproducibility/` documents a workaround.

**R3-m7 (moved archive).** No change unless the archive is released.

**R3-m8.** Thank you.

## What will not change

- **Results.** No experimental result, interval, p-value or verdict.
- **Frozen files.** `prereg/analysis_plan.md` and `prereg/FROZEN.json`.
- **Deviation log.** No existing entry in `prereg/deviations.md`. Any new entry is appended, and only on the
  researcher's decision.
- **The SESOI and the verdict rule.** They are preregistered. Their weaknesses are disclosed, not repaired after the
  fact.
