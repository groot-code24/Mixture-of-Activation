# Simulated peer review of the MoA-Causal manuscript (Phase 8)

> **This is a simulated internal review, not external peer review.** It was written on 2026-12-11 by the same AI
> assistant that helped run the analyses and draft the manuscript, writing from three reviewer perspectives in turn.
> These "reviewers" are not independent of the work: they share its authors' information and probably its blind
> spots. They cannot stand in for review by people outside the project, and nothing here should be described as
> external or independent review.
>
> Every factual statement about the manuscript or the repository was checked against the files at commit `d3c44df`.
> The reviewers' judgements and recommendations are opinions.

**Reviewed:** `paper/manuscript.md`, draft v0.3.1, together with the repository at commit `d3c44df`, including
`prereg/`, `results/`, `paper/figures/`, `paper/tables/` and `reproducibility/`.

**Concern identifiers:** R*n*-M*k* is a major concern and R*n*-m*k* a minor one. `consolidated_report.md` classifies
every concern, and `response_to_reviewers.md` answers each one.

---

## Reviewer 1: machine-learning methodology

### 1. Summary

The paper reimplements bi-MoA, a transformer feed-forward network with per-token sigmoid gates over six activation
functions. It trains three 3.35M-parameter models on 30M tokens of WikiText-103 and asks, under a preregistered plan,
how much the trained models depend on the token-adaptivity of their gates at inference time.
- **Primary result.** Replacing the gates with constants fitted on calibration data raises test NLL by 0.12–0.17
  nats/token.
- **Secondary results.**
  - A token-identity gate table recovers 87–90% of that gap.
  - Token-matched shuffling costs about 0.03 nats.
  - Fixing the per-token gain costs far more than fixing the per-token composition.
  - The dependence is concentrated in layer 0.
- **Pilot.** A single-seed comparison, extended post hoc to three SwiGLU seeds, finds that SwiGLU reaches lower test
  loss than MoA at this scale.

### 2. Main contribution assessment

The contribution is a careful characterisation, not a new method.
- **Main idea.** It applies optimal ablation (Li & Janson, 2024) to activation-mixing gates. The manuscript states
  this.
- **Additions.** A gain/composition decomposition and a lexical-versus-contextual analysis by intervention. Both are
  sensible and clearly defined.
- **Strongest part.** The experimental discipline: a frozen plan, fitted rather than mean replacements, explicit
  separation of dependence from benefit, and full disclosure.

The scientific significance is limited:
- The study is about one reimplemented architecture, at a scale about 36 times below the smallest model in the
  source paper.
- At this scale the architecture is not competitive with the standard baseline.
- Several headline patterns may follow from the architecture's structure rather than from what the gates learn (M3,
  M4 below).

As a methodological template and a cautionary example that dependence is not benefit, the work is useful. As
evidence about how MoA behaves in the regime where it is claimed to help, it is weak.

### 3. Major concerns

**R1-M1. Scale and training regime.**
- The models have 3.35M parameters and are trained on about 9 tokens per parameter, reaching a native test NLL of
  about 4.1 nats/token.
- Small, briefly trained language models rely heavily on lexical statistics. The lexical dominance (S1) and the
  layer-0 concentration (E4) could therefore be properties of this regime rather than of MoA gating.
- Nothing in the paper shows how dependence changes with model size or training length.
- The limitations section says patterns "may differ at scale". That is true, but it does not tell the reader which
  findings are most at risk.

**R1-M2. Lexical gates in layer 0 are close to structural.**
- In a pre-norm decoder with rotary position embeddings, nothing in the residual stream encodes absolute position.
  The layer-0 FFN input is therefore the token embedding plus a single attention update, and the layer-0 gates are
  computed from that input.
- Gates that are largely a function of the input token are expected there by construction. The routing descriptives
  confirm it: the token table explains 97–98% of layer-0 gate variance.
- Layer 0 also carries most of the dependence. For E1d its single-layer effect is 2.4–5 times that of the next
  layer, and it is the largest layer in all 30 E4 contrasts.
- So the headline "mostly lexical" (87–90%) is dominated by the layer where lexicality is nearly built in. The
  deeper layers, where the question is more interesting, are less lexical (55–87% of gate variance), but their
  lexical share of the *loss* dependence is not measured: E1e was run on all layers jointly only.
- The paper should say this and qualify "mostly lexical" accordingly.

**R1-M3. The activation dictionary is redundant, which confounds H-A3.**
- Four of the six dictionary functions (exact GELU, SiLU, ReLU and LeakyReLU with slope 0.01) nearly coincide for
  positive inputs. ReLU and LeakyReLU(0.01) are almost collinear everywhere.
- With such a dictionary, the composition can vary between tokens with little functional consequence. Fixing it at
  its mean would then be cheap for reasons that have nothing to do with how token-adaptive activation selection
  works in general.
- High composition entropy (0.79–0.90 of the maximum in every layer) fits this reading.
- S2 (gain ≫ composition) may therefore be partly a property of this dictionary. The paper should discuss this
  alternative explanation. A similarity analysis of the dictionary members on real pre-activation distributions
  would help decide it.

**R1-M4. Fixing the gain is exactly a per-token rescaling of the FFN output.**
- From §5.2, each branch's mixture is Σₖ gₖ φₖ(·) = s · Σₖ pₖ φₖ(·), and W₃ is linear. The FFN output is therefore
  s_ρ · s_π · W₃[(Σₖ pₖ φₖ(y)) ⊙ (Σₖ p′ₖ φₖ(z))], where p and p′ are the compositions of the two branches.
- E3-gain, which keeps p and p′ and replaces s_ρ and s_π by calibration means, changes each token's FFN output by a
  single scalar factor and nothing else.
- So S2 shows that the models depend on a token-specific scale on the FFN output. Many mechanisms could supply such a
  scale, so the result says little about *activation routing* as such.
- The authors' own Q-B `gain` arm, a static composition times a per-token gain, matched MoA on test (Δ −0.0013,
  interval includes 0). That agrees with this reading.
- The paper should state the identity, describe S2 as dependence on per-token output scaling, and reconsider
  phrases that attribute the effect to "activation selection".

**R1-M5. The replacements are not comparable to each other.**
- E1d is optimised for loss. E1e, E3-gain and E3-comp are calibration means. Comparisons across them mix *what* is
  replaced with *how well* it is replaced:
  - **S1.** A smoothed mean table is not the best lexical replacement, so the 0.016-nat residual is an upper bound on
    the non-lexical dependence, and the 87–90% lexical share is a lower bound. R2-M6 adds that λ was chosen at the
    edge of its grid.
  - **S2.** E3-gain alters the magnitude of the FFN output (R1-M4), while E3-comp keeps the magnitude and changes the
    mixture. The two moves take activations off the training distribution in different ways and by different amounts,
    so their difference does not cleanly measure which component "carries" the dependence.
- §10.2 says the absolute sizes are not comparable to E1d. It should also say that S1 is a bound and that S2 compares
  two non-optimised replacements that perturb different properties.

**R1-M6. Why this question matters when the model does not win.**
- The introduction motivates the study with the source paper's reported gains at 0.12B–2B parameters. At this
  study's scale, MoA loses to SwiGLU in each of three paired seeds.
- The paper is honest about this, but it does not explain why the dependence structure of a mechanism that gives no
  benefit here is worth studying.
- The best argument is in the authors' own data:
  - the static-mixture arm `la`, trained from scratch, is only 0.040 nats worse than MoA (seed 1);
  - removing MoA's adaptivity after training costs 0.168 nats in the same seed;
  - so inference-time dependence is about four times the training-time difference, a concrete case of dependence
    without proportional benefit.
- Making this argument explicit, labelled single-seed and descriptive, would sharpen the contribution.

### 4. Minor concerns

- **R1-m1.** The title still begins "MoA-Causal". It is the project name, but in a title it suggests causal claims
  that the paper disclaims. Drop it from the title.
- **R1-m2.** Q-B matches data and optimiser steps, not compute. MoA evaluates twelve activation maps per FFN call.
  State that the comparison is token-matched, not FLOP-matched. The paper rightly makes no efficiency claim.
- **R1-m3.** The reimplementation decisions R1–R7 are only referenced by file path. Summarise them in an appendix
  table, and say whether anything in the source paper's v3 is known to differ.
- **R1-m4.** E3-swap (largest ↔ smallest gate, 0.30–0.34 nats) is hard to interpret with a redundant dictionary
  (R1-M3). Swapping two near-identical functions and swapping two different ones are different interventions. Say
  that the result is not interpretable as "top-activation identity" without that information.
- **R1-m5.** Related work does not connect the gain finding to gated linear units (Dauphin et al., 2017; Shazeer,
  2020; both already cited), which already supply token-dependent, per-channel multiplicative gating. A sentence
  noting that SwiGLU's gate is richer than MoA's two per-token scalars would put R1-M4 in context. Any explanation of
  the Q-B ordering offered on this basis should be labelled speculative.
- **R1-m6.** The abstract asks "what carries that dependence". The interventions identify which replacements hurt,
  not mechanistic carriers. "What the dependence is associated with" or "which gate properties matter" would be more
  accurate.

### 5. Unsupported claims

1. §17: "a network trained with a mechanism adapts to it, whether or not the mechanism is the best available." This
   is a general proposition, and one architecture at one scale cannot establish it. Present it as an interpretation
   of these models.
2. §18: "The dependence is mostly lexical" needs the layer-0 qualifier (R1-M2).
3. §17: "gates acting mainly as a learned, token-specific scaling of the FFN." The identity in R1-M4 supports this
   more strongly than the paper realises, but "mainly" rests on S2, which compares two mean replacements (R1-M5).
   Say "consistent with".
4. §1.3, contribution 2: the decomposition is presented as identifying the gain or composition "role". Given R1-M4
   and R1-M5, it identifies dependence on per-token output scale versus per-token mixture, under mean replacement.

### 6. Statistical or methodological weaknesses

- The replacement values are of unequal quality: fitted for E1d, means for everything else (R1-M5).
- The dictionary is redundant (R1-M3).
- There is no per-layer lexical analysis of the loss (R1-M2).
- One learning rate, chosen on 3M-token runs at seed 0, is used for every arm at 30M tokens. The paper discloses
  this. It matters for Q-B because MoA had the lowest sweep loss at 3M tokens and lost at 30M.

### 7. Reproducibility concerns (from a methods perspective)

- **Checkpoints not released.** They are not in the repository, so nobody else can run the follow-up interventions
  that R1-M2 to R1-M5 call for.
- **Reimplementation decisions.** They are documented in the repository, but the paper depends on them (gate input,
  initialisation, no weight decay on gates) and should summarise them itself (R1-m3).

### 8. Required revisions

1. Add the gain identity from R1-M4 to §5.2 or §10.2, and describe S2 as dependence on per-token output scaling.
2. Qualify "mostly lexical" throughout (abstract, §17, §18) with the layer-0 point from R1-M2.
3. Discuss dictionary redundancy as an alternative explanation for S2 and E3-swap (R1-M3, R1-m4).
4. State that S1's residual is an upper bound and its lexical share a lower bound, and that S2 compares two
   non-optimised replacements (R1-M5).
5. Make the dependence-without-benefit argument explicit, with the seed-1 `la` comparison labelled descriptive
   (R1-M6).
6. Remove "MoA-Causal" from the title (R1-m1).
7. Fix the unsupported claims listed in §5.
8. **Future work, not required for this paper:**
   - a per-layer token table;
   - fitted lexical tables and fitted gain or composition replacements;
   - a non-redundant dictionary;
   - larger scale and longer training.

### 9. Overall recommendation

**Potentially suitable for workshop submission after revision.** The work is careful and honest, but its scale and
the structural explanations above limit what it can say about MoA. A main-venue paper would need at least one larger
scale and the analyses in item 8.

---

## Reviewer 2: statistics and causal inference

### 1. Summary

The confirmatory analysis is a preregistered, within-model test of the mean ΔNLL from replacing native gates with
fitted constants.
- **Unit and methods.** The unit is the 256-token window, with a window-cluster bootstrap interval, a sign-flip
  randomisation test and Holm adjustment across three seeds.
- **Verdict rule.** "Supported" requires Holm p < 0.05 and a mean above SESOI (0.005 nats) in every seed. The
  result is Supported.
- **Other families.** The secondary endpoints are Holm-adjusted within a family, and 630 exploratory tests form one
  Benjamini–Hochberg family.
- **Q-B.** Descriptive, with evaluation-noise intervals only.
- **Verification.** The statistics were recomputed by three separate implementations.

### 2. Main contribution assessment

The statistical design is better than is usual in this literature:
- a frozen plan;
- a non-token inferential unit;
- equivalence testing as a possible outcome;
- explicit multiplicity families;
- honest p-value reporting at the resolution floor;
- a deviation log.

The primary conclusion is not in statistical doubt: lower interval bounds are at least 24 times SESOI and d_z ≈ 3.
My concerns are about what the reported uncertainty covers, how the thresholds were chosen, and a few places where
interpretation goes past the estimand.

### 3. Major concerns

**R2-M1. The intervals describe each fitted model, not the training procedure.**
- **Within-seed intervals.** The 95% intervals have half-widths of 0.0023–0.0027 nats. They describe test-sample
  uncertainty for one fixed trained model.
- **Across seeds.** PE-A ranges from 0.122 to 0.168, a standard deviation of about 0.025, roughly ten times those
  half-widths.
- **What the narrow intervals mean.** A reader interested in "a bi-MoA trained with this recipe" faces much larger
  uncertainty than the abstract's narrow intervals suggest. The paper says this in words (limitation 4) but leads
  with the narrow intervals.
- **Request.** State in the abstract and in the Table 1 caption that each interval is conditional on one trained
  model, and give the across-seed range equal prominence.
- **Optional descriptive summary.** A t-interval over the three seed means, computed here from the Table 1 values, is
  [0.078, 0.201] (mean 0.140, n = 3, df = 2). Even its lower end is more than 15 times SESOI.
  - The same computation on Table 6 gives a mean of −0.0766, interval [−0.0888, −0.0644].
  - These are post hoc, use no data beyond the published means, and would need to be labelled as not preregistered.
    With n = 3 they are crude.

**R2-M2. Windows are nested in articles.**
- The 1,256 test windows come from only 60 articles. Windows from one article share topic, named entities and
  style, so they are not independent. Windows are cut from a packed stream and can straddle an article boundary,
  which makes article clustering slightly ambiguous.
- The window-cluster bootstrap therefore probably understates uncertainty for claims about new text. The effective
  number of independent units is closer to 60 than to 1,256.
- **PE-A.** With d_z ≈ 3 it will not change.
- **At risk.** Marginal exploratory results may not survive: the six BH discoveries with q in [0.040, 0.050), and
  some E5 coefficients.
- **What the paper says.** Section 16 says intervals "may be somewhat narrow". It should give the number of articles.
- **Request.** Add an article-cluster bootstrap of PE-A and S1–S3, labelled post hoc. It would reuse the stored test
  outputs and needs no new model evaluation.

**R2-M3. The verdict rule compares the point estimate, not an interval, with SESOI.**
- "Supported" requires *mean* > SESOI. The usual way to claim that an effect exceeds a threshold is a minimum-effect
  test: a lower confidence bound above SESOI, or a one-sided test against SESOI.
- As written, the rule could return "Supported" with an interval that reaches well below SESOI.
- Here the lower bounds (0.1198 and up) are far above SESOI, so the verdict is unaffected. The preregistered verdict
  should stand.
- The paper should report each lower bound against SESOI and note this weakness of the rule in §16.

**R2-M4. The SESOI borrows its scale from a different quantity.**
- SESOI is half the smallest *training-time improvement* that the source paper reports at 0.12B–2B parameters. PE-A
  is an *inference-time dependence* in a 3.35M-parameter model.
- Nothing links the two scales, so "at least 24 times SESOI" suggests a calibrated yardstick that does not exist.
- The choice cannot change the verdict. The paper should say the threshold is conventional and borrowed, and should
  de-emphasise the ratio in the abstract.

**R2-M5. Calibration-fitting uncertainty is not propagated.**
- The E1d constants, the E1e table and the E3 means are estimated on calibration data and then treated as fixed.
  The intervals reflect test-window sampling only.
- The convergence audit addresses optimisation error, not estimation variance.
- **E1d.** 48 parameters fitted on 9,672 windows; probably negligible.
- **E1e.** One 12-value entry per token and layer, shrunk to the layer mean; for rare tokens it may not be
  negligible. This connects to the paper's own remark about rare-token estimation error.
- **Request.** State the omission.

**R2-M6. The E1e shrinkage parameter was chosen at the edge of its grid.**
- λ = 1 was selected on dev in all three seeds. It is the smallest value in {1, 10, 100, 1000}. The plan has an
  edge-extension rule for the learning rate but none for λ.
- A smaller λ might fit better. The reported S1 residual (0.016 nats) is therefore an upper bound within this family
  of tables, and the lexical share is a lower bound.
- **Request.** State this in §10.2. Extending the grid would need new evaluations, so it belongs in future work.

### 4. Minor concerns

- **R2-m1. Holm across seeds.** The verdict requires significance in *every* seed. That is an intersection–union
  test, which keeps its level without adjustment, so Holm across seeds is conservative but unnecessary. Describe it
  that way; the plan, not the analysis, should change in any future study.
- **R2-m2. The resolution floor.** Many raw p-values, exploratory ones included, sit at 1/10,001. Their BH q-values
  are set by the floor and by ties, not by effect size, so their ordering carries no information. Note this beside
  the BH counts.
- **R2-m3. Dependence among the 630 tests.** The tests share windows, models and interventions, and they mix
  sign-flip tests, Wald tests and regression coefficients of either sign. BH is guaranteed under positive regression
  dependence, which is plausible here but not assured. A Benjamini–Yekutieli recount of the existing p-values would
  show how robust the discovery count is. It is a post hoc re-adjustment of stored test statistics.
- **R2-m4. Convergence wording.** §10.1 says the audit "gives no indication that [better constants] would reduce
  [PE-A] by more than a small fraction". G is a lower bound and the continued fit was still improving, so the audit
  bounds nothing from above. Say instead that 400 more steps improved calibration NLL by about 0.001 nats and that
  the remaining possible improvement is unknown.
- **R2-m5. H-A2 has no threshold.** The plan says the table recovers "most, but not all" of the loss without
  defining "most". "Consistent with H-A2" is therefore a judgement, and the paper should say so. The plan's S1 ratio
  makes the operationalisation explicit; the threshold was not.
- **R2-m6. The D1 mask is conservative.** It is computed against the whole 132M-token train split, but each model
  was trained on 30M tokens, about 23% of it. The mask therefore excludes more text than any model was trained on.
  Say so; it strengthens the D1 conclusion.
- **R2-m7. S3 measures more than context.** Token-matched shuffling breaks every association beyond token identity,
  including position and window. E2-`position` ≈ E2-`across` suggests position alone carries little. "Non-lexical
  dependence" is more accurate than "context information".
- **R2-m8. d_z.** It is computed on 256-token window means, so it depends on window length and cannot be compared
  across studies. Label it descriptive.

### 5. Unsupported claims

1. §8: "a positive effect means the rest of the network is adapted to token-varying gates". The positive effect is
   observed. "Adapted" is an explanation, and off-distribution states produce positive effects too, as §8 itself
   notes. Say "is consistent with".
2. §17: the general sentence about networks adapting to their mechanisms (as Reviewer 1).
3. §10.1, the convergence sentence (R2-m4).
4. §10.2: "indicates that the gates carry some context information". It shows non-lexical dependence, which is not
   necessarily contextual (R2-m7).

### 6. Statistical or methodological weaknesses (summary)

| Issue | Affects the PE-A verdict? | Affects interpretation? |
|---|---|---|
| Within-model intervals only (R2-M1) | no | yes: generality across training runs |
| Article nesting (R2-M2) | no (d_z ≈ 3) | yes for marginal exploratory results |
| Point-estimate verdict rule (R2-M3) | no here | yes in general |
| Borrowed SESOI (R2-M4) | no | yes: the "24×" framing |
| Unpropagated fitting uncertainty (R2-M5) | no | small for E1d; larger for E1e |
| λ at grid edge (R2-M6) | no | S1 is a bound |

**On causal interpretation.** The interventions are well-defined operations on gate tensors at fixed weights. The
manuscript calls their effects *functional dependence*, which is correct, and it separates dependence from
training-time benefit more carefully than most papers in this area. In particular:
- the title, abstract, §8 and §17 all disclaim training-time causation;
- Q-B is kept descriptive.

The remaining risks are small: the project name in the title (Reviewer 1, R1-m1), the "adapted" wording in §8, and
the general sentence in §17. The constructive version of the paper's central point is R1-M6: dependence (0.168) is
about four times the training-time gap to a static mixture (0.040) in seed 1. That is single-seed and descriptive,
and it should be presented that way.

### 7. Reproducibility concerns (statistical)

- **Recomputation.** The statistical recomputation is well documented. But "independent" here means independent
  code written within the project, not an independent analyst (see Reviewer 3, R3-M5).
- **Inputs.** The stored per-token outputs are not public, so no outside reader can repeat the recomputation.

### 8. Required revisions

1. In the abstract and Table 1, state that intervals are conditional on each trained model, and give the across-seed
   range prominently (R2-M1). Including the seed-level t-intervals is optional and, if done, they must be labelled
   post hoc.
2. Report the number of test articles and either add an article-cluster sensitivity analysis (R2-M2) or state the
   limitation in those terms.
3. Report lower bounds against SESOI and note the weakness of the verdict rule (R2-M3).
4. Describe the SESOI as conventional and borrowed, and de-emphasise "24×" (R2-M4).
5. State the unpropagated fitting uncertainty (R2-M5) and the λ edge (R2-M6).
6. Make the minor wording changes R2-m1, R2-m2, R2-m4, R2-m5, R2-m6, R2-m7 and R2-m8, and fix the unsupported claims
   in §5.
7. Optional: a Benjamini–Yekutieli recount (R2-m3).

### 9. Overall recommendation

**Minor revision** on statistical grounds. The confirmatory inference is sound, and nothing here threatens the PE-A
verdict. The required changes concern what the uncertainty covers and how strongly the thresholds are presented. The
article-level analysis (R2-M2) is the one substantive addition I would ask for.

---

## Reviewer 3: reproducibility and empirical rigour

### 1. Summary

I reviewed the manuscript against the repository: the git history, `prereg/`, the run records in `results/`, the
execution ledger, the deviation log and the reproducibility package in `reproducibility/`, including its fresh-clone
test results.

The project's record-keeping is unusually thorough:
- every run records commit, tree state, hashes, seeds, environment and times;
- frozen files are hash-checked;
- deviations are logged append-only;
- the reproducibility package says plainly what has and has not been reproduced.

My concerns are about what an outside reader can actually check, one undisclosed contact with the test split, two
statements in §19 that go further than the evidence, and licensing and disclosure gaps.

### 2. Main contribution assessment (from a rigour perspective)

The evidence record is a real contribution. A reader can trace every number in the paper to a file (Appendix C), and
the repository documents its own weaknesses in detail. However, the evidence that matters most can be checked only on
the authors' machine:
- per-token outputs;
- gate tensors;
- checkpoints.

### 3. Major concerns

**R3-M1. The artifacts needed to check the claims are not available.**
- Not in the repository:
  - checkpoints, about 1.24 GB;
  - per-token arrays, gate tensors and archived runs, about 2 GB;
  - processed data, about 0.6 GB.
  (`reproducibility/06_artifact_inventory.md`; about 3.8 GB in total).
- Without them a reader can neither repeat the statistical recomputation nor run any further intervention, so the
  verification in §9 can only be repeated by the authors.
- **Request.** Before submission, deposit at least the checkpoints and the per-token outputs in an archival
  repository with a persistent identifier, or explain why that is impossible.
- **Licensing.** Derived artifacts trained on text under CC BY-SA or GFDL may carry obligations (R3-M6).

**R3-M2. No independent re-execution, and the fresh-clone results are not in the paper.**
- Determinism has been shown only on the original machine:
  - provenance reruns that were byte-identical;
  - resume overlaps that were bit-identical.
- No end-to-end reproduction exists, and the manuscript says so.
- `reproducibility/` reports a fresh-clone test that the paper does not mention:
  - 100 of 101 unit tests pass in a clone;
  - the one failure is a line-ending hash check that is explained and has a documented remedy;
  - figures and tables regenerate identically;
  - 80/80 manuscript numbers match;
  - 0 recorded-hash mismatches.
- **Request.** Summarise these results in §19.
- **Future work.** Re-execute at least one training run and one Q-A evaluation on a second machine.

**R3-M3. One contact with the test split is not disclosed.**
- A code comment in `src/moa_causal/data/wikitext.py` (lines 63–64) shows that the rule for detecting article
  headers was written with reference to a specific line of the raw **test** text, an equation line in the article
  "Constant k filter".
- **Timing.** This happened during data preparation, before the plan was frozen and before any model existed.
- **Effect.** It shaped article boundaries, which define the split and the calibration carve-out, not any model
  output.
- **Recorded where.** It is in `reproducibility/03_dataset.md`, `08_reproduction_limitations.md` §5 and ledger L27,
  but not in §15 item 19, Appendix A or `prereg/deviations.md`.
- **Phase 7 contact.** While building the hash checker, one run hashed the bytes of the 1,008 stored test-output
  arrays without reading their values (ledger L27).
- **Request.** Disclose the first in the manuscript, list the second alongside the other test contacts, and decide
  whether either belongs in the deviation log.

**R3-M4. Two statements in §19 go further than the evidence.**
- (a) "Three scripts that import nothing from the pipeline recompute every reported statistic." Two things were not
  independently recomputed (`reproducibility/08_reproduction_limitations.md` §1):
  - the D7 replication comparison (same-code checks only);
  - the routing descriptives behind Figure 9.
  §9's narrower list is accurate, and §19 should match it.
- (b) "Their hashes are recorded in the run manifests" (of the per-token arrays and checkpoints).
  - **Checkpoints:** true.
  - **Test per-token arrays:** a per-file hash list exists.
  - **Dev per-token arrays:** no per-file hash list exists, only provenance ids and one bit-for-bit rerun comparison
    (`reproducibility/06_artifact_inventory.md`).
  State the exception.

**R3-M5. "Independent" means separate code, not a separate team.**
- The three recomputation scripts were written within the project, in the same workflow as the pipeline. They
  provide implementation diversity, which is valuable, but they share the plan's definitions and the authors'
  understanding of them.
- **Request.** Write "independent implementations written by the authors" wherever "independent" is used, and keep
  the sentence that no independent party has re-run the experiments.

**R3-M6. Licensing is unresolved.**
- (a) **Dataset.** The dataset card is internally inconsistent: CC BY-SA 3.0 and GFDL in the metadata, CC BY-SA 4.0
  in the text. The paper discloses this, but it is unresolved, and it governs what can be released (R3-M1).
- (b) **Code.** The repository has no software licence: no `LICENSE` file and no licence field in `pyproject.toml`.
  Without one, others have no clear right to reuse the code.
- **Request.** Add a licence and resolve the dataset licence question before releasing anything.

**R3-M7. AI assistance is not disclosed.**
- All 38 commits in the repository's history carry an AI co-author trailer, which indicates that an AI coding
  assistant took part in implementing, running, verifying and documenting the study.
- The manuscript contains no statement about AI assistance in the research or the writing, and most venues now
  require one.
- **Request.** Add a statement describing what the assistant did and how its work was checked. The authors should
  decide the wording; it should not be left out.

### 4. Minor concerns

- **R3-m1. Line endings.** Appendix D quotes `FROZEN.json` as `b4769be3…`. That is the hash of the Windows (CRLF)
  working-tree bytes; a fresh clone gives `86d112e2…`. §19 mentions the line-ending issue in general terms, but
  Appendix D should say which form each quoted hash refers to, or point to `reproducibility/07_hashes_and_line_endings.md`.
- **R3-m2. Deviation-log hash.** The log is append-only, so its hash changes with each entry. Appendix D should give
  the hash of the version current at submission (now `1533c2f8…`).
- **R3-m3. Destructive validation mode.** `validate_qa_pipeline.py pipeline` rewrites a tracked file
  (`results/qa_validation/drive_refusal.json`). That is documented in `reproducibility/`, but a reproducer could
  easily trip over it. Mention it in §19 or guard it in a future code release.
- **R3-m4. Compute time.** On the original laptop, one training run took 3–5 hours and one seed's test Q-A
  evaluation several hours. State in §19 that a full re-execution needs days of CPU time.
- **R3-m5. Platform.** Windows, Python 3.10.11, torch 2.11.0+cpu, fp32 and deterministic. Bit-identity on other
  platforms is untested and should not be expected. The paper says the former; it could add the latter.
- **R3-m6. Fixed paths.** Four verification scripts hard-code the original absolute repository path, and the lock
  file carries an editable install of it. Both are documented in `reproducibility/`, which provides a portable
  requirements file.
- **R3-m7. Moved archives.** One archived checksum list refers to paths before the archive was moved
  (`reproducibility/07_hashes_and_line_endings.md`). This is documented; mention it only if the archive is released.
- **R3-m8. Commendation.** The contamination analysis is handled well: an independent mask, exact counts and a
  clear definition with its limits. The same holds for the deviation log (D1–D7, dated, with decision timing).

### 5. Unsupported claims

1. §19: "recompute every reported statistic" (R3-M4a).
2. §19: "Their hashes are recorded in the run manifests", which does not hold for the dev per-token arrays (R3-M4b).
3. §1.3, §9 and §14.2: "independent" without saying that the code was written by the authors (R3-M5).
4. §15 item 19 and Appendix A list the test contacts as complete, but they omit the article-header rule (R3-M3).

### 6. Methodological weaknesses (rigour)

- **Single machine.** The work was run on one machine, often while it was in use for other things. Three
  interruptions were recovered with verified bit-identical overlaps, which is good practice, but cross-machine
  behaviour is unknown.
- **Untracked file during training.** `wikitext.py` was untracked when the MoA models were trained. Its identity
  rests on a hash recorded in a commit message (`f8e52ca`). This is disclosed, but it is a weak link in the data
  provenance chain.
- **Test-split reruns.** D6 re-ran test evaluations for provenance reasons, against the plan's run-once rule. They
  were byte-identical and are disclosed.

### 7. Reproducibility concerns (summary)

| Item | Status | Can an outside reader check it today? |
|---|---|---|
| Statistics from stored outputs | recomputed by separate code | no (outputs not public) |
| Figures, tables, manuscript numbers from result files | regenerated identically in a clean clone | yes (result files are committed) |
| Q-A interventions | same-machine reruns byte-identical | no (checkpoints not public) |
| Training | same-machine resume overlaps bit-identical | no (data preparation needed; no cross-machine test) |
| Data preparation | code and hashes recorded | partly (dataset is public at a pinned revision; licence unclear) |

### 8. Required revisions

1. Disclose the article-header test-line reference (R3-M3) in §15 item 19 and Appendix A. Decide whether it and the
   Phase 7 byte-hashing go in the deviation log.
2. Correct the two §19 statements (R3-M4) and the uses of "independent" (R3-M5).
3. Summarise the fresh-clone results in §19 (R3-M2).
4. Add an AI-assistance statement (R3-M7).
5. Add a software licence and record a decision on the dataset licence (R3-M6).
6. Plan an archival deposit of checkpoints and per-token outputs, or explain why it is impossible (R3-M1).
7. Make the minor changes R3-m1, R3-m2, R3-m3, R3-m4 and R3-m5.
8. **Future work:** an independent re-execution on a second machine.

### 9. Overall recommendation

**Major revision.** The record-keeping is excellent. Still, the paper needs the undisclosed test contact (R3-M3),
the §19 overstatements (R3-M4), the missing AI disclosure (R3-M7) and the missing licence (R3-M6) addressed before
any submission. The central evidence also cannot be checked by outsiders until the artifacts are deposited (R3-M1).
