# Dependence Is Not Benefit: Token-Adaptive Activation Gating in Small Transformer Language Models

*Mani Pal and Kiran Pandey. Industry research brief, 11 December 2026. Summarises `paper/manuscript_final.md`; every
number here is taken from that paper, where its source file is named. Not peer reviewed. The only review so far is a
simulated, internal one written by the AI assistant that helped with the work.*

---

## 1. Problem investigated

**The architecture.** Mixture of Activations (MoA) replaces the single nonlinearity in a transformer feed-forward
network (FFN) with a per-token, sigmoid-gated mixture of six activation functions: GELU, SiLU, ReLU², LeakyReLU, tanh
and ReLU. The original work reports lower training loss than tuned baselines at 0.12B–2B parameters.

**The question we asked.** We asked a question that loss comparisons cannot answer: once an MoA model is trained,
does it actually *use* the token-by-token variation in its gates? And is that the same thing as the gates making the
model better?

**Why an R&D team should care.** Ablations that remove a component from a trained model are routinely read as
evidence that the component is valuable. This study measures both quantities on the same models:
- **Dependence:** how much the trained model needs the mechanism.
- **Benefit:** whether the architecture with the mechanism predicts better than a standard alternative.

The two give opposite answers.

## 2. Experimental approach

**Models.**
- Three MoA language models: 4 layers, width 192, 3.35M parameters, 30M training tokens of WikiText-103 each, trained
  on one CPU.
- Four comparison FFNs at one seed each: a static mixture (LA), a gain-only control, a composition-only control and
  SwiGLU.
- Two further SwiGLU seeds, added after the fact.

**Preregistration.** The analysis plan, the hypotheses and the decision rule for the primary result were frozen and
hashed before any test-set evaluation. Seven departures from the plan are logged:
- four were decided before any test evaluation;
- one, an interval method, was decided after the primary test results;
- one discloses byte-identical reruns;
- one, the extra SwiGLU seeds, is post hoc.

**Interventions (inference time, weights frozen).** The native gates were replaced, on 1,256 held-out test windows of
256 tokens, with:
- the best *constant* gates, fitted on a separate calibration split (primary endpoint);
- a token-identity lookup table;
- shuffled gates;
- gates with the per-token gain or the per-token composition fixed.

**Statistics.**
- **Unit of inference.** The 256-token window, not the token.
- **Intervals and tests.** Window-cluster bootstrap intervals and sign-flip tests, with Holm correction for the
  confirmatory endpoints and Benjamini–Hochberg for 630 exploratory tests.
- **Independent recomputation.** The statistics were recomputed from the stored per-token outputs by separate
  implementations written within the project. The experiments themselves were not re-executed independently.

## 3. Key findings

| Finding | Result | Status |
|---|---|---|
| Removing token-adaptivity (best fitted constants) | test loss rises 0.168, 0.129, 0.122 nats/token in the three seeds (about 3–4% of native loss); 95% intervals [0.165, 0.171], [0.126, 0.131], [0.120, 0.124]; Holm p = 3/10,001 in each | **Confirmatory; preregistered verdict Supported** |
| How much is token identity | a per-token lookup table recovers 87–90% of that gap (a lower bound, dominated by the first layer) | Preregistered secondary |
| Beyond token identity | shuffling gates among same-token positions still costs 0.029–0.030 nats | Preregistered secondary |
| Gain vs composition | fixing each token's overall gain (an output scale) costs far more than fixing its mix of activations: difference 0.17–0.25 nats | Preregistered secondary |
| Where | the first layer carries most of the dependence | Exploratory |
| Contamination | excluding test text whose preceding 13-gram occurs in train changes the primary result by at most 0.0005 nats | Exploratory |
| MoA vs SwiGLU, seed 1 | SwiGLU test loss lower by 0.072 nats | Preregistered pilot; **descriptive only** |
| MoA vs SwiGLU, three paired seeds | SwiGLU lower in every pair: −0.0722, −0.0757, −0.0819 (mean −0.0766); every window interval excludes 0 | **Exploratory, post hoc** |
| Other arms, seed 1 | static mixture +0.040 (worse than MoA); gain-only −0.001 (matched MoA on test; slightly better on dev); composition-only +0.009 | Descriptive only |

**The central result.** These models depend heavily on a mechanism that does not make them better than SwiGLU at this
scale. In seed 1:
- removing MoA's token-adaptivity after training costs 0.168 nats;
- training a static mixture from scratch instead loses only 0.040 nats relative to MoA;
- the inference-time dependence is about four times the training-time difference.

A large ablation effect showed that the model *uses* the gates. It did not show that the gates *help*.

## 4. Expected versus observed

| Question | What the frozen plan expected | What we observed | Assessment |
|---|---|---|---|
| Is there dependence beyond the best constant gates? | effect above 0.005 nats/token in all three seeds | 0.122–0.168 nats/token in every seed | Supported |
| Is routing mostly lexical? | "most, but not all" recovered by a token table | 87–90% recovered; residual positive | Supported (no numeric threshold for "most") |
| Gain more important than composition? | fixing gain hurts more | yes, by 0.17–0.25 nats | Supported (means output scale over mixture) |
| Does MoA beat SwiGLU at this scale? | no prediction; plan prescribes the framing if not | no, in the pilot and in all three paired seeds | Descriptive pilot; replication exploratory |
| Frozen-gate fine-tuning; out-of-distribution test | listed, no prediction | not performed | Not tested |

The source paper would lead a reader to expect MoA to match or beat strong baselines. At 3.35M parameters, with one
learning rate and one corpus, it did not. The reason is untested; candidates include scale, tuning, the
reimplementation and the corpus.

## 5. Engineering implications

These follow from the evidence at this scale. None is a general rule.
1. **Do not read an ablation effect as a design endorsement.** A trained network co-adapts to whatever mechanism it
   has, so removing the mechanism hurts. Whether the mechanism is worth having is a separate, training-time question.
   It needs its own comparison against strong baselines, with several seeds.
2. **Use fitted replacement values in ablations.** Replacing the gates with their mean overstated the dependence by
   about a factor of two compared with the best fitted constants. Mean ablation can exaggerate how much a model relies
   on a component.
3. **In these models, token-adaptive gates behaved largely like a token lookup plus an output scale.** Most of the
   dependence was explained by the input token, sat in the first layer, and acted mainly as a per-token scaling of the
   FFN output. If a learned routing signal is largely lexical, a cheaper token-keyed mechanism may be worth testing.
   We did not test this.
4. **Keep a strong standard baseline in every comparison.** At this scale SwiGLU, with 9,216 fewer parameters,
   reached lower loss than MoA in every paired seed. That is not evidence about larger models, but it is a reminder to
   include the standard gated FFN.
5. **Budget for seeds and evaluation design.** The seed-to-seed standard deviation of the primary result was about
   ten times the half-width of each model's own interval. Decisions based on one trained model per arm, or on
   token-level error bars, can be overconfident.

## 6. What this research does not establish

- **No superiority claim.** That MoA is worse than SwiGLU in general, or better. The comparison is descriptive at one
  small scale; the three-seed result is post hoc.
- **No efficiency claim.** Nothing about inference efficiency, throughput or compute. The arms were matched on tokens
  and steps, not compute; MoA evaluates twelve activation maps per FFN call; no controlled timing was done.
- **No training-time causal claim.** Nothing about whether token-adaptive gating helps training. All interventions were
  at inference time on frozen weights.
- **No generalisation.** Nothing about larger models, other datasets, other tokenizers or other training recipes.
- **No independent reproduction.** Data preparation, training and interventions have not been re-run by another party
  or on another machine. Only the statistics were recomputed, within the project.
- **Uncertainty is understated.** The intervals ignore the nesting of test windows in 60 articles and the uncertainty
  of the calibration fits.

## 7. Reproducibility and evidence

| What | Where |
|---|---|
| Full paper, with claim-to-source map | `paper/manuscript_final.md` (Appendix C); `paper/manuscript_final_claims.csv` |
| Validation of every number in the paper | `paper/scripts/check_manuscript_final.py`; `paper/manuscript_final_validation.md` |
| Frozen analysis plan and deviation log | `prereg/analysis_plan.md`, `prereg/FROZEN.json`, `prereg/deviations.md` |
| Primary result | `results/qa/aggregate_test/primary.json` |
| Architecture comparison | `results/qb/pilot_losses.csv`, `results/qb_swiglu_rep/rep_losses_devtest.csv` |
| Environment, commands, hashes, known obstacles | `reproducibility/` |
| Run-by-run decision record | `results/EXECUTION_LEDGER.md` |

**Licence.** The code is released under the MIT License (`LICENSE.md`). The licence does not cover the dataset.

**Not yet available:**
- The trained checkpoints and per-token outputs are not deposited publicly [artifact availability: to be decided by
  the authors].
- The dataset is a pinned public revision; its licence statement is internally inconsistent and has not been
  reviewed legally.

**Compute.** The original runs used one laptop CPU. One training run took about 3–5 hours, so a full re-execution
needs days of CPU time.

## 8. Potential follow-up research

None of these has been done.
- **Scale.** Repeat at larger scale and on a second corpus, with per-arm learning-rate tuning and more training seeds
  for every arm.
- **Training-time interventions.** Train with constant gates, or with gain-only or composition-only variation, to
  measure benefit directly.
- **Frozen-gate fine-tuning,** as preregistered here, to test recoverability.
- **Dictionary design.** Use a non-redundant activation dictionary; here ReLU and LeakyReLU coincide for positive
  inputs, and GELU and SiLU are highly correlated with them.
- **Uncertainty.** Add article-level clustering and propagate the calibration-fitting uncertainty.
- **Independent reproduction** by another group, ideally with deposited artifacts.

**Contact.** [Contact details: to be added by the authors.] AI assistance: an AI coding assistant (Claude, Anthropic)
implemented code, ran the experiments and drafted this brief under the authors' direction; the authors' statement of
their own contributions is pending (paper §13).
