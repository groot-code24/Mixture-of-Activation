# Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time Intervention Analysis

*Mani Pal and Kiran Pandey. Preprint, 11 December 2026. Not submitted; not peer reviewed.*

> **About this version.**
> - **Source.** This paper derives from manuscript v0.4 (`paper/manuscript.md`, git commit `6177509`), which stays
>   unchanged as the historical version. Appendix H lists every change: a restructured layout, a section comparing
>   preregistered expectations with observed outcomes, three wording corrections (F1–F3), and the verification of
>   two references.
> - **Results unchanged.** No experimental result, interval, p-value or verdict changed.
> - **Number sources.** Every number is transcribed from a result file named in Appendix C or in the claim-to-source
>   matrix (`paper/manuscript_final_claims.csv`), with three exceptions:
>   - the post hoc seed-level intervals in §7.1 and §7.6, computed from the published seed means;
>   - the activation-function similarity values in §4.2, computed from the function definitions;
>   - a few derived ratios, recomputed by `paper/scripts/check_manuscript_final.py`.
> - **Review.** The only review so far is a simulated, internal one written by the AI assistant that helped with the
>   work. It is not external peer review.
> - **Open placeholders.** Bracketed placeholders (author contributions, AI-assistance statement, software licence,
>   declarations, artifact availability) await the authors' decision.

---

## Abstract

Mixture of Activations (MoA) replaces the fixed nonlinearity of a transformer feed-forward network (FFN) with a
token-dependent, sigmoid-gated mixture over a dictionary of activation functions. Prior work asks whether this
improves model quality. A trained network, however, can come to rely on a mechanism whether or not the mechanism
helped it learn: loss comparisons between architectures measure benefit, but they do not show what a trained model
uses, and the two questions are easily conflated. We ask whether a trained MoA model functionally depends on the
token-adaptivity of its gates at inference time and, if so, how large that dependence is relative to the best
constant gates, how much of it is lexical (determined by input-token identity), and whether it is carried by the
per-token gain or the per-token composition of the gates. Separately, as a preregistered descriptive pilot, we compare
MoA's terminal loss with four other FFN variants.

We trained three bi-MoA language models (4 layers, d = 192, 3.35M parameters, three training seeds, 30M tokens of
WikiText-103 each, trained on CPU). Under an analysis plan frozen before any test evaluation, we replaced the native
gates on the held-out test split (1,256 windows of 256 tokens) with constant gates fitted on a separate calibration
split, a token-identity lookup table, permuted gates, and gates whose per-token gain or per-token composition was
fixed. The inferential unit is the 256-token evaluation window, not the token.

Replacing the native gates with the best fitted constants raises test NLL by 0.168, 0.129 and 0.122 nats/token in the
three seeds (window-cluster bootstrap 95% CIs: [0.165, 0.171], [0.126, 0.131] and [0.120, 0.124]). In each seed the
raw sign-flip p is 1/10,001 < 1e-4, the resolution floor of 10,000 flips, and the Holm-adjusted p is 3/10,001 ≈
3.0e-4; the preregistered verdict is **Supported**. Each interval is conditional on one trained model and its fitted
constants; across the three training seeds the estimate ranges from 0.122 to 0.168, a spread about ten times the
interval half-widths. Among the preregistered secondary results, a token-identity table recovers most of the gap; it
leaves 0.016–0.017 nats, 10–13% of the constant-gate effect. This lexical share is a lower bound and is dominated by
the first layer, which carries most of the dependence. Token-matched shuffling still costs 0.029–0.030 nats. Fixing
the per-token gain, which rescales each token's FFN output by one factor, hurts more than fixing the per-token
composition, by 0.17–0.25 nats; both replacements are calibration means. In an exploratory contamination analysis, the
primary result changes by at most 0.0005 nats when test targets whose preceding 13-gram occurs in train are excluded.

The architecture comparison points the other way. In the single-seed, descriptive pilot at matched data and steps, MoA
did **not** reach lower test loss than SwiGLU (−0.072 nats in SwiGLU's favour). In an exploratory, post hoc
replication, SwiGLU had lower test NLL than MoA in each of three paired training seeds at this scale (Δ −0.072 to
−0.082). These intervals reflect evaluation-window uncertainty, not training-seed uncertainty.

The study has clear limits: small models, one corpus, one recipe and three MoA seeds; one training seed for every Q-B
arm except SwiGLU; intervals that ignore the nesting of windows in 60 test articles; and no independent re-execution
of the experiments. The interventions are inference-time only, so they show what the trained models use, not what
gating contributes during training. Within these limits, the study separates two quantities measured on the same
models. These models depend strongly on a mechanism (removing its token-adaptivity after training costs
0.12–0.17 nats/token) that gives them no training-time advantage over SwiGLU at this scale. A model's dependence on a
mechanism is therefore not evidence that the mechanism improves prediction.

---

## 1. Introduction

### 1.1 Why activation functions in transformer FFNs matter

Each transformer block contains a position-wise feed-forward network (Vaswani et al., 2017). In our models (d = 192,
d_ff = 512), the FFN matrices hold twice as many weights as the attention matrices. The FFN's nonlinearity is a design
choice with measurable consequences. Alternatives to ReLU include GELU and Swish/SiLU (Hendrycks & Gimpel, 2016;
Ramachandran et al., 2017), and gated linear units such as SwiGLU became standard strong baselines (Dauphin et al.,
2017; Shazeer, 2020). FFN layers have been analysed as key–value memories whose lower layers capture shallow patterns
(Geva et al., 2021). At the same time, architecture modifications, including activation changes, often fail to
transfer across implementations (Narang et al., 2021), so claimed improvements need careful evaluation.

### 1.2 Why token-adaptive activation selection is interesting

A long line of work makes the activation learnable (Agostinelli et al., 2015; Manessi & Rozza, 2018; Apicella et al.,
2021) or input-dependent (Chen et al., 2020; Ma et al., 2021). Mixture of Activations (MoA; Wang et al., 2026)
combines both ideas inside a language-model FFN: each token computes sigmoid gates over a dictionary of activation
functions, and the FFN applies the gated mixture. The source paper reports expressivity separations between fixed
activations, input-independent learnable mixtures (LA) and MoA, and lower terminal loss than tuned baselines at
0.12B–2B parameters.

Token-adaptive routing raises a question that a loss comparison cannot answer: what does the trained network actually
do with its gates? It could learn gates that vary from token to token but contribute little, so that a well-chosen
constant would serve almost as well. It could rely on gates that depend only on token identity, in effect a lexical
lookup. Or it could use gates that carry information beyond the current token.

### 1.3 Mechanism dependence versus predictive benefit

This paper separates two questions that are easily conflated:
1. **Dependence (Q-A).** *Does the trained model functionally depend on token-adaptive activation selection?*
2. **Benefit (Q-B).** *Does token-adaptive activation selection improve model quality?*

The two are logically independent. A model can depend heavily on a mechanism that gives it no training-time advantage
over an alternative architecture: the optimiser shapes the rest of the network around whatever mechanism is present,
so removing it afterwards hurts. Conversely, a beneficial mechanism could act mainly during training and leave little
inference-time dependence.

The distinction matters because inference-time interventions are widely used to argue that a component "matters",
and loss comparisons are used to argue that an architecture "helps". Reading either as evidence for the other is an
inferential error. This study measures both quantities on the same small models, with the dependence question
confirmatory and the benefit question descriptive.

### 1.4 Research gap

The source paper evaluates MoA by terminal loss and expressivity arguments; it does not report what trained MoA models
do with their gates. Intervention methods exist for this kind of question, notably activation patching (Vig et al.,
2020; Meng et al., 2022; Zhang & Nanda, 2024) and optimal ablation (Li & Janson, 2024). Within the limits of a
non-systematic literature search (§2), however, we found no preregistered intervention study of activation-mixing
gates, and none that reports, for the same models, both the inference-time dependence on a gating mechanism and the
training-time comparison against a standard FFN.

### 1.5 Research questions

The analysis plan (`prereg/analysis_plan.md`, v1.0) was frozen, and its SHA-256 recorded, before any evaluation on the
test split. Its questions, quoted in substance:

- **Q-A (dependence, inference time; confirmatory).** In a trained bi-MoA model:
  - how much predictive dependence on the gates is token-specific beyond the best constant gates?
  - how much of it is lexical (token identity) rather than contextual?
  - is it carried by per-token gain or by per-token composition?
- **Q-B (benefit, training time; pilot).** Do MoA, the static mixture (LA), a gain-only control, a composition-only
  control and SwiGLU differ in terminal loss at matched data and steps? One seed per arm, descriptive only, with no
  inferential claim.

The plan states that Q-A and Q-B are never combined into one conclusion. §3 lists the hypotheses and decision rules
and sets each beside the observed outcome.

### 1.6 Contributions

To our knowledge, and within the limits of a non-systematic literature search (§2), this work contributes:

1. **An empirical separation of mechanism dependence from predictive benefit, on the same models.**
   - **Dependence.** The trained MoA models depend strongly on the token-adaptivity of their gates (confirmatory).
   - **Benefit.** The same architecture did not reach lower loss than SwiGLU at matched data and steps (descriptive
     pilot, plus a post hoc paired replication).
   - **The gap in seed 1.** Removing the token-adaptivity after training costs about four times more than training
     the static mixture from scratch loses relative to MoA (§9.2).
2. **A preregistered intervention study of MoA gates.** It is confirmatory for one primary endpoint: native gates
   versus the best constant gates fitted on held-out calibration data. That is an application of the
   optimal-ablation idea of Li & Janson (2024) to activation-mixing gates.
3. **A decomposition of the gates into a per-token gain and a per-token composition.** Interventions fix each
   component at its calibration mean. Because the gain enters the FFN output as a scalar factor (§4.3), this separates
   dependence on a per-token output scale from dependence on the per-token mixture, under mean replacement.
4. **A lexical-versus-contextual analysis by intervention:** a token-identity gate table and token-matched shuffling.
   It parallels, by a different method, the observation that mixture-of-experts routing is largely token-determined
   (Xue et al., 2024).
5. **An evidence record built for audit.** It includes:
   - a frozen analysis plan;
   - window-level inference with Holm and Benjamini–Hochberg control;
   - three recomputations of the statistics from the stored per-token outputs, by independent implementations written
     by the authors (not re-executions of the experiments, and not checks by another party);
   - a contamination sensitivity analysis;
   - an append-only deviation log;
   - a claim-to-source matrix for every number in this paper.

**What we do not claim.** We do **not** claim:
- that MoA is better or worse than SwiGLU in general;
- any efficiency or throughput benefit;
- any training-time causal effect of the gates;
- any generalisation beyond this corpus and scale.

---

## 2. Related work

The full review is in `research/literature_review.md`, with one row per source in `research/related_work_matrix.csv`.
It was not a systematic review.
- **How references were checked.** Each reference below was checked against a primary record: the publisher, the
  proceedings, arXiv or an index record. The matrix's `verification` column states the depth, mostly metadata and
  abstract.
- **Two background references.** RoFormer and RMSNorm were checked against the publisher and proceedings records on
  2026-12-11.
- **Claims attributed to sources.** Where a cited claim rests on an abstract rather than the full text, the matrix
  says so.

### 2.1 Transformer FFN architectures

- **The standard block.** The transformer (Vaswani et al., 2017) applies a two-layer position-wise FFN with a fixed
  nonlinearity.
- **Gated linear units.** GLUs multiply one linear projection by a gated second projection (Dauphin et al., 2017);
  SwiGLU and related variants improved transformer language models (Shazeer, 2020). Architecture search found related
  FFN changes, such as squared ReLU (So et al., 2021).
- **Transfer.** Many modifications fail to transfer across implementations (Narang et al., 2021).
- **What FFNs compute.** FFN layers act as key–value memories: keys correlate with textual patterns, lower layers
  capture shallower patterns, and upper layers capture more semantic ones (Geva et al., 2021).

**Our backbone.** We use a Llama-style decoder with RMSNorm (Zhang & Sennrich, 2019) and rotary position embeddings
(Su et al., 2024).

### 2.2 Activation functions in neural networks

- **Fixed activations.** These include GELU (Hendrycks & Gimpel, 2016), and Swish, found by automated search
  (Ramachandran et al., 2017).
- **Trainable and adaptive activations.** These have a long history (Agostinelli et al., 2015; Qian et al., 2018;
  Sütfeld et al., 2020), surveyed by Apicella et al. (2021).
- **Learned combinations of basic activations** (Manessi & Rozza, 2018) anticipate the dictionary approach. In
  random-feature regression, a mixture of nonlinearities can improve train and test error over the best single nonlinearity (Adlam et al.,
  2019, arXiv preprint).

### 2.3 Mixture-of-experts and conditional computation

- **Sparse mixture-of-experts.** Tokens are routed to a subset of experts (Bengio et al., 2013; Shazeer et al., 2017;
  Fedus et al., 2022).
- **Hash routing.** It fixes each token's expert by its identity and is competitive with learned routing (Roller et
  al., 2021).
- **OpenMoE.** It reports that learned routing is mostly decided by token identity (Xue et al., 2024).

**How MoA differs.** MoA gates are dense and continuous: every activation is computed for every token, and the gates
weight them. MoA is therefore conditional *mixing*, not conditional *computation*. Our lexical-share analysis asks
OpenMoE's question for these gates, by intervention rather than by routing statistics.

### 2.4 Dynamic activation functions and activation mixtures

- **Input-conditioned activations** compute activation parameters from the input (Chen et al., 2020; Ma et al.,
  2021).
- **Input-dependent multiplicative modulation** of features has precedents in feature-wise linear modulation (Perez et
  al., 2018) and channel recalibration by sigmoid gates (Hu et al., 2018). These are relevant to our finding that the
  per-token *gain*, an output scale, carries most of the dependence (§7.2).
- **MoA** (Wang et al., 2026) is the architecture we study. The source paper's arXiv record (v1 2026-05-26; v3
  2026-11-04) carries a comment stating acceptance at NeurIPS 2026; we have not checked a proceedings record. No code
  was released, so we reimplemented it from the v1 text (Appendix G).

### 2.5 Mechanistic and causal intervention analysis

Activation patching and causal mediation analyses measure a component's role by replacing its activations:
- causal mediation analysis (Vig et al., 2020);
- causal abstraction (Geiger et al., 2021);
- localising factual associations (Meng et al., 2022);
- circuit analysis of GPT-2 (Wang et al., 2023);
- automated circuit discovery (Conmy et al., 2023).

**Earlier ablation studies** include head pruning (Michel et al., 2019) and the remove-and-retrain critique of
attribution methods (Hooker et al., 2019). That critique matters here because our interventions are inference-time
only, without retraining.

### 2.6 Inference-time interventions and the choice of replacement value

Zhang & Nanda (2024) show that patching conclusions depend on the replacement value and the metric. Li & Janson (2024)
propose *optimal ablation*: replacing a component with the constant that minimises expected loss.

**Our primary endpoint uses this idea**, with constants fitted on calibration data. We developed it from the plan's own
logic, but Li & Janson is the methodological antecedent, and we present our endpoint as an application of it. Our mean
and fitted replacements differ by about a factor of two (§7.3.1), which illustrates their point.

### 2.7 Statistical evaluation of neural network mechanisms

- **Bootstrap.** Bootstrap methods (Efron & Tibshirani, 1993) and their clustered form (Field & Welsh, 2007) underlie
  our window-level inference.
- **Significance testing.** We follow guidance on significance testing in NLP (Berg-Kirkpatrick et al., 2012; Dror et
  al., 2018) and on clustered error bars for language-model evaluations (Miller, 2024).
- **Equivalence and multiplicity.** Equivalence tests follow Lakens (2017); multiplicity control uses Holm (1979) and
  Benjamini & Hochberg (1995).
- **Training variance.** Variance across training runs is often comparable to reported differences (Dodge et al.,
  2020; Bouthillier et al., 2021). This is why Q-B is not used for inferential claims.
- **Preregistration** follows Nosek et al. (2018).

### 2.8 Data contamination

Overlap between test and training text can inflate evaluation (Lee et al., 2022; Magar & Schwartz, 2022; Sainz et al.,
2023). Our sensitivity analysis (§7.4) excludes test targets whose preceding 13-gram occurs in train.

---

## 3. Research questions and expected outcomes: Preregistered Expectations vs. Observed Outcomes

This section sets each research question beside what the frozen plan predicted, the decision rule it fixed, and what
was observed. The expected outcomes are quoted from `prereg/analysis_plan.md` (§2 hypotheses, §6 decision rules, §8
fidelity checks).
- **Where the plan made no prediction,** the "Expected outcome" field says so. We do not supply expectations the plan
  did not state.
- **Classification labels.** Supported, Not supported, Inconclusive, Descriptive only, Exploratory and Not tested. One
  question (RQ4) has no predicted direction; it is labelled accordingly.
- **Hypotheses.** The plan's hypotheses are stated "to test, not assumed". It commits to reporting null outcomes with
  equal prominence.

**RQ1: Is there token-specific dependence beyond the best constant gates? (H-A1; primary endpoint PE-A)**
- **Preregistered hypothesis.** H-A1: Δ_adapt, the ΔNLL from replacing native gates with optimal constant gates in all
  layers (E1d, joint fit), exceeds SESOI = 0.005 nats/token.
- **Frozen decision rule** (plan §6), with Holm across the three seeds:
  - *Supported* if every seed has Holm-p < 0.05 and mean > SESOI;
  - *Redundant* if every seed is TOST-equivalent within ±SESOI;
  - *Inconclusive* otherwise.
- **Observed.** PE-A = 0.16801, 0.12877 and 0.12210 nats/token. Each seed has Holm p = 3/10,001. No seed is
  TOST-equivalent.
- **Statistical evidence.** Window-cluster bootstrap 95% CIs exclude SESOI by a wide margin in every seed (Table 1).
  The post hoc seed-level t-interval is [0.078, 0.201].
- **Interpretation.** The trained models cannot use the fitted constants as well as their native, token-varying
  gates. Each interval is conditional on one trained model.
- **Assessment: Supported** (confirmatory; frozen rule applied as written).

**RQ2: How much of the dependence is lexical? (H-A2; secondary endpoint S1)**
- **Preregistered hypothesis.** H-A2: a token-identity-conditional gate table recovers most, but not all, of the
  native loss. In the plan's words, routing is substantially but not purely lexical.
- **Frozen decision rule.** S1 is in the secondary family:
  - Holm within the family, per seed;
  - claims require agreement across all three seeds;
  - the ratio ΔNLL(E1e)/Δ_adapt is reported with a bootstrap interval;
  - the plan sets no numeric threshold for "most".
- **Observed.** ΔNLL(E1e) = 0.016–0.017 nats/token (Holm p = 3/10,001 in every seed), which is 10–13% of PE-A. Token
  identity recovers 87–90% of the constant-to-native gap.
- **Interpretation.** Recovery is large but incomplete, in all three seeds. There are three qualifications (§7.2):
  - the table is a smoothed mean, so 87–90% is a lower bound on the lexical share;
  - the share is dominated by layer 0;
  - "most" is a judgement, because the plan gives no threshold.
- **Assessment: Supported**, with the qualification that "most" has no preregistered numeric definition.

**RQ3: Is the dependence carried by per-token gain or per-token composition? (H-A3; secondary endpoint S2)**
- **Preregistered hypothesis.** H-A3: fixing the per-token gain hurts more than fixing the per-token composition
  (Δ_gain > Δ_comp). It was motivated by the source paper's v1 Table 2, where softmax bi-MoA matched bi-LA and
  sigmoid bi-MoA was better.
- **Frozen decision rule.** S2 = L(E3-gain) − L(E3-comp), paired per window, in the secondary family. Holm within the
  family, per seed; agreement required across seeds.
- **Observed.** S2 = 0.24728, 0.19271 and 0.16575 nats/token, all with Holm p = 3/10,001.
  - E3-gain: 0.281, 0.220 and 0.192.
  - E3-comp: 0.034, 0.027 and 0.026.
- **Interpretation.** Fixing the gain rescales each token's FFN output by one scalar (§4.3). S2 therefore shows
  dependence on a per-token output *scale* far more than on the per-token *mixture*, under mean replacement of both.
  It is not a clean apportionment between the two components (§7.2).
- **Assessment: Supported**, as stated in the plan. Its meaning is narrower than "gain matters more for activation
  selection".

**RQ4: Does dependence survive token-matched shuffling? (secondary endpoint S3)**
- **Preregistered question.** Plan §6: "does any context information survive token-matched shuffling?"
- **Expected outcome.** The plan states the question but no predicted direction.
  - H-A2's "not all" is related: it implies some non-lexical dependence.
  - S3 tests a different intervention, so we do not treat it as a test of H-A2.
- **Frozen decision rule.** Secondary family: Holm within the family, per seed. Under D2 (approved before test), S3
  is the average over 5 permutation seeds.
- **Observed.** S3 = 0.02851, 0.02951 and 0.02916 nats/token, all with Holm p = 3/10,001.
- **Interpretation.** The models depend on gate variation beyond token identity. This is non-lexical dependence, not
  necessarily contextual in a semantic sense.
- **Assessment: no predicted direction.** The preregistered question is answered affirmatively in all three seeds.

**RQ5: Do the five FFN variants differ in terminal loss? (Q-B pilot; PE-B)**
- **Preregistered expectation.** None. The plan declares Q-B "descriptive only, no inferential claim" and "no
  hypothesis test".
- **Frozen decision rule.** Report the arm differences with bootstrap intervals that capture evaluation noise only.
  Plan §6 names token-bootstrap intervals; D5 (decided before any Q-B arm was trained) made the window-cluster
  interval primary and kept the token bootstrap as a sensitivity analysis.
- **Observed (test; Δ = arm − moa_s1).**
  - la +0.03993;
  - swiglu −0.07221;
  - gain −0.00132;
  - comp +0.00903.
- **Interpretation.** SwiGLU reached the lowest loss and LA the highest. The gain-only control matched MoA on test,
  and was slightly better on dev.
- **Assessment: Descriptive only.**

**RQ6: Does MoA beat SwiGLU at this scale? (fidelity check P1)**
- **Preregistered expectation.** None stated. The check exists because the source paper reported lower terminal loss
  for MoA than for tuned baselines at 0.12B–2B parameters (Wang et al., 2026), and the plan does not assume that this
  holds at 3.35M parameters.
- **Frozen decision rule.** Plan §8: "If not, Q-A is still reported but framed as 'dependence of a model that does not
  benefit'."
- **Observed.** No, on dev and on test. SwiGLU's test loss was lower by 0.072 nats in the seed-1 pilot.
- **Interpretation.** The plan's prescribed framing applies, and this paper uses it throughout.
- **Assessment: P1 outcome "no".** It is a preregistered fidelity check, not a hypothesis; the Q-B evidence behind it
  is descriptive only.

**RQ7: Is the P1 outcome stable across training seeds? (D7 replication; post hoc)**
- **Expected outcome.** Not preregistered. The protocol (`results/qb_swiglu_rep/PROTOCOL.md`), committed before
  training, fixed two possible sentences in advance.
- **Decision rule (protocol, post hoc to the plan).** If all three Δₖ < 0 with window intervals excluding 0:
  "swiglu had lower test NLL than moa in each of three paired training seeds at this scale". Otherwise the comparison
  is seed-dependent.
- **Observed.** Δ = −0.0722, −0.0757 and −0.0819; every window interval excludes 0.
- **Interpretation.** The first pre-specified sentence applies. The intervals reflect evaluation-window uncertainty
  only.
- **Assessment: Exploratory** (post hoc, deviation D7).

**RQ8: Where and how does the dependence arise? (E1a–c, other E2 variants, E3-swap, E3-dose, E4, E5)**
- **Expected outcome.** None preregistered. These analyses are in the exploratory BH family.
- **Observed.**
  - Mean constants cost roughly twice what fitted constants cost.
  - Unrestricted shuffling costs more than fitted constants.
  - Layer 0 carries most of the dependence.
  - Rare targets and mid-sentence capitalised words carry more dependence.
- **Assessment: Exploratory.**

**RQ9: Does the primary result rest on test text that overlaps train? (D1)**
- **Expected outcome.** None. D1 was added before any test evaluation as an exploratory robustness analysis.
- **Observed.** PE-A changes by at most 0.0005 nats when overlapping targets are excluded.
- **Assessment: Exploratory.** It does not re-decide the primary verdict.

**RQ10: Do the gates matter for recoverability after fine-tuning (H), and out of distribution (OOD)?**
- **Expected outcome.** The plan listed both as exploratory, with no predictions.
- **Observed.** Neither was performed (Appendix B).
- **Assessment: Not tested.**

§8 collects these outcomes in one table and discusses where the observations differ from what the source literature
would have led one to expect.

---

## 4. Architecture and model design

### 4.1 Backbone

A Llama-style decoder:
- 4 layers, model width d = 192, 4 attention heads;
- FFN hidden width d_ff = 512;
- vocabulary 8,192, context 256;
- RMSNorm pre-normalisation, rotary position embeddings and tied input/output embeddings (Zhang & Sennrich, 2019; Su
  et al., 2024).

### 4.2 bi-MoA FFN and the activation dictionary

For FFN input a = RMSNorm(h), the FFN computes two projections y = W₁a and z = W₂a, both in ℝ^{d_ff}. The output is

  FFN(a) = W₃ [ (Σₖ ρₖ(a) φₖ(y)) ⊙ (Σₖ πₖ(a) φₖ(z)) ],

where:
- φ₁…φ₆ is the activation dictionary: GELU (exact), SiLU, ReLU², LeakyReLU (slope 0.01), tanh and ReLU;
- ρₖ(a) = σ(vₖᵀa) and πₖ(a) = σ(uₖᵀa) are sigmoid gates without bias, one scalar per activation, per branch and per
  token, shared across hidden channels.

Each token therefore carries a gate vector g ∈ (0,1)¹² per layer.

**Reimplementation decisions.** Every choice the source paper leaves unstated is recorded as decisions R1–R7
(`docs/architecture/reimplementation_decisions.md`; Appendix G), including:
- gate input = FFN input;
- gate initialisation N(0, 0.02²);
- no weight decay on gate parameters, since decay would bias gates toward a constant, the very thing under study.

**Dictionary similarity.** The dictionary is partly redundant:
- **Identical on positive inputs.** ReLU and LeakyReLU (slope 0.01) are identical for positive inputs.
- **Close, not identical, on positive inputs.** GELU and SiLU are close to them there but not identical: on [0, 6]
  their largest absolute differences from ReLU are 0.17 (GELU, near x = 0.75) and 0.28 (SiLU, near x = 1.28).
- **Correlation.** Over a uniform grid on [−4, 4], the pairwise correlations among GELU, SiLU, ReLU and LeakyReLU are
  all at least 0.998.
- **Distinct members.** ReLU² and tanh are clearly different (correlations 0.70–0.97 with the others on the same
  grid).

These values were computed for this version from the function definitions alone, with no model data. They describe a
uniform grid, not the distribution of pre-activations in the trained models, and they are recomputed by
`paper/scripts/check_manuscript_final.py`.

### 4.3 Token-adaptive gates and the gain/composition decomposition

**Decomposition.** For each branch, the gain is s = Σₖ gₖ and the composition is p = g / s, a distribution over the
six activations. The gates are exactly g = s·p, so either component can be fixed while the other is kept. **Figure 2**
shows the FFN and the decomposition.

**The gain is an output scale.** Because W₃ is linear, the gains factor out of the FFN. With branch gains s_ρ, s_π and
compositions p, p′,

  FFN(a) = s_ρ(a) · s_π(a) · W₃ [ (Σₖ pₖ(a) φₖ(y)) ⊙ (Σₖ p′ₖ(a) φₖ(z)) ].

Fixing both gains while keeping the compositions (E3-gain, §6.1) therefore multiplies each token's FFN output by a
single scalar and changes nothing else. Dependence on the gain is dependence on a per-token scale of the FFN output.

![Figure 2. bi-MoA FFN and the gain/composition decomposition](figures/fig02_moa_ffn.png)

### 4.4 Comparison architectures (Q-B)

| Arm | FFN | Parameters |
|---|---|---|
| `moa` | bi-MoA, sigmoid gates (above) | 3,353,280 |
| `la` | bi-LA: input-independent learned coefficients (init 1.0) | 3,344,112 |
| `gain` | static learned composition × per-token sigmoid gain per branch | 3,345,648 |
| `comp` | per-token softmax composition × static learned gain per branch (init K/2) | 3,353,288 |
| `swiglu` | SwiGLU, same W₁, W₂, W₃ shapes | 3,344,064 |

- **Controls.** `gain` and `comp` are our controls, not part of the source paper. Their initial effective activation
  weights equal MoA's (0.5 each).
- **Parameter counts.** These are taken from the training manifests. MoA's gate vectors add 9,216 parameters over
  SwiGLU.
- **Scale.** The models are about 36 times smaller than the source paper's smallest (0.12B).
- **Compute per call.** MoA evaluates twelve activation maps per FFN call, so the arms are matched on tokens and steps,
  not on compute.

---

## 5. Dataset and training methodology

### 5.1 Data and splits

**Data.** WikiText-103-raw-v1 (Merity et al., 2017), Hugging Face `Salesforce/wikitext`, pinned at revision
`b08601e04326c79dfdd32d625aee71d232d685c3`. All splits are by article.

| Split | Source | Articles | Tokens | Role |
|---|---|---|---|---|
| train | official train minus the calibration carve-out | 27,929 | 132,262,726 | training only (each run uses 30M tokens) |
| calibration | official-train articles with sha256(title ∥ index) mod 100 < 2; never trained on | 543 | 2,476,069 | gate statistics, fitted constants, token tables, frequency quintiles |
| dev | official validation | 60 | 281,390 | LR selection, λ selection, debugging |
| test | official test | 60 | 321,623 | final endpoints only |

**Tokenisation.** A byte-level BPE tokeniser with an 8,192-token vocabulary, trained on train only. The tokeniser
file and all split files are hash-frozen in `prereg/FROZEN.json`. Articles are packed into streams with one EOS
between articles.

**Evaluation windows.** Every non-overlapping window of 256 input tokens (+1 target) from the start of a split:
- test: 1,256 windows, 321,536 scored targets;
- dev: 1,099 windows, 281,344 targets;
- calibration fits: 9,672 windows.

**Overlap.** The splits are article-disjoint, but 6.90% of test 13-grams (4.76% of dev 13-grams) also occur in train,
as shared Wikipedia phrasing (§7.4).

### 5.2 Test-split handling

The test split was reserved for the final endpoints. The order of events was:
- **Freeze.** The analysis plan was frozen and hashed before any model was evaluated on test.
- **Gate B.** The first model evaluation on test, after Gate B, was on 2026-12-08 at 19:14 IST.
- **Before that point.** All selection and calibration decisions were made: learning rate, fitted constants, λ, and
  deviations D1–D4.

The test split was not untouched before Gate B. Three contacts are disclosed:
1. **Data preparation and the overlap count.** These read the test token ids: to build the split, and on 2026-12-05
   (`scripts/contamination.py`) to count 13-gram overlap. No model output on test was computed or seen.
2. **Article-header rule.** During data preparation, before the plan was frozen and before any model existed, the rule
   that detects article headers (`src/moa_causal/data/wikitext.py`) was written with reference to one raw test-split
   line. That line is an equation line in the article "Constant k filter", which the rule must not treat as a header.
   It affects article boundaries only.
3. **Hashing of stored test outputs.** While the reproducibility package was being built, one run of its hash checker
   hashed the bytes of the 1,008 stored test-output arrays. No values were read, and every hash matched.

**After the Q-A test results.**
- The investigators saw the moa_s1 test NLL before Q-B training began. All Q-B settings had been fixed in advance and
  were verified by hash.
- Three Q-A evaluations were re-run for provenance reasons, not crashes (D6). The plan allows reruns only for crashes.
  The outputs were byte-identical to the originals, which are archived.

### 5.3 Training

| Setting | Value |
|---|---|
| Optimiser | AdamW (β = 0.9, 0.95); weight decay 0.1 on 2-D non-gating weights only |
| Schedule | 2% linear warm-up, cosine decay to lr/20 |
| Batch | 16,384 tokens per step |
| Budget | 30M tokens = 1,831 steps (≈ 9 tokens per parameter) |
| Learning rate | 0.002 (selection below) |
| Precision and determinism | fp32, deterministic algorithms, 8 threads, gradient clip 1.0 |
| Seeds | the seed sets initialisation and data order; seed k gives the same data order for every arm |
| Hardware | one Windows laptop, CPU only (4 cores, 8 threads), 7.3 GB RAM; no GPU |

**Training runs:**
- **Q-A:** 3 MoA models (seeds 1–3).
- **Q-B pilot:** 4 comparison models at seed 1 (LA, SwiGLU, gain-only, composition-only).
- **Post hoc replication (D7):** 2 more SwiGLU models (seeds 2 and 3), each paired with the MoA model of the same seed.

All runs share the architecture backbone, data, token budget, optimiser and learning rate, and differ only in the FFN
type.

**Learning-rate selection (preregistered).** A grid of {2e-3, 4e-3, 8e-3} was run for `moa`, `la` and `swiglu` on
3M-token runs at seed 0, scored by final loss on 128 fixed dev windows. Because 2e-3 was best at the lower edge of the
grid, the plan's edge rule added one point, 1e-3, once (12 runs in total).
- **Selected rate.** 0.002 was selected for all three. Its sweep losses were moa 5.705, la 5.769 and swiglu 5.896 (at
  1e-3: 5.820, 5.817 and 5.969).
- **Other arms.** `gain` and `comp` inherit the `moa` LR by rule.
- **Unknown optimum.** Each arm's optimal learning rate at 30M tokens is unknown.

**Stale defaults.** The repository's base configuration file still lists 50M tokens and LR 0.004, and one design note
says 50M.
- **What the runs used.** Every run used 30M tokens and LR 0.002, set by hash-checked queue files and verified after
  training.
- **Why the file is unedited.** Its hash is part of the recorded provenance. An erratum documents the discrepancy
  (`docs/errata_2026-12-10_scale_defaults.md`).

### 5.4 Checkpoint validation

Before any intervention analysis, each MoA checkpoint passed an 11-item validation harness on dev data only
(`results/checkpoint_validation_moa_s{1,2,3}.md`; 11 pass, 0 fail in each seed). The harness checks:
- the tokeniser hash against `FROZEN.json`;
- the architecture against the plan;
- the training configuration;
- the data hashes in the manifest;
- training completion at the planned 1,831 steps;
- finite logs and weights;
- a strict load with the parameter count equal to the manifest;
- reproduction of the final dev loss;
- bit-identical repeated evaluation, with gates in (0, 1).

Q-B and D7 checkpoints have pre-flight and post-flight provenance records with hashes
(`results/qb/provenance/`, `results/qb_swiglu_rep/provenance/`).

### 5.5 Resume methodology

**Mechanism.** A run that finds its `checkpoint.pt` resumes from it:
- model, optimiser, NumPy and torch RNG states and the step are restored;
- a resume event is appended to the training log;
- log records after that step from the interrupted attempt are superseded, not deleted.

**Interrupted runs.** Three runs were interrupted:
- `moa_s1` was interrupted by a machine shutdown and resumed from its step-1,413 checkpoint. All 21 overlapping steps
  have bit-identical loss and gradient norm.
- A battery shutdown interrupted `swiglu_s1` at step 1,068. It resumed from its step-957 checkpoint, and the 111
  recomputed steps were bit-identical to the superseded records.
- A manual power-off interrupted `swiglu_s3` at step 1,587. It resumed from its step-1,500 checkpoint, and the 87
  recomputed steps were bit-identical to the superseded records.

A unit test checks that resumption is bit-exact (`tests/unit/test_trainer.py`).

### 5.6 Contamination analysis

`scripts/contamination.py` counts 13-gram overlap between each evaluation split and train, on token ids
(`results/data_checks/contamination.json`). D1, decided before any test evaluation, turns this into an exploratory
sensitivity analysis of the endpoints (§7.4).

### 5.7 Deviations relevant to data, training and evaluation

Appendix A lists all seven deviations (D1–D7) from `prereg/deviations.md`, with dates and whether each was decided
before test evaluation. Two are relevant here:
- **D5.** The Q-B interval method was decided after the Q-A test results and before any Q-B arm was trained. It changes
  no point estimate.
- **D6.** Provenance-only reruns produced byte-identical outputs.

---

## 6. Intervention and statistical methodology

### 6.1 Interventions

All interventions act on the gate tensors only. Weights are frozen, and every constant comes from the calibration
split. **Figure 1** gives the design and intervention overview.

![Figure 1. Study design and interventions](figures/fig01_design.png)

**ΔNLL convention.** ΔNLL = NLL(intervened) − NLL(native), per target token; positive means worse.

| ID | Intervention | Question it addresses |
|---|---|---|
| E1a | global mean gate (all layers, all tokens) | naive constant |
| E1b | per-layer mean gate | naive per-layer constant; E1d's starting point |
| E1c | per-layer mean gain × dominant-activation frequency | heuristic constant |
| **E1d** | **calibration-fitted static gates: constants c* = σ(θ) minimising calibration NLL, with the model frozen.** Fitted jointly for all layers (Adam, lr 0.05, 300 steps × 16 windows, seed 0), and separately per layer for E4 | **best constant gates: the primary endpoint** |
| E1e | token-identity table: the calibration mean gate for each input token, shrunk to the layer mean with λ ∈ {1, 10, 100, 1000} chosen on dev (λ = 1 chosen in all seeds) | lexical share |
| E2 | gate shuffling: native gates permuted over positions, `across` (all positions), `within` (within a window), `position` (same t), `token` (same input id). `joint` uses one permutation for all layers; `indep` permutes each layer separately. 5 permutation seeds (all-layer) or 3 (single-layer), averaged per token (D2) | context alignment |
| E3-gain | gain-fixed: keep the composition p(a); fix the gain to the calibration mean gain | gain's role |
| E3-comp | composition-fixed: keep the gain s(a); fix the composition to the calibration mean composition | composition's role |
| E3-swap | within each branch, swap the largest and smallest gate | identity of the top activation |
| E3-dose | gate coordinate k ← clip(gₖ + δ, 0, 1), δ ∈ {±0.1, ±0.2}, each layer × 12 coordinates; first 128 test windows; seed 1 only | local sensitivity |
| E4 | layer-wise: E1b, E1d (per-layer fit), E2-across, E3-gain and E3-comp applied to one layer at a time, as a *total* effect (downstream recomputed) and a *direct* effect (downstream gates clamped to native) | layer localisation |
| E5 | token categories: per-token ΔNLL regressed on target-token category (below) | descriptive strata |

**Native-patch check (plan §8, P2).** Patching the native gates back in must reproduce the native outputs bit-exactly.
Unit tests check this (`tests/unit/test_interventions.py`, `tests/unit/test_models.py`).

### 6.2 What these interventions can and cannot establish

**What they measure.** These interventions measure *functional dependence*: how much the fixed, trained network's
predictions degrade when the gates are replaced. Because the weights are fixed, a positive effect means the rest of the
network cannot use the replacement equally well. That is consistent with the network being adapted to token-varying
gates, but off-distribution states (below) also produce positive effects.

**What they cannot establish:**
- **No training-time contribution.** They say nothing about whether gating helped training, or whether a network
  trained with constant gates would be worse. The preregistered fine-tuning experiment (H) that would partly address
  this was not run (Appendix B).
- **Off-distribution states.** A replacement moves downstream activations off the training distribution, so part of
  any effect may reflect that shift rather than the information the native gates carry. Fitting the constants (E1d)
  rather than using means (E1a–c) reduces this concern for the primary endpoint but does not remove it.
- **"Direct" is not mediation.** E4's "direct" effect clamps downstream *gates*, not downstream *states*. Total minus
  direct is therefore a gate-propagated component at fixed weights, not a causal-mediation effect (deviation D3).

**Why this is dependence, not benefit.** A trained network co-adapts all its parameters. Removing any mechanism the
network was trained with is expected to hurt, whether or not the mechanism helped training. A large intervention
effect is therefore compatible with any training-time effect: positive, zero or negative. Only a training-time
comparison can address benefit, and here that comparison (Q-B) is descriptive.

### 6.3 Unit of inference, intervals and tests

**Unit of analysis.** The evaluation window: 1,256 per seed on test, 128 for E3-dose.
- **Tokens.** Tokens within a window share article and context and are never treated as independent observations.
- **Seeds.** Each training seed is analysed separately.
- **Articles.** The 1,256 test windows come from 60 articles. Windows are cut from a packed stream, so some straddle an
  article boundary, and windows from one article are correlated. The window-cluster intervals do not account for that
  (§10.2).
- **Permutation seeds.** These are draws from an intervention's randomisation distribution; they are averaged per token
  and never counted as replicates (D2).

**Within-model inference:**
- **Interval:** window-cluster bootstrap, B = 10,000, 95% percentile interval.
- **Test:** two-sided sign-flip randomisation test on window-level mean differences, 10,000 flips, with p =
  (b + 1) / 10,001 for b flips at least as extreme as observed. The smallest attainable p is 1/10,001 < 1e-4; it is a
  resolution floor, not an estimate, and no p-value is reported as zero.
- **Effect size:** d_z on window means. It depends on the 256-token window length, so it is descriptive and not
  comparable across studies.
- **Equivalence:** TOST, with the 90% CI inside ±SESOI.

**SESOI: 0.005 nats/token,** half the smallest MoA improvement reported in the source paper's v1. This is a
conventional threshold borrowed from a different quantity: a training-time improvement at 0.12B–2B parameters,
applied here to an inference-time dependence in a 3.35M-parameter model. Nothing calibrates one scale to the other.

### 6.4 Multiplicity

- **PE-A: Holm across the three seeds.** The verdict requires significance in every seed (an intersection–union rule),
  so the Holm adjustment is conservative rather than necessary.
- **Secondary family (S1–S3):** Holm within the family, per seed.
- **Exploratory family:** every remaining test, in one Benjamini–Hochberg family at FDR 0.05: 630 tests (D4). It covers
  E1a–c, the averaged E2 variants, E3-swap, E3-dose, the E4 effects, contrasts and layer-heterogeneity tests, and the
  E5 category coefficients.
- **Cross-seed claims** require agreement across all three training seeds. No test across seeds is performed.

### 6.5 Secondary endpoints, token categories and Q-B

**Secondary endpoints:**
- **S1 (lexical share):** ΔNLL(E1e), and the ratio ΔNLL(E1e) / Δ_adapt (interval only).
- **S2 (gain vs composition):** ΔNLL(E3-gain) − ΔNLL(E3-comp), paired per window.
- **S3 (context alignment):** ΔNLL(E2 `token`, joint), the 5-permutation average.

**E5 token categories (exploratory).** For E1d, E1e, E2-across-joint, E3-gain and E3-comp, an OLS regression of
per-token ΔNLL on the category indicator, native NLL, log calibration frequency and position-bin dummies, with
window-clustered (CR1) standard errors.

The target-token categories were fixed before test evaluation:
- `eos`, `number`, `punct`, `word_initial`, `continuation`, `cap_mid`;
- calibration-frequency quintiles;
- position bins.

Categories are descriptive strata, not causal variables.

**E5 implementation choices.** Five choices are not stated in the plan (`results/final_test_statistical_audit.md`
§6). None affects PE-A or S1–S3:
- categories with fewer than 50 target tokens are excluded (none was: the smallest, `eos`, has 59);
- E5 p-values use the normal reference distribution (no classification changes against t with 1,255 df);
- position categories are fitted without the position-bin dummies, which would be collinear with them;
- log calibration frequency uses add-one smoothing, (count + 1) / (total + V), so that zero-count tokens are defined;
- a token's frequency quintile is set by cumulative token mass up to and including that token (boundary-sensitive;
  §7.3.5).

**Q-B (PE-B):**
- **Estimate:** the difference in mean test NLL between each arm and `moa_s1`.
- **Interval:** window-cluster bootstrap 95% interval (B = 10,000, seed 0), with a token bootstrap (seed 1) as
  sensitivity (D5).
- **No test.** These intervals capture evaluation noise for fixed trained models only, not training variance. No
  hypothesis test is declared.

### 6.6 Limits of the uncertainty estimates

The intervals in this paper are narrower than the uncertainty a reader should attach to the findings, for four
reasons:
1. **Training seeds.** Each within-model interval describes test-window sampling for one trained model. Variation
   across training seeds is larger (PE-A ranges over 0.122–0.168), and three seeds cannot estimate it well.
2. **Calibration fitting.** The fitted constants (E1d), the token table (E1e) and the E3 calibration means are
   estimated on calibration data and then treated as fixed. Their estimation uncertainty is not propagated into any
   interval; the intervals reflect test-window sampling only.
3. **Articles.** Windows are nested in 60 articles, and article-level clustering was not computed.
4. **Q-B.** Q-B intervals cover evaluation noise only.

### 6.7 Independent recomputation of the statistics

Every confirmatory and secondary statistic, all 630 exploratory tests, the D1 mask and the seed-1 Q-B differences were
recomputed from the stored per-token outputs by code that imports nothing from the project pipeline. These are
independent implementations written by the authors, in the same project, not checks by another party.

**Three stages.** The recomputation used:
- a different bootstrap random stream;
- a separate contamination mask with 128-bit hashing;
- a Dirichlet (Bayesian) bootstrap with t-intervals.

**Agreement.** Point estimates agree to < 1e-9. Interval endpoints agree within Monte Carlo error: ≤ 1.7e-4 for PE-A
and ≤ 3.2% of the interval width for exploratory rows.

**Scope.** This recomputation checks the analysis of the stored outputs. It does not re-execute data preparation,
training or the interventions, and no independent party has re-run the experiments (§11). Two results were not
recomputed independently:
- the D7 SwiGLU replication comparison (§7.6), which had same-code checks only;
- the routing descriptives (§7.3.5).

### 6.8 Timeline integrity

- **Before the first test evaluation** (2026-12-08 19:14 IST): all selection and calibration decisions were made,
  covering the LR, fitted constants, λ, and deviations D1–D4.
- **D5,** the Q-B interval method, was decided after the Q-A test results and before any Q-B arm was trained. It
  changes no point estimate.
- **D7,** the SwiGLU replication, is post hoc.

---

## 7. Experimental results

Sections 7.1–7.2 are confirmatory and secondary (preregistered). Sections 7.3–7.6 are exploratory or descriptive, and
each says which. Section 7.7 reports the statistical audit. Unless stated, n = 1,256 test windows (321,536 targets)
per seed.

### 7.1 (A) Confirmatory Q-A result: the primary endpoint PE-A

**Table 1.** PE-A = ΔNLL(E1d joint constants, all layers) on test. n = 1,256 windows (321,536 targets) per seed;
window-cluster bootstrap 95% CI; two-sided sign-flip p with 10,000 flips; Holm across the three seeds.
- **p-values.** The raw p 1/10,001 < 1e-4 is the resolution floor of the test; the Holm-adjusted p is 3/10,001 ≈
  3.0e-4.
- **What the intervals describe.** Each interval is conditional on one trained model and its fitted constants. It
  describes test-window sampling only, not variation across training seeds or in the calibration fit.
- **The wider uncertainty.** The across-seed range, 0.122–0.168, is the wider uncertainty.

| Seed | Native NLL | PE-A (nats/token) | 95% CI | d_z | p (raw) | p (Holm) | Mean / SESOI |
|---|---|---|---|---|---|---|---|
| moa_s1 | 4.1006 | 0.16801 | [0.16527, 0.17071] | 3.36 | 1/10,001 (< 1e-4) | 3/10,001 (≈ 3.0e-4) | 33.6 |
| moa_s2 | 4.0783 | 0.12877 | [0.12641, 0.13111] | 3.06 | 1/10,001 (< 1e-4) | 3/10,001 (≈ 3.0e-4) | 25.8 |
| moa_s3 | 4.0981 | 0.12210 | [0.11983, 0.12434] | 2.97 | 1/10,001 (< 1e-4) | 3/10,001 (≈ 3.0e-4) | 24.4 |

**Verdict under the preregistered rule: Supported.**
- **Rule met.** Every seed has Holm p < 0.05 and a mean above SESOI.
- **Lower bounds.** Every lower interval bound is also above SESOI: 0.16527, 0.12641 and 0.11983,
  about 33, 25 and 24 times SESOI. The preregistered rule compares the mean, not a bound, with SESOI (§10.2); here
  the distinction does not matter.
- **No equivalence.** No seed is TOST-equivalent.
- **No flip reached the observed statistic.** None of the 10,000 sign flips did, in any seed. The p-values are
  therefore bounds set by the number of flips (raw p < 1e-4), not estimates of how extreme the effect is.

![Figure 3. PE-A by seed with 95% intervals and the SESOI](figures/fig03_pea.png)

**Interpretation.**
- **Size.** In all three trained models, replacing the native token-adaptive gates with the best fitted constant gates
  raises test loss by 0.12–0.17 nats/token, about 3–4% of native NLL.
- **What this shows.** These models functionally depend on the token-adaptivity of their gates at inference time,
  relative to the fitted constants.
- **Seed dependence.** The magnitude varies across seeds (0.122–0.168): the dependence is consistent in sign and size
  class, but its exact size is seed-dependent.
- **What it does not show.** This is evidence of functional dependence in the trained models, not evidence that
  token-adaptive gating benefits training.

**Across training seeds (post hoc, descriptive).**
- **Spread.** The seed-to-seed standard deviation of PE-A (0.025) is about ten times the within-seed interval
  half-widths (0.0023–0.0027).
- **Seed-level interval.** A t-interval over the three seed means, computed after the fact from Table 1 alone and not
  preregistered, is [0.078, 0.201] (mean 0.140; n = 3, df = 2). With three seeds it is crude. Its lower end is still
  about 16 times SESOI.

**How good are the constants?** A diagnostic convergence audit used calibration data only, under a protocol written
before it was run. It continued the optimisation from the frozen constants for 400 more steps at a lower learning rate
and a larger batch.
- **Gap G** = calibration NLL(frozen constants) − best continued NLL: 0.00110, 0.00107 and 0.00086 nats/token in the
  three seeds. All are below SESOI (0.005).
- **Share achieved:** the frozen fit achieved 99.1–99.2% of the improvement from the layer-mean start to the best
  continued point.
- **G is a lower bound,** because the continuation was still improving at its last step. The 400 further steps
  improved calibration NLL by about 0.001 nats; how much further improvement is possible is unknown. PE-A is
  therefore measured against the preregistered fitted constants, not proven-optimal ones.

### 7.2 (B) Secondary preregistered results S1–S3

**Table 2.** Secondary endpoints on test (nats/token; 95% window-cluster CI; n = 1,256 windows per seed). All nine
tests have raw p = 1/10,001 < 1e-4 (the resolution floor) and Holm-adjusted p = 3/10,001 ≈ 3.0e-4.

| Endpoint | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| S1 ΔNLL(E1e token table) | 0.01614 [0.01540, 0.01686] | 0.01667 [0.01590, 0.01743] | 0.01631 [0.01554, 0.01706] |
| S1 ratio E1e / E1d (interval only) | 0.096 [0.092, 0.100] | 0.129 [0.124, 0.135] | 0.134 [0.128, 0.139] |
| S2 ΔNLL(E3-gain) − ΔNLL(E3-comp) | 0.24728 [0.24296, 0.25165] | 0.19271 [0.18896, 0.19646] | 0.16575 [0.16230, 0.16923] |
| S3 ΔNLL(E2 token-matched, joint; 5-perm avg) | 0.02851 [0.02771, 0.02931] | 0.02951 [0.02871, 0.03029] | 0.02916 [0.02829, 0.02999] |

**S1, lexical share (H-A2).** A gate table keyed only on the input token, built on calibration data, leaves
0.016–0.017 nats/token of loss.
- **Recovery.** That is 10–13% of the constant-gate effect, so token identity alone recovers 87–90% of the gap between
  constant and native gates.
- **Residual.** The remaining 0.016–0.017 nats is positive and exceeds SESOI in every seed.
- **Against H-A2.** Consistent with H-A2, routing is substantially but not purely lexical. The plan does not define
  "most" numerically, so "consistent" is a judgement.

Three qualifications apply:
- **A bound, not a point.** The table is a smoothed calibration mean, not a table fitted to minimise loss, and its
  shrinkage λ = 1 was the smallest value in the grid in every seed. The plan has an edge rule for the learning rate
  but none for λ. The 0.016–0.017-nat residual is therefore an upper bound on non-lexical dependence within this family of
  tables, and the 87–90% lexical share is a lower bound. Some of the residual may also reflect estimation error for
  rare tokens rather than context.
- **Dominated by layer 0.** Most of the dependence sits in layer 0 (§7.3.4). There the calibration token table
  explains 97–98% of the variance of the test gates (§7.3.5). This is an empirical finding that the architecture makes
  plausible, since the layer-0 FFN input still contains one context-dependent attention update; it is not a property
  that holds by construction. E1e was applied to all layers jointly, so the lexical share of the loss dependence in
  deeper layers, which are less lexical, is not measured.
- **Unequal replacements.** E1d is fitted to minimise loss; E1e is a mean. The comparison mixes what is replaced with
  how well it is replaced.

**S3, dependence beyond token identity.** Shuffling gates among positions that share the same input token keeps the
token-to-gate association and breaks every further association, including with position and window.
- **Cost.** It costs 0.029–0.030 nats/token in every seed, so the models depend on gate variation beyond token identity.
- **Nature.** This is non-lexical dependence; it is not necessarily contextual in a semantic sense, although §7.3.2
  suggests that position alone carries little.
- **Sensitivity.** A single-permutation sensitivity analysis (seed 0 only) gives 0.028–0.030.

**S2, gain vs composition (H-A3).** Fixing each token's gain at the calibration mean, while keeping its composition,
costs far more than the reverse:
- E3-gain: 0.281, 0.220 and 0.192;
- E3-comp: 0.034, 0.027 and 0.026;
- differences: 0.166–0.247.

This supports H-A3 (**Figure 6**), with three qualifications:
- **What E3-gain changes.** By the identity in §4.3, E3-gain rescales each token's FFN output by one scalar and changes
  nothing else; E3-comp keeps the output scale and changes the mixture.
  - S2 therefore shows that the models depend on a per-token scale of the FFN output far more than on the per-token
    mixture.
  - Many mechanisms could supply such a scale, so S2 says little about activation selection as such.
  - The seed-1 `gain` arm (a static composition with a per-token gain) matched MoA on test and was slightly better on
    dev (§7.5). That is consistent with this reading; it is single-seed and descriptive.
- **Non-optimised replacements.** Both interventions fix their component at a calibration *mean*, not a fitted
  optimum, and they move activations off the training distribution in different ways and by different amounts.
  - S2 compares two non-optimised replacements that perturb different properties; it does not cleanly apportion the
    dependence between gain and composition.
  - Their absolute sizes are not comparable to E1d. E3-gain exceeds E1d in every seed, which shows that a mean gain
    combined with native composition is a worse replacement than jointly fitted constants.
- **A partly redundant dictionary.** ReLU and LeakyReLU are identical for positive inputs, and GELU and SiLU are highly
  correlated with them, though not identical (§4.2). Fixing the composition may therefore be cheap partly because of
  this dictionary (§7.3.3, §10.2).

![Figure 6. Gain versus composition, and by layer](figures/fig06_gain_comp.png)

### 7.3 (C) Exploratory findings E1–E5

Every result in this section is exploratory.
- **q-values.** They come from the single 630-test BH family (D4): 551 of the 630 tests are discoveries at FDR 0.05,
  and six of them have q in [0.040, 0.050).
- **Floor ties.** Many raw p-values sit at the resolution floor of 1/10,001. Their q-values are then set by the floor
  and by ties, so the ordering among them carries no information.

#### 7.3.1 Naive constants (E1a–c) versus fitted constants (E1d)

**Table 3.** ΔNLL on test (nats/token).

| Seed | E1a global mean | E1b layer mean | E1c freq-weighted | E1d fitted (PE-A) |
|---|---|---|---|---|
| moa_s1 | 0.233 | 0.313 | 0.312 | 0.168 |
| moa_s2 | 0.188 | 0.262 | 0.251 | 0.129 |
| moa_s3 | 0.166 | 0.217 | 0.252 | 0.122 |

**Figure 4** shows these values with the token table (E1e).
- **Fitted versus mean constants.** Fitting the constants roughly halves the cost of the per-layer mean (E1b → E1d:
  ratios 0.49–0.56). An effect measured against per-layer-mean replacement would therefore overstate dependence by
  about a factor of two, and by about 1.4 times for the global mean (E1a).
- **Why PE-A uses fitted constants.** This is the reason the plan made the fitted constant primary, and it agrees with
  the argument for optimal ablation (Li & Janson, 2024).

![Figure 4. Constant and token-table gates](figures/fig04_static_gates.png)

#### 7.3.2 Gate shuffling (E2)

Shuffling gates across positions removes all token-gate alignment. It costs:
- `across`/joint: 0.373, 0.288, 0.272;
- `indep`: 0.401, 0.313, 0.299;
- `within`-window: 0.363, 0.280, 0.263;
- `position`: 0.369, 0.285, 0.269.

All of these exceed the fitted-constant effect, while token-matched shuffling costs only about 0.03 (`token`/joint:
S3; `token`/indep: 0.031–0.032).
- **Ordering.** The ordering is the same in every seed: token-matched ≪ fitted constant < mean constant ≲ unrestricted
  shuffle (**Figure 5**).
- **Topic and position.** Shuffling within a window and by position costs about as much as shuffling across the whole
  split. The gates' value is therefore not explained by window-level topic or absolute position.

![Figure 5. Gate shuffling](figures/fig05_shuffling.png)

#### 7.3.3 Gate structure (E3-swap, E3-dose)

**E3-swap.** Swapping the largest and smallest gate within each branch costs 0.314, 0.336 and 0.300 nats/token.
- **A partly redundant dictionary.** ReLU and LeakyReLU are identical for positive inputs, and GELU and SiLU are highly
  correlated with them, though not identical (§4.2).
- **Not interpretable as top-activation importance.** Swapping two near-identical functions and swapping two different
  ones are different interventions, and which pairs were swapped is not analysed here. E3-swap therefore does not
  measure the importance of the top activation's identity.
- **Link to S2.** The same redundancy may make the composition cheap to fix (S2, §7.2). Apart from the function-level
  comparison in §4.2, no analysis of how the trained models use similar dictionary members was done.

**E3-dose** (moa_s1 only, the first 128 windows, 192 conditions).
- **Discoveries.** 154 of 192 conditions are BH discoveries.
- **Borderline cases.** Four of the six borderline discoveries are dose conditions at δ = +0.1. One of them (layer 1,
  coordinate 5) flips across implementations at q ≈ 0.05.
- Dose results are single-seed and are not interpreted further.

#### 7.3.4 Layer localisation (E4)

**Table 4.** Single-layer total effects on test (ΔNLL, nats/token; one layer intervened, the others native).

| Seed | Intervention | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| moa_s1 | E1d per-layer fit | 0.136 | 0.030 | 0.011 | 0.012 |
| moa_s2 | E1d per-layer fit | 0.108 | 0.021 | 0.009 | 0.009 |
| moa_s3 | E1d per-layer fit | 0.084 | 0.035 | 0.010 | 0.011 |
| moa_s1 | E3-gain | 0.255 | 0.029 | 0.010 | 0.011 |
| moa_s2 | E3-gain | 0.201 | 0.019 | 0.008 | 0.009 |
| moa_s3 | E3-gain | 0.157 | 0.033 | 0.009 | 0.011 |

- **Layer 0 dominates** in every seed and intervention.
  - All 30 layer-heterogeneity Wald statistics are χ²₃ ≥ 2,039, so their p-values fall below double-precision
    resolution (computed as 0; reported as p < 1e-300).
  - The Wald statistics reproduce within 4.4% across independent implementations.
- **The gate-propagated component** (total − direct, D3) is small.
  - For E1b at layer 0 it is −0.0018, −0.0025 and −0.0045, i.e. letting downstream gates respond slightly *reduces* the
    damage.
  - At layer 3 total equals direct identically, as it must, and this holds bit for bit.

#### 7.3.5 Routing descriptives and token categories (E5)

**Routing descriptives (Figure 9).** These are descriptive statistics, with no test, and they were not recomputed
independently (§6.7).
- **Lexicality by layer.** On test, the calibration token table explains 97–98% of gate variance in layer 0, 77–87% in
  layer 1, 62–76% in layer 2 and 55–61% in layer 3.
- **Position.** Split-half position explains ≈ 0% at every layer.
- **Gain variability.** The coefficient of variation falls with depth, from 0.52–0.72 in layer 0 to 0.12–0.16 in
  layer 3.
- **Composition.** Entropy stays high (0.79–0.90 of the maximum), so no layer routes to a single activation.

**Why layer 0 is so lexical.** The near-complete lexicality of layer 0 is an empirical finding that the architecture
makes plausible:
- In a pre-norm decoder with rotary embeddings, no absolute position is added to the residual stream.
- The layer-0 FFN input is therefore the token embedding plus a single attention update.
- That attention update depends on context, so the gates are not a function of the input token by design.

Measured on test, however, they are close to such a function. Because layer 0 also carries most of the dependence (§7.3.4), the headline
lexical share (S1) is dominated by this layer.

![Figure 9. Routing descriptives and frequency quintiles](figures/fig09_routing.png)

**E5 categories.** The 14 strata have 59 to 241,152 target tokens; none was excluded. Two patterns are consistent
across seeds:
- **Rare targets.** Raw E1d dependence grows from the most frequent to the least frequent quintile.
- **Mid-sentence capitalised words** (`cap_mid`) carry more E1d dependence after adjustment, β = 0.040–0.064, q < 1e-20
  in each seed.

Other coefficients are not interpreted:
- **Unstable coefficients.** Several adjusted coefficients change sign across seeds (for example `punct` and `freq_q5`
  under E1d) or lose significance in one seed (`number`).
- **Boundary-sensitive quintiles.** An alternative, equally plan-compatible boundary rule moves four token ids and
  changes 8 of 75 quintile coefficients in sign or significance.
- **Small `eos` category.** Its coefficients rest on 59 tokens and are unreliable.

### 7.4 (D) D1 contamination sensitivity (exploratory)

The test split is article-disjoint from train, but 6.90% of test 13-grams also occur in train.
- **Mask.** D1 excludes every test target whose preceding 13-gram, ending at the target, occurs in train: 22,102 of
  321,536 targets (6.87%), the same mask for all seeds.
- **Method.** It then recomputes the estimates on the remaining tokens with the same window-cluster bootstrap.

**Table 5.** PE-A with all tokens vs clean tokens (95% CIs).

| Seed | All tokens (confirmatory) | Clean tokens | Δ clean − all | Contaminated tokens only |
|---|---|---|---|---|
| moa_s1 | 0.16801 [0.16524, 0.17081] | 0.16791 [0.16509, 0.17075] | −0.00010 [−0.00082, +0.00063] | 0.16930 [0.15920, 0.17993] |
| moa_s2 | 0.12877 [0.12647, 0.13109] | 0.12829 [0.12590, 0.13069] | −0.00048 [−0.00103, +0.00008] | 0.13528 [0.12721, 0.14332] |
| moa_s3 | 0.12210 [0.11983, 0.12442] | 0.12216 [0.11979, 0.12456] | +0.00006 [−0.00043, +0.00054] | 0.12129 [0.11474, 0.12827] |

(The all-token intervals here come from the D1 recomputation, so they differ from Table 1 by Monte Carlo error.)

**Result.** D1 is an exploratory robustness analysis (deviation D1, decided before any test evaluation).
- **PE-A.** PE-A changes by at most 0.0005 nats (0.37% of the estimate), and every Δ interval contains 0 (**Figure 7**).
- **Secondary endpoints.** These move by similarly small amounts. For example, S1 moves by −0.0002 to −0.0003,
  consistent with slightly easier lexical prediction on overlapping text.
- **Verdict.** The primary verdict is defined on the full test split and is not re-decided by D1. D1 shows that the
  verdict does not rest on text that also appears in train.

**Definition limits.** "Contamination" here means exact 13-gram overlap with train, computed on token ids.
- **Not captured.** It does not capture paraphrase, near-duplicates or semantic overlap.
- **Conservative mask.** The mask is computed against the whole 132M-token train split, whereas each model was trained
  on 30M tokens, about 23% of it. It therefore excludes more text than any model was trained on, which makes the check
  conservative.

![Figure 7. D1: all tokens versus clean tokens](figures/fig07_d1.png)

### 7.5 (E) Q-B architecture comparison (preregistered pilot; descriptive only)

**Table 6.** Q-B on test: 1,256 windows, 321,536 targets; Δ = arm − moa_s1. Primary interval: window-cluster
bootstrap (D5). Sensitivity interval: token bootstrap.

| Arm | Test NLL | Δ vs moa_s1 | Window 95% interval | Token 95% interval |
|---|---|---|---|---|
| moa_s1 (ref.) | 4.10064 | — | — | — |
| la_s1 | 4.14057 | +0.03993 | [+0.03659, +0.04323] | [+0.03716, +0.04273] |
| swiglu_s1 | 4.02843 | −0.07221 | [−0.07835, −0.06613] | [−0.07579, −0.06865] |
| gain_s1 | 4.09931 | −0.00132 | [−0.00449, +0.00195] | [−0.00410, +0.00145] |
| comp_s1 | 4.10966 | +0.00903 | [+0.00608, +0.01207] | [+0.00631, +0.01176] |

On dev (1,099 windows) the ordering is the same:
- swiglu −0.0555;
- la +0.0388;
- gain −0.0067 (interval excludes 0);
- comp +0.0069.

**What the intervals cover.**
- **Evaluation noise only.** Each arm is one trained model, so a different training seed could reorder arms with small
  differences. No difference is a statistical claim of superiority.
- **Matching.** The comparison is matched on tokens and optimiser steps, not on compute: MoA evaluates twelve
  activation maps per FFN call.

**Fidelity check P1 (preregistered).** P1 asks whether `moa` beats `swiglu` at this scale. **It does not**, on dev or
test. By the plan's rule, Q-A is reported as the gate dependence of a model that does not benefit from its gates
relative to SwiGLU at this scale.

This is not evidence against the source paper:
- our models are about 36 times smaller and trained on far fewer tokens;
- we used one corpus;
- the comparison is single-seed.

In the 3M-token LR sweep, `moa` had the lowest dev loss of the three swept arms. The ordering at 30M tokens differs,
and we offer no explanation.

**The training-time controls.** These give no evidence of a benefit from per-token composition:
- **`comp`** is slightly worse than `moa`.
- **`gain`** matched `moa` on test (interval including 0) and was slightly better on dev (interval excluding 0).

These are single-seed, terminal-loss comparisons. They do not show which gate component, if any, causes a
training-time difference, and we claim none.

![Figure 8. Q-B differences and the paired SwiGLU replication](figures/fig08_qb.png)

### 7.6 (F) Three-seed SwiGLU replication (D7; exploratory, post hoc)

Everything in this section is exploratory and post hoc (deviation D7). It is not part of the preregistered analysis.

**Why it was added.** The P1 outcome rests on one SwiGLU model. After all Q-A and Q-B seed-1 results were known, we
added two more SwiGLU runs (seeds 2 and 3). Each was configured identically to the MoA model of the same seed except
for the FFN type. Because the seed fixes the data order, each pair also shares its data order.

**Protocol.** The protocol, analysis and reporting rule were committed before training
(`results/qb_swiglu_rep/PROTOCOL.md`):
- Δₖ = NLL(swiglu_sₖ) − NLL(moa_sₖ), using the same window-cluster method;
- a descriptive summary across seeds, with no test across seeds;
- dev first, test only with separate approval.

The two pre-specified sentences were:
- if all three Δₖ < 0 with window intervals excluding 0: "swiglu had lower test NLL than moa in each of three paired
  training seeds at this scale";
- otherwise: the comparison is seed-dependent and P1 is qualified.

**Table 7.** SwiGLU − MoA by paired seed (nats/token; 95% window-cluster CI, B = 10,000). Test: 1,256 windows,
321,536 targets. Dev: 1,099 windows, 281,344 targets. Seed 1 is the Q-B pilot value, reused unchanged.

| Seed | SwiGLU test NLL | MoA test NLL | Test Δ | Test 95% CI | Dev Δ | Dev 95% CI |
|---|---|---|---|---|---|---|
| 1 | 4.0284 | 4.1006 | −0.0722 | [−0.0784, −0.0661] | −0.0555 | [−0.0616, −0.0496] |
| 2 | 4.0026 | 4.0783 | −0.0757 | [−0.0818, −0.0696] | −0.0614 | [−0.0669, −0.0557] |
| 3 | 4.0162 | 4.0981 | −0.0819 | [−0.0882, −0.0757] | −0.0603 | [−0.0662, −0.0545] |

**Result.** All three test Δₖ are negative and every window interval excludes 0 (mean −0.0766; range −0.0819 to
−0.0722).
- **Pre-specified sentence.** The first sentence therefore applies: **swiglu had lower test NLL than moa in each of
  three paired training seeds at this scale.**
- **Token bootstrap.** The token-bootstrap intervals agree.
- **P1.** The seed-1 P1 outcome therefore needs no qualification.
- **Seed-level interval.** A t-interval over the three paired test differences, computed after the fact from Table 7
  and not part of the protocol, is [−0.0888, −0.0644] (n = 3, df = 2). Like the one in §7.1, it is crude.

**What this does not establish.**
- **Interval scope.** The intervals reflect evaluation-window uncertainty for fixed model pairs, not training-seed
  uncertainty, and three pairs cannot estimate training-seed variance with any precision.
- **Generality.** The result does not establish that SwiGLU is better than MoA in general, and it does not extend to
  larger models or other data.
- **Design.** The replication was designed after the seed-1 result was known, uses one learning rate chosen on a short
  seed-0 sweep, and compares terminal loss only.
- **Status.** It is exploratory and specific to this scale, and it changes neither PE-A nor the framing of Q-A.

### 7.7 (G) Statistical audit and robustness findings

- **Independent recomputation.** PE-A, S1–S3, all 630 exploratory tests and the E5 regressions were recomputed, with
  matching results, by three scripts working from the stored per-token outputs (§6.7). They are independent
  implementations written by the authors. They recompute statistics; they do not re-run the models.
  Two discrepancies remain, both exploratory:
  - BH discoveries: 551 with the frozen p-values vs 550 with independently recomputed p-values;
  - the quintile boundary rule (§7.3.5).
- **Determinism.** Three Q-A evaluation runs were repeated, for provenance reasons only (deviation D6). They
  reproduced the original outputs byte for byte: 416 dev arrays, and 104 condition files plus native outputs for each
  of two test seeds.
- **Permutation averaging.** S3 on permutation seed 0 alone gives 0.028–0.030, matching the 5-seed average.
- **Verdict field.** The aggregate file `primary.json` carries an extra field with a stronger verdict label that the
  plan does not define. We report "Supported" only.
- **Not done.** Article-level clustering, a Benjamini–Yekutieli recount and a nested bootstrap that refits the
  replacements have not been computed (§10.2).

---

## 8. Expected vs. observed results

**Table 8.** Expected and observed outcomes.
- **Expected column.** This column states only what the frozen plan (or, for D7, its pre-training protocol) specified;
  "none preregistered" means the plan made no prediction.
- **Assessment labels.** These are defined in §3.

| Research question | Expected outcome | Observed outcome | Evidence | Assessment |
|---|---|---|---|---|
| RQ1 / H-A1: dependence beyond the best constant gates (PE-A) | Δ_adapt > SESOI (0.005); verdict by frozen rule (all seeds Holm-p < 0.05 and mean > SESOI) | 0.168, 0.129, 0.122 nats/token; every Holm p = 3/10,001; no seed TOST-equivalent | Table 1; `results/qa/aggregate_test/primary.json` | **Supported** (confirmatory) |
| RQ2 / H-A2: lexical share (S1) | token table recovers "most, but not all" of the native loss (no numeric threshold) | residual 0.016–0.017 nats (> 0, Holm-significant in every seed); recovery 87–90% (lower bound) | Table 2; `secondary.csv` | **Supported** ("most" is a judgement) |
| RQ3 / H-A3: gain vs composition (S2) | Δ_gain > Δ_comp | S2 = 0.247, 0.193, 0.166; Holm-significant in every seed | Table 2; `secondary.csv`; `summary.csv` | **Supported** (meaning: output scale over mixture, under mean replacement) |
| RQ4: dependence after token-matched shuffling (S3) | question only; no predicted direction | 0.029–0.030 nats; Holm-significant in every seed | Table 2; `secondary.csv` | No predicted direction; answered "yes" in all seeds |
| RQ5: Q-B terminal-loss differences (PE-B) | none preregistered; descriptive only | test Δ vs moa_s1: swiglu −0.072, la +0.040, gain −0.001, comp +0.009 | Table 6; `results/qb/pilot_losses.csv` | **Descriptive only** |
| RQ6: does MoA beat SwiGLU? (P1) | none stated; plan prescribes the framing if not | no, on dev and test | Table 6 | P1 outcome "no"; descriptive evidence |
| RQ7: is P1 stable across seeds? (D7) | protocol fixed two sentences before training; not preregistered in the plan | SwiGLU lower in all three paired seeds (−0.0722, −0.0757, −0.0819) | Table 7; `rep_losses_devtest.csv` | **Exploratory** (post hoc) |
| RQ8: where and how dependence arises (E1a–c, E2, E3-swap/dose, E4, E5) | none preregistered | mean constants ≈ 2× fitted; unrestricted shuffles > fitted constants; layer 0 dominates; rare and `cap_mid` targets more dependent | Tables 3–4; `exploratory_all.csv` | **Exploratory** |
| RQ9: contamination sensitivity (D1) | none preregistered | PE-A changes by ≤ 0.0005 nats | Table 5; `d1_independent.csv` | **Exploratory** |
| RQ10: frozen-gate fine-tuning (H); OOD | none preregistered (listed as exploratory) | not performed | Appendix B | **Not tested** |
| TOST "Redundant" outcome for PE-A | a possible outcome under the frozen rule | not observed in any seed | `primary.json` (`tost_equivalent`) | Not observed |

**Where observations differ from expectations, and why.**

1. **The preregistered Q-A hypotheses were all supported.** H-A1, H-A2 and H-A3 were each supported in all three seeds.
   The observed effects were far from their thresholds: PE-A was at least 24 times SESOI. Three caveats limit what
   this means:
   - **SESOI.** It was borrowed from a training-time quantity at a much larger scale, so "far above SESOI" means only
     that the dependence is not negligible by a conventional yardstick (§6.3).
   - **H-A2.** It had no numeric threshold.
   - **H-A3.** It was confirmed in a narrower sense than its motivation suggests. The source paper's observation
     concerned training-time behaviour of softmax versus sigmoid gating. Our S2 is an inference-time contrast between
     two mean replacements, and the gain replacement is exactly a per-token output rescaling (§4.3). The result
     agrees with H-A3 as written, but it does not test the training-time observation that motivated it.

2. **The architecture comparison went the other way from the source paper.** The plan made no prediction for Q-B. The
   source paper's results at 0.12B–2B parameters would, however, lead a reader to expect MoA to match or beat strong
   baselines.
   - **At this scale, it did not.** SwiGLU was lower in the pilot and in all three paired seeds of the post hoc
     replication, and the static mixture (LA) was the worst arm.
   - **Possible reasons, untested here:**
     - the scale is about 36 times smaller, with far fewer tokens;
     - one learning rate was chosen on a 3M-token sweep in which MoA was in fact best, so the optimum at 30M tokens is
       unknown for every arm;
     - the comparison is matched on tokens and steps but not on compute or per-arm tuning;
     - the reimplementation may differ from the source design in ways the v1 text does not determine (R1–R7);
     - the single corpus may matter.
   - **Status.** None of these explanations was tested. The comparison is descriptive, and the replication post hoc.

3. **Dependence and benefit diverge.** The plan anticipated this possibility in P1. The data realise it:
   - **Dependence.** The models depend strongly on their token-adaptive gates (RQ1–RQ4).
   - **No benefit.** The architecture that has them gives no loss advantage over SwiGLU (RQ5–RQ7).
   - **Controls.** The gain-only control matches MoA on test and is slightly better on dev, and the
     composition-only control does not improve on it.

   The dependence is therefore real but is not evidence of benefit. §9 discusses why this pattern is expected.

4. **Exploratory surprises.**
   - **Fitted versus mean constants.** Mean constants overstate dependence by about a factor of two relative to fitted
     constants, which illustrates the replacement-value sensitivity reported by Zhang & Nanda (2024) and Li & Janson
     (2024).
   - **Shuffles versus constants.** Unrestricted shuffles cost more than fitted constants. A wrong token-specific gate
     is worse than a good constant one.
   - **Layer 0.** It carries most of the dependence, which concentrates the headline lexical share in one layer.

---

## 9. Discussion

### 9.1 What the evidence shows

In three independently trained small bi-MoA models, the network depends substantially on the token-adaptivity of its
gates at inference time:
- **Beyond constants.** The best fitted constants cost 0.12–0.17 nats/token.
- **Mostly lexical, mainly through layer 0.** Token identity alone recovers at least 87–90% of that gap. This share is
  dominated by the first layer, where the calibration token table explains 97–98% of gate variance on test.
- **Some dependence beyond token identity.** Token-matched shuffling still costs about 0.03 nats.
- **Output scale over mixture.** Fixing the per-token gain, which only rescales each token's FFN output, costs far more
  than fixing the per-token composition, under mean replacement of both.
- **Concentrated in layer 0.** The dependence sits mainly in the first layer.

**A consistent reading.** The results fit gates that act as a learned, token-specific scaling of the FFN output, set
largely by the input token, with a smaller non-lexical component.

### 9.2 Why functional dependence does not imply architectural benefit

**The benefit evidence.** None of the dependence evidence implies that token-adaptive gating is beneficial:
- **SwiGLU comparison.** In the seed-1 pilot, the MoA model reached higher test loss than a SwiGLU baseline at matched
  data and steps. The exploratory, post hoc replication found the same direction in each of three paired seeds
  (§7.6).
- **Controls.** The gain-only control matched MoA on test and was slightly better on dev, and the composition-only
  control was slightly worse. These single-seed results give no evidence that per-token composition helps training at
  this scale.

**Two questions, one coherent answer.** The dependence result and the benefit result answer different questions
(§1.3). In these models the combination is coherent: they depend on a mechanism that gives them no advantage at this
scale. We read this as the rest of each network having adapted to the gates it was trained with. One architecture at
one scale cannot show that this holds in general.

**Dependence without proportional benefit.** Two numbers already in the paper make the point concrete for seed 1:
- **Removing the adaptivity.** Removing MoA's token-adaptivity after training, by fitted constants, costs 0.168 nats
  (Table 1).
- **Never having it.** Training the static mixture `la` from scratch instead ends only 0.040 nats worse than MoA
  (Table 6).

The inference-time dependence is about four times the training-time difference.
- **Caveats.** The two quantities differ in kind: one is an intervention on fixed weights, the other a comparison of
  separately trained models. Both are single-seed, so the comparison is descriptive.
- **What it illustrates.** Dependence on a mechanism should not be read as evidence that the mechanism helps.

**Why the gap is expected.** A network trained with a mechanism co-adapts every other parameter to it, so removing
the mechanism produces a mismatch whether or not the mechanism was useful. A network trained without it has adapted
to its absence. Inference-time ablation therefore measures the cost of a mismatch, while a from-scratch comparison
measures the value of the mechanism under training. Both are legitimate, but they answer different questions. The
remove-and-retrain critique of attribution methods (Hooker et al., 2019) makes the analogous point for input
features.

### 9.3 The role of token identity

**What the lexical share says.** The lexical share says that most of what the gates contribute, relative to the best
constants, could be supplied by a lookup table on the input token.
- **The analogy.** It resembles OpenMoE's report that learned expert routing is mostly decided by token identity (Xue
  et al., 2024), and the competitiveness of hash routing (Roller et al., 2021).
- **The difference.** Here the evidence comes from intervention rather than routing statistics, and it concerns dense,
  continuous gates.

**Two cautions.**
- **Layer 0.** The share is dominated by layer 0, where the gates are almost lexical (an empirical finding,
  §7.3.5). Deeper layers are less lexical, and their lexical share of the loss dependence was not measured separately.
- **Scale.** Small, briefly trained models may rely more on lexical statistics than larger ones, so the share may be
  specific to this regime (§10.1, item 1).

### 9.4 The role of gain and composition

**The finding.** The per-token gain carries most of the dependence, and by the identity in §4.3 the gain is a
per-token scale of the FFN output.
- **Agreement with the H-A3 motivation.** This agrees with the observation that motivated H-A3: in the source paper,
  softmax-normalised bi-MoA, which removes gain variation, matched bi-LA. Our evidence is inference-time and
  small-scale, so it does not test that training-time observation.
- **The controls point the same way.** The seed-1 `gain` control has a per-token gain but a static composition, and it
  matched MoA on test; `comp` has the reverse and was slightly worse.

**A speculation.** Gated linear units (Dauphin et al., 2017; Shazeer, 2020) already apply a token-dependent,
per-channel multiplicative gate inside the FFN. Feature-wise modulation (Perez et al., 2018; Hu et al., 2018) is a
related idea. MoA's per-token gain is a much coarser version: two scalars per token per layer. Whether this has
anything to do with SwiGLU's lower loss in Q-B is untested; we mention it only as a speculation.

### 9.5 The significance of the SwiGLU comparison

**The design rule it confirms.** The SwiGLU comparison is the reason the dependence result must not be read as a
design recommendation.
- **What a reader might infer.** A reader who saw only Q-A might conclude that token-adaptive gating is important to
  these models and therefore valuable.
- **What Q-B and D7 show.** At this scale, a standard gated FFN with the same projection shapes and 9,216 fewer
  parameters reached lower loss in all three paired seeds.

**What it does not show.**
- **No reversal of the source paper.** The comparison does not show that MoA is worse than SwiGLU in general. It is
  descriptive, post hoc for seeds 2 and 3, and run at one small scale with one learning rate.
- **No efficiency claim.** The arms were matched on tokens and steps, not compute, and no controlled efficiency
  measurement was made.

### 9.6 What the negative predictive result teaches

**For evaluating mechanisms.** Two separate measurements are needed:
- one of dependence, by intervention on the trained model;
- one of benefit, by training-time comparison against strong baselines with several seeds.

Here they disagree in direction: high dependence, no benefit. Studies that report only one of them, for any
mechanism, leave the other open.

**For this architecture.** The source paper's gains at 0.12B–2B parameters are not reproduced at 3.35M parameters in
this setting. We cannot say whether that is a scale effect, a tuning effect, a reimplementation difference or a corpus
effect (§8, point 2).

### 9.7 Alternative explanations

- **Off-distribution states.** Part of every intervention effect may come from moving downstream activations off
  their training distribution, not from information the native gates carry (§6.2). Fitted constants reduce this for
  PE-A but do not remove it.
- **Non-optimised replacements.** E1e, E3-gain and E3-comp use means, not fitted values. Better-fitted replacements
  could change the lexical share and the gain–composition contrast.
- **Dictionary redundancy.** Fixing the composition may be cheap because several dictionary members behave similarly,
  rather than because the composition carries little information in general (§4.2).
- **Article correlation.** The intervals would widen under article-level clustering. That would not change PE-A's
  verdict, given its distance from SESOI, but it could affect marginal exploratory results.

### 9.8 Relation to conditional computation and mechanistic interpretability

**Conditional computation.** MoA is conditional mixing rather than conditional computation: every activation is
evaluated for every token. Our results suggest that, at this scale, its token-conditional behaviour is largely a
token-identity lookup applied as an output scale in the first layer. That is closer to a learned per-token
normalisation than to expert specialisation.

**Mechanistic interpretability.** The study illustrates two cautions:
- **Replacement value.** It changes the measured effect by a factor of about two (§7.3.1), as Zhang & Nanda (2024) and
  Li & Janson (2024) argue.
- **Interpretation.** A large ablation effect identifies a component the trained model uses, not one that the
  architecture needs.

---

## 10. Limitations and threats to validity

### 10.1 Limitations

1. **Small scale.** The models have 3.35M parameters (4 layers, d = 192) and were trained for 30M tokens on CPU.
   - That is about 36 times smaller than the source paper's smallest model, with far less data.
   - Dependence patterns, and the MoA–SwiGLU ordering, may differ at scale.
   - The findings most exposed to this regime are the lexical share (S1) and the layer-0 concentration (E4): small,
     briefly trained models lean heavily on lexical statistics.
   - The direction of any change with scale is unknown.
2. **Training from scratch, one recipe.** One optimiser recipe and one learning rate (0.002, chosen on 3M-token runs)
   were used for all arms. Each arm's optimum at 30M tokens is unknown.
3. **Single dataset.** WikiText-103 only, with no validated out-of-distribution (OOD) evaluation (item 12).
4. **Three MoA training seeds.** The PE-A verdict holds in all three, but the effect size varies (0.122–0.168). Three
   seeds cannot characterise the seed distribution; the post hoc seed-level interval in §7.1 is crude.
5. **Limited training-seed coverage in Q-B.** Every Q-B arm except SwiGLU (LA, gain-only, composition-only) has one
   seed. SwiGLU has three post hoc paired seeds (§7.6). All Q-B intervals capture evaluation noise only, so the
   orderings among LA, gain, comp and MoA could change with other training seeds.
6. **E1d convergence.** The "optimal" constants are the output of a fixed, preregistered procedure. The convergence gap
   is a lower bound (0.0009–0.0011 nats, below SESOI), so PE-A is measured against fitted, not proven-optimal,
   constants.
7. **N1 diagnostic.** For moa_s3 layer 2, the per-layer fitted constant was 4.8e-6 nats *worse* than its starting point
   on the 256-token calibration probe.
   - This affects only the exploratory E4 single-layer E1d rows.
   - On the larger audit set (309,504 calibration tokens), the fitted constant was better (−6.3e-5), so the probe
     result did not replicate.
   - The joint constants used by PE-A improved clearly in every seed (−0.096 to −0.137 nats on the probe).
8. **E5 sensitivity.** The quintile categories depend on a boundary rule the plan did not specify (§7.3.5). The `eos`
   category has 59 test tokens, so its coefficients are unreliable. Five E5 implementation choices are not stated in the
   plan (§6.5).
9. **Contamination definition.** Exact 13-gram token overlap only (§7.4). D1 is exploratory and does not re-decide the
   primary verdict.
10. **Inference-time only.** No experiment here establishes a training-time causal benefit of token-adaptive gating.
    The preregistered fine-tuning experiment H (freeze the gates at c*, fine-tune the rest) was classified as future
    work and not run. Even H would address recoverability after fine-tuning, not training from scratch.
11. **Inference-time interventions move states off-distribution** (§6.2). Part of every effect may reflect that shift.
12. **No validated OOD study.** A preregistered OOD analysis was not performed.
13. **No controlled efficiency comparison.** Training wall times are incidental: the laptop was in use, and runs were
    interrupted. We make no efficiency or throughput claim. A controlled benchmark was judged not justified by the
    evidence.
14. **Reimplementation.** There is no official code. We reimplemented from the source paper's v1 and did not compare
    its v3 with our design (R1–R7; Appendix G).
15. **Evaluation-window uncertainty only.** Within-model intervals describe test-window sampling for one trained model.
    They do not include training-seed variation, calibration-fitting uncertainty (§6.6) or article-level correlation.
16. **Windows nested in 60 articles.** The intervals do not account for article-level correlation (§10.2).
17. **Calibration-fitting uncertainty.** The fitted constants, the token table and the E3 means are treated as fixed;
    their estimation uncertainty is not propagated. It may not be negligible for rare tokens in the E1e table.
18. **D7 is exploratory and post hoc.** The SwiGLU replication (§7.6) was designed after the seed-1 Q-B result was
    known. Its intervals reflect evaluation-window uncertainty, not training-seed uncertainty.
19. **Deviations D1–D7.** Appendix A lists every deviation. In particular:
    - **D5.** The Q-B interval method was decided after the Q-A test results were known, though before any Q-B arm
      was trained.
    - **D6.** Three Q-A evaluations were re-run for provenance reasons, not crashes, which the plan does not allow;
      the outputs were byte-identical.
    - **D7.** The replication is post hoc.
20. **Test-split contacts before Gate B.** The test split was not untouched before Gate B (§5.2):
    - test token ids were read for data preparation and the 13-gram overlap count;
    - the article-header rule was written with reference to one raw test line;
    - the stored test-output arrays were later hashed without reading their values.

    No model output on test was computed or seen before Gate B.
21. **No independent re-execution.** Data preparation, tokeniser training, model training and intervention
    generation have not been re-executed independently, by another party or on another machine. Independent
    verification covers the statistics computed from the stored outputs only, by independent implementations written
    by the authors (§6.7, §11).
22. **Dataset licence not resolved.** The dataset card at the pinned revision is internally inconsistent: its metadata
    lists CC BY-SA 3.0 and GFDL, and its licensing section names CC BY-SA 4.0. This was not reviewed legally. The
    repository does not redistribute the data.
23. **Artifacts not deposited.** The code is released under the MIT License (`LICENSE.md`), but the checkpoints and
    per-token outputs are not deposited anywhere public, so the stored-output analyses cannot be checked by others
    (§11).
24. **Partly redundant activation dictionary.** ReLU and LeakyReLU are identical for positive inputs, and GELU and
    SiLU are highly correlated with them, though not identical (§4.2). This may make the composition cheap to fix
    (S2), and it makes E3-swap hard to interpret (§7.3.3).
25. **AI-assisted implementation and drafting.** An AI coding assistant implemented and tested most of the code, ran
    the training and evaluation jobs, recomputed the statistics, generated figures and tables, and drafted this
    paper (§13).
    - The only review so far is a simulated, internal one written by the same assistant; it is not external peer
      review.
    - Errors that the authors and the assistant share would not be caught by that review.
26. **Literature coverage.** The related-work review was not systematic. Most references were checked at the level of
    metadata and abstract (§2).
27. **Other documented departures.** These are listed in Appendix A:
    - the unused, non-preregistered verdict label;
    - the stale configuration defaults;
    - a data-loading source file that was untracked when the MoA models were trained (§11).

### 10.2 Threats to validity

**Internal validity.**
- **Analyst degrees of freedom.** These were limited by the frozen plan, but the deviation log records seven
  departures:
  - D1–D4 were decided before any test evaluation.
  - D5 (the Q-B interval method) was decided after the Q-A test results. It changes no point estimate.
  - D6 discloses provenance-only reruns with byte-identical outputs. The plan says test evaluation runs once per
    condition, with reruns only for crashes, and these reruns were not for crashes.
  - D7 (the SwiGLU replication) is post hoc.
- **Prior exposure.** The investigators saw the moa_s1 test NLL before Q-B training began, and the LR-sweep dev losses
  before the plan was frozen. All Q-B settings were fixed in advance and verified by hash.
- **Test contacts.** Test token ids, not model outputs, were read before Gate B (§5.2).

**Statistical conclusion validity.**
- **Article nesting.** Window-level inference addresses within-window correlation, but the 1,256 test windows come
  from only 60 articles.
  - Windows from the same article are correlated, so the intervals are probably too narrow for claims about new text.
    The effective number of independent units may be closer to 60 than to 1,256.
  - Article-level clustering was not preregistered and has not been computed.
  - PE-A is far from any threshold, but marginal exploratory results may not survive it. Examples are the six
    discoveries with q in [0.040, 0.050) and some E5 coefficients.
- **The verdict rule.** The preregistered rule compares the *mean*, not a lower confidence bound, with SESOI. It could
  therefore in principle return "Supported" with an interval reaching below SESOI. Here every lower bound is far
  above SESOI (§7.1). The verdict is reported as preregistered.
- **Fitting uncertainty.** The calibration-fitted replacements are treated as fixed, and their estimation uncertainty
  is not in the intervals (§6.6). For E1d (48 parameters fitted on 9,672 windows) it is probably small; for the E1e
  token table it may not be negligible for rare tokens.
- **Multiple testing under dependence.** The 630 exploratory tests share windows, models and interventions. BH controls
  the FDR under positive regression dependence, which is plausible here but not assured. A Benjamini–Yekutieli recount
  has not been done.
- **Resolution.** Permutation p-values are bounded by resolution.
- **Sample size.** Many exploratory discoveries (551 of 630) reflect large samples and strong interventions, not
  necessarily important effects.

**Construct validity.**
- **"Dependence relative to fitted constants" is not "importance".** A positive PE-A means the network cannot use the
  fitted constants as well as its varying gates. It does not show that the variation encodes useful computation that
  another architecture could not provide.
- **The gain/composition decomposition is one of several possible parameterisations.** Fixing a component at its
  calibration mean is a specific, non-optimal replacement. Fixing the gain is exactly a per-token rescaling of the FFN
  output (§4.3), so S2 concerns output scale versus mixture, not activation selection in general.
- **The dictionary is partly redundant.** ReLU and LeakyReLU coincide for positive inputs, and GELU and SiLU are highly
  correlated with them (§4.2).
  - With such a dictionary the composition can vary between tokens with little functional consequence. That is an
    alternative explanation for the low cost of fixing it (S2) and for the high composition entropy (§7.3.5).
  - How far S2 is a property of this dictionary, rather than of token-adaptive activation mixing in general, is not
    tested.

**External validity.** One corpus, one scale, one tokeniser, one recipe.

---

## 11. Reproducibility and research transparency

### 11.1 Repository structure

| Path | Contents |
|---|---|
| `prereg/` | frozen analysis plan, `FROZEN.json` (data revision, tokeniser and split hashes), append-only deviation log |
| `src/moa_causal/` | data pipeline, models (FFN variants), trainer, interventions, statistics |
| `scripts/` | data preparation, training queue, Q-A evaluation, aggregation, E5, BH family, routing, Q-B evaluation, independent checks |
| `configs/` | training configurations and hash-checked queue files |
| `tests/` | unit and statistical tests |
| `results/` | per-run provenance, Q-A and Q-B aggregate outputs, audits, execution ledger (`results/EXECUTION_LEDGER.md`) |
| `research/` | literature review and related-work matrix |
| `paper/` | manuscripts, figures, tables, generation and check scripts, simulated internal review |
| `reproducibility/` | environment, dataset, model, training and evaluation guides, hash notes, artifact inventory, limitations |
| `docs/` | architecture decisions (R1–R7), errata, status notes |
| `data/` | gitignored; created by data preparation |

### 11.2 Environment

The original runs used:
- **Software.** Windows 11, Python 3.10.11, torch 2.11.0+cpu, numpy 2.2.6, scipy 1.15.3 and pandas 2.3.3.
- **Hardware.** One CPU with 4 cores and 8 threads, no GPU, 7.3 GB RAM.
- **Numerics.** fp32 with `torch.use_deterministic_algorithms(True)`.

The pinned package list is `requirements.lock.txt`; `reproducibility/requirements-portable.txt` is the same list
without its one machine-specific line. Installation and the expected test result in a fresh clone are in
`reproducibility/02_environment.md`.

### 11.3 Data access

`python scripts/prepare_data.py` downloads `Salesforce/wikitext` (WikiText-103-raw-v1) at the pinned revision and
then:
- builds the article-level splits and the calibration carve-out;
- trains the tokeniser on train only;
- writes the tokenised splits.

The resulting hashes must match `prereg/FROZEN.json`; `reproducibility/03_dataset.md` gives the details. The dataset
is not redistributed, and its licence status is unresolved (§10.1, item 22).

### 11.4 Training and evaluation commands

From `reproducibility/05_training_and_evaluation.md`:

```
python scripts/run_queue.py configs/train/lr_sweep.queue      # LR sweep, 3M tokens, seed 0
python scripts/select_lr.py                                   # edge rule; writes lr_extension.queue
python scripts/run_queue.py configs/train/lr_extension.queue  # one-time 1e-3 extension
python scripts/select_lr.py
python scripts/run_queue.py configs/train/main_qa.queue       # moa_s1, moa_s2, moa_s3 (30M tokens)
python scripts/qb_launch.py preflight                         # read-only checks
python scripts/qb_launch.py run                               # la_s1, swiglu_s1, gain_s1, comp_s1
python scripts/qb_launch.py --profile swiglu_rep run          # swiglu_s2, swiglu_s3 (D7)

python scripts/run_qa.py --run moa_s<k> --split dev
python scripts/run_qa.py --run moa_s<k> --split test --threads 4   # after Gate B only
python scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test
python scripts/analyze_e5.py   --runs moa_s1 moa_s2 moa_s3 --split test
python scripts/exploratory_bh.py --split test
python scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test
python scripts/eval_qb.py --splits dev test
```

**Do not run one validation mode.** `scripts/validate_qa_pipeline.py pipeline` rewrites a tracked result file
(`results/qa_validation/drive_refusal.json`) and should not be run.

### 11.5 Artifact inventory, hashes and provenance

**Inventory.** `reproducibility/06_artifact_inventory.md` and `artifact_inventory.csv` list the artifacts with their
recorded hashes. The inventory predates the final reports and does not list them.

**Hashes.** Appendix D gives the frozen-plan, `FROZEN.json`, tokeniser, split and checkpoint hashes.
`reproducibility/scripts/verify_hashes.py` checks the recorded hashes against the files, allowing for line endings.

**Per-run provenance.** Each run records:
- git commit and tree state;
- source, configuration, checkpoint, tokeniser and split hashes;
- seeds;
- environment, threads, and start and end times.

**Execution ledger.** `results/EXECUTION_LEDGER.md` records every run and decision.

**In the repository:**
- the frozen analysis plan, its SHA-256 and `prereg/FROZEN.json`;
- the append-only deviation log;
- the training, evaluation and analysis code, with its unit tests;
- the queue files and commands used for every run;
- the aggregate result files and the per-run Q-A summaries, manifests and logs;
- the three statistical verification scripts and their outputs;
- the figure and table generation scripts, and the manuscript check scripts.

**Not in the repository:**
- the dataset, a pinned revision of a public dataset, which is not redistributed;
- the per-token arrays, gate tensors and checkpoints. Checkpoints and the test per-token arrays have recorded
  hashes. The dev per-token arrays have no per-file hash list, only provenance ids and one bit-for-bit rerun
  comparison.

**Availability.** [Artifact availability: to be decided by the authors. At present the checkpoints and per-token
outputs are not deposited anywhere public, so the analyses of the stored outputs cannot be checked by others.]

**Licence.** The code in this repository is released under the MIT License (`LICENSE.md`). The licence does not
cover the WikiText-103 dataset, which is not redistributed and keeps its own terms (§11.3).

### 11.6 What has been verified, and what has not

- **Statistics: independently recomputed.** Three scripts that import nothing from the pipeline recompute the
  statistics listed in §6.7 from the stored per-token outputs. They are independent implementations written by the
  authors. The D7 replication comparison and the routing descriptives were not independently recomputed.
- **Determinism: checked within this machine.**
  - Three provenance reruns reproduced their outputs byte for byte (D6).
  - Three interrupted training runs (moa_s1, swiglu_s1, swiglu_s3) resumed with bit-identical overlapping steps (§5.5).
- **Fresh clone of the repository (same machine).**
  - 100 of 101 unit tests pass; the one failure is a line-ending hash check, explained in `reproducibility/`.
  - The figures and tables regenerate identically.
  - 80 of 80 checked manuscript numbers match their result files.
  - Every recorded hash mismatch has a documented explanation.
- **This paper.** `paper/scripts/check_manuscript_final.py` re-runs those number checks against this paper and adds
  checks for its new statements (`paper/manuscript_final_validation.md`).
- **Not demonstrated:** an independent end-to-end reproduction. Data preparation, tokeniser training, model training
  and intervention generation have not been re-executed by another party or on another machine.

### 11.7 Known obstacles to reproduction

- **Hard-coded paths.** Four verification scripts hard-code the original absolute repository path.
- **Line endings.** File hashes in the audit records were computed on the Windows working-tree bytes (CRLF line
  endings). For text files they therefore differ from hashes of a fresh git checkout with LF line endings.
- **Untracked source file.** `src/moa_causal/data/wikitext.py` was untracked when moa_s1–s3 were trained; its identity
  rests on the hash recorded in the message of commit `f8e52ca`.
- **Stale defaults.** The base configuration file keeps stale defaults (50M tokens, LR 0.004) that the queue files
  override (§5.3).
- **Platform.** Training is on CPU in fp32 with deterministic algorithms (Windows, Python 3.10.11, torch 2.11.0+cpu).
  Bit-identity on other hardware or library versions has not been tested and should not be expected.
- **Compute.** On the original laptop one 30M-token training run took about 3–5 hours, and one seed's test Q-A
  evaluation took several hours. A full re-execution therefore needs days of CPU time.

---

## 12. Conclusion and future work

### 12.1 Conclusion

A preregistered intervention analysis of three small bi-MoA language models finds that they functionally depend on
their token-adaptive gates at inference time. The best fitted constant gates raise test loss by 0.12–0.17 nats/token
in every seed, far above the preregistered threshold; the size varies across seeds, and each interval describes one
trained model. The dependence is mostly lexical, a share dominated by the first layer, where the gates are close to a
function of the input token (an empirical finding), and it is concentrated in that layer. It is associated mainly with
the per-token scale of the FFN output rather than the per-token mixture of activations, and it is robust to excluding
test text that overlaps train.

This is the dependence of models that did not outperform SwiGLU at this scale: in a single-seed pilot and in an
exploratory, post hoc three-seed paired replication, SwiGLU reached lower test loss.

The central point is that a trained model can depend strongly on a computational mechanism that does not improve its
predictions relative to a standard alternative. Inference-time dependence and training-time benefit must be measured
separately. These results describe how these trained models use their gates, not whether gating is beneficial.

### 12.2 Future work

None of the following has been done; each is a question for future studies, not a result.
- **Training-time interventions:**
  - the preregistered frozen-gate fine-tuning experiment H;
  - training from scratch with constant gates, or with gains fixed while compositions vary.
- **Larger transformer models** and longer training, to test whether the lexical share, the layer-0 concentration and
  the MoA–SwiGLU ordering change with scale.
- **Additional corpora,** and an OOD study with a validated shift.
- **More training seeds,** for all Q-B arms, with per-arm learning-rate tuning at the full budget.
- **Alternative activation dictionaries:**
  - a non-redundant dictionary;
  - an analysis of how the trained models use similar members.
- **Stronger uncertainty analysis:**
  - article-level clustering;
  - a nested bootstrap that refits the calibration replacements;
  - a Benjamini–Yekutieli recount;
  - per-layer and loss-fitted token tables, fitted gain and composition replacements, and a wider λ grid.
- **Independent reproduction:** re-execution of data preparation, training and interventions on another machine, by
  another party, ideally with the artifacts deposited.

---

## 13. Author contributions and AI assistance

[**For the authors to complete and approve. Nothing in this section is a statement by the authors until they have
written or confirmed it.**]

| Area | Human author(s) | AI assistant (Claude, Anthropic) |
|---|---|---|
| Research conception (questions, hypotheses) | [to be stated by the authors] | [authors to confirm the assistant's role, if any] |
| Experimental decisions (analysis plan, gates, deviations, approvals) | [to be stated by the authors] | proposed options and drafted documents for decision, as recorded in `results/EXECUTION_LEDGER.md` [authors to confirm] |
| Code implementation | [to be stated by the authors] | implemented and tested code |
| Training execution | [to be stated by the authors] | ran the training and evaluation jobs |
| Statistical analysis | [to be stated by the authors] | implemented the analysis and the independent recomputations |
| Manuscript drafting | [to be stated by the authors] | drafted and revised text, figures and tables, including this paper and an internal simulated review |
| Responsibility for content | the authors take responsibility for the content [authors to confirm] | — |

The AI-assistant column describes what the project record shows. The authors should state which parts they carried
out or decided themselves.

**Draft disclosure statement.** [Bracketed sentence to be written by the authors.]

An AI coding assistant (Claude, Anthropic) was used throughout this project under the authors' direction. It:
- implemented and tested code;
- ran the training and evaluation jobs;
- recomputed the statistics;
- generated figures and tables;
- drafted and revised text, including this manuscript and an internal simulated review used during revision.

[State which parts the authors carried out or decided themselves, for example the research questions, the
preregistered plan and the approval of each recorded decision.] The authors take responsibility for the content.

Statements in this paper about independent verification refer to separate implementations written within the
project, not to review by an independent party. The simulated review is not external peer review.

**Declarations.**
- **Corresponding author.** [Corresponding author and contact address: to be stated by the authors.]
- **Competing interests.** [Competing-interests statement: to be stated by the authors.]
- **Funding.** [Funding statement: to be stated by the authors.]

---

## References

Each reference was checked against a primary record (publisher, proceedings, arXiv or index), mostly at the level of
metadata and abstract; `research/related_work_matrix.csv` records the depth for each. Su et al. (2024) and Zhang &
Sennrich (2019) were checked against the ScienceDirect and NeurIPS 2019 records on 2026-12-11.

- Adlam, B., Levinson, J., & Pennington, J. (2019). A random matrix perspective on mixtures of nonlinearities for deep learning. arXiv:1912.00827.
- Agostinelli, F., Hoffman, M., Sadowski, P., & Baldi, P. (2015). Learning activation functions to improve deep neural networks. ICLR 2015 workshop. arXiv:1412.6830.
- Apicella, A., Donnarumma, F., Isgrò, F., & Prevete, R. (2021). A survey on modern trainable activation functions. *Neural Networks*, 138, 14–32. doi:10.1016/j.neunet.2021.01.026.
- Bengio, Y., Léonard, N., & Courville, A. (2013). Estimating or propagating gradients through stochastic neurons for conditional computation. arXiv:1308.3432.
- Benjamini, Y., & Hochberg, Y. (1995). Controlling the false discovery rate: a practical and powerful approach to multiple testing. *JRSS Series B*, 57(1), 289–300.
- Berg-Kirkpatrick, T., Burkett, D., & Klein, D. (2012). An empirical investigation of statistical significance in NLP. EMNLP-CoNLL 2012, 995–1005.
- Bouthillier, X., et al. (2021). Accounting for variance in machine learning benchmarks. MLSys 2021.
- Chen, Y., Dai, X., Liu, M., Chen, D., Yuan, L., & Liu, Z. (2020). Dynamic ReLU. ECCV 2020. doi:10.1007/978-3-030-58529-7_21.
- Conmy, A., Mavor-Parker, A., Lynch, A., Heimersheim, S., & Garriga-Alonso, A. (2023). Towards automated circuit discovery for mechanistic interpretability. NeurIPS 2023. arXiv:2304.14997.
- Dauphin, Y. N., Fan, A., Auli, M., & Grangier, D. (2017). Language modeling with gated convolutional networks. ICML 2017, PMLR 70, 933–941.
- Dodge, J., Ilharco, G., Schwartz, R., Farhadi, A., Hajishirzi, H., & Smith, N. (2020). Fine-tuning pretrained language models: weight initializations, data orders, and early stopping. arXiv:2002.06305.
- Dror, R., Baumer, G., Shlomov, S., & Reichart, R. (2018). The hitchhiker's guide to testing statistical significance in natural language processing. ACL 2018, 1383–1392.
- Efron, B., & Tibshirani, R. J. (1993). *An Introduction to the Bootstrap*. Chapman & Hall.
- Fedus, W., Zoph, B., & Shazeer, N. (2022). Switch Transformers: scaling to trillion parameter models with simple and efficient sparsity. *JMLR*, 23(120), 1–39.
- Field, C. A., & Welsh, A. H. (2007). Bootstrapping clustered data. *JRSS Series B*, 69(3), 369–390.
- Geiger, A., Lu, H., Icard, T., & Potts, C. (2021). Causal abstractions of neural networks. NeurIPS 2021.
- Geva, M., Schuster, R., Berant, J., & Levy, O. (2021). Transformer feed-forward layers are key-value memories. EMNLP 2021, 5484–5495.
- Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hooker, S., Erhan, D., Kindermans, P.-J., & Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. NeurIPS 2019, 9737–9748.
- Hu, J., Shen, L., & Sun, G. (2018). Squeeze-and-excitation networks. CVPR 2018, 7132–7141.
- Lakens, D. (2017). Equivalence tests: a practical primer for t tests, correlations, and meta-analyses. *Social Psychological and Personality Science*, 8(4), 355–362. doi:10.1177/1948550617697177.
- Lee, K., Ippolito, D., Nystrom, A., Zhang, C., Eck, D., Callison-Burch, C., & Carlini, N. (2022). Deduplicating training data makes language models better. ACL 2022, 8424–8445.
- Li, M., & Janson, L. (2024). Optimal ablation for interpretability. NeurIPS 2024, 109233–109282.
- Ma, N., Zhang, X., Liu, M., & Sun, J. (2021). Activate or not: learning customized activation. CVPR 2021, 8032–8042.
- Magar, I., & Schwartz, R. (2022). Data contamination: from memorization to exploitation. ACL 2022 (short), 157–165.
- Manessi, F., & Rozza, A. (2018). Learning combinations of activation functions. ICPR 2018. doi:10.1109/ICPR.2018.8545362.
- Meng, K., Bau, D., Andonian, A., & Belinkov, Y. (2022). Locating and editing factual associations in GPT. NeurIPS 2022. arXiv:2202.05262.
- Merity, S., Xiong, C., Bradbury, J., & Socher, R. (2017). Pointer sentinel mixture models. ICLR 2017. arXiv:1609.07843.
- Michel, P., Levy, O., & Neubig, G. (2019). Are sixteen heads really better than one? NeurIPS 2019.
- Miller, E. (2024). Adding error bars to evals: a statistical approach to language model evaluations. arXiv:2411.00640.
- Narang, S., et al. (2021). Do transformer modifications transfer across implementations and applications? EMNLP 2021, 5758–5773.
- Nosek, B. A., Ebersole, C. R., DeHaven, A. C., & Mellor, D. T. (2018). The preregistration revolution. *PNAS*, 115(11), 2600–2606.
- Perez, E., Strub, F., de Vries, H., Dumoulin, V., & Courville, A. (2018). FiLM: visual reasoning with a general conditioning layer. AAAI 2018. doi:10.1609/aaai.v32i1.11671.
- Qian, S., Liu, H., Liu, C., Wu, S., & Wong, H.-S. (2018). Adaptive activation functions in convolutional neural networks. *Neurocomputing*, 272, 204–212.
- Ramachandran, P., Zoph, B., & Le, Q. V. (2017). Searching for activation functions. arXiv:1710.05941.
- Roller, S., Sukhbaatar, S., Szlam, A., & Weston, J. (2021). Hash layers for large sparse models. NeurIPS 2021. arXiv:2106.04426.
- Sainz, O., Campos, J., García-Ferrero, I., Etxaniz, J., Lopez de Lacalle, O., & Agirre, E. (2023). NLP evaluation in trouble: on the need to measure LLM data contamination for each benchmark. Findings of EMNLP 2023, 10776–10787.
- Shazeer, N. (2020). GLU variants improve transformer. arXiv:2002.05202.
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. ICLR 2017.
- So, D. R., Mańke, W., Liu, H., Dai, Z., Shazeer, N., & Le, Q. V. (2021). Primer: searching for efficient transformers for language modeling. NeurIPS 2021.
- Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: enhanced transformer with rotary position embedding. *Neurocomputing*, 568, 127063. doi:10.1016/j.neucom.2023.127063. (Preprint arXiv:2104.09864.)
- Sütfeld, L. R., et al. (2020). Adaptive blending units: trainable activation functions for deep neural networks. SAI 2020. doi:10.1007/978-3-030-52243-8_4.
- Vaswani, A., et al. (2017). Attention is all you need. NeurIPS 2017, 5998–6008.
- Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., & Shieber, S. (2020). Investigating gender bias in language models using causal mediation analysis. NeurIPS 2020.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. ICLR 2023.
- Wang, M., Wang, J., Xia, Y., Shen, K., & Zhong, S. (2026). More expressive feedforward layers: Part I. Token-adaptive mixing of activations. arXiv:2605.26647 (v1 2026-05-26; v3 2026-11-04). The arXiv comment states acceptance at NeurIPS 2026; no proceedings record was checked.
- Xue, F., et al. (2024). OpenMoE: an early effort on open mixture-of-experts language models. ICML 2024, PMLR 235, 55625–55655.
- Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization. NeurIPS 2019. arXiv:1910.07467.
- Zhang, F., & Nanda, N. (2024). Towards best practices of activation patching in language models: metrics and methods. ICLR 2024.

---

## Appendix A. Preregistration and deviations

**Preregistration.** The analysis plan is `prereg/analysis_plan.md` (v1.0, SHA-256 `317bdbd9…`), frozen before any
test evaluation. Its §9 records the amendments made before freezing, when no model results existed:
- **Reduced budgets** after measuring CPU throughput:
  - training 50M → 30M tokens;
  - sweep 5M → 3M tokens;
  - E2 permutation seeds 10 → 5 (all-layer) and 5 → 3 (single-layer);
  - dose grid 6 → 4 values on 128 windows, seed 1 only.
- **A data-preparation fix:** equation lines had been detected as article headers, which gave 62 test "articles"
  instead of 60.

**Deviations.** The full text is in `prereg/deviations.md` (append-only; SHA-256 at this draft `1533c2f8…`).

| ID | Date | What | Decided before test? | Effect |
|---|---|---|---|---|
| D1 | 2026-12-05 | added 13-gram contamination sensitivity (exploratory) | yes | adds Table 5 |
| D2 | 2026-12-06 | E2 permutation seeds averaged per token; S3 = 5-seed average | yes | S3, E5, exploratory E2/E4 |
| D3 | 2026-12-06 | E4 contrasts defined (gate-propagated; heterogeneity Wald) | yes | adds exploratory tests |
| D4 | 2026-12-06 | one exploratory BH family (630 tests) | yes | exploratory q-values |
| D5 | 2026-12-09 | Q-B interval: window-cluster primary, token bootstrap as sensitivity | no (after Q-A test; before Q-B training) | interval presentation only |
| D6 | 2026-12-10 (disclosure) | provenance-only reruns of moa_s2 dev and moa_s2/s3 test; byte-identical | n/a | none |
| D7 | 2026-12-10 | exploratory SwiGLU seed replication (seeds 2, 3) | no (post hoc) | adds §7.6 |

**Other disclosures:**
- **Verdict label.** `primary.json` carries an extra verdict field with a stronger label that the plan does not
  define. We report "Supported" only.
- **Stale defaults.** The stale configuration defaults are documented in an erratum (§5.3).
- **E5 choices.** Five E5 implementation choices are not stated in the plan (§6.5).
- **Untracked file.** `src/moa_causal/data/wikitext.py` was untracked when the MoA models were trained (§11.7).
- **Test token ids.** These were read before Gate B for data preparation and the overlap count (§5.2).
- **Article-header rule.** The rule in `src/moa_causal/data/wikitext.py` was written with reference to one raw
  test-split line, during data preparation and before the plan was frozen (§5.2). It is not a departure from the
  frozen plan and has no entry in `prereg/deviations.md`; it is recorded here and in the execution ledger (L27).
- **Stored test outputs.** While the reproducibility package was being built, the bytes of the 1,008 stored test-output arrays were hashed once; no
  values were read (§5.2; ledger L27).
- **Post hoc intervals.** The seed-level t-intervals in §7.1 and §7.6 are post hoc and not preregistered.
- **Full list.** The full disclosure list is `results/stage7_deviation_disclosure_matrix.md`.

## Appendix B. Experiments preregistered but not performed

| Item | Plan status | Classification (2026-12-10) | Reason |
|---|---|---|---|
| H (frozen-gate fine-tuning) | exploratory | future work; not performed | compute; would not establish training-from-scratch causality |
| OOD evaluation | exploratory | future work; not performed | no validated shift set prepared |
| Efficiency benchmark | not in plan | not justified | no claim depends on it |

## Appendix C. Claim-to-source evidence map

**The full matrix.** `paper/manuscript_final_claims.csv` lists every checked numerical claim in this paper. For each
one it gives:
- the section;
- the claim;
- the source artifact;
- the verification method;
- the status from the last run of `paper/scripts/check_manuscript_final.py`.

**The summary below** maps each group of claims to its evidence.

| Claim | Evidence |
|---|---|
| PE-A means, CIs, d_z, p, Holm p | `results/qa/aggregate_test/primary.json`; independently recomputed from the stored per-token arrays in `results/final_audit/out/phase2_independent_checks.json` (statistics only, by an implementation written by the authors; the experiment was not re-executed) |
| Verdict "Supported" | plan §6 rule applied to the above; `results/final_independent_scientific_audit.md` §2.1 |
| Lower bounds vs SESOI | `ci_low` in `primary.json` / 0.005: 33.05, 25.28, 23.97; smallest mean 0.12210 / 0.005 = 24.4 |
| Seed-level t-intervals (post hoc) | Student t (df = 2) over the three seed means: PE-A from `primary.json` (`mean`), D7 from `results/qb/pilot_losses.csv` (s1) and `rep_losses_devtest.csv` (s2, s3), column `diff_vs_moa` |
| Gain identity (§4.3) | algebra from the FFN definition; no data |
| Dictionary similarity (§4.2) | computed from the function definitions on uniform grids ([0, 6] and [−4, 4]); recomputed by `paper/scripts/check_manuscript_final.py`; no model data |
| FFN vs attention weights (§1.1) | 3 × 192 × 512 = 294,912 vs 4 × 192² = 147,456 per layer; arithmetic from §4.1 |
| 60 test articles | `prereg/FROZEN.json` |
| Hypotheses and decision rules (§3, §8) | `prereg/analysis_plan.md` §2, §6, §8 |
| Checkpoint validation (§5.4) | `results/checkpoint_validation_moa_s{1,2,3}.md` |
| Fresh-clone results (§11.6) | `reproducibility/07_hashes_and_line_endings.md`; `reproducibility/README.md` |
| Compute time (§11.7) | `reproducibility/02_environment.md`, `08_reproduction_limitations.md` item 11 |
| Native test NLL 4.1006 / 4.0783 / 4.0981 | means of `results/qa/moa_s{1,2,3}/test/native_nll.npy` (arrays, not in the repository); the same values are in `results/qb/pilot_losses.csv` (s1) and `results/qb_swiglu_rep/rep_losses_devtest.csv` (s1–s3) |
| S1–S3 values, ratio | `results/qa/aggregate_test/secondary.csv` |
| E3-gain, E3-comp, E1a–c, E3-swap means | `results/qa/moa_s{k}/test/summary.csv` |
| E2, E4 values, BH counts, Wald statistics | `results/qa/aggregate_test/exploratory_qa.csv`, `exploratory_all.csv` (column `wald`), `exploratory_family.json`; audit §2.3 |
| Routing descriptives | `results/qa/aggregate_test/routing_descriptives.csv` |
| E5 counts and coefficients | `results/qa/aggregate_test/e5_category_counts.json`, `e5_categories.csv`; boundary sensitivity in `results/final_test_statistical_audit.md` |
| Convergence gap G | `results/convergence_audit/e1d_moa_s{1,2,3}.json`; protocol `results/convergence_audit/PROTOCOL.md` |
| N1 | `results/final_dev_validation_report.md` §6; audit-set values in the convergence JSONs |
| D1 values | Table 5: `results/phase6_stage3/out/d1_independent.csv` (Stage 3 recomputation); mask counts: `results/phase6_stage3/out/d1_summary.json`; frozen-pipeline values: `results/qa/aggregate_test/d1_contamination_robustness.csv`; report: `results/final_D1_sensitivity_report.md` |
| Q-B values, P1 | `results/qb/pilot_losses.csv` (sha256 `98e15afa…`); `results/final_QB_execution_report.md` |
| SwiGLU replication | `results/qb_swiglu_rep/rep_losses_devtest.csv` (sha256 `62120d16…`); `results/qb_swiglu_rep/REPLICATION_RESULTS.md`; protocol `results/qb_swiglu_rep/PROTOCOL.md` |
| LR sweep losses | `results/lr_selection.json` |
| Parameter counts | `results/runs/<run>/manifest.json` (`n_params`) |
| Split sizes, overlap fractions | `prereg/FROZEN.json` (tokens, articles, hashes); `results/data_checks/contamination.json`; the local `data/processed/wikitext103/manifest.json` is gitignored |
| Literature statements | `research/literature_review.md`, `research/related_work_matrix.csv` |
| "No training-time benefit claimed" | design limitation: all interventions are inference-time (§6.2); Q-B is single-seed and descriptive (plan §1, §6), except the post hoc SwiGLU replication (§7.6), which compares terminal loss only |
| E5 implementation choices | `results/final_test_statistical_audit.md` §6 |
| Disclosures (test-id read, untracked source file, verdict label) | `results/stage7_deviation_disclosure_matrix.md` (X3, X5, X9) |
| Dataset licence statement | dataset card `README.md` of `Salesforce/wikitext` at revision `b08601e0…`, read 2026-12-11 |

## Appendix D. Detailed configuration and hashes

**Configuration.** Hyperparameters are in §4 and §5.3. Training configurations and the hash-checked queue files are in
`configs/`.

**Hashes.** The full values are in `prereg/FROZEN.json`:
- frozen plan `317bdbd9…`;
- `FROZEN.json` `b4769be3…`;
- tokeniser `fa6dbdb3…`;
- split files: train `4e69e24d…`, calibration `323ba9d8…`, dev `714a492c…`, test `7bcb996a…`.

**Checkpoint hashes:**
- **MoA `final.pt`:** in `results/qa/moa_s{1,2,3}/dev/manifest.json` (`final_pt_sha256`).
- **MoA `fit.pt`:** in the Q-A manifests (`provenance.fit_pt_sha256`).
- Both are listed in `results/final_execution_inventory.md`.
- **Q-B and replication arms:** `results/qb/provenance/<arm>.postflight.json` and
  `results/qb_swiglu_rep/provenance/<arm>.postflight.json`.
- The artifact inventory in `reproducibility/` collects them.

**Line endings.** Recorded hashes are of the original working-tree bytes on Windows.
- **Same in a fresh clone.** The analysis plan and the deviation log were LF there, and the tokeniser and split files
  are binary, so their hashes are the same in a fresh clone.
- **`FROZEN.json` differs.** It was CRLF: `b4769be3…` is its working-tree hash, and a fresh LF checkout gives
  `86d112e2…`.
- **How to check.** `reproducibility/07_hashes_and_line_endings.md` explains how to check either form.
- **Deviation log.** It is append-only, so its hash changes with each entry; at this draft it is `1533c2f8…`.

## Appendix E. Figures and tables: files and sources

Figures and table files are generated by scripts in `paper/scripts/` from tracked result files only. No value is
typed by hand. Table numbers below are those of this paper; `paper/tables/INDEX.md` uses the numbering of manuscript
v0.4, in which D1 is Table 7, Q-B Table 5 and D7 Table 6.

| Item | File (in `paper/`) | Source | Section |
|---|---|---|---|
| Figure 1. Design and interventions | `figures/fig01_design.png` | schematic; no data plotted (split sizes and counts in its labels are read from `prereg/FROZEN.json` and result files) | §6.1 |
| Figure 2. bi-MoA FFN and gain/composition | `figures/fig02_moa_ffn.png` | schematic; no data | §4.3 |
| Figure 3. PE-A by seed | `figures/fig03_pea.png` | `results/qa/aggregate_test/primary.json` | §7.1 |
| Figure 4. Constant and token-table gates | `figures/fig04_static_gates.png` | `results/qa/moa_s{1,2,3}/test/summary.csv` | §7.3.1 |
| Figure 5. Gate shuffling | `figures/fig05_shuffling.png` | `results/qa/aggregate_test/exploratory_qa.csv`, `secondary.csv` | §7.3.2 |
| Figure 6. Gain vs composition, and by layer | `figures/fig06_gain_comp.png` | `results/qa/moa_s{1,2,3}/test/summary.csv` (panel A); `results/qa/aggregate_test/exploratory_all.csv` (panel B, E4) | §7.2 |
| Figure 7. D1 all vs clean tokens | `figures/fig07_d1.png` | `results/phase6_stage3/out/d1_independent.csv` | §7.4 |
| Figure 8. Q-B and SwiGLU replication | `figures/fig08_qb.png` | `results/qb/pilot_losses.csv`, `results/qb_swiglu_rep/rep_losses_devtest.csv` | §7.5, §7.6 |
| Figure 9. Routing descriptives and frequency quintiles | `figures/fig09_routing.png` | `results/qa/aggregate_test/routing_descriptives.csv` (panels A–C); `results/qa/aggregate_test/e5_categories.csv` (panel D) | §7.3.5 |
| Table files | `tables/` | the same files; `paper/tables/INDEX.md` maps each file to its manuscript table | — |

## Appendix F. Additional tables

**Q-B on dev.** Δ vs moa_s1 is swiglu −0.0555, la +0.0388, gain −0.0067 and comp +0.0069; window-cluster intervals
are in `results/qb/pilot_losses.csv`. The intervals for la, swiglu and comp exclude 0 in the direction of the
estimate, and so does gain's (interval [−0.0101, −0.0033]).

**Where the tables are.** Training configuration, split and statistics tables are in `paper/tables/`:
- `tab01_model_config` to `tab03_training`;
- `tab08_statistics`;
- `tab09_deviations_limitations`.

## Appendix G. Reimplementation decisions

The source paper released no code. Choices it leaves unstated are recorded as R1–R7
(`docs/architecture/reimplementation_decisions.md`), from its v1 text. Its v3 (2026-11-04) was not compared with this
reimplementation.

| ID | Decision | Basis in the source paper (v1) |
|---|---|---|
| R1 | Gate input = FFN input a = RMSNorm(h) | gates take the FFN input; consistent |
| R2 | sigmoid(uₖᵀa), no bias; one scalar per activation per token, shared across hidden channels | Eq. 9; sigmoid best in its Table 2 |
| R3 | Dictionary GELU (exact), SiLU, ReLU², LeakyReLU (slope 0.01), tanh, ReLU on both branches; no identity | "favour the largest dictionary"; LeakyReLU slope and GELU form unstated |
| R4 | Gate vectors N(0, 0.02²); LA coefficients initialised to 1.0 | stated |
| R5 | No weight decay on gate and mixing parameters | unstated |
| R6 | Other weights N(0, 0.02²); residual-output projections N(0, (0.02/√(2L))²) | unstated (GPT-2 convention) |
| R7 | Scale: d = 192, L = 4, context 256, CPU fp32 | the paper uses ≥ 0.12B parameters and context 1,024 |

**Erratum.** R7 in the decisions file still records a 50M-token budget and "~35×" smaller. Every run used 30M tokens
(§5.3; `docs/errata_2026-12-10_scale_defaults.md`), and the parameter ratio is about 36 (§4.4). The file is left
unedited; this appendix records the correction.

## Appendix H. Changes from manuscript v0.4

**No experimental result, interval, p-value or verdict changed.** Manuscript v0.4 (`paper/manuscript.md`, commit
`6177509`) is unchanged and remains the historical version; its version history (v0.2–v0.4) is in its Appendix F.

**Changes:**
- **Structure.** The paper is reorganised into its present section structure.
  - New: §3 (preregistered expectations vs observed outcomes, with the frozen decision rules) and §8 (an expected vs
    observed table with interpretation).
  - Expanded: §2 (related work by topic), §5 (test-split handling, checkpoint validation, resume methodology), §9
    (discussion) and §11 (repository structure and commands).
  - Tables are renumbered in order of appearance: D1 is now Table 5, Q-B Table 6 and D7 Table 7.
- **Central framing.** The separation of mechanism dependence from predictive benefit is stated as the main
  contribution (abstract, §1.3, §1.6, §9.2, §12). This framing is the plan's own: P1 prescribes it.
- **F1.** v0.4 said that layer-0 gates are close to a function of the input token "by construction" (abstract, §10.2,
  §17, §18). That overstated the argument, because the layer-0 FFN input includes a context-dependent attention update.
  It is now stated as an empirical finding: the token table explains 97–98% of layer-0 gate variance on test, and the
  architecture makes this plausible (§7.2, §7.3.5, §9.1, §12.1).
- **F2.** v0.4 said that four dictionary functions "nearly coincide" for positive inputs (§10.2, §11.3, §15 item 26,
  §16). That is accurate for ReLU and LeakyReLU, which are identical there, but not for GELU and SiLU. Their maximum
  absolute differences from ReLU on [0, 6] are 0.17 and 0.28; they are highly correlated with ReLU (≥ 0.998 on [−4, 4])
  but not identical. These values were computed from the function definitions (§4.2).
- **F3.** v0.4 §17 said that the gain-only control "matched MoA". It now says: matched on test, and slightly better on
  dev (interval excluding 0) (§7.5, §9.2).
- **References.** The two references marked † in v0.4 (RoFormer, RMSNorm) were checked against the ScienceDirect and
  NeurIPS 2019 records; the RoFormer DOI was added.
  - The Wang et al. (2026) entry now attributes the NeurIPS 2026 acceptance to the arXiv comment.
  - Five matrix references not cited in v0.4 are now cited in §1–§2 and §9: Adlam et al., Geva et al., Hu et al.,
    Perez et al. and Ramachandran et al.
- **New statements, each checked by script:**
  - the dictionary similarity values (§4.2);
  - the FFN-to-attention weight ratio (§1.1);
  - the Q-B dev interval for gain (Appendix F).
- **Limitations.**
  - Merged: the v0.4 list of 28 items is merged into 27, combining the E5 items and the window-uncertainty items.
  - Added: AI-assisted implementation and drafting, and literature coverage.
  - Removed: the "two unverified references" item, now resolved.
- **§13.** A structured author-contribution placeholder, which the authors must complete.
- **Companion reproducibility note.** The stale sentence in `reproducibility/08_reproduction_limitations.md` §5, which
  said the article-header rule was not mentioned in the manuscript, was corrected with a dated note (F4).
