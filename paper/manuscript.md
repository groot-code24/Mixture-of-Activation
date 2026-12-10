# MoA-Causal: A Causal Functional Analysis of Token-Adaptive Activation Routing in Transformer Feed-Forward Networks

*Draft v0.2, 2026-12-11. Anonymous authors (double-blind draft). Not submitted.*

> **Draft status.** Every number in this draft is transcribed from a verified result file named in Appendix C. v0.2
> adds the exploratory SwiGLU seed replication (deviation D7), evaluated on dev and, after approval, on test. Figures
> are referenced by number; Phase 6 generates them by script from the same files.

---

## Abstract

Mixture of Activations (MoA) replaces the fixed nonlinearity of a transformer feed-forward network (FFN) with a
token-dependent, sigmoid-gated mixture over a dictionary of activation functions. Prior work asks whether this
improves model quality. We ask a different question: **does a trained MoA model functionally depend on the
token-adaptivity of its gates at inference time, and if so, what carries that dependence?**

**Setup.** We trained three bi-MoA language models: 4 layers, d = 192, 3.35M parameters, three training seeds, 30M
tokens of WikiText-103 each, on CPU. Under a preregistered plan, we replaced the native gates on the held-out test
split (1,256 windows of 256 tokens) with:
- constant gates fitted on a separate calibration split;
- a token-identity lookup table;
- permuted gates;
- gates whose per-token gain or per-token composition was fixed.

**Results.**
- **Primary endpoint.** Replacing the native gates with the best fitted constants raises test NLL by 0.168, 0.129
  and 0.122 nats/token in the three seeds. Window-cluster bootstrap 95% CIs: [0.165, 0.171], [0.126, 0.131] and
  [0.120, 0.124]. Each Holm-adjusted randomisation p is at the resolution floor of 3/10,001. Each effect is at least
  24 times the preregistered smallest effect size of interest (0.005 nats).
- **Token identity.** A table keyed on the input token recovers most of this gap: it leaves 0.016 nats, 10–13% of the
  constant-gate effect.
- **Context.** Shuffling gates among positions that share the same token still costs 0.029 nats.
- **Gain vs composition.** Fixing the per-token gain hurts more than fixing the per-token composition, by 0.17–0.25
  nats.
- **Contamination.** The primary result changes by at most 0.0005 nats when test targets whose preceding 13-gram
  occurs in train are excluded.

**Interpretation and key limitation.** These are inference-time interventions on fixed weights. They show what the
trained models use, not what gating contributes during training. In a single-seed descriptive pilot at matched
data and steps, the MoA model did **not** reach lower test loss than a SwiGLU baseline (−0.072 nats in SwiGLU's
favour). As the plan prescribes, we therefore report the result as the gate dependence of a model that does not
benefit from its gates relative to SwiGLU at this scale. In an exploratory, post hoc
replication with two more SwiGLU seeds, SwiGLU had lower test NLL than MoA in each of three paired training seeds at
this scale (Δ −0.072 to −0.082). All results come from small models on one corpus.

---

## 1. Introduction

### 1.1 Why token-adaptive activation routing is interesting

The FFN of a standard transformer applies one fixed nonlinearity, such as ReLU, GELU or a gated variant like SwiGLU,
to every token (Vaswani et al., 2017; Hendrycks & Gimpel, 2016; Shazeer, 2020).
- **Learnable activations.** A long line of work makes the activation itself learnable (Agostinelli et al., 2015;
  Manessi & Rozza, 2018; Apicella et al., 2021).
- **Input-dependent activations.** Another line makes the activation input-dependent (Chen et al., 2020; Ma et al.,
  2021).
- **MoA.** Mixture of Activations (MoA; Wang et al., 2026) combines both ideas inside a language-model FFN. Each
  token computes sigmoid gates over a dictionary of activation functions, and the FFN applies the gated mixture.
  - The source paper reports expressivity separations between fixed activations, input-independent learnable
    mixtures (LA) and MoA.
  - It also reports lower terminal loss than tuned baselines at 0.12B–2B parameters.

Token-adaptive routing raises a question that a loss comparison cannot answer: what does the trained network actually
do with its gates? A model could:
- learn gates that vary from token to token but contribute little, so that a well-chosen constant would serve almost
  as well;
- rely on gates that depend only on token identity, a lexical lookup;
- use gates that carry contextual information beyond the current token.

These possibilities have different implications for interpretation and for design.

### 1.2 Two different hypotheses

This paper separates two questions that are easily conflated:
1. **Dependence (Q-A):** *Does the trained model functionally depend on token-adaptive activation selection?*
2. **Benefit (Q-B):** *Does token-adaptive activation selection improve model quality?*

They are logically independent:
- A model can depend heavily on a mechanism that, at training time, gives no advantage over an alternative
  architecture. The optimiser shapes the rest of the network around whatever mechanism is present.
- Conversely, a beneficial mechanism could act early in training and leave little inference-time dependence.

Our confirmatory question is Q-A. Q-B appears only as a preregistered, single-seed, descriptive pilot, plus a post
hoc replication of one of its arms (§12.2). We never combine the two into one conclusion.

### 1.3 Contributions

To our knowledge, and within the limits of a non-systematic literature search (§3), this work contributes:
1. **A preregistered intervention study of MoA gates.** It is confirmatory for one primary endpoint: native gates vs
   the best constant gates fitted on held-out calibration data. That is an application of the optimal-ablation idea
   of Li & Janson (2024) to activation-mixing gates.
2. **A decomposition of the gates into a per-token gain and a per-token composition**, with interventions that fix
   each component separately.
3. **A lexical-vs-contextual analysis by intervention:** a token-identity gate table and token-matched shuffling.
   It parallels, by a different method, the observation that mixture-of-experts routing is largely token-determined
   (Xue et al., 2024).
4. **An evidence record built for audit.** It includes:
   - a frozen analysis plan;
   - window-level inference with Holm and Benjamini–Hochberg control;
   - three independent statistical re-implementations;
   - a contamination sensitivity analysis;
   - a public deviation log.

We do **not** claim that MoA is better or worse than SwiGLU in general, any efficiency benefit, any training-time
causal effect of the gates, or any generalisation beyond this corpus and scale.

---

## 2. Research questions and hypotheses

The analysis plan (`prereg/analysis_plan.md`, v1.0) was frozen, and its SHA-256 recorded, before any evaluation on the
test split.

**Q-A (dependence, inference time; confirmatory).** In a trained bi-MoA model:
- How much predictive dependence on the gates is token-specific beyond the best constant gates?
- How much of it is lexical (token identity) rather than contextual?
- Is it carried by per-token gain or by per-token composition?

**Q-B (benefit, training time; pilot).** Do MoA, the static mixture (LA), a gain-only control, a composition-only
control and SwiGLU differ in terminal loss at matched data and steps? One seed per arm, descriptive only, with no
inferential claim.

**Hypotheses (to test, not assumed):**
- **H-A1:** Δ_adapt, the ΔNLL from replacing native gates with optimal constant gates in all layers, exceeds the
  smallest effect size of interest (SESOI = 0.005 nats/token).
- **H-A2:** a token-identity gate table recovers most, but not all, of the native loss. Routing is substantially but
  not purely lexical.
- **H-A3:** fixing the per-token gain hurts more than fixing the per-token composition. This was motivated by the
  source paper's v1 Table 2, where softmax-normalised bi-MoA matched bi-LA and sigmoid bi-MoA was better.

The plan commits to reporting null outcomes with equal prominence.

**Confirmatory verdict rule for the primary endpoint PE-A (= H-A1):**
- *Supported* if every seed has Holm-adjusted p < 0.05 and mean > SESOI.
- *Redundant* if every seed is TOST-equivalent within ±SESOI.
- *Inconclusive* otherwise.

---

## 3. Related work (summary)

The full review is in `research/literature_review.md`, with one row per source in `research/related_work_matrix.csv`.
It was not a systematic review.

**Activation functions.** Trainable and adaptive activations have a long history (Agostinelli et al., 2015; Manessi &
Rozza, 2018; Qian et al., 2018; Sütfeld et al., 2020; Apicella et al., 2021). Some are input-conditioned (Chen et al.,
2020; Ma et al., 2021). In transformers, gated linear units such as SwiGLU are standard strong baselines (Dauphin et
al., 2017; Shazeer, 2020; So et al., 2021), although architecture modifications often fail to transfer across
implementations (Narang et al., 2021). MoA (Wang et al., 2026) is the architecture we study. We reimplemented it from
its v1 text because no code was released.

**Conditional computation and routing.** Sparse mixture-of-experts models route tokens to experts (Bengio et al.,
2013; Shazeer et al., 2017; Fedus et al., 2022). Hash routing fixes each token's expert by its identity (Roller et
al., 2021), and OpenMoE reports that learned routing is mostly decided by token identity (Xue et al., 2024). Our
lexical-share analysis asks the analogous question for activation-mixing gates, by intervention rather than by
routing statistics. MoA gates are dense and continuous, not discrete expert choices.

**Interventions and ablations.** Activation patching and causal mediation analyses measure a component's role by
replacing its activations (Vig et al., 2020; Geiger et al., 2021; Meng et al., 2022; Wang et al., 2023; Conmy et al.,
2023). Zhang & Nanda (2024) show that conclusions depend on the replacement value and the metric. Li & Janson (2024)
propose *optimal ablation*: replacing a component with the constant that minimises expected loss. Our primary
endpoint uses the same idea: constants fitted on calibration data. We developed it from the plan's own logic, but Li &
Janson is the methodological antecedent and we present our endpoint as an application of it. Earlier
ablation studies include head pruning (Michel et al., 2019) and the remove-and-retrain critique (Hooker et al., 2019).
That critique is relevant because our interventions are inference-time only.

**Evaluation statistics.** Bootstrap methods (Efron & Tibshirani, 1993) and their clustered form (Field & Welsh,
2007) underlie our window-level inference. We follow guidance on significance testing in NLP (Berg-Kirkpatrick et
al., 2012; Dror et al., 2018) and on clustered error bars for language-model evaluations (Miller, 2024). Equivalence
tests follow Lakens (2017); multiplicity control uses Holm (1979) and Benjamini & Hochberg (1995). Variance across
training runs is often comparable to reported differences (Dodge et al., 2020; Bouthillier et al., 2021), which is
why Q-B is not used for inferential claims. Preregistration follows Nosek et al. (2018).

**Data contamination.** Overlap between test and training text can inflate evaluation (Lee et al., 2022; Magar &
Schwartz, 2022; Sainz et al., 2023). Our sensitivity analysis (§13) excludes test targets whose preceding 13-gram
occurs in train.

---

## 4. Experimental setup (overview)

The study was run on one Windows laptop: CPU only, 4 cores and 8 threads, fp32, with deterministic algorithms.
- **Q-A:** 3 MoA models (seeds 1–3).
- **Q-B pilot:** 4 comparison models at seed 1 (LA, SwiGLU, gain-only, composition-only).
- **Post hoc replication:** 2 more SwiGLU models (seeds 2 and 3), each paired with the MoA model of the same seed.

All runs share the architecture, data, token budget, optimiser and learning rate, and differ only in the FFN type.
Every run records the git commit, the tree state, source and configuration hashes, data and tokenizer hashes, the
seed, the environment, and the start and end times (Appendix C).

**Figure 1** (Phase 6) gives the design and intervention overview.

---

## 5. Model architecture

### 5.1 Backbone

A Llama-style decoder:
- 4 layers, model width d = 192, 4 attention heads;
- FFN hidden width d_ff = 512;
- vocabulary 8,192, context 256;
- RMSNorm pre-normalisation, rotary position embeddings and tied input/output embeddings (Zhang & Sennrich, 2019; Su
  et al., 2024).

### 5.2 bi-MoA FFN

For FFN input a = RMSNorm(h), the FFN computes two projections y = W₁a and z = W₂a, both in ℝ^{d_ff}. The output is

  FFN(a) = W₃ [ (Σₖ ρₖ(a) φₖ(y)) ⊙ (Σₖ πₖ(a) φₖ(z)) ],

where:
- φ₁…φ₆ is the activation dictionary: GELU (exact), SiLU, ReLU², LeakyReLU (slope 0.01), tanh and ReLU;
- ρₖ(a) = σ(vₖᵀa) and πₖ(a) = σ(uₖᵀa) are sigmoid gates without bias, one scalar per activation, per branch and per
  token, shared across hidden channels.

Each token therefore carries a gate vector g ∈ (0,1)¹² per layer. Every choice the source paper leaves unstated is
recorded as decisions R1–R7 (`docs/architecture/reimplementation_decisions.md`), including:
- gate input = FFN input;
- gate initialisation N(0, 0.02²);
- no weight decay on gate parameters, since decay would bias gates toward a constant, the very thing under study.

**Gain/composition decomposition.** For each branch, the gain is s = Σₖ gₖ and the composition is p = g / s, a
distribution over the six activations. The gates are exactly g = s·p, so either component can be fixed while the
other is kept.

### 5.3 Comparison arms (Q-B)

| Arm | FFN | Parameters |
|---|---|---|
| `moa` | bi-MoA, sigmoid gates (above) | 3,353,280 |
| `la` | bi-LA: input-independent learned coefficients (init 1.0) | 3,344,112 |
| `gain` | static learned composition × per-token sigmoid gain per branch | 3,345,648 |
| `comp` | per-token softmax composition × static learned gain per branch (init K/2) | 3,353,288 |
| `swiglu` | SwiGLU, same W₁, W₂, W₃ shapes | 3,344,064 |

`gain` and `comp` are our controls, not part of the source paper. Their initial effective activation weights equal
MoA's (0.5 each). Parameter counts are taken from the training manifests; MoA's gate vectors add 9,216 parameters
over SwiGLU. The models are about 36 times smaller than the source paper's smallest (0.12B).

---

## 6. Dataset and data splits

**Data.** WikiText-103-raw-v1 (Merity et al., 2017), Hugging Face `Salesforce/wikitext`, at a pinned revision. All
splits are by article.

| Split | Source | Articles | Tokens | Role |
|---|---|---|---|---|
| train | official train minus the calibration carve-out | 27,929 | 132,262,726 | training only (each run uses 30M tokens) |
| calibration | official-train articles with sha256(title ∥ index) mod 100 < 2; never trained on | 543 | 2,476,069 | gate statistics, fitted constants, token tables, frequency quintiles |
| dev | official validation | 60 | 281,390 | LR selection, λ selection, debugging |
| test | official test | 60 | 321,623 | final endpoints only |

**Tokenisation.** A byte-level BPE tokenizer with an 8,192-token vocabulary, trained on train only. The tokenizer
file and all split files are hash-frozen. Articles are packed into streams with one EOS between articles.

**Evaluation windows.** Every non-overlapping window of 256 input tokens (+1 target) from the start of a split:
- test: 1,256 windows, 321,536 scored targets;
- dev: 1,099 windows, 281,344 targets;
- calibration fits: 9,672 windows.

**Overlap.** The splits are article-disjoint, but 6.90% of test 13-grams (4.76% of dev 13-grams) also occur in train,
as shared Wikipedia phrasing (§13.1).

---

## 7. Training protocol

| Setting | Value |
|---|---|
| Optimiser | AdamW (β = 0.9, 0.95); weight decay 0.1 on 2-D non-gating weights only |
| Schedule | 2% linear warm-up, cosine decay to lr/20 |
| Batch | 16,384 tokens per step |
| Budget | 30M tokens = 1,831 steps (≈ 9 tokens per parameter) |
| Learning rate | 0.002 (selection below) |
| Precision and determinism | fp32, deterministic algorithms, 8 threads, gradient clip 1.0 |
| Seeds | the seed sets initialisation and data order; seed k gives the same data order for every arm |

**Learning-rate selection (preregistered).** A grid of {2e-3, 4e-3, 8e-3} was run for `moa`, `la` and `swiglu` on
3M-token runs at seed 0, scored by final loss on 128 fixed dev windows.
- 0.002 was selected for all three. Its sweep losses were moa 5.705, la 5.769 and swiglu 5.896.
- `gain` and `comp` inherit the `moa` LR by rule.
- Each arm's optimum at 30M tokens is unknown.

**Note on stale defaults.** The repository's base configuration file still lists 50M tokens and LR 0.004, and one
design note says 50M. Every run used 30M tokens and LR 0.002, set by hash-checked queue files and verified after
training. The base file is left unedited because its hash is part of the recorded provenance; an erratum documents
this (`docs/errata_2026-12-10_scale_defaults.md`).

**Operational events.**
- A battery shutdown interrupted `swiglu_s1` at step 1,068. It resumed from its step-957 checkpoint, and the 111
  recomputed steps were bit-identical to the superseded records.
- `moa_s1` also has a verified bit-identical resume overlap.
- A manual power-off interrupted `swiglu_s3` at step 1,587. It resumed from its step-1,500 checkpoint, and the 87
  recomputed steps were bit-identical to the superseded records.

---

## 8. Intervention design

All interventions act on the gate tensors only. Weights are frozen, and every constant comes from the calibration
split.

**ΔNLL convention.** ΔNLL = NLL(intervened) − NLL(native), per target token; positive means worse.

| ID | Intervention | Question it addresses |
|---|---|---|
| E1a | global mean gate (all layers, all tokens) | naive constant |
| E1b | per-layer mean gate | naive per-layer constant; E1d's starting point |
| E1c | per-layer mean gain × dominant-activation frequency | heuristic constant |
| **E1d** | **constants c* = σ(θ) minimising calibration NLL, with the model frozen.** Fitted jointly for all layers (Adam, lr 0.05, 300 steps × 16 windows, seed 0), and separately per layer for E4 | **best constant gates: the primary endpoint** |
| E1e | token-ID table: the calibration mean gate for each input token, shrunk to the layer mean with λ ∈ {1, 10, 100, 1000} chosen on dev (λ = 1 chosen in all seeds) | lexical share |
| E2 | native gates permuted over positions: `across` (all positions), `within` (within a window), `position` (same t), `token` (same input id). `joint` uses one permutation for all layers; `indep` permutes each layer separately. 5 permutation seeds (all-layer) or 3 (single-layer), averaged per token (D2) | context alignment |
| E3-gain | keep the composition p(a); fix the gain to the calibration mean gain | gain's role |
| E3-comp | keep the gain s(a); fix the composition to the calibration mean composition | composition's role |
| E3-swap | within each branch, swap the largest and smallest gate | identity of the top activation |
| E3-dose | gate coordinate k ← clip(gₖ + δ, 0, 1), δ ∈ {±0.1, ±0.2}, each layer × 12 coordinates; first 128 test windows; seed 1 only | local sensitivity |
| E4 | E1b, E1d (per-layer fit), E2-across, E3-gain and E3-comp applied to one layer at a time, as a *total* effect (downstream recomputed) and a *direct* effect (downstream gates clamped to native) | layer localisation |

**What these interventions can establish.** They measure *functional dependence*: how much the fixed, trained network's
predictions degrade when the gates are replaced. Because the weights are fixed, a positive effect means the rest of the
network is adapted to token-varying gates and cannot use the replacement equally well.

**What they cannot establish:**
- **No training-time contribution.** They say nothing about whether gating helped training, or whether a network
  trained with constant gates would be worse. The preregistered fine-tuning experiment (H) that would partly address
  this was not run (§14).
- **Off-distribution states.** A replacement moves downstream activations off the training distribution, so part of
  any effect may reflect that shift rather than the information the native gates carry. Fitting the constants (E1d)
  rather than using means (E1a–c) reduces this concern for the primary endpoint but does not remove it.
- **"Direct" is not mediation.** E4's "direct" effect clamps downstream *gates*, not downstream *states*, so total
  minus direct is a gate-propagated component at fixed weights, not a causal-mediation effect (deviation D3).

---

## 9. Statistical methodology

**Unit of analysis.** The evaluation window: 1,256 per seed on test, 128 for E3-dose. Tokens within a window share
article and context and are never treated as independent observations. Each training seed is analysed separately.
Permutation seeds are draws from an intervention's randomisation distribution; they are averaged per token and never
counted as replicates (D2).

**Within-model inference:**
- **Interval:** window-cluster bootstrap, B = 10,000, 95% percentile interval.
- **Test:** two-sided sign-flip randomisation test on window-level mean differences, 10,000 flips. The smallest
  attainable p is 1/10,001.
- **Effect size:** d_z on window means.
- **Equivalence:** TOST, with the 90% CI inside ±SESOI.
- **SESOI:** 0.005 nats/token, half the smallest MoA improvement reported in the source paper's v1.

**Multiplicity:**
- **PE-A:** Holm across the three seeds.
- **Secondary family (S1–S3):** Holm within the family, per seed.
- **Exploratory family:** every remaining test (E1a–c, averaged E2 variants, E3-swap, E3-dose, E4 effects, contrasts and
  layer-heterogeneity tests, and E5 category coefficients) in one Benjamini–Hochberg family at FDR 0.05: 630 tests
  (D4).

**Cross-seed claims** require agreement across all three training seeds. No test across seeds is performed.

**Secondary endpoints:**
- **S1 (lexical share):** ΔNLL(E1e), and the ratio ΔNLL(E1e) / Δ_adapt (interval only).
- **S2 (gain vs composition):** ΔNLL(E3-gain) − ΔNLL(E3-comp), paired per window.
- **S3 (context alignment):** ΔNLL(E2 `token`, joint), the 5-permutation average.

**E5 token categories (exploratory).** For E1d, E1e, E2-across-joint, E3-gain and E3-comp, an OLS regression of
per-token ΔNLL on the category indicator, native NLL, log calibration frequency and position-bin dummies, with
window-clustered (CR1) standard errors. The target-token categories were fixed before test evaluation:
- `eos`, `number`, `punct`, `word_initial`, `continuation`, `cap_mid`;
- calibration-frequency quintiles;
- position bins.

Categories are descriptive strata, not causal variables.

**Q-B (PE-B):**
- **Estimate:** the difference in mean test NLL between each arm and `moa_s1`.
- **Interval:** window-cluster bootstrap 95% interval (B = 10,000, seed 0), with a token bootstrap (seed 1) as
  sensitivity (D5).
- These intervals capture evaluation noise for fixed trained models only, not training variance. No hypothesis test is
  declared.

**Independent verification.** Every confirmatory and secondary statistic, all 630 exploratory tests, the D1 mask and
the Q-B differences were recomputed by code that imports nothing from the project pipeline, in three stages:
- a different bootstrap random stream;
- a separate contamination mask with 128-bit hashing;
- a Dirichlet (Bayesian) bootstrap with t-intervals.

Point estimates agree to < 1e-9. Interval endpoints agree within Monte Carlo error: ≤ 1.7e-4 for PE-A and ≤ 3.2% of
the interval width for exploratory rows.

**Timeline integrity:**
- All selection and calibration decisions were made before the first model evaluation on test (2026-12-08 19:14
  IST): LR, fitted constants, λ, and deviations D1–D4.
- D5, the Q-B interval method, was decided after the Q-A test results and before any Q-B arm was trained. It changes no
  point estimate.
- D7, the SwiGLU replication, is post hoc.

---

## 10. Confirmatory results (Q-A)

### 10.1 Primary endpoint PE-A

**Table 1.** PE-A = ΔNLL(E1d joint constants, all layers) on test. n = 1,256 windows (321,536 targets) per seed;
window-cluster bootstrap 95% CI; two-sided sign-flip p with 10,000 flips; Holm across the three seeds.

| Seed | Native NLL | PE-A (nats/token) | 95% CI | d_z | p (raw) | p (Holm) | Mean / SESOI |
|---|---|---|---|---|---|---|---|
| moa_s1 | 4.1006 | 0.16801 | [0.16527, 0.17071] | 3.36 | 1/10,001 | 3/10,001 | 33.6 |
| moa_s2 | 4.0783 | 0.12877 | [0.12641, 0.13111] | 3.06 | 1/10,001 | 3/10,001 | 25.8 |
| moa_s3 | 4.0981 | 0.12210 | [0.11983, 0.12434] | 2.97 | 1/10,001 | 3/10,001 | 24.4 |

**Verdict under the preregistered rule: Supported.**
- Every seed has Holm p < 0.05 and a mean above SESOI.
- No seed is TOST-equivalent.
- No sign flip out of 10,000 reached the observed statistic in any seed. The p-values are therefore bounds set by the
  number of flips, not estimates of how extreme the effect is.

**Interpretation.** In all three trained models, replacing the native token-adaptive gates with the best fitted
constant gates raises test loss by 0.12–0.17 nats/token, about 3–4% of native NLL. These models functionally depend on
the token-adaptivity of their gates at inference time, relative to the fitted constants. The magnitude varies across
seeds (0.122–0.168): the dependence is consistent in sign and size class, but its exact size is seed-dependent.

**How good are the constants?** A diagnostic convergence audit (calibration data only; protocol written before it was
run) continued the optimisation from the frozen constants for 400 more steps at a lower learning rate and larger batch.
- **Gap G** = calibration NLL(frozen constants) − best continued NLL: 0.00110, 0.00107 and 0.00086 nats/token in the
  three seeds. All are below SESOI (0.005).
- **Share achieved:** the frozen fit achieved 99.1–99.2% of the improvement from the layer-mean start to the best
  continued point.
- **G is a lower bound,** because the continuation was still improving at its last step. PE-A is therefore measured
  against the preregistered fitted constants, not proven-optimal ones. Better constants could reduce it slightly; the
  audit gives no indication that they would reduce it by more than a small fraction.

### 10.2 Secondary family (S1–S3)

**Table 2.** Secondary endpoints on test (nats/token; 95% window-cluster CI; n = 1,256 windows per seed). All nine
tests have raw p = 1/10,001 and Holm p = 3/10,001.

| Endpoint | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| S1 ΔNLL(E1e token table) | 0.01614 [0.01540, 0.01686] | 0.01667 [0.01590, 0.01743] | 0.01631 [0.01554, 0.01706] |
| S1 ratio E1e / E1d (interval only) | 0.096 [0.092, 0.100] | 0.129 [0.124, 0.135] | 0.134 [0.128, 0.139] |
| S2 ΔNLL(E3-gain) − ΔNLL(E3-comp) | 0.24728 [0.24296, 0.25165] | 0.19271 [0.18896, 0.19646] | 0.16575 [0.16231, 0.16927] |
| S3 ΔNLL(E2 token-matched, joint; 5-perm avg) | 0.02851 [0.02771, 0.02931] | 0.02951 [0.02871, 0.03029] | 0.02916 [0.02833, 0.03001] |

**S1, lexical share (H-A2).** A gate table keyed only on the input token, built on calibration data, leaves 0.016
nats/token of loss. That is 10–13% of the constant-gate effect, so token identity alone recovers 87–90% of the gap
between constant and native gates. The remaining 0.016 nats is positive and exceeds SESOI in every seed. Consistent
with H-A2, routing is substantially but not purely lexical. The table is a smoothed calibration mean, so some of the
residual may reflect estimation error for rare tokens rather than context.

**S3, context beyond token identity.** Shuffling gates among positions that share the same input token keeps the
token-to-gate association and breaks any further dependence on context. It costs 0.029 nats/token in every seed, which
indicates that the gates carry some context information the models use. A single-permutation sensitivity (seed 0 only)
gives 0.028–0.030.

**S2, gain vs composition (H-A3).** Fixing each token's gain at the calibration mean, while keeping its composition,
costs far more than the reverse:
- E3-gain: 0.281, 0.220 and 0.192;
- E3-comp: 0.034, 0.027 and 0.026;
- differences: 0.166–0.247.

This supports H-A3. The two interventions fix their component at a calibration *mean*, not a fitted optimum, so their
absolute sizes are not comparable to E1d. E3-gain exceeds E1d in every seed, which shows that a mean gain combined with
native composition is a worse replacement than jointly fitted constants.

---

## 11. Exploratory results

Every result in this section is exploratory. Q-values are from the single 630-test BH family (D4): 551 of the 630
tests are discoveries at FDR 0.05, and six of them have q in [0.040, 0.050). Unless stated, n = 1,256 windows per
seed.

### 11.1 Naive constants (E1a–c) versus fitted constants (E1d)

**Table 3.** ΔNLL on test (nats/token).

| Seed | E1a global mean | E1b layer mean | E1c freq-weighted | E1d fitted (PE-A) |
|---|---|---|---|---|
| moa_s1 | 0.233 | 0.313 | 0.312 | 0.168 |
| moa_s2 | 0.188 | 0.262 | 0.251 | 0.129 |
| moa_s3 | 0.166 | 0.217 | 0.252 | 0.122 |

Fitting the constants roughly halves the cost of the per-layer mean (E1b → E1d: ratios 0.49–0.56), so an effect
measured against per-layer-mean replacement would overstate dependence by about a factor of two (about 1.4 times for
the global mean, E1a). This is the reason the plan made the fitted constant
primary, and it agrees with the argument for optimal ablation (Li & Janson, 2024).

### 11.2 Gate shuffling (E2)

Shuffling gates across positions removes all token-gate alignment. It costs:
- `across`/joint: 0.373, 0.288, 0.272;
- `indep`: 0.401, 0.313, 0.299;
- `within`-window: 0.363, 0.280, 0.263;
- `position`: 0.369, 0.285, 0.269.

All of these exceed the fitted-constant effect. Token-matched shuffling costs only about 0.03 (`token`/joint: S3;
`token`/indep: 0.031–0.032). The ordering is the same in every seed: token-matched ≪ fitted constant < mean constant
≲ unrestricted shuffle. Shuffling within a window and by position costs about as much as shuffling across the whole
split, so the gates' value is not explained by window-level topic or absolute position.

### 11.3 Gate structure (E3-swap, E3-dose)

- **E3-swap.** Swapping the largest and smallest gate within each branch costs 0.314, 0.336 and 0.300 nats/token.
- **E3-dose** (moa_s1 only, the first 128 windows, 192 conditions): 154 of 192 conditions are BH discoveries. Four of
  the six borderline discoveries are dose conditions at δ = +0.1; one of them (layer 1, coordinate 5) flips across
  implementations at q ≈ 0.05. Dose results are single-seed and are not interpreted further.

### 11.4 Layer localisation (E4)

**Table 4.** Single-layer total effects on test (ΔNLL, nats/token; one layer intervened, the others native).

| Seed | Intervention | L0 | L1 | L2 | L3 |
|---|---|---|---|---|---|
| moa_s1 | E1d per-layer fit | 0.136 | 0.030 | 0.011 | 0.012 |
| moa_s2 | E1d per-layer fit | 0.108 | 0.021 | 0.009 | 0.009 |
| moa_s3 | E1d per-layer fit | 0.084 | 0.035 | 0.010 | 0.011 |
| moa_s1 | E3-gain | 0.255 | 0.029 | 0.010 | 0.011 |
| moa_s2 | E3-gain | 0.201 | 0.019 | 0.008 | 0.009 |
| moa_s3 | E3-gain | 0.157 | 0.033 | 0.009 | 0.011 |

- **Layer 0 dominates** in every seed and intervention. Layer heterogeneity Wald tests have p = 0 to machine
  precision; the statistics reproduce within 4.4% across implementations.
- **The gate-propagated component** (total − direct, D3) is small. For E1b at layer 0 it is −0.0018, −0.0025 and
  −0.0045, i.e. letting downstream gates respond slightly *reduces* the damage. At layer 3 total equals direct
  identically, as it must, and this holds bit for bit.

### 11.5 Routing descriptives and token categories (E5)

**Routing descriptives (Figure 9, Phase 6).** On test, the calibration token table explains 97–98% of gate variance
in layer 0, 77–87% in layer 1, 62–76% in layer 2 and 55–61% in layer 3. Split-half position explains ≈ 0% at every
layer. Gain variability (coefficient of variation) falls with depth, from 0.52–0.72 in layer 0 to 0.12–0.16 in layer
3. Composition entropy stays high (0.79–0.90 of the maximum), so no layer routes to a single activation. These are
descriptive statistics, with no test.

**E5 categories.** The 14 strata have 59 to 241,152 target tokens; none was excluded. Two patterns are consistent
across seeds:
- **Rare targets.** Raw E1d dependence grows from the most frequent to the least frequent quintile.
- **Mid-sentence capitalised words** (`cap_mid`) carry more dependence after adjustment, β = 0.040–0.064, q < 1e-20 in
  each seed.

Several adjusted coefficients change sign across seeds (for example `punct` and `freq_q5` under E1d) or lose
significance in one seed (`number`), so they are not interpreted. The quintile coefficients are **boundary-sensitive**: an alternative, equally plan-compatible
boundary rule moves four token ids and changes 8 of 75 quintile coefficients in sign or significance. The `eos`
coefficients rest on 59 tokens and are unreliable.

---

## 12. Q-B: descriptive comparison of FFN variants

### 12.1 Seed-1 pilot (preregistered)

**Table 5.** Q-B on test: 1,256 windows, 321,536 targets; Δ = arm − moa_s1. Primary interval: window-cluster
bootstrap (D5). Sensitivity interval: token bootstrap.

| Arm | Test NLL | Δ vs moa_s1 | Window 95% interval | Token 95% interval |
|---|---|---|---|---|
| moa_s1 (ref.) | 4.10064 | — | — | — |
| la_s1 | 4.14057 | +0.03993 | [+0.03659, +0.04323] | [+0.03716, +0.04273] |
| swiglu_s1 | 4.02843 | −0.07221 | [−0.07835, −0.06613] | [−0.07579, −0.06865] |
| gain_s1 | 4.09931 | −0.00132 | [−0.00449, +0.00195] | [−0.00410, +0.00145] |
| comp_s1 | 4.10966 | +0.00903 | [+0.00608, +0.01207] | [+0.00631, +0.01176] |

On dev (1,099 windows) the ordering is the same:
- swiglu −0.0556;
- la +0.0388;
- gain −0.0067 (interval excludes 0);
- comp +0.0069.

**These intervals cover evaluation noise only.** Each arm is one trained model, so a different training seed could
reorder arms with small differences. No difference is a statistical claim of superiority.

**Fidelity check P1 (preregistered).** P1 asks whether `moa` beats `swiglu` at this scale. **It does not**, on dev or
test. By the plan's rule, Q-A is reported as the gate dependence of a model that does not benefit from its gates
relative to SwiGLU at this scale. This is not evidence against the source paper:
- our models are about 36 times smaller and trained on far fewer tokens;
- we used one corpus;
- the comparison is single-seed.

In the 3M-token LR sweep, `moa` had the lowest dev loss of the three swept arms. The ordering at 30M tokens differs,
and we offer no explanation.

The training-time controls give no evidence of a benefit from per-token composition: `comp` is slightly worse than
`moa`, and `gain` is indistinguishable on test. These are single-seed, terminal-loss comparisons. They do not show
which gate component, if any, causes a training-time difference, and we claim none.

### 12.2 Exploratory SwiGLU seed replication (post hoc; D7)

**Why it was added.** The P1 outcome rests on one SwiGLU model. After all Q-A and Q-B seed-1 results were known, we
added two more SwiGLU runs (seeds 2 and 3), each configured identically to the MoA model of the same seed except for
the FFN type. Because the seed fixes the data order, each pair also shares its data order.

**Protocol.** The protocol, analysis and reporting rule were committed before training
(`results/qb_swiglu_rep/PROTOCOL.md`):
- Δₖ = NLL(swiglu_sₖ) − NLL(moa_sₖ), using the same window-cluster method;
- a descriptive summary across seeds, with no test across seeds;
- dev first, test only with separate approval.

The two pre-specified sentences were:
- if all three Δₖ < 0 with window intervals excluding 0: "swiglu had lower test NLL than moa in each of three paired
  training seeds at this scale";
- otherwise: the comparison is seed-dependent and P1 is qualified.

**Table 6.** SwiGLU − MoA by paired seed (nats/token; 95% window-cluster CI, B = 10,000). Test: 1,256 windows,
321,536 targets. Dev: 1,099 windows, 281,344 targets. Seed 1 is the Q-B pilot value, reused unchanged.

| Seed | SwiGLU test NLL | MoA test NLL | Test Δ | Test 95% CI | Dev Δ | Dev 95% CI |
|---|---|---|---|---|---|---|
| 1 | 4.0284 | 4.1006 | −0.0722 | [−0.0784, −0.0661] | −0.0555 | [−0.0616, −0.0496] |
| 2 | 4.0026 | 4.0783 | −0.0757 | [−0.0818, −0.0696] | −0.0614 | [−0.0669, −0.0557] |
| 3 | 4.0162 | 4.0981 | −0.0819 | [−0.0882, −0.0757] | −0.0603 | [−0.0662, −0.0545] |

All three test Δₖ are negative and every window interval excludes 0 (mean −0.0766; range −0.0819 to −0.0722), so the
first sentence applies: **swiglu had lower test NLL than moa in each of three paired training seeds at this scale.**
The token-bootstrap intervals agree. The seed-1 P1 outcome therefore needs no qualification.

The intervals cover evaluation noise for fixed model pairs, not training-seed variance, and three pairs cannot
estimate that variance with any precision. The replication was designed after the seed-1 result was known, uses one
learning rate chosen on a short seed-0 sweep, and compares terminal loss only. It is exploratory, it is specific to
this scale, and it changes neither PE-A nor the framing of Q-A.

---

## 13. Robustness and contamination analysis

### 13.1 D1: excluding train-overlapping 13-grams (exploratory)

The test split is article-disjoint from train, but 6.90% of test 13-grams also occur in train. D1 excludes every test
target whose preceding 13-gram, ending at the target, occurs in train: 22,102 of 321,536 targets (6.87%), the same
mask for all seeds. It then recomputes the estimates on the remaining tokens with the same window-cluster bootstrap.

**Table 7.** PE-A with all tokens vs clean tokens (95% CIs).

| Seed | All tokens (confirmatory) | Clean tokens | Δ clean − all | Contaminated tokens only |
|---|---|---|---|---|
| moa_s1 | 0.16801 [0.16524, 0.17081] | 0.16791 [0.16509, 0.17075] | −0.00010 [−0.00082, +0.00063] | 0.16930 [0.15920, 0.17993] |
| moa_s2 | 0.12877 [0.12647, 0.13109] | 0.12829 [0.12590, 0.13069] | −0.00048 [−0.00103, +0.00008] | 0.13528 [0.12721, 0.14332] |
| moa_s3 | 0.12210 [0.11983, 0.12442] | 0.12216 [0.11979, 0.12456] | +0.00006 [−0.00043, +0.00054] | 0.12129 [0.11474, 0.12827] |

(The all-token intervals here come from the D1 recomputation, so they differ from Table 1 by Monte Carlo error.)

PE-A changes by at most 0.0005 nats (0.37% of the estimate), and every Δ interval contains 0. The secondary endpoints
move by similarly small amounts. For example, S1 moves by −0.0002 to −0.0003, consistent with slightly easier lexical
prediction on overlapping text. The primary verdict is defined on the full test split and is not re-decided by D1. D1
shows that the verdict does not rest on text that also appears in train.

**Definition limits.** "Contamination" here means exact 13-gram overlap with train, computed on token ids. It does not
capture paraphrase, near-duplicates or semantic overlap.

### 13.2 Other robustness checks

- **Independent implementations.** PE-A, S1–S3, all 630 exploratory tests and the E5 regressions reproduce across
  three independent re-implementations (§9). Two discrepancies remain, both exploratory:
  - BH discoveries: 551 with the frozen p-values vs 550 with independently recomputed p-values;
  - the quintile boundary rule (§11.5).
- **Determinism.** Three Q-A evaluation runs were repeated, for provenance reasons only (deviation D6). They
  reproduced the original outputs byte for byte: 416 dev arrays, and 104 condition files plus native outputs for
  each of two test seeds.
- **Permutation averaging.** S3 on permutation seed 0 alone gives 0.028–0.030, matching the 5-seed average.

---

## 14. Limitations

1. **Small scale.** The models have 3.35M parameters (4 layers, d = 192) and were trained for 30M tokens on CPU. That is
   about 36 times smaller than the source paper's smallest model, with far less data. Dependence patterns, and the
   MoA–SwiGLU ordering, may differ at scale.
2. **Training from scratch, one recipe.** One optimiser recipe and one learning rate (0.002, chosen on 3M-token runs)
   were used for all arms. Each arm's optimum at 30M tokens is unknown.
3. **Single dataset.** WikiText-103 only, with no validated out-of-distribution (OOD) evaluation (item 12).
4. **Three MoA training seeds.** The PE-A verdict holds in all three, but the effect size varies (0.122–0.168). Three
   seeds cannot characterise the seed distribution.
5. **Single-seed Q-B.** Every Q-B arm except SwiGLU has one seed; SwiGLU has three post hoc paired seeds (§12.2). All
   Q-B intervals capture evaluation noise only.
6. **E1d convergence.** The "optimal" constants are the output of a fixed, preregistered procedure. The convergence gap
   is a lower bound (0.0009–0.0011 nats, below SESOI), so PE-A is measured against fitted, not proven-optimal,
   constants.
7. **N1 diagnostic.** For moa_s3 layer 2, the per-layer fitted constant was 4.8e-6 nats *worse* than its starting point
   on the 256-token calibration probe.
   - This affects only the exploratory E4 single-layer E1d rows.
   - On the larger audit set (309,504 calibration tokens), the fitted constant was better (−6.3e-5), so the probe
     result did not replicate.
   - The joint constants used by PE-A improved clearly in every seed (−0.096 to −0.137 nats on the probe).
8. **Frequency-quintile sensitivity.** The quintile categories depend on a boundary rule the plan did not specify (§11.5).
9. **End-of-text sample size.** The `eos` category has 59 test tokens. Its coefficients are unreliable.
10. **Contamination definition.** Exact 13-gram token overlap only (§13.1).
11. **Inference-time only.** No experiment here establishes a training-time causal benefit of token-adaptive gating.
    The preregistered fine-tuning experiment H (freeze the gates at c*, fine-tune the rest) was classified as future
    work and not run. Even H would address recoverability after fine-tuning, not training from scratch.
12. **No validated OOD study.** A preregistered OOD analysis was not performed.
13. **No controlled efficiency comparison.** Training wall times are incidental: the laptop was in use, and runs were
    interrupted. We make no efficiency claim. A controlled benchmark was judged not justified by the evidence.
14. **Reimplementation.** There is no official code. We reimplemented from the source paper's v1 and could not check v3
    against our design (R1–R7).
15. **Inference-time interventions move states off-distribution** (§8). Part of every effect may reflect that shift.

---

## 15. Threats to validity

**Internal validity:**
- **Analyst degrees of freedom.** These were limited by the frozen plan, but the deviation log records seven departures.
  - D1–D4 were decided before any test evaluation.
  - D5 (the Q-B interval method) was decided after the Q-A test results. It changes no point estimate.
  - D6 discloses provenance-only reruns with byte-identical outputs. The plan says test evaluation runs once per
    condition, with reruns only for crashes, and these reruns were not for crashes.
  - D7 (the SwiGLU replication) is post hoc.
- **Prior exposure.** The investigators saw the moa_s1 test NLL before Q-B training began, and the LR-sweep dev losses
  before the plan was frozen. All Q-B settings were fixed in advance and verified by hash.
- **Test token ids, not model outputs, were read before Gate B** for data preparation and the 13-gram overlap count.

**Statistical conclusion validity:**
- Window-level inference addresses within-window correlation. Windows from the same article are still correlated, so
  intervals may be somewhat narrow; article-level clustering was not preregistered.
- Permutation p-values are bounded by resolution.
- Many exploratory discoveries (551 of 630) reflect large samples and strong interventions, not necessarily important
  effects.

**Construct validity:**
- **"Dependence relative to fitted constants" is not "importance".** A positive PE-A means the network is adapted to
  varying gates. It does not show that the variation encodes useful computation that another architecture could not
  provide.
- **The gain/composition decomposition is one of several possible parameterisations.** Fixing a component at its
  calibration mean is a specific, non-optimal replacement.

**External validity:** one corpus, one scale, one tokenizer, one recipe.

---

## 16. Discussion

**What the evidence shows.** In three independently trained small bi-MoA models, the network depends substantially on
the token-adaptivity of its gates at inference time:
- **Beyond constants.** The best fitted constants cost 0.12–0.17 nats/token.
- **Mostly lexical.** Token identity alone recovers 87–90% of that gap.
- **Some context.** Token-matched shuffling still costs about 0.03 nats.
- **Gain over composition.** Per-token gain carries far more of the dependence than per-token composition.
- **Concentrated in layer 0.** The dependence sits mainly in the first layer, where the gates are almost a function of
  the token.

The picture is of gates acting mainly as a learned, token-specific scaling of the FFN, set largely by the input token,
with a smaller contextual component in deeper layers.

**What it does not show.** None of this implies that token-adaptive gating is beneficial:
- In the seed-1 pilot, the MoA model reached higher test loss than a SwiGLU baseline at matched data and steps, and
  the exploratory, post hoc replication found the same direction in each of three paired seeds (§12.2).
- The gain-only control matched MoA, and the composition-only control was slightly worse. These single-seed results
  give no evidence that per-token composition helps training at this scale.

The dependence result and the benefit result answer different questions (§1.2), and the combination is coherent: a
network trained with a mechanism adapts to it, whether or not the mechanism is the best available.

**Relation to prior work.**
- **OpenMoE.** The lexical dominance resembles the token-identity dominance OpenMoE reports for expert routing (Xue et
  al., 2024), here measured by intervention rather than by routing statistics, for dense continuous gates.
- **Mean vs fitted replacement.** The roughly twofold gap between per-layer-mean and fitted-constant effects (§11.1)
  agrees with the case for optimal ablation (Li & Janson, 2024) and with the sensitivity of patching conclusions to the
  replacement value (Zhang & Nanda, 2024).
- **H-A3 and the source paper.** The gain-over-composition result is consistent with the observation motivating H-A3:
  softmax-normalised bi-MoA, which removes gain variation, matched bi-LA in the source paper's v1. Our evidence is
  inference-time and small-scale, so it does not test that training-time observation.

**Future work:**
- the frozen-gate fine-tuning experiment H;
- an OOD study with a validated shift;
- more training seeds for Q-B;
- larger scale;
- article-level clustering for the intervals.

---

## 17. Conclusion

A preregistered intervention analysis of three small bi-MoA language models finds that they functionally depend on
their token-adaptive gates at inference time. The best fitted constant gates raise test loss by 0.12–0.17 nats/token
in every seed, far above the preregistered threshold. The dependence is mostly lexical, carried mainly by per-token
gain and concentrated in the first layer. It is robust to excluding test text that overlaps train.

This is the dependence of models that did not outperform SwiGLU at this scale: in a single-seed pilot and in an
exploratory, post hoc three-seed paired replication, SwiGLU reached lower test loss. It describes how these trained
models use their gates, not whether gating is beneficial.

---

## 18. Reproducibility statement

The repository contains:
- the frozen analysis plan (with its SHA-256);
- the deviation log;
- all training and evaluation code;
- the exact commands;
- per-run provenance records: git commit and tree state, source, configuration, checkpoint, tokenizer and split hashes,
  seeds, environment, threads, and times;
- the verified summary outputs;
- three independent verification scripts.

The data are a pinned revision of a public dataset. The splits and tokenizer are hash-frozen. Phase 7 adds a
step-by-step reproduction guide and an environment specification (`reproducibility/`). Large arrays and checkpoints
are not in the repository; their hashes are.

---

## 19. References

Entries marked † are standard background references that are not in the project's verified literature matrix. Check
them against the publisher record before submission.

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
- Hendrycks, D., & Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415.
- Holm, S. (1979). A simple sequentially rejective multiple test procedure. *Scandinavian Journal of Statistics*, 6(2), 65–70.
- Hooker, S., Erhan, D., Kindermans, P.-J., & Kim, B. (2019). A benchmark for interpretability methods in deep neural networks. NeurIPS 2019, 9737–9748.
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
- Qian, S., Liu, H., Liu, C., Wu, S., & Wong, H.-S. (2018). Adaptive activation functions in convolutional neural networks. *Neurocomputing*, 272, 204–212.
- Roller, S., Sukhbaatar, S., Szlam, A., & Weston, J. (2021). Hash layers for large sparse models. NeurIPS 2021. arXiv:2106.04426.
- Sainz, O., Campos, J., García-Ferrero, I., Etxaniz, J., Lopez de Lacalle, O., & Agirre, E. (2023). NLP evaluation in trouble: on the need to measure LLM data contamination for each benchmark. Findings of EMNLP 2023, 10776–10787.
- Shazeer, N. (2020). GLU variants improve transformer. arXiv:2002.05202.
- Shazeer, N., Mirhoseini, A., Maziarz, K., Davis, A., Le, Q., Hinton, G., & Dean, J. (2017). Outrageously large neural networks: the sparsely-gated mixture-of-experts layer. ICLR 2017.
- So, D. R., Mańke, W., Liu, H., Dai, Z., Shazeer, N., & Le, Q. V. (2021). Primer: searching for efficient transformers for language modeling. NeurIPS 2021.
- † Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024). RoFormer: enhanced transformer with rotary position embedding. *Neurocomputing*, 568, 127063.
- Sütfeld, L. R., et al. (2020). Adaptive blending units: trainable activation functions for deep neural networks. SAI 2020. doi:10.1007/978-3-030-52243-8_4.
- Vaswani, A., et al. (2017). Attention is all you need. NeurIPS 2017, 5998–6008.
- Vig, J., Gehrmann, S., Belinkov, Y., Qian, S., Nevo, D., Singer, Y., & Shieber, S. (2020). Investigating gender bias in language models using causal mediation analysis. NeurIPS 2020.
- Wang, K., Variengien, A., Conmy, A., Shlegeris, B., & Steinhardt, J. (2023). Interpretability in the wild: a circuit for indirect object identification in GPT-2 small. ICLR 2023.
- Wang, M., Wang, J., Xia, Y., Shen, K., & Zhong, S. (2026). More expressive feedforward layers: Part I. Token-adaptive mixing of activations. arXiv:2605.26647 (v1 2026-05-26; v3 2026-11-04; accepted at NeurIPS 2026).
- Xue, F., et al. (2024). OpenMoE: an early effort on open mixture-of-experts language models. ICML 2024, PMLR 235, 55625–55655.
- Zhang, F., & Nanda, N. (2024). Towards best practices of activation patching in language models: metrics and methods. ICLR 2024.
- † Zhang, B., & Sennrich, R. (2019). Root mean square layer normalization. NeurIPS 2019.

---

## Appendix A. Deviations from the frozen plan

| ID | Date | What | Decided before test? | Effect |
|---|---|---|---|---|
| D1 | 2026-12-05 | added 13-gram contamination sensitivity (exploratory) | yes | adds Table 7 |
| D2 | 2026-12-06 | E2 permutation seeds averaged per token; S3 = 5-seed average | yes | S3, E5, exploratory E2/E4 |
| D3 | 2026-12-06 | E4 contrasts defined (gate-propagated; heterogeneity Wald) | yes | adds exploratory tests |
| D4 | 2026-12-06 | one exploratory BH family (630 tests) | yes | exploratory q-values |
| D5 | 2026-12-09 | Q-B interval: window-cluster primary, token bootstrap as sensitivity | no (after Q-A test; before Q-B training) | interval presentation only |
| D6 | 2026-12-10 (disclosure) | provenance-only reruns of moa_s2 dev and moa_s2/s3 test; byte-identical | n/a | none |
| D7 | 2026-12-10 | exploratory SwiGLU seed replication (seeds 2, 3) | no (post hoc) | adds §12.2 |

Full text: `prereg/deviations.md`. Other disclosures:
- `primary.json` carries an extra verdict field with a stronger label that the plan does not define. We report
  "Supported" only.
- Stale configuration defaults are documented in an erratum (§7).

## Appendix B. Experiments preregistered but not performed

| Item | Plan status | Classification (2026-12-10) | Reason |
|---|---|---|---|
| H (frozen-gate fine-tuning) | exploratory | future work; not performed | compute; would not establish training-from-scratch causality |
| OOD evaluation | exploratory | future work; not performed | no validated shift set prepared |
| Efficiency benchmark | not in plan | not justified | no claim depends on it |

## Appendix C. Claim audit and source files

Each substantive claim in the abstract, introduction, results and conclusion is mapped to its evidence.

| Claim | Evidence |
|---|---|
| PE-A means, CIs, d_z, p, Holm p | `results/qa/aggregate_test/primary.json`; independently reproduced in `results/final_audit/out/phase2_independent_checks.json` |
| Verdict "Supported" | plan §6 rule applied to the above; `results/final_independent_scientific_audit.md` §2.1 |
| ≥ 24 × SESOI | smallest mean 0.12210 / 0.005 = 24.4 |
| Native test NLL 4.1006 / 4.0783 / 4.0981 | `results/qa/moa_s{1,2,3}/test/native_nll.npy` (means) |
| S1–S3 values, ratio | `results/qa/aggregate_test/secondary.csv` |
| E3-gain, E3-comp, E1a–c, E3-swap means | `results/qa/moa_s{k}/test/summary.csv` |
| E2, E4 values, BH counts | `results/qa/aggregate_test/exploratory_qa.csv`, `exploratory_all.csv`, `exploratory_family.json`; audit §2.3 |
| Routing descriptives | `results/qa/aggregate_test/routing_descriptives.csv` |
| E5 counts and coefficients | `results/qa/aggregate_test/e5_category_counts.json`, `e5_categories.csv`; boundary sensitivity in `results/final_test_statistical_audit.md` |
| Convergence gap G | `results/convergence_audit/e1d_moa_s{1,2,3}.json`; protocol `results/convergence_audit/PROTOCOL.md` |
| N1 | `results/final_dev_validation_report.md` §6; audit-set values in the convergence JSONs |
| D1 values | `results/final_D1_sensitivity_report.md`; `results/phase6_stage3/out/d1_summary.json` |
| Q-B values, P1 | `results/qb/pilot_losses.csv` (sha256 `98e15afa…`); `results/final_QB_execution_report.md` |
| LR sweep losses | `results/lr_selection.json` |
| Parameter counts | `results/runs/<run>/manifest.json` (`n_params`) |
| Split sizes, overlap fractions | `data/processed/wikitext103/manifest.json`; `results/data_checks/contamination.json` |
| Literature statements | `research/literature_review.md`, `research/related_work_matrix.csv` |
| "No training-time benefit claimed" | design limitation; Q-B is single-seed and descriptive (plan §1, §6) |
| SwiGLU replication | `results/qb_swiglu_rep/rep_losses_devtest.csv` (sha256 `62120d16…`); `results/qb_swiglu_rep/REPLICATION_RESULTS.md` |

## Appendix D. Hyperparameters and hashes

Phase 7 adds a full table: frozen-plan hash `317bdbd9…`, `FROZEN.json` `b4769be3…`, tokenizer `fa6dbdb3…`, split
files (train `4e69e24d…`, calibration `323ba9d8…`, dev `714a492c…`, test `7bcb996a…`), and the `final.pt` and `fit.pt`
hash of each run.
