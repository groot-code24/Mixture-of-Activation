# Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time Intervention Analysis

*Research brief, MoA-Causal project, 12 December 2026. Preprint; not submitted and not peer reviewed.*

> **Full research paper:** [FULL_PAPER_LINK_TO_BE_ADDED]\
> **Research repository:** <https://github.com/groot-code24/Mixture-of-Activation>
>
> This brief summarises the final manuscript (`paper/manuscript_final.md`). Every number is taken from that paper,
> which names the result file behind each one.
>
> **Disclosures.** An AI coding assistant (Claude, Anthropic) implemented most of the code, ran the experiments and
> drafted text under the authors' direction (paper §13). The only review so far is a simulated, internal one written
> by that assistant; it is not external peer review.

## 1. Executive Research Overview

**Summary.** Mixture of Activations (MoA) replaces the fixed nonlinearity of a transformer feed-forward network (FFN)
with a token-dependent, sigmoid-gated mixture over a dictionary of activation functions. We trained three small
bi-MoA language models and asked, under an analysis plan frozen before any test evaluation, whether the trained
models functionally depend on the token-adaptivity of their gates. They do. Replacing the native gates with the best
fitted constant gates raises test NLL by 0.168, 0.129 and 0.122 nats/token in the three seeds, and the preregistered
verdict is **Supported**. The same architecture, however, did not reach lower test loss than SwiGLU: in an
exploratory, post hoc replication, SwiGLU had lower test NLL than MoA in each of three paired training seeds at this
scale. A model's dependence on a mechanism is therefore not evidence that the mechanism improves prediction.

**Scientific motivation.** Inference-time ablations are widely read as evidence that a component "matters", and loss
comparisons as evidence that an architecture "helps". The two questions are logically independent. A trained network
co-adapts all of its parameters to whatever mechanism it was trained with, so removing that mechanism afterwards can
hurt whether or not it helped learning. Conversely, a mechanism could help during training and leave little
inference-time dependence. This study measures both quantities on the same models.

**Central research question.** *Does a trained MoA model functionally depend on token-adaptive activation selection
at inference time (Q-A), and does token-adaptive activation selection improve model quality (Q-B)?* Q-A is
confirmatory for one primary endpoint; Q-B is a preregistered, descriptive pilot. The plan states that the two are
never combined into one conclusion.

**Why token-adaptive activation selection is worth investigating.** In our models the FFN matrices hold twice as
many weights as the attention matrices. Its nonlinearity is a design choice with measurable consequences, and gated
units such as SwiGLU became standard strong baselines. The source paper (Wang et al., 2026; arXiv v1, which our
reimplementation follows) reports lower terminal loss for MoA than for tuned baselines at 0.12B–2B parameters, but it
does not report what trained MoA models do with their gates. They could vary from token to token yet contribute
little, act as a lexical lookup on the input token, or carry information beyond the current token. The answer
matters for how routing-style mechanisms are evaluated.

## 2. Research Methodology

**Architecture and gating.** Each model is a Llama-style decoder (RMSNorm pre-normalisation, rotary position
embeddings, tied embeddings). For FFN input a, the bi-MoA FFN computes two projections y = W₁a and z = W₂a and
outputs

  FFN(a) = W₃ [ (Σₖ ρₖ(a) φₖ(y)) ⊙ (Σₖ πₖ(a) φₖ(z)) ],

where ρₖ(a) = σ(vₖᵀa) and πₖ(a) = σ(uₖᵀa) are sigmoid gates without bias: one scalar per activation, per branch and
per token, shared across hidden channels (12 gates per token per layer). The **activation dictionary** is GELU
(exact), SiLU, ReLU², LeakyReLU (slope 0.01), tanh and ReLU. It is partly redundant: ReLU and LeakyReLU are identical
for positive inputs, and GELU and SiLU are highly correlated with them. For each branch the gates factor into a
**gain** s = Σₖ gₖ and a **composition** p = g / s. Because W₃ is linear, fixing the gains rescales each token's FFN
output by one scalar and changes nothing else. The source paper released no code, so we reimplemented MoA from its
v1 text; every unstated choice is recorded as reimplementation decision R1–R7.

![Figure 1. The bi-MoA FFN. Each branch mixes the same six activations with per-token sigmoid gates computed from the FFN input; the two branches are multiplied and projected by W₃. Right: the gain/composition decomposition used by the E3 interventions. Reproduced from the paper (Figure 2).](figures/fig02_moa_ffn.png)

**Table 1.** Model configuration, data and training (from paper §4–§5).

| Item | Value |
|---|---|
| Model | 4 layers, d = 192, 4 heads, d_ff = 512, vocabulary 8,192, context 256; MoA 3,353,280 parameters |
| Data | WikiText-103-raw-v1, pinned revision; article-level splits; byte-level BPE tokeniser trained on train only |
| Splits | train 27,929 articles; calibration 543 articles (never trained on); dev 60; test 60 articles, 1,256 windows of 256 tokens (321,536 targets) |
| Training | 30M tokens (1,831 steps of 16,384 tokens); AdamW; LR 0.002 chosen by a preregistered sweep; fp32 on one laptop CPU |
| Seeds | MoA seeds 1–3; the seed fixes initialisation and data order, so seed k gives every arm the same data order |

**Experimental arms (Q-B).** Five FFN variants at matched data and steps (not matched on compute): `moa`; `la`, a
static learned mixture; `gain`, a static composition with a per-token gain; `comp`, a per-token composition with a
static gain; and `swiglu`, with the same projection shapes and 9,216 fewer parameters than MoA. Q-B used one seed
per arm. After the seed-1 result was known, two further SwiGLU seeds were added as a post hoc replication (deviation
D7), each paired with the MoA model of the same seed.

**Inference-time interventions (Q-A).** All interventions act on the gate tensors of the frozen trained models; every
replacement value comes from the calibration split. The primary endpoint, **PE-A**, replaces all gates with constants
fitted to minimise calibration NLL (E1d), an application of optimal ablation (Li & Janson, 2024). Secondary
endpoints: **S1**, a token-identity gate table (lexical share); **S2**, gain-fixed minus composition-fixed, each at its
calibration mean; **S3**, gates shuffled among positions with the same input token. Exploratory analyses (E1a–c, E2,
E3-swap, E3-dose, E4, E5) cover mean constants, shuffles, layer localisation and token categories.

**Statistics.** The unit of inference is the 256-token evaluation window. Intervals are window-cluster bootstrap 95%
intervals (B = 10,000); tests are two-sided sign-flip tests with 10,000 flips, so the smallest attainable p is
1/10,001. Multiplicity: Holm across the three seeds for PE-A, Holm within the secondary family, and one
Benjamini–Hochberg family (FDR 0.05) for 630 exploratory tests. The smallest effect size of interest (SESOI) is 0.005
nats/token. Q-B intervals capture evaluation noise only, and no Q-B hypothesis test is declared.

## 3. Results: Expected vs. Observed

**Table 2.** Expected and observed outcomes, grouped by evidential status. Status labels: *Confirmatory* (primary
endpoint, frozen rule), *Preregistered secondary*, *Exploratory*, *Post hoc*, *Descriptive*, *Not tested*. The first
column states only what the frozen plan (or, for D7, its pre-training protocol) specified.

| Research hypothesis or expectation | Experimental evidence | Actual result | Interpretation |
|---|---|---|---|
| Preregistered endpoints (Q-A, frozen analysis plan) | | | |
| **H-A1 (Confirmatory).** Dependence beyond the best constant gates exceeds SESOI = 0.005. *Supported* if every seed has Holm p < 0.05 and mean > SESOI | PE-A: ΔNLL from fitted constant gates (E1d), all layers, test | 0.16801, 0.12877, 0.12210 nats/token; raw p = 1/10,001 and Holm p = 3/10,001 in each seed; no seed TOST-equivalent | **Supported.** The trained models cannot use fitted constants as well as their native, token-varying gates |
| **H-A2 (Preregistered secondary).** A token table recovers "most, but not all" of the native loss; no numeric threshold | S1: token-identity gate table (E1e) | residual 0.016–0.017 nats (10–13% of PE-A); recovery 87–90%; Holm p = 3/10,001 in each seed | Supported; recovery is a lower bound, dominated by layer 0; "most" is a judgement |
| **H-A3 (Preregistered secondary).** Fixing the gain hurts more than fixing the composition | S2 = ΔNLL(E3-gain) − ΔNLL(E3-comp) | 0.24728, 0.19271, 0.16575; Holm p = 3/10,001 in each seed | Supported, in a narrow sense: dependence on a per-token output *scale* over the mixture, under mean replacement |
| **S3 (Preregistered secondary).** Question only, no predicted direction | Token-matched gate shuffling (5-permutation average) | 0.02851, 0.02951, 0.02916; Holm p = 3/10,001 in each seed | Dependence on gate variation beyond token identity; non-lexical, not necessarily semantic |
| Exploratory and descriptive analyses (not confirmatory) | | | |
| **None preregistered (Exploratory).** How replacement value and layer matter | E1a–c, E2, E4 (BH family: 551 of 630 discoveries) | Mean constants cost about twice fitted ones (E1b → E1d ratios 0.49–0.56); unrestricted shuffles cost more than fitted constants; layer 0 carries most of the dependence | Mean ablation would overstate dependence about twofold |
| **None preregistered (Exploratory, D1).** Robustness to train–test overlap | Exclude test targets whose preceding 13-gram occurs in train (22,102 of 321,536, 6.87%) | PE-A changes by at most 0.0005 nats; every Δ interval contains 0 | The primary verdict does not rest on overlapping text; D1 does not re-decide it |
| **None (Descriptive, Q-B pilot).** Terminal-loss differences, one seed per arm | Test Δ vs moa_s1, window-cluster 95% intervals | la +0.03993; swiglu −0.07221; gain −0.00132 (interval includes 0); comp +0.00903 | SwiGLU lowest, LA highest; no claim of superiority |
| **P1 fidelity check.** Does MoA beat SwiGLU at this scale? No prediction; the plan prescribes the framing if not | Q-B pilot, dev and test | No, on dev and on test | Q-A is reported as the dependence of a model that does not benefit |
| Post hoc replication and untested items | | | |
| **Protocol fixed before training (Post hoc, D7).** Is P1 stable across seeds? | Paired SwiGLU − MoA, seeds 1–3 (Table 3) | −0.0722, −0.0757, −0.0819; every window interval excludes 0 | Pre-specified sentence applies (below); exploratory |
| **Listed as exploratory (Not tested).** Frozen-gate fine-tuning (H); out-of-distribution test | — | Not performed | Open questions |

**Table 3.** Primary endpoint and paired SwiGLU replication on test (nats/token; window-cluster 95% intervals,
n = 1,256 windows per seed). PE-A is confirmatory; the SwiGLU − MoA differences are exploratory and post hoc (seed 1
is the Q-B pilot value). All intervals describe evaluation-window uncertainty for one trained model or model pair,
**not** variation across training seeds.

| Seed | PE-A | PE-A 95% CI | p (raw) | p (Holm) | SwiGLU − MoA | 95% CI |
|:---:|---:|---:|---:|---:|---:|---:|
| 1 | 0.16801 | [0.16527, 0.17071] | 1/10,001 | 3/10,001 | −0.0722 | [−0.0784, −0.0661] |
| 2 | 0.12877 | [0.12641, 0.13111] | 1/10,001 | 3/10,001 | −0.0757 | [−0.0818, −0.0696] |
| 3 | 0.12210 | [0.11983, 0.12434] | 1/10,001 | 3/10,001 | −0.0819 | [−0.0882, −0.0757] |

Each raw p is the resolution floor of the sign-flip test (< 1e-4); the Holm-adjusted p is 3/10,001 ≈ 3.0e-4. Across
seeds PE-A ranges from 0.122 to 0.168; its seed-to-seed standard deviation (0.025) is about ten times the within-seed
interval half-widths. For the replication, the sentence fixed in advance applies: **SwiGLU had lower test NLL than
MoA in each of three paired training seeds at this scale** (mean −0.0766).

![Figure 2. NLL differences between Q-B arms (nats/token). (A) Q-B pilot, seed 1: each arm minus moa_s1; descriptive, one training seed per arm. (B) Paired SwiGLU − MoA differences for seeds 1–3 on test (filled) and dev (open); exploratory and post hoc. Bars are window-cluster 95% intervals and describe evaluation-window uncertainty only. Reproduced from the paper (Figure 8).](figures/fig08_qb.png)

## 4. Scientific Interpretation and Limitations

**What the evidence establishes.** In three independently trained small bi-MoA models, the network depends
substantially on the token-adaptivity of its gates at inference time. Most of that dependence could be supplied by a
lookup table on the input token, mainly in layer 0, where the calibration token table explains 97–98% of gate
variance on test. A smaller part goes beyond token identity. The dependence is carried mostly by the per-token gain,
an output scale, rather than by the per-token mixture of activations.

**Dependence is not training-time benefit.** The interventions are inference-time only, on fixed weights. They show
what the trained models use, not what gating contributes during training. In seed 1, removing MoA's
token-adaptivity after training costs 0.168 nats, while training the static mixture `la` from scratch ends only
0.040 nats worse than MoA: the inference-time dependence is about four times the training-time difference. The two
quantities differ in kind and are single-seed, so this comparison is descriptive.

**The negative SwiGLU result.** At this scale MoA did not outperform SwiGLU in the pilot or in any of the three paired
seeds. This is not evidence against the source paper, whose smallest model is about 36 times larger, and it does not
show that MoA is worse than SwiGLU in general. The cause is untested; candidates include scale, a single learning rate
chosen on a short sweep, matching on tokens rather than compute, the reimplementation and the corpus. We make no
efficiency or throughput claim.

**Limitations.**
- **Scale and data.** 3.35M-parameter models, 30M training tokens, one corpus (WikiText-103), one recipe and one
  learning rate. The lexical share and the layer-0 concentration are the findings most exposed to this regime.
- **Seeds.** Three MoA seeds; one seed for every Q-B arm except SwiGLU, which has three post hoc paired seeds.
- **Uncertainty is understated.** Intervals ignore the nesting of the 1,256 test windows in 60 articles, variation
  across training seeds, and the estimation uncertainty of the calibration-fitted replacements.
- **Replacement values.** S1, S2 and the gain/composition contrast use calibration means, not fitted optima, and every
  intervention moves downstream states off the training distribution.
- **Exploratory and post hoc analyses.** Layer localisation, token categories, D1 and the SwiGLU replication are not
  confirmatory; marginal exploratory results may not survive article-level clustering.
- **Reproducibility.** Separate implementations written within the project recomputed the statistics from the
  stored per-token outputs. Data preparation, training and the interventions have not been re-executed by another
  party or on another machine. The per-token outputs are in the public repository; the trained model checkpoints are
  not public, and no artifact has an archival deposit with a persistent identifier.
- **AI-assisted work and review.** The AI assistant named above wrote most of the code, ran the experiments and
  drafted the text; the only review was a simulated one by the same assistant, so errors that the authors and the
  assistant share would not have been caught.

**Deviations from the preregistered protocol.** Seven are logged in the append-only deviation record. D1–D4
(contamination sensitivity, permutation averaging, E4 contrasts, one exploratory BH family) were decided before any
test evaluation. D5, the Q-B interval method, was decided after the Q-A test results but before any Q-B training. D6
discloses provenance-only reruns that the plan does not allow; their outputs were byte-identical. D7, the SwiGLU
replication, is post hoc. Before the first model evaluation on test, the test token ids were read for data
preparation and the overlap count, and one raw test line informed the article-header rule; no model output on test
was computed or seen.

## 5. Research Significance and Resources

**Contribution.** The study separates two quantities that are easily conflated, measured on the same models: strong
inference-time dependence on a gating mechanism (0.12–0.17 nats/token) and no training-time advantage over SwiGLU at
this scale. For activation routing specifically, the results suggest that the gates act largely as a token-keyed
output scale in the first layer, closer to a learned per-token normalisation than to expert specialisation. These
are findings about these small models, not general properties of MoA.

**Implications for future research (not demonstrated here).** Evaluations of routing or gating mechanisms may need two
separate measurements: dependence, by intervention on the trained model, and benefit, by training-time comparison
against strong baselines with several seeds. Ablations may need fitted replacement values, since mean replacement
overstated dependence about twofold here. If a learned routing signal is largely lexical, a cheaper token-keyed
mechanism may be worth testing; we did not test it.

**Open questions and follow-up experiments.**
- Training-time interventions: the preregistered frozen-gate fine-tuning experiment H; training from scratch with
  constant gates, or with gains fixed while compositions vary.
- Larger models, longer training and additional corpora, with per-arm learning-rate tuning and more seeds for every
  Q-B arm; an out-of-distribution study with a validated shift.
- A non-redundant activation dictionary.
- Article-level clustering, a nested bootstrap that refits the calibration replacements, and a
  Benjamini–Yekutieli recount.
- Independent re-execution by another party, ideally with deposited artifacts.

**Inspecting the work.** The repository contains the frozen analysis plan and its hash (`prereg/analysis_plan.md`,
`prereg/FROZEN.json`), the deviation log (`prereg/deviations.md`), the model, intervention and statistics code
(`src/moa_causal/`), the aggregate results (`results/qa/aggregate_test/`, `results/qb/`,
`results/qb_swiglu_rep/`), the per-token outputs of the interventions (`results/qa/`), a claim-to-source matrix for
every number in the paper (`paper/manuscript_final_claims.csv`), and a reproducibility guide with exact commands and
known obstacles (`reproducibility/`).

**Licence.** The code and documentation are released under the MIT License (`LICENSE.md`). The licence does not
cover the WikiText-103 dataset, which the repository does not redistribute and which keeps its own terms, or
third-party dependencies, which keep their own licences.

**Full Research Paper:** [FULL_PAPER_LINK_TO_BE_ADDED]\
**Research Repository:** <https://github.com/groot-code24/Mixture-of-Activation>\
**Authors:** Mani Pal and Kiran Pandey.

**Citation.** Pal, M., & Pandey, K. (2026). Token-adaptive activation gating in transformer feed-forward networks: an
inference-time intervention analysis. Preprint, not peer reviewed. [FULL_PAPER_LINK_TO_BE_ADDED]

**References cited in this brief.** Li, M., & Janson, L. (2024). Optimal ablation for interpretability. NeurIPS 2024,
109233–109282. Wang, M., Wang, J., Xia, Y., Shen, K., & Zhong, S. (2026). More expressive feedforward layers: Part I.
Token-adaptive mixing of activations. arXiv:2605.26647 (v1 2026-05-26; v3 2026-11-04). The arXiv comment states
acceptance at NeurIPS 2026; no proceedings record was checked.
