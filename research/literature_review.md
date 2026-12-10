# Literature review: MoA-Causal

- **Date:** 2026-12-10.
- **Purpose:** to place MoA-Causal in prior work before the manuscript is written, and to establish which claims of
  difference the literature supports.
- **Companion file:** `research/related_work_matrix.csv` holds one row per source, with the fields the master
  prompt requires.

## 0. Method and limits of this review

- **How sources were found.**
  - The candidate list was drawn from prior knowledge of the field and then checked with web searches run on
    2026-12-10.
  - Each source in the matrix was confirmed against a primary record: the publisher or proceedings page, the
    arXiv abstract page, the ACL Anthology, PMLR, PubMed Central or OpenReview. That record gave the title,
    authors, year and venue.
  - For the four arXiv-only 2026 items and Adlam et al., the abstract page itself was read.
- **Depth of verification.** Most entries were checked at the level of metadata and abstract. The "claim
  supported" column states only what the abstract or proceedings summary supports. Where a claim rests on a
  secondary summary, the matrix says so (`verification` column).
  - Full texts were not read for this review, except the MoA paper v1, which was read for the reimplementation
    (`docs/architecture/reimplementation_decisions.md`).
- **Not a systematic review.** There was no database protocol, inclusion criteria or second screener. A missed
  closely related paper is possible, especially from 2025–2026. Every "we found no prior work" statement below is
  bounded by this search and must be worded that way in the manuscript.
- **Status of the source paper.** The MoA source paper is recent: v1 26 May 2026, v3 4 Nov 2026, with the arXiv
  comment "accepted by NeurIPS 2026". This study reimplemented from v1. v3 could not be read as text, so any
  difference between v1 and v3 that affects the design is unchecked. This is a known limitation, already recorded.

## 1. The source study

**Wang, Wang, Xia, Shen and Zhong (2026)**, "More Expressive Feedforward Layers: Part I. Token-Adaptive Mixing of
Activations". arXiv 2605.26647; the NeurIPS 2026 poster is titled "Mixture of Activations: Token-Adaptive Mixing for
Expressive Feedforward Layers".

**What the paper proposes.**
- **Mixture of Activations (MoA):** an FFN whose activation is a token-dependent, gated mixture over a dictionary of
  activation functions, with the linear projections shared.
- **Learnable activations (LA):** the input-independent counterpart.

**What it claims.**
- Finite-width expressivity separations among fixed-activation FFNs, LA and MoA.
- Lower terminal loss than well-tuned baselines, on dense and MoE language models from 0.12B to 2B parameters.

**Relation to MoA-Causal.** This is the architecture under study.

| | Source paper | MoA-Causal |
|---|---|---|
| Question | *whether* MoA helps (training-time benefit) | *how* a trained bi-MoA model *depends on* its gates at inference time (Q-A), plus a single-seed, descriptive training-time pilot (Q-B) |
| Scale | 0.12B–2B parameters | L = 4, d = 192, 30M tokens: about 35× smaller than its smallest model |
| Code | no official code or checkpoints released | a reimplementation from the v1 text (decisions R1–R7) |

**How Q-B compares.** The Q-B pilot, with swiglu lower than moa at seed 1, is not a test of the paper's claim. The
scale, data, budget and tuning differ, and Q-B is single-seed. The manuscript must not present it as a failed
replication.

## 2. Mixture of activations and adaptive activation functions (topic 1)

**Trainable activations.** There is a long line of work on activation functions with learned parameters:
- Agostinelli et al. (2015, ICLR workshop): adaptive piecewise-linear units learned per neuron.
- Apicella et al. (2021): a survey of trainable activations, with a taxonomy.

**Searched and hand-designed activations.** Several members of MoA's dictionary come from this work:
- Ramachandran, Zoph and Le (2017): Swish, i.e. SiLU, found by automated search. The venue listing is ambiguous
  (ICLR 2018 workshop page), so the matrix cites the arXiv version.
- Hendrycks and Gimpel (2016): GELU.
- So et al. (2021, NeurIPS): squared ReLU, reported as the most effective single change in Primer's
  language-model search.

**Input-dependent activation functions.** These are the closest methods.

| Work | What adapts to the input | Difference from MoA |
|---|---|---|
| Dynamic ReLU (Chen et al. 2020, ECCV) | the slopes and intercepts of a piecewise-linear activation, computed by a hyper-function of the input | adapts the shape of one function, not a mixture over a dictionary; vision CNNs |
| ACON / meta-ACON (Ma et al. 2021, CVPR) | a learned switch between linear and non-linear behaviour, made input-dependent in meta-ACON | the same: one function's shape, in vision CNNs |
| Qian et al. (2018, Neurocomputing) | combinations of basic activations, with strategies that adapt to inputs | verified at metadata level only; the mechanism should be checked in the full text before it is described in detail |

**Conceptual relatives.**
- Adlam, Levinson and Pennington (2019, arXiv preprint): in random-feature regression, a mixture of nonlinearities
  can beat the best single one.
- Lesser and Chowdhury (2026, arXiv preprint): random per-neuron mixtures and criticality.

Both concern mixtures of nonlinearities, not learned token-adaptive gates.

**Relation.** These are related methods. None of them studies what a trained token-adaptive activation mixture
*uses* its adaptivity for, which is MoA-Causal's Q-A.

## 3. Conditional computation and token-adaptive routing (topic 2)

**Background.**
- Conditional computation as a goal: Bengio, Léonard and Courville (2013).
- Sparsely-gated mixture of experts: Shazeer et al. (2017, ICLR).
- Simplified top-1 routing at scale: Fedus, Zoph and Shazeer (2022, JMLR).

**Two findings that bear directly on Q-A's lexical-versus-contextual question.**
- **Roller et al. (2021, NeurIPS):** fixed hash routing of input tokens, with no learned router, is competitive with
  learned MoE routing.
- **Xue et al. (2024, ICML, OpenMoE):** routing in their MoE models is largely determined by token ID, with minimal
  dependence on context ("context-independent specialization"), and it is fixed early in training.

**Relation.**
- These are conceptual similarities. They concern expert routing in sparse MoE, not dense activation-mixing gates.
- MoA's gates are soft, sigmoid and per-token, and every branch is computed. So "routing" here mixes nonlinearities
  rather than selecting parameters.
- Q-A's S1 asks a question parallel to OpenMoE's: how much of the gates' value a token-ID-conditional table recovers.
  It answers it with a different method, an intervention measured in loss rather than descriptive routing
  statistics.
- The MoE findings give a prior that token-adaptive gates may be largely lexical. Q-A tests that prior on MoA by
  intervention.

## 4. Transformer feed-forward networks (topic 3)

**Background.**
- Architecture: Vaswani et al. (2017).
- Mechanistic accounts of FFN layers:
  - Geva et al. (2021, EMNLP): FFN layers act as key-value memories; lower layers capture shallow patterns and
    upper layers more semantic ones.
  - Meng et al. (2022, NeurIPS): causal tracing points to mid-layer FFN modules in factual recall.

**Relation.** This is conceptual background: the FFN is a site of token- and pattern-specific computation. MoA-Causal
does not analyse FFN weights or memories. It intervenes only on the activation-mixing gates.

## 5. SwiGLU and gated activation functions (topic 4)

**Background.**
- Gated linear units: Dauphin et al. (2017, ICML).
- GLU variants in Transformer FFNs: Shazeer (2020, arXiv), which reports quality gains over ReLU or GELU for some
  variants. SwiGLU, from this line, is the strong baseline arm in Q-B.
- Narang et al. (2021, EMNLP) found that most proposed Transformer modifications did not transfer across
  implementations and tasks. The ones that helped were mostly minor or came from the same codebase.

**Relation.**
- These are related methods. GLU-family FFNs gate multiplicatively at each hidden unit. MoA instead gates a few
  scalar mixing weights per token over whole activation functions, shared across hidden channels (R2).
- Narang et al. is the right context for the Q-B pilot: an architecture gain reported at one scale and setup need
  not appear in another. It is a caution, not evidence about MoA.

## 6. Static activation mixtures (topic 5)

**Learned, input-independent combinations of activation functions.**

| Work | How the mixture is learned | Base set |
|---|---|---|
| Manessi and Rozza (2018, ICPR) | convex or affine combinations, learned during training | identity, ReLU, tanh and similar |
| Sütfeld et al. (2020, SAI; arXiv 2018), adaptive blending units | a trainable linear blend | tanh, ELU, ReLU, Swish and identity (per a survey summary; see matrix) |

**Relation.** These are the direct ancestors of the paper's LA arm and of this study's `la` arm. The source paper's
contribution relative to them is input dependence. MoA-Causal's E1 interventions ask how much predictive dependence
a trained MoA model places on that input dependence beyond the best constant mixture. This is the question the
static-versus-adaptive distinction raises, measured after training.

## 7. Conditional gain and feature modulation (topic 6)

**Background.**
- FiLM (Perez et al. 2018, AAAI): feature-wise affine modulation conditioned on an input.
- Squeeze-and-Excitation (Hu, Shen and Sun 2018, CVPR): input-dependent channel gating through a sigmoid.

**Relation.**
- These are conceptual similarities. MoA's sigmoid gates can be read as a per-token gain on each branch together
  with a composition over activations.
- That decomposition, a gain-only control (`gain`) and a composition-only control (`comp`), is this study's own
  construction for H-A3 and S2. We found no prior work that separates gain from composition in an activation
  mixture, within the limits in §0.

## 8. Causal interventions and mechanistic analysis (topic 7)

**Interventional analysis of trained networks.**
- Causal mediation for neurons and heads: Vig et al. (2020, NeurIPS).
- Causal abstraction with interchange interventions: Geiger et al. (2021, NeurIPS).
- Causal tracing: Meng et al. (2022).
- Circuit analysis with causal interventions: Wang et al. (2023, ICLR).
- Automated circuit discovery: Conmy et al. (2023, NeurIPS).

**Methodological sensitivity.** Zhang and Nanda (2024, ICLR) show that choices in activation patching (the
corruption method, the metric) can change conclusions. They recommend in-distribution counterfactuals over noise or
zeroing.

**Relation.** These are related methods.
- MoA-Causal's interventions are intervention-on-a-component experiments in this tradition.
- Its replacements are chosen to stay in distribution: calibration means, optimal constants, token tables, and
  permutations of real gate values (E2). The choice follows the concern Zhang and Nanda raise.
- Its outcome is the full next-token loss on a held-out corpus, not a task-specific logit difference.

## 9. Functional ablations and counterfactual interventions (topic 8)

**Li and Janson (2024, NeurIPS): optimal ablation.** They set a component to the constant that minimises the
expected loss, and argue this has better causal faithfulness than zero, mean or resample ablation.
- This is the closest methodological antecedent of the primary endpoint. E1d fits constant gates c* that minimise
  calibration NLL with the model frozen. That is an optimal ablation of the gates' input dependence.
- PE-A is therefore a direct application of optimal ablation to MoA gates.
- The manuscript should cite it as the general method. Neither the plan nor the project documents cite it, so it
  should be described as converging work, not as the source of E1d.

**Michel, Levy and Neubig (2019, NeurIPS).** Many attention heads can be removed at test time with little loss, and
the paper gives evidence that training dynamics matter for why multiple heads help.
- This is the general caveat behind the inference-versus-training separation: dependence at test time and benefit
  in training are different questions.

**Hooker et al. (2019, NeurIPS): ROAR.** Removal without retraining and removal with retraining measure different
things.
- This parallels the plan's rule that Q-A (inference-time dependence) and Q-B (training-time benefit) are never
  combined.
- It is also why H, the fine-tuning-with-frozen-gates experiment, was the planned bridge, and why its omission
  (future work) leaves the training-time question open.

**Relation.** These are methodological antecedents. What is new here is the *object*: the gates of a token-adaptive
activation mixture. The intervention logic is not new.

## 10. Statistical inference for correlated token-level observations (topic 9)

**Clustered resampling and errors.**
- Bootstrap foundations: Efron and Tibshirani (1993).
- Bootstrap for clustered data: Field and Welsh (2007, JRSS-B), who show that consistency depends on the assumed
  cluster model.
- For language-model evals, Miller (2024, arXiv) recommends clustered standard errors when items are grouped, and
  reports clustered errors more than 3× larger than naive ones on one benchmark.
- MoA-Causal's choice of the 256-token window as the resampling unit, rather than the token, follows this
  reasoning. The D5 dev illustration (token intervals 15–25% too narrow) is the same phenomenon at a smaller size.

**Significance testing in NLP.** Berg-Kirkpatrick, Burkett and Klein (2012, EMNLP) and Dror et al. (2018, ACL)
document paired-test practice and its frequent omission.

**Equivalence and multiplicity.**
- TOST with a smallest effect size of interest: Lakens (2017). This is the basis of the "Redundant" outcome and the
  SESOI.
- Holm (1979): family-wise error control, used for PE-A and S1–S3.
- Benjamini and Hochberg (1995): the false discovery rate, used for the exploratory family.

**Training-seed variance.**
- Bouthillier et al. (2021, MLSys): initialisation and data sampling contribute substantially to benchmark
  variance.
- Dodge et al. (2020, arXiv): initialisation and data order contribute comparably in fine-tuning.
- These are why one seed per Q-B arm supports no inferential claim, and why shuffle seeds are not treated as model
  seeds.

**Preregistration.** Nosek et al. (2018, PNAS).

**Relation.** These are methodological foundations. None is specific to MoA.

## 11. Evaluation leakage and contamination (topic 10)

**Dataset.** WikiText-103: Merity et al. (2017, ICLR).

**Duplication and leakage.**
- Lee et al. (2022, ACL): near-duplicates are common in language-modelling corpora, and train–test overlap affects
  over 4% of the validation sets of standard datasets.
- Magar and Schwartz (2022, ACL): contamination can be memorised without being exploited, depending on factors such
  as model size and frequency of exposure.
- Sainz et al. (2023, Findings of EMNLP): defines levels of contamination and argues it should be measured per
  benchmark.

**Relation.** These are related concerns, but MoA-Causal's setting differs.
- The models are trained from scratch on a fixed WikiText-103 article split, so there is no web-scale pretraining
  corpus to leak a benchmark.
- The relevant risk is duplicated text across the train and test articles. That inflates absolute loss but is
  shared by every intervention on the same windows.
- The splits are article-disjoint, but 6.9% of test 13-grams also occur in train, from shared Wikipedia phrasing.
- D1 is an exploratory contamination-robustness analysis. It excludes the 22,102 test target tokens whose
  preceding 13-gram occurs in train, and leaves the PE-A means essentially unchanged (0.16791, 0.12829 and 0.12216,
  against 0.16801, 0.12878 and 0.12210).
- This is the appropriate check here. It is not a benchmark-contamination audit.

## 12. Classification of prior work

| Category | Work |
|---|---|
| Directly studies the same question (dependence of a trained token-adaptive activation mixture on its gates) | **None found.** The source paper studies benefit and expressivity, not dependence. |
| Same architecture, different question | Wang et al. 2026 (MoA). |
| Related methods: what was intervened on | static and adaptive activation mixtures (Manessi and Rozza; Sütfeld et al.; Dynamic ReLU; ACON; Qian et al.) |
| Related methods: how | optimal ablation (Li and Janson); activation patching and causal tracing (Zhang and Nanda; Meng et al.; Vig et al.; Geiger et al.) |
| Related methods: baselines | GLU and SwiGLU (Dauphin et al.; Shazeer 2020) |
| Conceptual similarities | token-ID-dominated routing in MoE (Xue et al.; Roller et al.); FFNs as memories (Geva et al.); feature modulation (FiLM; SE); inference-versus-training ablation (Michel et al.; Hooker et al.); mixtures of nonlinearities in theory (Adlam et al.; Lesser and Chowdhury) |
| Methodological foundations | clustered inference (Field and Welsh; Miller); significance and equivalence (Berg-Kirkpatrick et al.; Dror et al.; Lakens; Holm; Benjamini and Hochberg); seed variance (Bouthillier et al.; Dodge et al.); preregistration (Nosek et al.); contamination (Lee et al.; Magar and Schwartz; Sainz et al.) |

## 13. What is different about this study, as far as this review supports

Each item is bounded by the search in §0, and the manuscript should keep the qualifier "to our knowledge, based on a
non-systematic search".

1. **Object of study.** We found no prior work that measures, by intervention, how much a trained token-adaptive
   activation mixture depends on its per-token gates beyond the best constant gates. The method, optimal-constant
   ablation, is not new (Li and Janson 2024). Applying it to MoA gates is.
2. **Decomposition.** We found no prior work that splits an activation-mixture gate into per-token gain and
   per-token composition and tests which carries the dependence (H-A3, S2, the `gain` and `comp` controls).
3. **Lexical versus contextual share of activation gating.** OpenMoE reports token-ID-dominated routing for sparse MoE
   experts, by descriptive analysis. Q-A measures the lexical share of *activation-mixing* gates by intervention,
   with a token-ID table (E1e) and token-matched permutation (E2 `token`). The question is parallel and the method
   differs; it is not a first.
4. **Evidence standard.** The study is preregistered, with a frozen plan and hashes, window-cluster inference, a
   SESOI with TOST, Holm and BH families, and deviations logged. None of these is new on its own. Their
   combination in an architecture-mechanism study is uncommon, but this review did not measure how uncommon, so
   the manuscript should not claim it is unique.
5. **Independent reimplementation.** No official MoA code exists, and we found no other reimplementation. This is a
   property of the study, not a scientific contribution.

**Claims this review does *not* support, and which the manuscript must not make:**
- that MoA is better or worse than SwiGLU in general;
- that the Q-B pilot contradicts the source paper, whose scale and setup differ;
- that inference-time dependence shows the gates help training (Michel et al. and Hooker et al. are the relevant
  cautions);
- any first-ever claim stated without the search-bounded qualifier.

## 14. Open items for the manuscript

- Read the full text of Li and Janson (2024) before describing the relation of E1d to optimal ablation in detail.
- Read Qian et al. (2018) before describing it beyond the metadata level.
- Recheck the MoA v3 text against v1-derived details (R1–R7), if v3 becomes readable.
- If time allows, run a targeted search for 2025–2026 analyses or reimplementations of MoA and similar
  token-adaptive activations, since this field moves quickly.
