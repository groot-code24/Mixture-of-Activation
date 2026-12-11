# Final research completion report

*Phase 9 of the 2026-12-11 master prompt. Prepared 2026-12-11 at repository commit `6177509` (manuscript v0.4).*

> **Scope of this report.** This report summarises the completed study and its evidence record. It introduces no new
> result: every number is transcribed from the manuscript (`paper/manuscript.md`, v0.4) or from the result files that
> the manuscript's Appendix C names. No experiment was run, no model was evaluated and no test-split data were read to
> prepare it. The peer review referred to in §20 is a **simulated, internal** review written by the AI assistant that
> helped carry out the work; it is not external peer review.

Labels used for findings throughout:

| Label | Meaning |
|---|---|
| **Confirmatory** | the preregistered primary endpoint PE-A, judged by the frozen verdict rule |
| **Secondary (preregistered)** | S1–S3, Holm-controlled within the family, per seed |
| **Exploratory** | preregistered or declared exploratory analyses; one Benjamini–Hochberg family (630 tests) |
| **Descriptive** | estimates with intervals but no hypothesis test (Q-B pilot, routing descriptives) |
| **Post hoc** | designed or computed after related results were known (D7 replication; seed-level t-intervals) |
| **Diagnostic** | checks on procedure rather than findings (convergence audit, determinism reruns) |

---

## 1. Executive summary

**Question.** Does a trained Mixture-of-Activations (MoA) language model functionally depend on the token-adaptivity
of its activation-mixing gates at inference time, and which properties of the gates does that dependence involve?
The study deliberately separates this *dependence* question (Q-A, confirmatory) from the *benefit* question (Q-B:
does token-adaptive gating improve model quality?), which appears only as a preregistered single-seed descriptive
pilot plus a post hoc replication of one arm.

**What was done.** Three bi-MoA models (4 layers, d = 192, 3.35M parameters, 30M tokens of WikiText-103 each, CPU,
seeds 1–3) were trained. Under an analysis plan frozen before any test evaluation, their native gates were replaced on
the held-out test split (1,256 windows of 256 tokens; 321,536 targets) by fitted constant gates, a token-identity
table, permuted gates, and gates with a fixed per-token gain or composition. Four comparison arms (LA, SwiGLU,
gain-only, composition-only) were trained at seed 1, and two further SwiGLU seeds were added post hoc.

**Main findings.**

| Finding | Status | Result |
|---|---|---|
| PE-A: fitted constant gates raise test NLL | Confirmatory | 0.16801, 0.12877, 0.12210 nats/token (seeds 1–3); 95% window-cluster CIs [0.16527, 0.17071], [0.12641, 0.13111], [0.11983, 0.12434]; raw p = 1/10,001 (resolution floor), Holm p = 3/10,001 in each seed. **Verdict: Supported.** |
| S1: token-identity table leaves a residual | Secondary | 0.016 nats/token in each seed; lexical share 87–90%, a lower bound dominated by layer 0 |
| S2: fixing gain costs more than fixing composition | Secondary | differences 0.166–0.247 nats/token; fixing the gain is exactly a per-token rescaling of the FFN output |
| S3: dependence beyond token identity | Secondary | token-matched shuffling costs 0.029 nats/token in every seed |
| Layer localisation | Exploratory | layer 0 dominates in every seed and intervention |
| Contamination sensitivity (D1) | Exploratory | PE-A changes by at most 0.0005 nats when train-overlapping 13-gram targets are excluded |
| Q-B pilot | Descriptive, single seed | SwiGLU −0.072 nats vs MoA; LA +0.040; gain −0.001; comp +0.009 |
| SwiGLU replication (D7) | Exploratory, post hoc | SwiGLU lower than MoA in each of three paired seeds (Δ −0.072 to −0.082) |

**Bottom line.** The study establishes, for these three small models, a robust inference-time dependence on
token-adaptive gates relative to fitted constants. It does not establish any training-time benefit of token-adaptive
gating; at this scale MoA reached higher test loss than SwiGLU in every paired seed. All findings come from one
corpus at one small scale.

**Readiness.** The work is **not** ready for submission. Open items: three author-owned placeholders in the
manuscript (AI-assistance sentence, software licence, artifact availability), an unresolved dataset licence, two
unverified references, no artifact deposit, no external review, no independent re-execution, and a stale artifact
inventory. The conservative recommendation (§23) is a **focused workshop paper** after these items are resolved, with
a **larger-scale follow-up study** before any full conference submission.

---

## 2. Research objective

To measure, by inference-time intervention on fixed trained weights, how much a trained MoA model's predictions depend
on its token-adaptive activation gates, and to decompose that dependence into lexical versus non-lexical parts and
into per-token gain versus per-token composition. The objective is *functional dependence of trained models*, not the
value of MoA as an architecture.

Out of scope by design (manuscript §1.3): any claim that MoA is better or worse than SwiGLU in general, any efficiency
claim, any training-time causal effect of the gates, and any generalisation beyond this corpus and scale.

---

## 3. Research questions and hypotheses

Source: `prereg/analysis_plan.md` v1.0, frozen at commit `32d2051` (SHA-256 `317bdbd9…`) before any test evaluation.

**Q-A (dependence; inference time; confirmatory).** How much predictive dependence on the gates is token-specific
beyond the best constant gates? How much is lexical? Is it carried by per-token gain or per-token composition?

**Q-B (benefit; training time; pilot).** Do MoA, LA, gain-only, composition-only and SwiGLU differ in terminal loss
at matched data and steps? One seed per arm, descriptive only.

| Hypothesis | Statement | Outcome |
|---|---|---|
| H-A1 (= PE-A) | Δ_adapt, the ΔNLL from replacing native gates by optimal constants in all layers, exceeds SESOI = 0.005 nats/token | **Supported** in all three seeds under the preregistered rule |
| H-A2 | a token-identity table recovers most but not all of the native loss | consistent (87–90% recovered; residual > SESOI in every seed). "Most" has no numeric threshold in the plan, so "consistent" is a judgement |
| H-A3 | fixing the per-token gain hurts more than fixing the per-token composition | consistent (S2 > 0 in every seed), with the interpretive limits in §8 |
| P1 (fidelity check) | MoA beats SwiGLU at this scale | **not met** on dev or test; Q-A is therefore reported as the dependence of a model that does not benefit from its gates relative to SwiGLU at this scale |

Verdict rule for PE-A: *Supported* if every seed has Holm-adjusted p < 0.05 and mean > SESOI; *Redundant* if every
seed is TOST-equivalent within ±SESOI; *Inconclusive* otherwise.

---

## 4. Model architecture

- **Backbone.** Llama-style decoder: 4 layers, d = 192, 4 heads, d_ff = 512, vocabulary 8,192, context 256, RMSNorm
  pre-normalisation, rotary position embeddings, tied embeddings.
- **bi-MoA FFN.** FFN(a) = W₃[(Σₖ ρₖ(a) φₖ(W₁a)) ⊙ (Σₖ πₖ(a) φₖ(W₂a))], with sigmoid gates ρₖ, πₖ (no bias, one
  scalar per activation per branch per token) over the dictionary GELU (exact), SiLU, ReLU², LeakyReLU (0.01), tanh,
  ReLU. Each token carries 12 gates per layer.
- **Decomposition.** Gain s = Σₖ gₖ and composition p = g/s per branch, so g = s·p exactly. Because W₃ is linear,
  FFN(a) = s_ρ·s_π·W₃[(Σ pₖφₖ(y)) ⊙ (Σ p′ₖφₖ(z))]: fixing the gains rescales each token's FFN output by one scalar
  and changes nothing else (manuscript §5.2, added in v0.4).
- **Reimplementation.** The source paper (Wang et al., 2026) released no code. Unstated choices are recorded as R1–R7
  (`docs/architecture/reimplementation_decisions.md`; manuscript Appendix G), from the paper's v1. Its v3 was not
  compared. R7 in the decisions file still says 50M tokens and "~35×"; the runs used 30M tokens and the ratio is about
  36× (erratum in Appendix G).

| Arm | FFN | Parameters |
|---|---|---|
| `moa` | bi-MoA, sigmoid gates | 3,353,280 |
| `la` | bi-LA, input-independent learned coefficients | 3,344,112 |
| `gain` | static learned composition × per-token sigmoid gain | 3,345,648 |
| `comp` | per-token softmax composition × static learned gain | 3,353,288 |
| `swiglu` | SwiGLU, same W₁, W₂, W₃ shapes | 3,344,064 |

---

## 5. Dataset and split methodology

WikiText-103-raw-v1, Hugging Face `Salesforce/wikitext` at revision `b08601e0…`. All splits are article-disjoint.

| Split | Source | Articles | Tokens | Role |
|---|---|---|---|---|
| train | official train minus calibration carve-out | 27,929 | 132,262,726 | training (each run uses 30M tokens) |
| calibration | official-train articles with sha256(title ∥ index) mod 100 < 2; never trained on | 543 | 2,476,069 | fitted constants, token tables, gate statistics |
| dev | official validation | 60 | 281,390 | LR selection, λ selection, debugging |
| test | official test | 60 | 321,623 | final endpoints only |

- Byte-level BPE tokenizer (8,192 tokens) trained on train only; tokenizer and split files are hash-frozen in
  `prereg/FROZEN.json`.
- Evaluation windows: non-overlapping 256-token windows; test 1,256 windows (321,536 targets), dev 1,099 (281,344),
  calibration fits 9,672 windows.
- Overlap: 6.90% of test 13-grams (4.76% of dev) also occur in train.
- Licence: the dataset card at the pinned revision is internally inconsistent (CC BY-SA 3.0 and GFDL in metadata, CC
  BY-SA 4.0 in its text). Not legally reviewed; the repository does not redistribute the data.

---

## 6. Experimental design

| Component | Runs / conditions |
|---|---|
| LR selection | 12 runs of 3M tokens at seed 0 (`moa`, `la`, `swiglu` × {1e-3, 2e-3, 4e-3, 8e-3}; 1e-3 added once by the preregistered edge rule) |
| Q-A | `moa_s1`, `moa_s2`, `moa_s3`, each evaluated under every intervention on dev and then, after Gate B, on test |
| Q-B pilot | `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1` against `moa_s1` |
| D7 replication | `swiglu_s2`, `swiglu_s3` against `moa_s2`, `moa_s3` |

**Interventions (gate tensors only; weights frozen; all constants from calibration data).**

| ID | Intervention | Role |
|---|---|---|
| E1a / E1b / E1c | global mean / per-layer mean / frequency-weighted heuristic constant | naive constants |
| **E1d** | constants c* = σ(θ) minimising calibration NLL (Adam, lr 0.05, 300 steps × 16 windows) | **primary endpoint** |
| E1e | token-ID table, shrunk to the layer mean with λ chosen on dev (λ = 1 in all seeds, the grid edge) | lexical share (S1) |
| E2 | gate permutations: across, within window, by position, by token (joint or independent across layers) | context alignment (S3 = token-matched, joint) |
| E3-gain / E3-comp | fix gain (keep composition) / fix composition (keep gain) at calibration means | S2 |
| E3-swap, E3-dose | swap largest and smallest gate; ±0.1, ±0.2 dose on each coordinate (seed 1, 128 windows) | exploratory |
| E4 | single-layer versions of E1b, E1d, E2-across, E3-gain, E3-comp; total and "direct" effects | layer localisation |
| E5 | token-category regressions of per-token ΔNLL | exploratory strata |

**What the design can and cannot establish.** It measures functional dependence of fixed trained networks. It cannot
establish a training-time contribution of gating; replacements move states off the training distribution; E4's
"direct" effect clamps downstream gates, not states, so it is not causal mediation.

**Gate B.** All selection and calibration decisions (LR, fitted constants, λ, deviations D1–D4) were made before the
first model evaluation on test (2026-12-08 19:14 IST).

---

## 7. Training methodology

| Setting | Value |
|---|---|
| Optimiser | AdamW (β = 0.9, 0.95); weight decay 0.1 on 2-D non-gating weights; no decay on gate parameters |
| Schedule | 2% linear warm-up; cosine decay to lr/20 |
| Batch / budget | 16,384 tokens per step; 30M tokens = 1,831 steps (≈ 9 tokens per parameter) |
| Learning rate | 0.002 for all arms (selected; `gain` and `comp` inherit the `moa` LR by rule) |
| Precision | fp32, deterministic algorithms, 8 threads, gradient clip 1.0 |
| Seeds | the seed sets initialisation and data order; seed k gives the same data order for every arm |

- LR sweep losses at 2e-3: moa 5.705, la 5.769, swiglu 5.896. Each arm's optimum at 30M tokens is unknown.
- Stale defaults: `configs/train/base.yaml` still lists 50M tokens and LR 0.004; every run used 30M and 0.002, set by
  hash-checked queue files (erratum `docs/errata_2026-12-10_scale_defaults.md`).
- Interruptions: `swiglu_s1` (step 1,068) and `swiglu_s3` (step 1,587) resumed from checkpoints, with 111 and 87
  recomputed steps bit-identical to the superseded records; `moa_s1` also has a verified bit-identical resume overlap.
- Provenance: every run records git commit and tree state, source, configuration, data and tokenizer hashes, seed,
  environment and times. Q-B arms were trained at commit `8410bfe` and the replication arms at `57d4c0f`.
- Disclosure: `src/moa_causal/data/wikitext.py` was untracked when `moa_s1`–`s3` were trained; its identity rests on
  the hash in the message of commit `f8e52ca`.

---

## 8. Confirmatory Q-A results

### 8.1 Primary endpoint PE-A (confirmatory)

| Seed | Native NLL | PE-A | 95% CI | d_z | p (raw) | p (Holm) |
|---|---|---|---|---|---|---|
| moa_s1 | 4.1006 | 0.16801 | [0.16527, 0.17071] | 3.36 | 1/10,001 | 3/10,001 |
| moa_s2 | 4.0783 | 0.12877 | [0.12641, 0.13111] | 3.06 | 1/10,001 | 3/10,001 |
| moa_s3 | 4.0981 | 0.12210 | [0.11983, 0.12434] | 2.97 | 1/10,001 | 3/10,001 |

Source: `results/qa/aggregate_test/primary.json`.

- **Verdict: Supported.** Every seed has Holm p < 0.05 and a mean above SESOI; every lower bound is also above SESOI
  (about 33, 25 and 24 times). No seed is TOST-equivalent.
- p-values are resolution floors of 10,000 sign flips, not estimates of extremity.
- Each interval is conditional on one trained model and its fitted constants. The across-seed range 0.122–0.168 is
  about ten times the within-seed half-widths (0.0023–0.0027).
- **Post hoc, descriptive:** a t-interval over the three seed means is [0.078, 0.201] (mean 0.140, df = 2); its lower
  end is about 16 times SESOI. It is crude and was not preregistered.
- **Diagnostic (convergence audit):** continuing the constant fit for 400 steps improved calibration NLL by 0.00110,
  0.00107 and 0.00086 nats/token (below SESOI); this gap is a lower bound, so PE-A is measured against fitted, not
  proven-optimal, constants.

### 8.2 Secondary family S1–S3 (preregistered; Holm within family)

| Endpoint | moa_s1 | moa_s2 | moa_s3 |
|---|---|---|---|
| S1 ΔNLL(E1e) | 0.01614 [0.01540, 0.01686] | 0.01667 [0.01590, 0.01743] | 0.01631 [0.01554, 0.01706] |
| S1 ratio E1e / E1d | 0.096 [0.092, 0.100] | 0.129 [0.124, 0.135] | 0.134 [0.128, 0.139] |
| S2 ΔNLL(E3-gain) − ΔNLL(E3-comp) | 0.24728 [0.24296, 0.25165] | 0.19271 [0.18896, 0.19646] | 0.16575 [0.16230, 0.16923] |
| S3 ΔNLL(E2 token-matched) | 0.02851 [0.02771, 0.02931] | 0.02951 [0.02871, 0.03029] | 0.02916 [0.02829, 0.02999] |

All nine tests: raw p = 1/10,001, Holm p = 3/10,001. Source: `results/qa/aggregate_test/secondary.csv`.

Interpretive limits, all stated in the manuscript:
- **S1** is a lower bound on lexical share: the table is a smoothed mean, λ sat at the edge of its grid, and the
  share is dominated by layer 0, where the token table explains 97–98% of gate variance (an empirical finding the
  architecture makes plausible; the layer-0 FFN input still contains one context-dependent attention update). E1d is
  fitted while E1e is a mean, so the ratio mixes replacement content with replacement quality.
- **S2** concerns per-token output scale versus per-token mixture, not activation selection in general. Both
  replacements are calibration means, not fitted optima, and the redundant dictionary may make the composition cheap
  to fix.
- **S3** shows non-lexical dependence; it is not necessarily contextual in a semantic sense.

---

## 9. Q-B results (preregistered pilot; descriptive; single seed)

| Arm | Test NLL | Δ vs moa_s1 | Window 95% interval | Token 95% interval |
|---|---|---|---|---|
| moa_s1 | 4.10064 | — | — | — |
| la_s1 | 4.14057 | +0.03993 | [+0.03659, +0.04323] | [+0.03716, +0.04273] |
| swiglu_s1 | 4.02843 | −0.07221 | [−0.07835, −0.06613] | [−0.07579, −0.06865] |
| gain_s1 | 4.09931 | −0.00132 | [−0.00449, +0.00195] | [−0.00410, +0.00145] |
| comp_s1 | 4.10966 | +0.00903 | [+0.00608, +0.01207] | [+0.00631, +0.01176] |

Source: `results/qb/pilot_losses.csv`. Dev ordering is the same (swiglu −0.0555; la +0.0388; gain −0.0067; comp +0.0069).

- Intervals cover evaluation noise for fixed trained models only, not training variance. No superiority claim is made.
- Matched on tokens and optimiser steps, not compute (MoA evaluates twelve activation maps per FFN call).
- **P1 not met:** MoA did not beat SwiGLU at this scale. This is not evidence against the source paper (36× smaller
  models, far fewer tokens, one corpus, one seed).
- The controls give no evidence that per-token composition helps training at this scale; this is single-seed.
- In the 3M-token LR sweep MoA had the lowest dev loss of the three swept arms; the ordering at 30M differs, and no
  explanation is offered.

---

## 10. D7 three-seed SwiGLU replication (exploratory; post hoc)

Protocol, analysis and reporting sentences were committed before training (`results/qb_swiglu_rep/PROTOCOL.md`,
ledger L20). Seed 1 reuses the Q-B pilot value.

| Seed | Test Δ (SwiGLU − MoA) | Test 95% CI | Dev Δ | Dev 95% CI |
|---|---|---|---|---|
| 1 | −0.0722 | [−0.0784, −0.0661] | −0.0555 | [−0.0616, −0.0496] |
| 2 | −0.0757 | [−0.0818, −0.0696] | −0.0614 | [−0.0669, −0.0557] |
| 3 | −0.0819 | [−0.0882, −0.0757] | −0.0603 | [−0.0662, −0.0545] |

Source: `results/qb_swiglu_rep/rep_losses_devtest.csv`.

- The pre-specified first sentence applies: **"swiglu had lower test NLL than moa in each of three paired training
  seeds at this scale."** Token-bootstrap intervals agree.
- Post hoc t-interval over the three paired differences: [−0.0888, −0.0644] (mean −0.0766, df = 2); crude.
- The intervals reflect evaluation-window uncertainty for fixed pairs, not training-seed uncertainty. D7 was designed
  after the seed-1 result was known, uses one LR chosen on a short seed-0 sweep, and compares terminal loss only.
- D7 was checked with same-code checks only; it was **not** independently recomputed.

---

## 11. Robustness findings

| Check | Status | Result |
|---|---|---|
| D1 contamination sensitivity: exclude 22,102 of 321,536 test targets (6.87%) whose preceding 13-gram occurs in train | Exploratory; decided before test | PE-A changes by at most 0.0005 nats (0.37%); every clean − all interval contains 0; S1 moves by −0.0002 to −0.0003 |
| D1 mask scope | — | computed against the full 132M-token train split, while each model saw 30M (about 23%): conservative. Exact token 13-grams only; no paraphrase or near-duplicate detection |
| Independent statistical recomputation | Independently recomputed (statistics only) | PE-A, S1–S3, all 630 exploratory tests, E5 regressions, the D1 mask and the seed-1 Q-B differences, by three scripts importing nothing from the pipeline; point estimates agree to < 1e-9, PE-A interval endpoints within 1.7e-4 |
| Remaining recomputation discrepancies | Exploratory only | BH discoveries 551 (frozen p) vs 550 (recomputed p); quintile boundary rule |
| Determinism (D6) | Verified internally | three Q-A evaluations re-run for provenance reasons reproduced the originals byte for byte (416 dev arrays; 104 condition files plus native outputs per test seed) |
| Training resume | Verified internally | three interrupted runs resumed with bit-identical overlapping steps |
| Permutation averaging | Exploratory | S3 on a single permutation seed gives 0.028–0.030, matching the 5-seed average |
| Convergence of E1d | Diagnostic | gap 0.0009–0.0011 nats (lower bound); frozen fit achieved 99.1–99.2% of the improvement |
| N1 diagnostic | Diagnostic | for moa_s3 layer 2 the per-layer constant was 4.8e-6 worse than its start on a 256-token probe; on 309,504 calibration tokens it was better (−6.3e-5). Affects only exploratory E4 single-layer E1d rows |

---

## 12. Exploratory findings

All exploratory; q-values from one 630-test BH family (D4): 551 discoveries at FDR 0.05, six with q in [0.040, 0.050).
Many raw p-values sit at the 1/10,001 floor, so their ordering carries no information.

- **Naive vs fitted constants (E1a–c vs E1d).** Fitting roughly halves the cost of per-layer-mean replacement (ratios
  0.49–0.56). Mean replacement would overstate dependence by about a factor of two.
- **Gate shuffling (E2).** Unrestricted, within-window and position-matched shuffles cost 0.263–0.401 nats, all above
  E1d; token-matched shuffling costs about 0.03. Ordering in every seed: token-matched ≪ fitted constant < mean
  constant ≲ unrestricted shuffle. Window topic and absolute position do not explain the gates' value.
- **E3-swap.** 0.300–0.336 nats; not interpretable as the importance of the top activation, because the dictionary is
  partly redundant (ReLU and LeakyReLU are identical for positive inputs; GELU and SiLU are highly correlated with
  them) and which pairs were swapped is not analysed.
- **E3-dose.** Seed 1 only, 128 windows: 154 of 192 conditions are BH discoveries; not interpreted further.
- **Layer localisation (E4).** Layer 0 dominates in every seed and intervention (e.g. E1d per-layer fit 0.084–0.136
  at L0 vs ≤ 0.035 elsewhere). All 30 heterogeneity Wald statistics are χ²₃ ≥ 2,039. The gate-propagated component
  is small and, at layer 0 for E1b, slightly negative.
- **Routing descriptives (descriptive; not independently recomputed).** The token table explains 97–98% of gate
  variance in layer 0, falling to 55–61% in layer 3; position explains ≈ 0%; gain variability falls with depth;
  composition entropy stays at 0.79–0.90 of maximum.
- **E5 token categories.** Raw E1d dependence grows toward rarer target tokens; mid-sentence capitalised words carry
  more adjusted dependence (β = 0.040–0.064, q < 1e-20 per seed). Several coefficients change sign across seeds;
  quintile coefficients are boundary-sensitive (8 of 75 change in sign or significance under an alternative rule);
  `eos` rests on 59 tokens.
- **Dependence without proportional benefit (descriptive; seed 1).** Removing MoA's adaptivity after training costs
  0.168 nats; training the static LA mixture from scratch ends only 0.040 nats worse than MoA, about a quarter of the
  intervention cost. The two quantities differ in kind and both are single-seed.

---

## 13. Statistical methodology

- **Unit:** the 256-token evaluation window (1,256 per seed on test). Tokens are never treated as independent.
  Training seeds are analysed separately; no test across seeds.
- **Intervals:** window-cluster bootstrap, B = 10,000, 95% percentile.
- **Tests:** two-sided sign-flip randomisation on window means, 10,000 flips, p = (b + 1)/10,001.
- **Effect size:** d_z on window means; descriptive and window-length dependent.
- **Equivalence:** TOST with 90% CI inside ±SESOI.
- **SESOI:** 0.005 nats/token, half the smallest MoA improvement in the source paper's v1. A conventional threshold
  borrowed from a training-time quantity at much larger scale; nothing calibrates it to this setting.
- **Multiplicity:** Holm across seeds for PE-A (conservative under the intersection–union verdict rule); Holm within
  S1–S3 per seed; one BH family of 630 exploratory tests (D4).
- **E5:** OLS with window-clustered CR1 standard errors; five implementation choices not stated in the plan, none
  affecting PE-A or S1–S3.
- **Q-B:** window-cluster bootstrap primary, token bootstrap as sensitivity (D5); no hypothesis test.
- **Not propagated:** calibration-fitting uncertainty of E1d, E1e and the E3 means; article-level clustering (60
  test articles). Neither was preregistered or computed.
- **Independent recomputation:** three stages (different bootstrap stream; separate 128-bit-hash contamination mask;
  Dirichlet bootstrap with t-intervals), written by the authors within the project. They recompute statistics from
  stored outputs; they are not re-executions and not checks by another party.

---

## 14. Deviations and procedural departures

Full text: `prereg/deviations.md` (append-only; SHA-256 `1533c2f8…` at this report). Disclosure matrix:
`results/stage7_deviation_disclosure_matrix.md`.

| ID | What | Decided before test? |
|---|---|---|
| D1 | 13-gram contamination sensitivity (exploratory) | yes |
| D2 | E2 permutation seeds averaged per token; S3 = 5-seed average | yes |
| D3 | E4 contrasts defined (gate-propagated; heterogeneity Wald) | yes |
| D4 | one exploratory BH family (630 tests) | yes |
| D5 | Q-B intervals: window-cluster primary, token bootstrap sensitivity | no (after Q-A test; before Q-B training) |
| D6 | provenance-only reruns of moa_s2 dev and moa_s2/s3 test; byte-identical (the plan allows reruns only for crashes) | n/a (disclosure) |
| D7 | exploratory SwiGLU seed replication | no (post hoc) |

Other disclosures (not entries in the deviation log):
- `primary.json` carries a stronger, non-preregistered verdict label; only "Supported" is reported.
- Stale configuration defaults (erratum).
- Five unstated E5 implementation choices.
- `wikitext.py` untracked during MoA training.
- Test token ids read before Gate B for data preparation and the 13-gram overlap count.
- The article-header rule was written with reference to one raw test-split line during data preparation, before the
  plan was frozen (disclosed in manuscript v0.4 and ledger L27, by decision not in `deviations.md`).
- During Phase 7 the bytes of the 1,008 stored test-output arrays were hashed once; no values were read.
- The seed-level t-intervals are post hoc.

---

## 15. Limitations

The manuscript lists 28 limitations (§15) and the threats to validity (§16). The most consequential:

1. **Scale and corpus.** 3.35M parameters, 30M tokens, CPU, WikiText-103 only; about 36× smaller than the source
   paper's smallest model. S1 and the layer-0 concentration are the findings most exposed to this regime.
2. **Inference-time only.** No experiment establishes a training-time causal effect. The preregistered frozen-gate
   fine-tuning experiment H was not run, and would address recoverability, not training from scratch.
3. **Narrow uncertainty.** Intervals are conditional on each trained model and its fitted replacements; they ignore
   calibration-fitting uncertainty and article-level correlation (60 test articles). Three MoA seeds cannot
   characterise the seed distribution.
4. **Replacement quality.** E1e and the E3 replacements are means, not fitted optima; λ sat at the grid edge; the
   dictionary is redundant. These limit what S1 and S2 can say.
5. **Single-seed Q-B** for every arm except SwiGLU; one LR for all arms, chosen on 3M-token runs.
6. **No independent re-execution** of data preparation, training or interventions; artifacts not deposited.
7. **Procedural departures and test contacts** (D5, D6, D7; test-id reads; header rule; Phase 7 hashing).
8. **No OOD evaluation, no efficiency comparison, unverified references (2), unresolved dataset licence, no software
   licence.**

---

## 16. Reproducibility status

| Item | Status label | Evidence |
|---|---|---|
| Statistics from stored per-token outputs (PE-A, S1–S3, 630 exploratory tests, E5, D1 mask, seed-1 Q-B) | **Independently recomputed** (by implementations written by the authors) | `results/final_audit/out/phase2_independent_checks.json`, `results/phase6_stage3/out/`; ledger L7, L17 |
| D7 replication comparison; routing descriptives | **Not independently recomputed** | same-code checks only |
| Q-A evaluation outputs (3 reruns) | **Verified internally** (byte-identical on the original machine) | D6; ledger |
| Training resume overlaps | **Verified internally** | §7 |
| Fresh clone (same machine, commit `1574e1d`) | **Verified internally** | pytest 100/101 (one line-ending failure, remedied as documented); 80/80 numbers; 284/284 figure and table checks; figures and tables regenerate identically |
| Data preparation, tokenizer training, model training, interventions | **Not independently reproduced** | no re-execution by another party or on another machine |
| Cross-platform bit-identity | **Not verified** | untested; should not be expected |

At this report (working tree at `6177509`): `pytest` 101 passed; `check_manuscript_numbers.py` 80/80;
`check_v04_additions.py` 23/23.

Known obstacles: four historical verification scripts hard-code the original path; audit hashes of CRLF text files
differ in a fresh LF clone (`reproducibility/07_hashes_and_line_endings.md`); stale configuration defaults; days of
CPU time for full re-execution (3–5 h per training run); `scripts/validate_qa_pipeline.py pipeline` rewrites a tracked
file and must not be run.

---

## 17. Artifact inventory

- **Inventory:** `reproducibility/artifact_inventory.csv`, built in Phase 7 by `reproducibility/scripts/build_inventory.py`,
  with 614 entries: 492 committed, 122 not committed. By role: 288 evidence, 111 verification, 94 reproduce,
  80 documentation, 14 data, 27 not required. Each row records path, purpose, type, provenance, hash (git form and
  recorded form), line endings and whether the recorded hash matches.
- **Not distributed:** the dataset (pinned public revision), checkpoints, fitted constants, gate tensors and per-token
  arrays (about 3.8 GB, local only). Checkpoints and test per-token arrays have recorded hashes; dev per-token arrays
  have provenance ids and one bit-for-bit rerun comparison but no per-file hash list.
- **Stale:** the inventory predates commits `5a5c272` (Phase 8), `6177509` (v0.4) and this report. It will be
  refreshed in the cross-document QA (Part 9 of the master prompt), not here.
- **Untracked local artifacts** (arrays, gate tensors, fits, archives under `results/qa/`, `results/qa_archive/`,
  `results/qb*/…_arrays/`, `results/phase6_stage3/out/d1_mask_independent.npy`) are deliberately not committed.

---

## 18. Manuscript status

- `paper/manuscript.md`, **draft v0.4**, committed at `6177509`; 1,283 lines; "Anonymous authors"; not submitted.
- Title: "Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time Intervention
  Analysis".
- Every number is transcribed from a result file named in Appendix C; checked by `check_manuscript_numbers.py`
  (80/80) and `check_v04_additions.py` (23/23).
- History: v0.2 `745c68b`, v0.3 `b8cd50a`, v0.3.1 `d61f698`, v0.4 `6177509` (Appendix F lists the changes).
- **Open in the manuscript:**
  - §20 AI-assistance statement: the bracketed sentence must be written by the authors.
  - §19 software licence placeholder.
  - §19 artifact-availability placeholder.
  - Two † references (RoFormer, RMSNorm) unverified against publisher records.

---

## 19. Figure and table status

- **Figures:** nine PNGs in `paper/figures/` (design, MoA FFN, PE-A, static gates, shuffling, gain vs composition,
  D1, Q-B and replication, routing), generated by scripts in `paper/scripts/` from tracked result files only, with
  `paper/figures/MANIFEST.json` and plotted data in `paper/figures/data/`.
- **Tables:** nine table files (`tab01`–`tab09`, CSV and Markdown) in `paper/tables/`, with `INDEX.md` mapping each
  to the manuscript table it reproduces and `MANIFEST.json` recording sources. T9 (deviations and limitations) has 35
  rows after v0.4.
- **Validation:** `paper/scripts/validate_figures_tables.py`, 284 checks, 0 failed at v0.4
  (`paper/figures_tables_checks.md`); figures and tables regenerated identically in the Phase 7 fresh clone.
- Figures 1 and 2 are schematics with no plotted data.

---

## 20. Simulated reviewer assessments

> Simulated, internal review by the AI assistant that helped carry out the work (`paper/review/`, ledger L28). It is
> not independent and not external peer review.

| Reviewer persona | Focus | Recommendation on v0.3.1 |
|---|---|---|
| 1 | Machine-learning methodology | potentially suitable for workshop submission after revision |
| 2 | Statistics and causal inference | minor revision |
| 3 | Reproducibility and empirical rigour | major revision |

**Consolidated: major revision; realistic target after revision a workshop.** None of the 41 concerns (19 major, 22
minor) threatens the PE-A verdict. They concern how far the secondary findings can be interpreted, what the
uncertainty covers, overstatements, and disclosure, licensing and artifact availability.

**Status after v0.4:**
- Class A (text revisions): applied in v0.4.
- Class B (article-cluster bootstrap; Benjamini–Yekutieli recount): not approved, not run; limitations stated.
- Class C (new experiments): future work, not authorised.
- Class D (researcher decisions): title, seed-level t-intervals and the header-rule disclosure (manuscript only)
  decided and applied; AI-statement wording, software licence, dataset-licence handling and artifact deposit still
  open.

No experimental result was changed in response to the simulated review.

---

## 21. Unresolved issues

**Need a new experiment (not authorised; future work):** larger scale and longer training (U1); per-layer and
loss-fitted lexical tables, λ below 1 (U2); dictionary similarity analysis and non-redundant dictionary (U3); fitted
gain-only and composition-only replacements (U4); more training seeds (U5); nested bootstrap refitting the replacements
(U6); re-execution on a second machine (U7); experiment H or training-from-scratch ablations (U8); validated OOD
shift (U9).

**Need approval (analysis of stored test outputs):** article-cluster bootstrap (U10); Benjamini–Yekutieli recount
(U11).

**Need the researcher's decision:** AI-assistance wording (U12); software licence (U13); dataset-licence handling
(U14); artifact deposit, which is publication and needs separate authorisation (U15).

**Permanent features of the record (disclosure only):** untracked `wikitext.py` at MoA training; stale defaults; D6
reruns; test-id reads and header rule; CRLF audit hashes; the mean-based verdict rule and borrowed SESOI; quintile
boundary sensitivity and the 59-token `eos` stratum.

**Process items:** the review was not independent (U19); two references unverified (U20); no new literature search
since the project's non-systematic review (U21); the artifact inventory is stale until Part 9.

---

## 22. Future research directions

In rough order of how much each would strengthen the contribution:

1. **Scale.** The same frozen protocol at one or more larger scales and longer training, to test whether the lexical
   share, the layer-0 concentration and the MoA–SwiGLU ordering persist.
2. **Training-time evidence.** Training-from-scratch ablations (MoA vs fixed-gain or fixed-composition variants with
   several seeds), and the preregistered experiment H for recoverability.
3. **Better replacements.** Per-layer and loss-fitted token tables, an extended λ grid, and fitted gain-only and
   composition-only replacements, so that S1 and S2 compare equally optimised replacements.
4. **Dictionary.** A similarity analysis of the dictionary members and a non-redundant dictionary.
5. **Seeds.** More training seeds for every Q-B arm.
6. **Uncertainty.** Article-cluster bootstrap and a nested bootstrap that refits the replacements.
7. **Generality.** A second corpus and a validated OOD shift.
8. **Reproduction.** Re-execution of at least one training run and one Q-A evaluation on a second machine, ideally by
   another party, using deposited checkpoints.

---

## 23. Publication-readiness assessment

### 23.1 Answers to the required questions

**What did the research establish?** In three small bi-MoA models trained on WikiText-103, replacing the native
token-adaptive gates with the best fitted constant gates raises test NLL by 0.122–0.168 nats/token, far above the
preregistered SESOI in every seed (confirmatory, Supported). Within the preregistered secondary family, most of that
dependence is recoverable from token identity (a lower bound of 87–90%, dominated by layer 0), a residual of about
0.03 nats survives token-matched shuffling, and fixing the per-token output scale costs far more than fixing the
per-token mixture under mean replacement. The primary result is insensitive to excluding train-overlapping text.

**What did it fail to establish?** Any training-time benefit or causal role of token-adaptive gating; any advantage
of MoA over SwiGLU (the opposite ordering was observed in every paired seed at this scale); whether the findings hold
at larger scale, on other corpora, or out of distribution; how the lexical share is distributed across layers; how
much of S2 reflects the redundant dictionary; any efficiency property; and an independent end-to-end reproduction.

**Which results are confirmatory?** PE-A only, with S1–S3 as the preregistered secondary family under Holm control.
**Which are exploratory?** E1a–c, E2 variants other than S3, E3-swap, E3-dose, E4, E5, D1; descriptive: Q-B pilot and
routing descriptives; post hoc: D7 and the seed-level t-intervals; diagnostic: convergence audit and N1.

**Strongest methodological limitations.** (1) One small scale and one corpus. (2) Inference-time interventions only.
(3) Intervals conditional on each model and blind to article nesting and fitting uncertainty, with only three seeds.
(4) Unequally optimised replacements and a redundant dictionary limiting S1 and S2. (5) No independent re-execution.

**Can another researcher inspect the artifacts?** Only partly, and only once the researcher shares the repository
(nothing has been pushed or published). The repository contains the frozen plan, deviation log, code and tests, queue
files, provenance records, aggregate results, figure and table sources, verification scripts and the execution
ledger. The checkpoints, fitted constants and per-token arrays (about 3.8 GB) exist only on the original machine, so
the stored-output analyses cannot currently be checked by anyone else.

**What would independent reproduction require?** A released repository with a software licence; the dataset at the
pinned revision (with its licence checked); the pinned environment; either deposited checkpoints and per-token arrays
(to re-run interventions and statistics) or a full re-execution (nine 30M-token training runs at 3–5 h each plus
several hours of Q-A evaluation per seed and split on a comparable CPU); comparison against the recorded hashes,
allowing for line endings; and, to count as independent, execution by another party on another machine. Bit-identity
across hardware should not be expected, so agreement would need a stated numerical tolerance.

**What further experiments would materially strengthen the contribution?** Larger scale (§22 item 1),
training-from-scratch ablations with several seeds (item 2), equally optimised lexical and gain/composition
replacements with per-layer tables (item 3), a non-redundant dictionary (item 4), and cross-machine re-execution
(item 8). The article-cluster bootstrap would strengthen the statistics without new experiments but needs approval
because it analyses test outputs.

### 23.2 Venue assessment

| Option | Assessment |
|---|---|
| **Focused workshop paper** | **Suitable after the pre-submission items below.** The contribution is methodological and mechanistic: a preregistered, audited intervention study with a clear separation of dependence from benefit and an informative negative Q-B result. A workshop on interpretability, science of deep learning or reproducibility is a natural fit for one small-scale setting. |
| **Short empirical research paper** (main venue) | **Not recommended now.** Reviewers would very likely ask for at least one larger scale and more seeds; the secondary findings are narrow in what they can show (lower-bound lexical share dominated by layer 0; S2 limited to output scale under mean replacement); and the artifacts are not available to check. |
| **Larger-scale follow-up before submission** | **Recommended before any full conference submission.** The scale-dependent findings (S1, layer-0 concentration, MoA vs SwiGLU) are the ones a follow-up would test, and the frozen protocol can be reused. This requires new training runs, which have not been authorised. |

### 23.3 Conservative recommendation

The research is **complete as a preregistered study** and its confirmatory result is secure within its stated scope,
but it is **not publication-ready**. Generating the documentation does not make it so. Before any workshop
submission the following must be done by, or with the explicit authorisation of, the researcher:

1. Write the AI-assistance sentence in §20.
2. Choose a software licence and decide how the unresolved dataset licence is handled.
3. Decide on artifact availability; depositing checkpoints and per-token outputs is publication and needs separate
   authorisation.
4. Verify the two † references.
5. Obtain at least one review from people outside the project (contacting them needs separate authorisation).
6. Optionally approve the article-cluster bootstrap and BY recount (class B).
7. Complete the external research audit and cross-document QA (Parts 8–9), including the inventory refresh.

With these done, a focused workshop paper is the appropriate target. A main-venue paper should wait for a
larger-scale, multi-seed follow-up.

---

## Appendix. Phase and commit record

| Phase | Commit | Ledger |
|---|---|---|
| Plan frozen (v1.0) | `32d2051` | — |
| LR selection | `2c3d62f` | — |
| Q-A training and dev evaluation | `c186f37`, `1b1ba65` | — |
| Gate B test execution and audits | `08584b6` | L4–L10 |
| Q-B training and evaluation | `ebc0050`, `3fa3808` | L14–L16 |
| Independent scientific audit; optional-experiments memo | `2faa728` | L17–L18 |
| D7 protocol, training, dev, test | `57d4c0f`, `77f99d9`, `ec896c5`, `b17c685` | L20–L23 |
| Manuscript v0.2 / v0.3 / v0.3.1 | `745c68b`, `b8cd50a`, `d61f698` | L25 |
| Phase 6 figures and tables | `1574e1d`, `8ed2159` | L26 |
| Phase 7 reproducibility package | `d3c44df` | L27 |
| Phase 8 simulated review | `5a5c272` | L28 |
| Manuscript v0.4 | `6177509` | L29 |
| Phase 9 (this report) | the commit that adds this file | L30 |
