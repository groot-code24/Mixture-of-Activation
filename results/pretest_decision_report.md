# Pre-test decision report: C3, C4, C5 (Gate A)

**Date:** 2026-12-05.

**Status:** awaiting the researcher's decision. Nothing here has been implemented, and no test data were read to prepare it.

**Sources:**
- `prereg/analysis_plan.md` v1.0 (sha256 `317bdbd9…3679d41`, unchanged), quoted with line numbers.
- `scripts/aggregate_qa.py`, `scripts/analyze_e5.py`, `scripts/run_qa.py`, `src/moa_causal/interventions/gates.py`.
- Design information from **dev** smoke outputs of the 3M-token stand-in checkpoint `sweep_moa_lr0.002` (16 windows). These describe the variance structure only and are not results about the Q-A models.

**What this report does not touch:** none of the three decisions affects PE-A (`aggregate_qa.py:46–58`: E1d all-layer, Holm across 3 seeds, the SUPPORTED/REDUNDANT/INCONCLUSIVE rule). The primary endpoint and its decision rule stay exactly as frozen.

---

## C3: How the E2 permutation seeds enter inference

### Preregistered wording
- §5 (l. 68): "E2 | native gates permuted over positions: `across`, `within` (window), `position` (same t), `token` (same input id); `joint` (one permutation for all layers) vs `indep`; **permutation seeds 0–4 (all-layer), 0–2 (single-layer)**".
- §6 (l. 96): "S3 context alignment: ΔNLL(E2 `token`, joint) — does any context information survive token-matched shuffling?"
- §6 (l. 98): "Exploratory … all other E2 variants …"
- §7 (l. 113): "for each intervention in {E1d, E1e, **E2-across-joint**, E3-gain, E3-comp} …"
- §9 (l. 130): the number of seeds was reduced "10 → 5 (all-layer) and 5 → 3 (single-layer)" to save compute.

### What the code does
- `run_qa.py` evaluates each permutation seed as a separate condition (`E2_<kind>_<joint|indep>_s<k>`, 40 all-layer; `E4_L<l>_<mode>_E2across_s<k>`, 3 per layer and mode).
- S3 uses **only** `E2_token_joint_s0` (`aggregate_qa.py:68`).
- E5 uses only `E2_across_joint_s0` (`analyze_e5.py:21`). D1 also uses `E2_token_joint_s0`.
- Every other seed realization, including `E2_token_joint_s1…s4`, enters the exploratory BH family as a **separate test** (`aggregate_qa.py:86–88`).
- `e2_by_type.csv` reports the mean, minimum and maximum over seeds descriptively only.

### The ambiguity
- The plan never designates seed 0 as the confirmatory realization. "s0" is a choice made in the code.
- The plan defines E2 as a condition **with** five realizations. The seed count was budgeted like a Monte Carlo sample size (10 → 5), which suggests the realizations were meant to be averaged.
- The plan does not say how S3 and E5 combine them.

### What a permutation seed is
It is a draw from the randomization distribution of the intervention. It is **not** a model-training seed. The training seeds are the 3 MoA models, and every claim still requires all three to agree (§6, l. 85–86). Five shuffle seeds are five noisy measurements of one quantity on the same windows and the same model. They are strongly dependent and must never be counted as n = 5 replications.

### Design information (stand-in, dev, 16 windows; not a result)
- **Between-seed spread of the condition mean:** for `E2_token_joint`, an SD of 0.0012 around a mean of 0.0129.
- **Within each window:** the SD of the window-mean ΔNLL across the 5 permutations is 0.0047, against a between-window SD of 0.0071.
- **Consequence:** permutation noise is a large share of per-window variance. A single realization makes S3 noticeably noisier than the condition's expected effect requires.

### Options
| | Option A: s0 confirmatory, 5-seed mean as robustness | **Option B: average the realizations within each window, then infer at window level** | Option C: test each seed, combine p-values |
|---|---|---|---|
| Estimand | The effect of **one** randomly drawn shuffle | The **expected** effect over the shuffle distribution, estimated with 5 Monte Carlo draws | Same as B, combined after testing |
| Relation to the plan | The plan doesn't name s0; this would freeze a code default | Matches "ΔNLL(E2 token, joint)" as a condition defined with seeds 0–4. The plan is silent on combination, so this is a **clarification**. | Not in the plan, and the dependence across seeds makes combination rules invalid or ad hoc |
| Precision | Lowest: the realization noise stays in | Higher: realization variance falls by about 1/5 | — |
| Window independence | Unchanged | Unchanged. Each window still contributes one paired value, and bootstrap and sign-flip run over windows. | — |
| Risks | Lower power for S3. A seed is privileged arbitrarily. | Slightly more compute in aggregation only, since all seeds are already evaluated | Anti-conservative if seeds are treated as independent |

**Does averaging change the estimand?**
- Formally, both A and B estimate the same population quantity: the expected ΔNLL under a random token-matched shuffle.
- A uses one draw, so its estimate carries extra Monte Carlo error.
- B changes the **statistic** and its precision, not the scientific question.
- B does not turn the 5 seeds into replicates: the inferential unit stays the window.

**Limitation that applies to every option:**
- The `across`, `position` and `token` permutations move gates **between** windows, so one window's intervened NLL depends on gates drawn from other windows.
- Window-level paired differences are therefore weakly dependent under these kinds.
- This is inherent in the preregistered design; it should be stated as a limitation, and it doesn't change the choice between A and B.

### Recommendation: Option B, with full per-seed transparency
- **S3:** the per-token ΔNLL averaged over `E2_token_joint_s0…s4`, then `paired_summary` on window means, with Holm in the secondary family as frozen.
- **E5:** `E2-across-joint` averaged over s0–4.
- **D1:** the same averaged S3 quantity.
- **Exploratory E2:**
  - All-layer: one test per (kind × joint/indep × model) on the 5-seed average, giving 7 tests per model seed besides S3.
  - E4 single-layer E2-across: one test per (layer × mode × model) on the 3-seed average.
  - This replaces 5 or 3 highly dependent tests of one condition.
- **Reported descriptively:** every individual seed's estimate, as a minimum–maximum spread, in a supplementary table.
- **Sensitivity:** S3 on s0 alone, labelled.
- **Status:** a pre-test **clarification of an unspecified detail**, to be logged in `deviations.md` as D2 with the date and the reason above. It is not a change to any hypothesis or endpoint.

---

## C4: E4 layer-specific and total-versus-direct contrasts

### Preregistered wording
- §5 (l. 73): "E4 | E1b, E1d (per-layer fit), E2-across, E3-gain, E3-comp applied to one layer at a time; **total effect (downstream recomputed)** and **direct effect (downstream clamped to native)**".
- §6 (l. 98–99): exploratory BH includes "**E4 layer and total-vs-direct contrasts**".

### What the code does
- **Evaluation:** `run_qa.py` evaluates all 56 E4 conditions (`E4_L<l>_<total|direct>_<intervention>`). Each is a paired test against the native model.
- **What "direct" means:** the pipeline validation (§3.9) confirmed:
  - in direct mode, the gates of every layer after *l* are replaced by the **native recorded gates**;
  - the downstream hidden states, attention and FFN outputs are still recomputed from the perturbed residual stream;
  - layers before *l* are bit-identical to native.
- **Layer 3:** total and direct are bit-identical, because nothing is downstream. On the stand-in this held for all 5 interventions, which makes it a useful invariant.
- **Gap:** no layer contrast and no total-minus-direct contrast is computed (`aggregate_qa.py` stops at per-condition tests).
- **E1d per-layer constants:** each is fitted with the other layers native and downstream gates recomputed, so they are optimal for total mode. Direct mode reuses them.

### Proposed definitions
All quantities are per model seed *s*, layer *l* ∈ {0,1,2,3}, and intervention *i* ∈ {E1b, E1d, E2-across (C3 average), E3-gain, E3-comp}. Signs follow the plan: positive means worse.

- Δ_total(l,i) = mean NLL[i at l, downstream recomputed] − NLL[native]
- Δ_direct(l,i) = mean NLL[i at l, downstream gates clamped to native] − NLL[native]
- **Δ_gate-propagated(l,i) = Δ_total − Δ_direct**, computed per token and then per window. It is 0 by construction at l = 3, so it is reported for l = 0, 1, 2 only.
  - **> 0:** downstream gates re-routing in response to the perturbation make the damage **worse**.
  - **< 0:** the re-routing **compensates**.
  - The stand-in shows negative values at layers 0–2. That is design information only.
- **Layer heterogeneity:** H0: Δ_total(0,i) = … = Δ_total(3,i). The same is tested separately for Δ_direct.

### What these quantities can and cannot establish
- **Can:** the share of an intervention's inference-time effect that depends on downstream gates being free to change, at fixed downstream weights.
- **Cannot:**
  - It is **not** a natural indirect effect, and it is **not** a causal mediation estimate. The "direct" condition holds downstream gates at their native values while the residual stream they would act on has changed. That makes it a controlled-direct-effect-style contrast with the mediator fixed at a value that is jointly impossible with the perturbed state, and the two paths interact non-linearly, so the difference is not additive.
  - It does not show that layers "use" routing for any particular function, and it says nothing about training-time causality.
- **Reporting:** the manuscript will call it "the gate-propagated component (total − direct)" and attach this caveat.

### Statistical specification
| Item | Specification |
|---|---|
| Paired unit | The evaluation window. Per-token differences are averaged within windows first, using the same `window_sums` as everywhere else. |
| Per-layer effects and Δ_gate-propagated | `paired_summary`: window-cluster bootstrap (B = 10,000, percentile 95% CI), two-sided sign-flip on window means, d_z. The per-token contrast is formed before window aggregation. |
| Layer heterogeneity (omnibus) | Per (seed, intervention, mode): the vector of the 4 layer effects; Wald statistic on the 3 centred contrasts, with the covariance from the same 10,000 window-bootstrap resamples; compared with χ²(3). One omnibus per (seed, intervention, mode), so 10 per seed. Pairwise layer differences are reported **descriptively** with bootstrap CIs and are not tested, to avoid 6 more tests per cell. The test's size will be checked by simulation under H0 before use. |
| Multiplicity | All E4 tests are **exploratory** (plan l. 98–99) and enter the exploratory BH family defined by C5. Nothing in E4 is confirmatory. |
| Per model seed | 15 gate-propagated contrasts + 10 heterogeneity omnibus tests; the 40 per-layer effect tests already exist. |
| Cross-seed claims | Described as consistent only if all 3 seeds agree in sign, and in BH significance where significance is claimed. |

**Status:** this is an **operationalization** of quantities the plan names without defining them. It is not a change to any hypothesis or endpoint. To be logged as D3.

---

## C5: Exploratory multiple-testing family

### Preregistered wording
- §6 (l. 98–99): "**Exploratory (Benjamini–Hochberg FDR 0.05 across all remaining tests):** E1a–c, all other E2 variants, E3-dose/swap, E4 layer and total-vs-direct contrasts, **E5 categories**, OOD, H, Q-B pilot."
- §7 (l. 113–115): "OLS of per-token ΔNLL on the category indicator + … window-clustered (CR1) SEs; report β_category, **BH across categories × interventions × seeds**."
- §6 (l. 101–103), Q-B: "**No hypothesis test is declared for Q-B.**"
- OOD is not defined anywhere in the plan. H (§5, l. 74) has no implementation.

### What the code does
- **Q-A exploratory family:** one BH across all runs over every condition except the 5 used by PE-A and S1–S3 (`aggregate_qa.py:86–88`). On smoke it had 291 rows.
- **E5 family:** a **separate** BH over categories × interventions × seeds (`analyze_e5.py:85`).
- **Seeds:** both families pool the three model seeds.

### The ambiguity
- §6 lists E5 as a member of **one** family "across all remaining tests". §7 specifies BH for E5 over its own index set.
- **Reading (i):** §7 restates which E5 tests enter BH, inside the §6 family.
- **Reading (ii):** §7 defines a separate E5 family.
- The code implements (ii).
- Separately, the §6 list contains elements that contribute no tests: Q-B declares none, OOD is undefined and H isn't implemented.

### Approximate family sizes
Assuming C1 fixed, C3 Option B and C4 as proposed:

| Component | Tests |
|---|---|
| Q-A exploratory per model seed: E1a–c (3), E2 averaged (7), E3-swap (1), E4 per-layer effects (40), E4 gate-propagated contrasts (15), E4 heterogeneity (10) | 76 × 3 seeds = 228 |
| E3-dose (seed 1 only, 4 δ × 12 coordinates × 4 layers) | 192 |
| E5: 5 interventions × up to 14 categories × 3 seeds, minus categories with < 50 tokens | ≤ 210 |
| **Total under one global family** | about 630 |

### Options
| | **Option 1: one global family** | Option 2: separate families (current code) | Option 3: conservative intersection |
|---|---|---|---|
| Plan fit | The literal §6 text; reads §7 as listing the E5 index set | The literal §7 phrase; departs from §6's "all remaining tests" | Not specified by the plan |
| FDR guarantee | FDR ≤ 0.05 over all exploratory claims together, under BH's PRDS condition | FDR ≤ 0.05 within each family. The expected false discoveries across families add up, so the overall FDR can approach the sum. | At least as strict as either |
| Power | Mixed. Strong E2/E4 effects with tiny p raise the BH threshold for everything, so E5 can become **easier** to pass, not harder. A larger m alone is not more conservative under BH. | Each family adapts to its own signal density | Lowest |
| Risk of selective use | Low once fixed now | Low once fixed now | Low, but more complex to report |

### Recommendation: Option 1 as the reported analysis, Option 2 as a fully reported sensitivity analysis
**Why Option 1:**
- §6 is the clause that **defines** the exploratory family, and it explicitly lists "E5 categories".
- §7 is compatible with it, because it names the dimensions over which E5 tests are corrected.
- One family gives the cleanest statement: "FDR 0.05 over all exploratory claims".

**Sensitivity:** q-values under Option 2 are reported in an adjacent column for every test. Any finding whose classification differs between the two options is flagged as such in the text.

**Family membership:**
- In: every exploratory **test** that actually exists (the components above).
- **Q-B contributes no test,** in line with "No hypothesis test is declared" (l. 103). Its CIs are descriptive.
- **OOD and H are not run.** They are reported as "not performed", so they contribute nothing. Adding either later would need a logged deviation (Gate C).
- **D1 robustness** reports CIs and adds no tests.

**Unchanged:** PE-A (Holm across seeds) and the secondary family (Holm within family, per seed) stay as frozen.

**Status:** resolving an internal inconsistency in the frozen text before test, and documenting that OOD, H and Q-B tests are absent. To be logged as D4.

---

## Implementation fixes C1 and C2 (no decision needed; for information)
Both are applied **after the training queue ends**, because editing tracked files now would mark the `moa_s2` and `moa_s3` manifests dirty.

- **C1:**
  - `run_qa.py` refuses `dose` unless the run is MoA seed 1, matching plan l. 71 ("`moa` seed 1 only").
  - The default stages are derived from the seed.
  - `aggregate_qa` and `analyze_e5` expect dose rows only for seed 1 and report the seed count per analysis.
  - Regression tests for the refusal and for aggregation with s2/s3 lacking dose.
- **C2:**
  - The run manifest gains `final.pt` and `fit.pt` sha256, the training config hash, the tokenizer, data-manifest and frozen-plan hashes, the git SHA and dirty flag, an evaluation-config hash, the seed, the stage and timestamps.
  - Each condition JSON records its manifest's hash.
  - `aggregate_qa` refuses inputs whose provenance is missing or mismatched: a different checkpoint sha, or a `fit.pt` not matching the evaluated checkpoint.
  - Regression tests for each refusal.

## Requested approval (Gate A)
Please approve, modify or reject each item:
1. **C3:** Option B (5-seed window-level average for S3, E5, D1 and the exploratory E2 tests; 3-seed average for E4 E2-across); per-seed values descriptive; S3-on-s0 as labelled sensitivity.
2. **C4:** the definitions above:
   - total, direct and gate-propagated contrast for layers 0–2;
   - the cluster-bootstrap Wald χ²(3) heterogeneity test;
   - pairwise layer differences descriptive only;
   - everything exploratory.
3. **C5:** Option 1, one global exploratory BH family; Option 2 q-values reported as sensitivity; Q-B, OOD and H contribute no tests.

After approval I will log D2–D4 in `prereg/deviations.md` with the date and rationale, implement only the approved choices with regression tests, and confirm that `analysis_plan.md` still hashes to `317bdbd9…3679d41`.
