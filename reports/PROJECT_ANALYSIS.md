# Project analysis: what was done, what was not, and what still needs attention

*Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time Intervention Analysis
(repository name: MoA-Causal). Analysis dated 2026-12-11, at repository commit `6177509` (manuscript draft v0.4).*

**Who this is for.** ML researchers and industry R&D readers who were not involved in the project and want to judge
it: what it implements, what it found, how far the evidence goes, and what remains open. It is also the author's
checklist before the project is shared.

**How it was prepared.** It draws on the manuscript (`paper/manuscript.md`), the frozen plan, the deviation log, the
execution ledger and the reproducibility package. It also re-checks some claims directly against the code and the
result files; those checks are listed in §7. No experiment was run, no model was evaluated and no test-split data were
read to prepare it. One small calculation is new: a numerical comparison of the activation functions in §7, done on a
fixed grid of inputs, not on model data.

**Status labels used throughout.**

| Label | Meaning |
|---|---|
| Confirmatory | the preregistered primary endpoint, judged by the frozen verdict rule |
| Secondary | preregistered secondary endpoints S1–S3, multiplicity-controlled |
| Exploratory | analyses declared exploratory; one false-discovery-rate family of 630 tests |
| Descriptive | estimates with intervals and no hypothesis test |
| Post hoc | designed or computed after related results were known |
| Verified internally | checked on the original machine, by the project's own code or by re-running it |
| Independently recomputed | statistics recomputed from stored outputs by separate code written within the project |
| Not independently reproduced | not re-executed by another party or on another machine |

---

## 1. Summary in one page

**The question.** Mixture of Activations (MoA) replaces the fixed nonlinearity of a transformer feed-forward network
(FFN) with a token-dependent, sigmoid-gated mixture of six activation functions. The project asks whether a trained
MoA model *functionally depends* on that token-adaptivity at inference time, and which properties of the gates the
dependence involves. It keeps that question (Q-A) separate from whether token-adaptivity *helps* (Q-B).

**What was done.** Three MoA language models (3.35M parameters, 30M tokens of WikiText-103 each, CPU) were trained,
and their gates were replaced on a held-out test split by fitted constants, a token-identity table, shuffled gates and
partly fixed gates, under an analysis plan frozen before any test evaluation. Four comparison architectures were
trained at one seed, and SwiGLU at two further seeds.

**What it found.**
- *Confirmatory:* replacing the gates with the best fitted constants raises test loss by 0.122–0.168 nats/token
  across the three models, far above the preregistered threshold (0.005). Verdict under the frozen rule: Supported.
- *Secondary:* most of the dependence (a lower bound of 87–90%) is recoverable from the input token's identity,
  mostly through the first layer; about 0.03 nats survives shuffling among same-token positions; fixing each token's
  output scale costs far more than fixing its mixture of activations.
- *Descriptive and post hoc:* MoA did **not** reach lower test loss than SwiGLU. SwiGLU was lower by 0.072–0.082
  nats/token in each of three paired seeds.

**What it does not show.** That token-adaptive gating helps training; that MoA is better or worse than SwiGLU in
general; anything about larger models, other data, out-of-distribution inputs or efficiency.

**Maturity.** The study is complete as a preregistered experiment and thoroughly documented. It is **not yet ready for
submission or release**: the software licence, the dataset-licence position, the AI-assistance statement and artifact
availability are undecided; two references are unverified; no one outside the project has reviewed it; and no one
has re-executed it. §8 lists every open item.

**How the work was done.** An AI coding assistant (Claude, Anthropic) carried out most of the implementation, the
runs, the statistical recomputations, the figures and tables and the drafting, under the author's direction and with
the author approving each recorded decision. The "simulated review" in `paper/review/` was written by that same
assistant and is not external peer review. The "independent" recomputations are separate implementations written
within the project, not checks by another party.

---

## 2. The project in brief

| Item | Value |
|---|---|
| Source architecture | MoA, Wang et al. (2026), arXiv:2605.26647; reimplemented from its v1 text because no code was released; its v3 was not compared |
| Model | 4-layer decoder, d = 192, 4 heads, d_ff = 512, vocabulary 8,192, context 256, RMSNorm, rotary embeddings, tied embeddings |
| MoA FFN | two projections, each passed through a sigmoid-gated mixture of GELU, SiLU, ReLU², LeakyReLU (0.01), tanh and ReLU; 12 gates per token per layer |
| Data | WikiText-103-raw-v1 at a pinned revision; article-disjoint train / calibration / dev / test splits |
| Training | AdamW, 30M tokens (1,831 steps of 16,384 tokens), LR 0.002, fp32, deterministic, on one 4-core laptop CPU |
| Seeds | MoA seeds 1–3; LA, gain-only and composition-only at seed 1; SwiGLU seeds 1–3 |
| Preregistration | `prereg/analysis_plan.md` v1.0, frozen at commit `32d2051` (SHA-256 `317bdbd9…`) before any test evaluation |
| Main documents | manuscript `paper/manuscript.md`; plan `prereg/`; deviations `prereg/deviations.md`; ledger `results/EXECUTION_LEDGER.md`; reproduction guide `reproducibility/README.md`; completion report `reports/FINAL_RESEARCH_COMPLETION_REPORT.md` |

---

## 3. What was implemented

All code is in the repository. About 6,800 lines of Python sit in `src/`, `scripts/` and `tests/`, with further
scripts in `paper/scripts/`, `reproducibility/scripts/` and the audit folders under `results/`.

| Component | Where | What it does | How it is checked |
|---|---|---|---|
| Data pipeline | `src/moa_causal/data/wikitext.py`, `scripts/prepare_data.py` | downloads the pinned dataset, splits it by article, carves out the calibration split by hash, trains the BPE tokenizer, packs streams | hashes of tokenizer and split files frozen in `prereg/FROZEN.json`; 1 unit test |
| Contamination count | `scripts/contamination.py` | counts 13-gram overlap between splits | recomputed with separate 128-bit hashing (Stage 3) |
| Models | `src/moa_causal/models/ffn.py`, `transformer.py` | MoA, LA (static mixture), gain-only, composition-only and SwiGLU FFNs in one decoder; gate decomposition into gain and composition | 12 unit tests, including bit-exact identity interventions |
| Trainer | `src/moa_causal/train/trainer.py`, `scripts/train.py`, `scripts/run_queue.py` | deterministic, resumable training with manifests | resume bit-exactness test; three real resumes bit-identical |
| Intervention engine | `src/moa_causal/interventions/gates.py` | constant, table, permuted, gain-fixed, composition-fixed, swap and dose replacements of gate tensors, per layer | 9 unit tests, including native patch = baseline exactly (fidelity check P2) |
| Q-A harness | `scripts/run_qa.py`, `src/moa_causal/evaluation/` | fits constants and token tables on calibration data, runs every intervention, writes per-token outputs with provenance | provenance checks; refuses dirty trees and hash mismatches |
| Statistics | `src/moa_causal/statistics/inference.py`, `scripts/aggregate_qa.py`, `scripts/exploratory_bh.py`, `scripts/analyze_e5.py` | window-cluster bootstrap, sign-flip test, d_z, TOST, Holm, Benjamini–Hochberg, cluster-robust OLS, Wald tests, the verdict rule | 7 statistical tests; three separate recomputations (§6) |
| Q-B evaluation and launch safeguards | `scripts/eval_qb.py`, `scripts/qb_launch.py`, `src/moa_causal/utils/qb_checks.py` | pre-flight and post-flight hash checks, paired evaluation of arms | 40 test functions |
| Diagnostics | `scripts/convergence_audit_e1d.py`, `scripts/compare_rerun_determinism.py`, `scripts/describe_routing.py` | convergence of the fitted constants; byte-level rerun comparison; routing descriptives | outputs committed under `results/` |
| Figures and tables | `paper/scripts/make_figures.py`, `make_tables.py`, `validate_figures_tables.py` | 9 figures and 9 table files generated from tracked result files only, with manifests | 284 checks, 0 failed; regenerated byte-identically in a fresh clone |
| Manuscript checks | `paper/scripts/check_manuscript_numbers.py`, `check_v04_additions.py` | compare manuscript numbers with result files | 80/80 and 23/23 |
| Reproducibility package | `reproducibility/` | environment, dataset, model, training, artifact inventory, hashes and line endings, limitations; hash and inventory scripts | fresh-clone test on the original machine |
| Records | `prereg/`, `results/EXECUTION_LEDGER.md` (L1–L30), audit reports in `results/` | frozen plan, append-only deviation log, every run and decision | — |

**Test suite.** 101 test cases (85 test functions, some parametrised); all pass in the working tree. In a fresh
clone one test fails because of line endings, until the documented remedy is applied. Coverage is uneven: the
Q-B safeguards and pre-test fixes are tested heavily, while the data pipeline has one test and the trainer two. The
data pipeline is protected mainly by frozen hashes rather than by tests.

---

## 4. What was run

| Experiment | Count | Status |
|---|---|---|
| Learning-rate sweep (3M tokens, seed 0; `moa`, `la`, `swiglu` × 4 learning rates) | 12 runs | done; 0.002 selected for all arms |
| MoA training, 30M tokens | 3 runs (`moa_s1`–`s3`) | done; checkpoints validated |
| Q-A on dev (all interventions) | 3 models | done; used for selection and debugging only |
| Q-A on test (after explicit authorisation, "Gate B", 2026-12-08) | 3 models | done once per condition; three provenance-only reruns, byte-identical (deviation D6) |
| Q-B comparison arms, 30M tokens | 4 runs (`la`, `swiglu`, `gain`, `comp`, seed 1) | done; evaluated on dev and test |
| SwiGLU replication (post hoc, D7) | 2 runs (`swiglu_s2`, `swiglu_s3`) | done; evaluated on dev, then test after separate approval |
| Contamination sensitivity (D1) | 1 mask, 3 seeds | done |
| E1d convergence audit (calibration data only) | 3 seeds | done |
| Statistical recomputations | 3 stages | done |

---

## 5. What was not implemented or not run

| Item | Planned? | Code exists? | Status and reason |
|---|---|---|---|
| H: freeze gates at the fitted constants and fine-tune the rest | yes, exploratory | no | not run (compute); even if run it would test recoverability, not training from scratch |
| Out-of-distribution evaluation | yes, exploratory | no | not run; no validated shift set was prepared |
| Efficiency or throughput benchmark | no | no | not justified; no claim depends on it. Training wall times are incidental and not reported as efficiency |
| More training seeds for LA, gain-only and composition-only | no | training code exists | not run; those arms have one seed each |
| Larger models or longer training | no | partly (configurable) | not run; all findings are at 3.35M parameters and 30M tokens |
| A second corpus | no | no | not run |
| Per-layer or loss-fitted token tables; λ below 1 | no | no | not run; the lexical share is therefore a lower bound |
| Fitted (rather than mean) gain-only and composition-only replacements | no | no | not run; S2 compares two non-optimised replacements |
| Similarity analysis of the activation dictionary; a non-redundant dictionary | no | no | not run |
| Article-level cluster bootstrap (60 test articles) | no | no | not run; analysing stored test outputs needs the author's approval |
| Benjamini–Yekutieli recount of the exploratory family | no | no | not run; same approval needed |
| Nested bootstrap that refits the calibration replacements | no | no | not run; fitting uncertainty is not in any interval |
| Independent recomputation of the D7 comparison and the routing descriptives | — | — | not done; same-code checks only |
| Re-execution by another party or on another machine | — | — | not done |
| External peer review | — | — | not done; only a simulated, internal review exists |

---

## 6. Results and how strong they are

### 6.1 Confirmatory: primary endpoint PE-A

ΔNLL from replacing the native gates in all layers with constants fitted on calibration data. Test split, 1,256
windows of 256 tokens per model.

| Model | ΔNLL (nats/token) | 95% window-cluster CI | raw p | Holm p |
|---|---|---|---|---|
| moa_s1 | 0.16801 | [0.16527, 0.17071] | 1/10,001 | 3/10,001 |
| moa_s2 | 0.12877 | [0.12641, 0.13111] | 1/10,001 | 3/10,001 |
| moa_s3 | 0.12210 | [0.11983, 0.12434] | 1/10,001 | 3/10,001 |

Source: `results/qa/aggregate_test/primary.json`.

- **Verdict: Supported** under the frozen rule (every seed Holm p < 0.05 and mean > 0.005). The p-values are the
  resolution floor of 10,000 sign flips.
- The effect is 3.0–4.1% of native test loss.
- **Strength of evidence:** high *for these three trained models*. Each interval reflects test-window sampling for one
  model and its fitted constants only. The spread across seeds (0.122–0.168) is about ten times the interval
  half-widths. A post hoc t-interval over the three seed means is [0.078, 0.201], crude with three seeds, and its
  lower end is still about 16 times the threshold.
- The constants are fitted, not proven optimal: continued optimisation improved calibration loss by a further
  0.0009–0.0011 nats, a lower bound on the remaining gap.

### 6.2 Secondary (preregistered; Holm-controlled)

| Endpoint | Result (three seeds) | What it can and cannot show |
|---|---|---|
| S1: residual after a token-identity gate table | 0.016 nats/token; lexical share 87–90% | a lower bound on the lexical share (mean table; λ at the edge of its grid), dominated by layer 0; per-layer shares not measured |
| S2: fixing gain minus fixing composition | 0.166–0.247 nats/token | fixing the gains is exactly a per-token rescaling of the FFN output, so S2 shows dependence on output *scale* over *mixture*, under mean replacement; it says little about activation selection as such |
| S3: token-matched gate shuffling | 0.029 nats/token | dependence beyond token identity; not necessarily semantic context |

Source: `results/qa/aggregate_test/secondary.csv`.

### 6.3 Q-B (preregistered pilot; descriptive; one seed per arm)

Test loss relative to `moa_s1`: SwiGLU −0.072, LA +0.040, gain-only −0.001 (interval includes 0), composition-only
+0.009 nats/token. Dev shows the same ordering, but there gain-only is −0.0067 with an interval excluding 0. Intervals
cover evaluation noise only, not training variance. Source: `results/qb/pilot_losses.csv`.

### 6.4 SwiGLU replication (exploratory; post hoc; D7)

SwiGLU minus MoA on test: −0.0722, −0.0757, −0.0819 nats/token in seeds 1–3, every window interval excluding 0.
The protocol and the reporting sentence were committed before training: "swiglu had lower test NLL than moa in each of
three paired training seeds at this scale." Not independently recomputed. Source:
`results/qb_swiglu_rep/rep_losses_devtest.csv`.

### 6.5 Exploratory and robustness

- Layer 0 carries most of the dependence in every seed and intervention.
- Per-layer mean constants roughly double the measured dependence compared with fitted constants (fitted/mean ratios 0.49–0.56).
- Unrestricted gate shuffles cost 0.263–0.401 nats/token; token-matched shuffles about 0.03.
- Excluding test targets whose preceding 13-gram occurs in train changes PE-A by at most 0.0005 nats.
- 551 of 630 exploratory tests are discoveries at FDR 0.05. That mostly reflects large samples and strong
  interventions, not importance.

### 6.6 The point that matters most for interpretation

The models depend strongly on a mechanism that gives them no advantage at this scale. In seed 1, removing MoA's
adaptivity after training costs 0.168 nats, while training the static mixture (LA) from scratch ends only 0.040 nats
worse than MoA. Dependence on a mechanism is not evidence that the mechanism helps. Both numbers are single-seed and
the comparison is descriptive.

---

## 7. Accuracy checks made for this analysis

| Claim | Check | Result |
|---|---|---|
| Verdict logic matches the frozen plan | compared `scripts/aggregate_qa.py` (`primary`) with plan §6 | matches: Supported if every seed has Holm p < 0.05 and mean > SESOI; Redundant if every seed is TOST-equivalent |
| Statistics are as described | read `src/moa_causal/statistics/inference.py` | the estimate is the ratio of window sums; the bootstrap resamples windows; p = (b + 1)/(n + 1); Holm and BH are standard |
| PE-A values and verdict | read `primary.json` | 0.16801, 0.12877, 0.12210; `SUPPORTED` |
| Derived numbers in the manuscript | recomputed from published values | all consistent: 9,216 extra parameters for MoA vs SwiGLU; ≈ 9 tokens per parameter; ≈ 36× smaller than 0.12B; D1 excludes 6.87% of targets; at most 0.37% change in PE-A; 30M of 132M ≈ 23%; fitted/mean ratios 0.49–0.56; lexical share 87–90%; dependence/benefit ratio 4.2; D7 mean −0.0766; E3-gain exceeds E1d in every seed |
| "Gates in layer 0 are close to a function of the input token **by construction**" (manuscript abstract, §10.2, §17, §18) | architecture | **overstated.** The layer-0 FFN input contains one attention update, which depends on context. The near-lexicality (97–98% of gate variance explained by the token table) is an empirical finding that the architecture makes plausible, not a guarantee. Wording fix needed (§8.1) |
| "Four of the six dictionary functions **nearly coincide** for positive inputs" (manuscript §10.2, §11.3, §15, §16) | numerical comparison on a uniform grid (computed for this analysis; not on model data) | **only partly accurate.** ReLU and LeakyReLU are identical for x > 0. GELU and SiLU are highly correlated with them (r ≥ 0.998 over [−4, 4]) but differ from ReLU by up to 0.17 (GELU, near x = 0.75) and 0.28 (SiLU, near x = 1.28). "Highly correlated" is accurate; "nearly coincide" is not. Wording fix needed (§8.1) |
| "The gain-only control matched MoA" (manuscript §17) | Q-B table | true on test (interval includes 0); on dev gain-only was slightly better with an interval excluding 0. §10.2 says "on test"; §17 omits the qualifier. Wording fix recommended |
| Fidelity check P2 (native patch reproduces native outputs bit-exactly) | plan §8; test suite | implemented and tested (`test_native_patch_reproduces_baseline_exactly`), but not reported in the manuscript. Optional addition |
| Article-header rule and the test split | plan §9; `wikitext.py` | the frozen plan's own amendments already record the fix ("test had 62 'articles' instead of 60; now 60/60"), so this contact with the test split was partly on record before the freeze. The manuscript discloses the contact but does not cite plan §9. Optional addition |
| Source paper "accepted at NeurIPS 2026" | `research/related_work_matrix.csv` | taken from the arXiv comment of the source paper, not from a proceedings record |
| Repository size | git object store | the committed history is about 19 MiB. The local `.git` folder is much larger because of unreachable leftovers that a clone does not carry |

---

## 8. What needs fixing, and what does not

### 8.1 Must fix before sharing: accuracy of the text

| # | Item | Where | Fix |
|---|---|---|---|
| F1 | "by construction" for layer-0 lexicality | `paper/manuscript.md` lines 43, 518, 908, 968 | say the gates are empirically close to a function of the input token (97–98% of variance), as the architecture makes plausible |
| F2 | "nearly coincide for positive inputs" | `paper/manuscript.md` lines 548, 592, 842, 893 | say ReLU and LeakyReLU are identical for positive inputs and GELU and SiLU are highly correlated with them; keep "redundant" as a hypothesis, since no similarity analysis on model activations was done |
| F3 | "The gain-only control matched MoA" | `paper/manuscript.md` line 920 | add "on test; on dev it was slightly better" |
| F4 | Stale statement that the article-header rule "is not mentioned in the manuscript" | `reproducibility/08_reproduction_limitations.md` §5 | update: manuscript v0.4 discloses it (§15 item 19, Appendix A) |
| F5 | The same two phrases in the completion report | `reports/FINAL_RESEARCH_COMPLETION_REPORT.md` | **already corrected** in the staged, uncommitted report |

F1–F3 are wording changes. They change no number, interval or verdict. They would make a manuscript v0.4.1.

### 8.2 Must resolve before submission or public release: decisions for the author

| # | Item | Why it matters |
|---|---|---|
| D1 | Software licence; there is no `LICENSE` file | without one, others have no right to reuse the code |
| D2 | Dataset licence position | the dataset card is internally inconsistent (CC BY-SA 3.0 and GFDL vs CC BY-SA 4.0); not legally reviewed; the repository does not redistribute the data |
| D3 | The AI-assistance sentence in manuscript §20 | a bracketed sentence must be written by the author, stating which parts the author did or decided |
| D4 | Artifact availability | checkpoints, fitted constants and per-token arrays (about 3.8 GB) exist only on the original machine, so nobody else can check the stored-output analyses. Depositing them is a publication decision |
| D5 | Two unverified references (RoFormer, RMSNorm, marked †) | must be checked against publisher records |
| D6 | External feedback | only a simulated review by the same AI assistant exists |
| D7 | Anonymisation for double-blind venues | the manuscript says "Anonymous authors", but the git history records the author's identity; a double-blind submission needs an anonymised copy of the code |
| D8 | Optional analyses of stored test outputs (article-cluster bootstrap; BY recount) | they would tighten the statistical claims; each needs explicit approval because it touches test outputs |

### 8.3 Should fix: usability for outside readers

| # | Item | Fix |
|---|---|---|
| U1 | No README at the repository root | add a short root README: what the project is, where the manuscript, plan, results and reproduction guide are, and which documents are historical |
| U2 | `reproducibility/artifact_inventory.csv` predates the last three commits | regenerate with `reproducibility/scripts/build_inventory.py` (planned for the final cross-document check) |
| U3 | Historical status documents look current: `docs/IMPLEMENTATION_STATUS.md` ("Current status: 2026-12-08") and `docs/STATUS_2026-12-10.md` (which says independent implementations "reproduce the result" and "at least 24 × SESOI") | do not edit them (they are records); have the root README mark them as historical and point to the current documents |
| U4 | Older audit reports use "independently reproduced" for what was a recomputation of statistics (e.g. `results/final_independent_scientific_audit.md` §2) | same: leave the records unedited; note the corrected terminology in the README and the audit package |
| U5 | One unit test fails in a fresh clone because of line endings | either make the test accept both line-ending forms, as the figure validator already does, or keep the documented remedy |
| U6 | `pyproject.toml` declares no dependencies; `requirements.lock.txt` contains the original machine's path | installation already works through `reproducibility/requirements-portable.txt`; optionally add dependencies to `pyproject.toml` |
| U7 | Manuscript header says the cross-document check "confirms that each cited figure exists before release" | that check has not run yet; it is the next planned step |

### 8.4 Does not need fixing, and why

| Item | Why it stays as it is |
|---|---|
| `primary.json` carries an extra field with a stronger, non-preregistered verdict label | it is a frozen result file and must not be edited; the label is disclosed and never reported |
| `configs/train/base.yaml` lists 50M tokens and LR 0.004; R7 in the decisions file says 50M and "~35×" | their hashes are part of the provenance; every run overrode them; an erratum and manuscript Appendix G record the correction |
| Four historical verification scripts hard-code the original path | they are audit records; the reproduction guide says how to run a copy elsewhere |
| Audit hashes are of CRLF working-tree bytes | documented with both forms in `reproducibility/07_hashes_and_line_endings.md` |
| `wikitext.py` was untracked when the MoA models were trained | a permanent fact; its identity rests on the hash in commit `f8e52ca`; disclosed |
| D6 reruns of test evaluations | disclosed; byte-identical; originals archived |
| Smoke-test arrays committed under `results/qa/smoke_moa/` and `results/qa/sweep_moa_lr0.002/` | small, labelled "not required" in the inventory; harmless |
| Large local `.git` folder | unreachable local objects; not part of the repository that a clone or push transfers |
| Unfavourable results (MoA behind SwiGLU; limitations) | they are findings and must stay |

---

## 9. Strengths

- **Preregistration that held.** The plan, its hash and the data, tokenizer and split hashes were frozen before any
  test evaluation. Every selection (learning rate, fitted constants, λ, deviations D1–D4) predates the first test
  evaluation, and every later departure (D5–D7) is logged and labelled.
- **A clear separation of dependence from benefit,** carried through every section, including an unfavourable
  benefit result reported with equal prominence.
- **Appropriate inference.** The 256-token window, not the token, is the statistical unit; seeds are analysed
  separately; multiplicity is controlled; p-values at the resolution floor are reported as bounds.
- **An unusually complete audit trail.** Thirty ledger entries; per-run provenance (commit, tree state, source,
  configuration, data and checkpoint hashes); statistics recomputed three times by separate code; figures, tables and
  80 manuscript numbers checked mechanically against result files.
- **Honest scope.** 28 limitations and a threats-to-validity section, including uncomfortable ones (test-split
  contacts, reruns, untracked source file, borrowed threshold).

---

## 10. Weaknesses and risks for reception

- **Scale.** 3.35M parameters and 30M tokens on CPU is very small. Reviewers are likely to ask whether anything
  survives at realistic scale, and the study cannot answer.
- **Narrow secondary findings.** The lexical share is a lower bound concentrated in layer 0; S2 concerns output scale
  under mean replacement; the dictionary is partly redundant.
- **Uncertainty is per model.** The intervals ignore training-seed variation, article-level correlation (60 test
  articles) and calibration-fitting uncertainty.
- **No outside verification.** No re-execution, no deposited artifacts, no external review.
- **Heavy AI involvement.** This must be disclosed clearly; some venues and readers will weigh it.
- **No positive architectural result.** The project does not show MoA is useful. Its value is methodological and
  interpretive.

---

## 11. What the project offers different audiences

**ML researchers.** A preregistered, audited template for asking whether a trained model depends on a mechanism,
separately from whether the mechanism helps, applied to activation-mixing gates. The confirmatory result is secure
within its scope, and the negative benefit result at this scale is informative. Suitable, after the items in §8.1 and
§8.2, as a **focused workshop paper**. A full conference paper would need a larger-scale, multi-seed follow-up.

**Industry R&D readers.** Evidence of a rigorous evaluation workflow: frozen plans, provenance, statistical
recomputation, mechanical checks of every reported number. It is **not** evidence that MoA improves models or saves
compute: at this scale MoA trained to higher loss than SwiGLU, and efficiency was not measured.

**Claims that must not be made when presenting this work:**
- that token-adaptive gating improves training or model quality;
- that MoA is better than SwiGLU, or worse in general;
- any efficiency, scale or out-of-distribution result;
- that the results were independently reproduced (only the statistics were recomputed, by separate code written
  within the project);
- that the work has been peer reviewed.

---

## 12. Where to inspect the evidence

| Question | File |
|---|---|
| What was planned, before the results | `prereg/analysis_plan.md`, `prereg/FROZEN.json` |
| What changed from the plan | `prereg/deviations.md`; manuscript Appendix A; `results/stage7_deviation_disclosure_matrix.md` |
| Every run and decision, in order | `results/EXECUTION_LEDGER.md` |
| Primary and secondary results | `results/qa/aggregate_test/primary.json`, `secondary.csv` |
| Exploratory results | `results/qa/aggregate_test/exploratory_*.csv`, `exploratory_family.json`, `e5_*`, `routing_descriptives.csv` |
| Q-B and replication | `results/qb/pilot_losses.csv`; `results/qb_swiglu_rep/rep_losses_devtest.csv`, `REPLICATION_RESULTS.md` |
| Independent recomputation | `results/final_independent_scientific_audit.md`; `results/phase6_stage2/`, `results/phase6_stage3/`, `results/final_audit/` |
| Claim-to-source map | manuscript Appendix C |
| Reproduction | `reproducibility/README.md` and files 01–08 |
| Overall status and recommendation | `reports/FINAL_RESEARCH_COMPLETION_REPORT.md` |

---

## 13. Recommended next steps, in order

1. Apply the wording fixes F1–F4 (manuscript v0.4.1; no result changes).
2. Add a root README that marks the current and historical documents (U1, U3, U4).
3. Author decisions D1–D4: licence, dataset-licence position, AI-assistance sentence, artifact availability.
4. Verify the two † references (D5).
5. Finish the external research audit package and the cross-document check, including the inventory refresh (U2).
6. Optionally approve the article-cluster bootstrap and BY recount (D8).
7. Prepare an anonymised copy for any double-blind venue (D7).
8. Seek feedback from researchers outside the project (D6). Contacting them, publishing or depositing artifacts are
   separate decisions for the author.
9. For a full conference paper: a larger-scale, multi-seed follow-up (§5), which would need new training runs.
