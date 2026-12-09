# Stage 5: H and OOD status report (documentation only)

Date: 2026-12-09. HEAD `11ba4c7`. Nothing was implemented, trained or evaluated. No dataset was selected or
downloaded. Labels: **FACT** (cited), **OPEN** (researcher decision), **PROPOSAL** (not executed). Items listed
as decisions below are questions, not answers: none of them is preregistered, and none should be presented as
if it were.

**Summary.** H has a one-line preregistered definition (exploratory) but no implementation and several
undefined parameters. OOD is a single word in the plan's exploratory list with no definition of any kind. Neither
was run, and both are recorded as "not performed" in `prereg/deviations.md` D4 and
`results/qa/aggregate_test/exploratory_family.json`. Neither can be executed without new protocol decisions.
Because the test results of Q-A are now known, any protocol written from here on is **post-test**, and results
would have to be labelled post-hoc exploratory, not preregistered.

## 1. H (healing test)

### 1.1 Preregistered text (FACT)

`prereg/analysis_plan.md` (sha256 `317bdbd9…9d41`):

* §5 table, l. 74: "**H (exploratory)** | freeze gates at c*, fine-tune all other weights on 1M train tokens at
  lr = 0.1×peak constant; control = native model fine-tuned identically".
* §6, l. 98–99: H is listed in the exploratory Benjamini–Hochberg family.
* H does not appear in the §4 execution order (l. 56–57) and has no outcome, metric or split defined.
* D4 (`prereg/deviations.md`, 2026-12-06, before test): "OOD and H were not performed, so none of them contributes
  a test."

### 1.2 Implementation status (FACT)

| Component | Status | Evidence |
|---|---|---|
| Fitted constants c* (E1d joint, per seed) | **Exist** (frozen) | `results/qa/moa_s{1,2,3}/fit/fit.pt`, hashes in the freeze record (s1 `836c7df0…`, s2 `220a0a5e…`, s3 `b39f3ad4…`) |
| Mechanism to replace gates by constants at inference | Exists (used by Q-A E1d) | `src/moa_causal/interventions/gates.py`, `_GatedBase._apply_hooks` in `src/moa_causal/models/ffn.py` |
| Fine-tuning with gates frozen at c* | **Missing.** No code in `src/` or `scripts/` | search for heal / fine-tune: no matches; `docs/IMPLEMENTATION_STATUS.md` §6 |
| Control fine-tuning of the native model | **Missing** | — |
| Evaluation and statistics for H | **Missing**, and not defined in the plan | — |
| Outputs | None | — |

The trainer (`src/moa_causal/train/trainer.py`) trains from initialisation with a warmup–cosine schedule. It has
no mode for starting from `final.pt`, a constant LR, or freezing parameters, so H needs new code.

### 1.3 What is undefined (why H cannot run as written)

| Parameter | Plan says | Undefined |
|---|---|---|
| Models | — | Which seeds (1, 2, 3 or a subset) |
| Gate freezing | "freeze gates at c*" | Which c* (E1d joint, all layers, is the natural reading, but not stated); whether gate projections are removed or kept constant via the intervention hook |
| Trainable set | "all other weights" | Whether embeddings, norms and the tied output layer are included (likely yes; not stated) |
| Data | "1M train tokens" | Which tokens: a fixed slice, a random sample, overlap with the original training order; data seed |
| Optimiser | "lr = 0.1×peak constant" | Peak = 0.002, so lr 0.0002 is implied; AdamW state fresh or restored; weight decay; clipping; batch size (16,384 tokens/step would give ≈ 61 steps; not stated) |
| Control | "native model fine-tuned identically" | Implied: same tokens, order and optimiser with native gates. Clear enough, but exact equivalence must be specified |
| Outcome | — | **Not defined.** E.g. loss gap healed vs control, recovery fraction relative to Δ_adapt, dev or test |
| Split | — | Not defined. Plan §3: test is for "final endpoints only"; dev for "debugging"; neither assigned to H |
| Statistics | "exploratory", in the BH family | Test, unit, and family membership. D4's global family (630 tests) is already computed on test; adding H tests would change existing q-values (see §3) |
| Interpretation | — | H is the only planned item touching **training-time** dependence. Its result would still be an exploratory, single-recipe fine-tuning observation; it cannot by itself establish training-time causality |

### 1.4 Decisions required before H could proceed (OPEN)

1. Whether to run H at all, given that its protocol would now be completed after the Q-A test results are known.
2. A written protocol fixing every row in §1.3, logged as a deviation before execution.
3. Which split H is evaluated on, and whether test may be used again (plan §10: test "exactly once per
   (model, intervention, seed)"; a fine-tuned model is arguably a new model, but this needs an explicit decision).
4. How H's tests relate to the already-computed exploratory family (§3).
5. New code (fine-tuning mode) with tests, reviewed before any run, and its compute: ESTIMATE ≈ 1M tokens per
   fine-tune at ≈ 1,500–1,900 tok/s ≈ 10–15 min each, two fine-tunes (healed + control) per seed, plus evaluation;
   small, but only an estimate from training logs.

## 2. OOD

### 2.1 Every reference (FACT)

Full-repository search for "OOD" / "out-of-distribution" (excluding the virtual environment and tokenizer
vocabulary entries):

| Location | Content |
|---|---|
| `prereg/analysis_plan.md` l. 99 | the word "OOD" in the exploratory BH list: "… E5 categories, OOD, H, Q-B pilot." **This is the only occurrence in the frozen plan.** |
| `prereg/deviations.md` l. 60 (D4) | "OOD and H were not performed, so none of them contributes a test." |
| `results/qa/aggregate_test/exploratory_family.json` | `not_in_family`: "OOD (not performed)" |
| `docs/IMPLEMENTATION_STATUS.md` l. 14, 58, 234 | not implemented; "No OOD dataset was selected or downloaded, and no code exists" |
| `docs/STATUS_2026-12-07.md` l. 40, 175, 184 | N2: "OOD is named in the plan but undefined there" |
| `results/final_execution_state.md` l. 104, 118, 146; `final_execution_inventory.md` l. 42; `final_source_of_truth_audit.md` l. 108–113; `pretest_decision_report.md` l. 130–181; `pretest_freeze_record.md` l. 150; `final_dev_validation_report.md` l. 275; `gate_b_status.md` l. 41, 156; `phase6_resume_integrity_audit.md` l. 148; `EXECUTION_LEDGER.md` l. 62, 174 | status notes, all "not defined / not run / needs authorisation" |

### 2.2 Why OOD cannot be executed

The plan specifies none of: the dataset or domain; its version, licence and source; how it is tokenised (the
frozen BPE was trained on WikiText-103 train only); window construction; which models or interventions are
evaluated on it; the outcome (ΔNLL per intervention? native loss?); the statistics; or its contamination check
against train. "OOD" relative to WikiText-103 is itself undefined (another Wikipedia dump, news, code, books?).
Executing it would require inventing all of these, which the research-integrity rules forbid presenting as
preregistered.

### 2.3 Decisions required before OOD could proceed (OPEN)

1. Whether to add OOD at all, as a **post-hoc exploratory** analysis (it cannot become preregistered now).
2. Dataset: name, exact version or revision, licence, size, and the reason it counts as out-of-distribution.
3. Preprocessing: tokenisation with the frozen BPE (expected higher fragmentation; to be reported), EOS handling,
   window construction identical to plan §3.
4. Contamination check against train (as in D1), and its threshold.
5. Scope: which models (moa_s1–3), which interventions (e.g. PE-A's E1d only, or the S1–S3 set), which outcomes.
6. Statistics and family membership (§3).
7. Compute: forward passes only, so small (ESTIMATE: ≈ 1.5–2 min per condition per 1,000 windows at 4 threads,
   from Q-A timings), but dependent on the dataset size.

## 3. Cross-cutting issue: the exploratory family is already closed

D4 defines one global BH family over "every exploratory test that exists" and records H and OOD as contributing
none. That family (630 tests, 551 discoveries) is computed on test and reported. Adding H or OOD tests now would
either:

* (a) recompute the global family, changing q-values of already-reported tests; or
* (b) put them in a new, separately corrected family, explicitly labelled post-hoc.

(b) leaves the reported results untouched and is the transparent choice, but it is the researcher's decision
(OPEN) and must be logged before any H or OOD result exists.

## 4. Status for reporting

* H: "preregistered as exploratory (one-line definition, plan §5); not implemented; not performed."
* OOD: "named in the plan's exploratory list without a definition; not performed."
* Neither may be described as run, partially run, or as evidence for or against any hypothesis.
