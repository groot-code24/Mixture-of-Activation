# Phase 3: decision memo on optional experiments

**Date:** 2026-12-10. **HEAD:** `3fa3808`.

**Status:** a memo only. Nothing was run, implemented or downloaded. Each experiment below needs explicit approval
before any execution (master prompt §7, §14).

**Question the paper answers.** Q-A asks whether trained MoA models depend at inference time on the token-adaptivity
of their gates, relative to fitted constant gates. PE-A is SUPPORTED. Q-B, descriptive, adds that moa does not beat
swiglu at this scale (P1). None of the experiments below is needed to validate PE-A.

**Timing.** Q-A test results are known, so any protocol written now is post hoc. Any result from it is exploratory
and must be labelled so.

## Summary

| Experiment | Classification | Recommendation |
|---|---|---|
| H: fine-tuning with frozen gates | **Future work** | Do not run for this paper. Report as "not performed" (D4) and as a future question |
| OOD evaluation | **Future work** | Do not run. The paper limits its claims to WikiText-103 in-distribution text |
| Efficiency benchmark | **Not justified** for the current paper | Do not run. The paper makes no efficiency claim, and existing throughput numbers are not evidence |
| (Not in the master list) additional swiglu seeds for Q-B | **Useful but optional** | The only extension that bears directly on a reported finding (P1). It needs a prospective protocol and approval |

## 1. H: fine-tuning with frozen gates (the "healing" test)

**What the plan specifies (§5, l. 74; exploratory):** "freeze gates at c*, fine-tune all other weights on 1M train
tokens at lr = 0.1×peak constant; control = native model fine-tuned identically".

**What it does not specify** (master prompt §7; `results/final_H_OOD_status_report.md`):
- seeds;
- whether c* are the joint or the per-layer constants;
- exactly which parameters are trainable (norms? embeddings?);
- data ordering and the train window;
- the optimizer state (fresh or restored);
- warm-up and schedule;
- the outcome metric and split;
- the statistical analysis and family;
- the stopping rule.

There is no implementation.

**Would it answer the research question?** Not the confirmatory one. H asks whether the rest of the network can
compensate for the loss of adaptivity. That is a training-time question, and Q-A deliberately does not make
training-time claims. A positive "healing" result would not weaken PE-A, which concerns the trained model as it is.
A negative result would not establish training-time causality either: one short fine-tune is a different
intervention from training with constant gates from scratch.

**Cost and risk:**
- about 1M tokens per arm (minutes to an hour on this CPU per model and seed) plus implementation and testing;
- every design choice above would be made after seeing test results, which is a garden-of-forking-paths risk.

**Classification:** **Future work.** If pursued, it needs a new prospective protocol written and frozen before any
run, labelled exploratory, and must never be described as establishing training-time causality.

## 2. OOD evaluation

**What the plan specifies:** the word "OOD" in the §6 exploratory list, and nothing else. There is no dataset, domain,
version, license, preprocessing, tokenizer treatment, evaluation procedure, contamination analysis or statistical
plan.

**Would it answer the research question?** Only a different one: whether the dependence generalises beyond the
training distribution. The paper can be honest without it, by limiting its claims to in-distribution WikiText-103
text (threat 2 in the Phase 2 audit).

**Risk:** choosing a dataset now, after the test results, invites selecting one that makes the paper look more
general. The master prompt forbids inventing OOD to look comprehensive.

**Classification:** **Future work.** A future OOD study needs a fully specified protocol: dataset and version,
license, BPE treatment of out-of-vocabulary text, the Q-A pipeline unchanged, a contamination check against train, and
window-level statistics fixed in advance.

## 3. Efficiency benchmark

**Status:** a proposal (`results/efficiency_benchmark_proposal.md`) for a machine-specific CPU timing grid of about
3–6 h. Existing throughput figures come from uncontrolled smoke runs and training logs, with background activity and
battery state varying. They are not architecture evidence (disclosures P7 and L14).

**Would it answer the research question?** No. The paper claims no efficiency benefit, and Q-B shows no loss benefit
for moa over swiglu. A timing grid on one laptop CPU with an unfused implementation would describe this
implementation, not the architecture. A fused kernel or a GPU could change the ranking.

**Classification:** **Not justified** for the current paper. Revisit only if a future paper makes efficiency claims,
with a controlled protocol run on its own (never alongside training).

## 4. Not in the master list, but relevant: Q-B seed replication

**Why it matters.** P1, a reported finding, rests on one swiglu seed. Existing accepted outputs give descriptive
context:

| Model | Test NLL |
|---|---|
| moa_s1 | 4.1006 |
| moa_s2 | 4.0783 |
| moa_s3 | 4.0981 |
| swiglu_s1 | 4.0284 |

So moa's seed-to-seed range is 0.022 nats, and swiglu_s1 lies 0.050 below the best moa seed. This suggests the P1
outcome is unlikely to be a seed artefact. It is still one swiglu seed, and no test is implied.

**What it would take:**
- swiglu seeds 2 and 3, trained exactly like swiglu_s1 (the same launcher; about 3 h each, extrapolated from swiglu_s1's 874 resumed steps taking 84.6 min);
- moa_s2 and moa_s3 already exist, trained under the identical protocol.

The result would be a 3-seed descriptive comparison, labelled post hoc exploratory.

**Classification:** **Useful but optional.** It strengthens a reported finding; it does not touch PE-A. If approved,
it needs:
1. a short prospective protocol in `prereg/deviations.md`: arms, seeds, the descriptive-only analysis, and no test;
2. launcher support for the new arms (new queue entries, so a code and config change, committed before launch);
3. about 6–7 h of training on AC power, with nothing else running.

## 5. Recommendation

- Run none of H, OOD or the benchmark.
- In the manuscript, list H and OOD as "preregistered as exploratory, not performed" (D4), with the reasons above.
  State plainly that the paper makes no efficiency claim.
- Decide separately whether the swiglu seed replication (§4) is wanted before the manuscript is finalised. The
  manuscript can be written either way; with one seed, P1 is reported as a single-seed descriptive observation, with
  the moa seed range as context.

**Human approval required** before executing any item. Recording these classifications as the plan of record also
needs the researcher's agreement.
