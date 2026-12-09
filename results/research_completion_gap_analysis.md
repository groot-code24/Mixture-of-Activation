# Research completion gap analysis

- **Date:** 2026-12-09.
- **HEAD:** `11ba4c7`.
- **Scope:** what each phase of the master execution prompt needs, what exists, and what blocks it.
- **Compute and effort figures:** ESTIMATES, not measurements.

## 1. Status by phase

| Phase | Deliverable | Exists now | Gap | Blocked by |
|---|---|---|---|---|
| 0 Reconnaissance | the 4 audit documents | yes (this phase) | — | — |
| 1 Q-B method | D5 proposal | no | write the proposal | nothing; then approval R3 |
| 1 Q-B method | `eval_qb.py` safeguards with tests | no | code change plus tests (checklist C8) | R5 |
| 1 Q-B method | provenance wrapper | no | new script plus tests (checklist C4) | R4 |
| 1 Q-B method | clean tracked tree | no (ledger modified) | one commit | R1 |
| 1 Q-B training | `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1` | no | ≈ 17–20 h CPU (ESTIMATE) | R1, R4, R7 |
| 1 Q-B evaluation | `results/final_QB_execution_report.md` | no | ≈ 15–30 min evaluation, plus the report | training, R3, R5, R8 |
| 2 Final audit | `results/final_independent_scientific_audit.md` | partly: Stage 2 (Q-A statistics) and Stage 3 (D1) are independent | add Q-B, a sample-count and denominator ledger, and a check that no test output fed selection or calibration; E1–E4 per-condition values are covered by Stage 2's 420-row reproduction | Q-B finished |
| 3 Optional experiments | decision memo for H, OOD and the benchmark | partly: Stage 5 and 6 reports | a classification memo (required, optional, future or not justified) | nothing |
| 4 Literature | `research/literature_review.md`, `research/related_work_matrix.csv` | no | search and verify primary sources; every citation must be checked against a stable URL or DOI | nothing (web access available) |
| 5 Manuscript | `paper/manuscript.md` | no | full draft; Q-B section waits for Q-B | literature for Related Work; Q-B for §13 |
| 6 Figures and tables | `paper/figures/`, `paper/tables/`, `paper/scripts/` | no | scripts that read the verified CSV and JSON files; figure 8 and table 7 wait for Q-B | Q-B for two items |
| 7 Reproducibility | `reproducibility/README.md`, checklist, environment file | `pyproject.toml` and `requirements.lock.txt` only | README, checklist, environment export, data acquisition steps, licence check | WikiText-103 licence UNVERIFIED |
| 8 External review | `paper/external_review_simulation.md` | no | adversarial review | manuscript draft |
| 9 Completion | `results/final_research_completion_report.md` | no | final report | everything above |

## 2. What can proceed without any experiment

These need no new authorisation beyond the master prompt §14 list:

- writing the D5 proposal, without finalising it;
- writing the provenance wrapper and the `eval_qb.py` safeguards as code changes with unit tests, if the researcher
  approves code changes (R4, R5);
- the Phase 3 decision memo;
- the literature review;
- figures and tables for Q-A and D1 built from verified outputs;
- manuscript sections that do not depend on Q-B;
- the reproducibility documents.

Running these alongside Q-B training is possible: they are light, but compete for 4 cores and 7.3 GB of RAM. The
recommendation is to keep heavy figure generation and any analysis that reads large arrays off the machine while
training runs.

## 3. Evidence gaps that affect the paper's claims

| Gap | Effect on claims | Can this project close it? |
|---|---|---|
| Q-B untrained | Cannot say whether MoA predicts better or worse than LA, gain, comp or SwiGLU at this scale. P1 framing unknown | Yes, as a one-seed descriptive pilot only. Even then it cannot support a superiority claim |
| Single dataset, small model (3.35M parameters, 4 layers, 30M tokens), trained from scratch | No generalisation to other scales, data or pretrained models | Not within the current compute |
| Three training seeds | Cross-seed consistency is shown for direction and SESOI only; there is no population-level inference over seeds | More seeds are possible (≈ 4–5 h each, ESTIMATE) but not preregistered |
| E1d constants not proven optimal | PE-A is biased upward by about the remaining convergence gap. G ≈ 0.001 nats/token is a lower bound on that gap (`results/gate_b_status.md`), against effects of 0.12–0.17. The pre-specified convergence criterion, G < 0.005, was met | Not without post-test refitting, which would be exploratory |
| No OOD | No distribution-shift claim | Only with a new protocol (post hoc) |
| No H | No training-time causal claim | Only with a new protocol (post hoc); still would not establish training-time benefit in general |
| No controlled efficiency benchmark | No speed or cost claim | Yes, with the Stage 6 protocol (≈ 3–6 h), separately approved |

## 4. Smallest path to an honest submission

1. Make decisions R1, R3, R4 and R5, then approve and run Q-B (R7, R8): about one day of compute.
2. Run the Phase 2 final audit, including Q-B.
3. In parallel and without compute: literature review, Q-A and D1 figures and tables, manuscript draft and
   reproducibility package.
4. Run the external-review simulation, then write the completion report.

If Q-B is declined, the paper can still be written as a functional-dependence study with Q-B listed as not done.
P1 is then unanswered, and the manuscript must say so.

**Readiness forecast:** UNVERIFIED until Phases 2 and 8. Given one dataset, one small scale and three seeds, a
workshop paper is the realistic ceiling.

## 5. Decisions requiring researcher authorisation (consolidated)

| ID | Decision | Needed before |
|---|---|---|
| R1 | A commit that cleans the tracked tree. Proposed: the ledger and the untracked reports and small logs, following the existing policy (reports, logs and aggregate CSV/JSON committed; per-condition arrays and checkpoints not). Exact file list to be confirmed | Q-B training |
| R2 | Adopt the p-value wording in audit F2 for every new document | Manuscript |
| R3 | D5 interval method for PE-B | Q-B evaluation |
| R4 | Write and commit a provenance wrapper for training (no change to `trainer.py`) | Q-B training |
| R5 | `eval_qb.py` safeguards, and reusing moa_s1's accepted `native_nll.npy` instead of a second native test pass | Q-B evaluation |
| R6 | Add a disclosure D-entry for the provenance reruns (X4), or leave them recorded in the ledger only | Manuscript |
| R7 | Start the full Q-B training queue, and whether to run gain and comp smoke tests first | Q-B training |
| R8 | Run the Q-B test evaluation | after training |
| R9 | Fix stale documents (R7 says 50M tokens) by adding a note, not by rewriting | optional |
| R10 | H, OOD and the efficiency benchmark: go or no-go (Phase 3) | optional |
| R11 | Any external publication or submission | end |
