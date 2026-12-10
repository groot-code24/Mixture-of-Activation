# Manuscript v0.3: quality-control report

- **Date:** 2026-12-11.
- **File:** `paper/manuscript.md`, draft v0.3.
- **Baseline:** v0.2 at commit `745c68b`. Its blob is `75c90b36…` and its SHA-256 is `154d9544…`. v0.2 is kept
  unchanged in git history, under decision D-b.
- **Scope:** Part 3 of the 2026-12-11 master prompt. The checks cover:
  - structure;
  - the required interpretations;
  - the required limitations;
  - numbers, citations and cross-references;
  - placeholders and wording.
- **Number check:** `paper/scripts/check_manuscript_numbers.py`, which reads tracked result files only.

## 1. Required structure

| # | Required section | Location in v0.3 | Status |
|---|---|---|---|
| 1 | Title | line 1 | PASS |
| 2 | Abstract | Abstract | PASS |
| 3 | Introduction | §1 | PASS |
| 4 | Research questions and hypotheses | §2 | PASS |
| 5 | Related work | §3 | PASS |
| 6 | Model architecture | §5 | PASS |
| 7 | Experimental setup | §4, §6 (data) | PASS |
| 8 | Training methodology | §7 | PASS |
| 9 | Intervention methodology | §8 | PASS |
| 10 | Statistical analysis | §9 | PASS |
| 11 | Confirmatory results | §10 | PASS |
| 12 | Exploratory and robustness analyses | §11, §14 | PASS |
| 13 | Q-B comparison | §12 | PASS |
| 14 | D7 SwiGLU replication | §13 (its own section since v0.3) | PASS |
| 15 | Discussion | §17 | PASS |
| 16 | Limitations | §15 (and §16, threats to validity) | PASS |
| 17 | Conclusion | §18 | PASS |
| 18 | Reproducibility statement | §19 | PASS |
| 19 | References | §20 | PASS |
| 20 | Appendices | A (deviations) to F (changes from v0.2) | PASS |

Limitations (§15) come before the Discussion (§17), which is not the order of the list in the prompt. The prompt
requires the sections to be present, not a particular order, so the order of v0.2 was kept.

## 2. Required interpretations

| Requirement | Where | Status |
|---|---|---|
| PE-A means and CIs, per seed: s1 0.16801 [0.16527, 0.17071], s2 0.12877 [0.12641, 0.13111], s3 0.12210 [0.11983, 0.12434] | Table 1; abstract (3 decimals) | PASS (number check) |
| p-value floor reported as p < 1e-4, not as zero | abstract, §9, Table 1, §10.1, Table 2 | PASS: raw p = 1/10,001 < 1e-4; Holm p = 3/10,001 ≈ 3.0e-4 (decision D-a) |
| The inferential unit is the evaluation window | abstract, §9 | PASS |
| PE-A supports functional dependence, not training-time benefit | abstract, §8, §10.1, §15 item 11, §17 | PASS |
| D7 Δ per seed and CIs; mean −0.0766 | Table 6, §13 | PASS (number check) |
| The permitted D7 sentence, verbatim | abstract, §13 | PASS |
| D7 labelled exploratory and post hoc | abstract, §4, §13 heading and first line, §15 item 16, Appendix A | PASS |
| CIs are evaluation-window uncertainty, not training-seed uncertainty | abstract, §13, §15 item 16 | PASS |
| No claim of universal SwiGLU superiority, and no generalisation to larger models | §12.1, §13, §1.3 | PASS |

## 3. Required limitations

| Required limitation | §15 item(s) | Status |
|---|---|---|
| One dataset | 3 | PASS |
| Small model scale | 1 | PASS |
| Limited training-seed coverage | 4, 5 | PASS |
| D7 is exploratory and post hoc | 16 | PASS |
| Q-B is a one-seed pilot | 5 | PASS |
| D5 interval-method decision | 17 | PASS |
| D6 procedural departures and reruns | 18 | PASS |
| Test-split exposure before Gate B | 19 (and §16) | PASS |
| D1 is exploratory | 20 | PASS |
| E1d fitted constants are not proven optimal | 6 | PASS |
| E5 implementation choices and quintile-boundary sensitivity | 8, 9, 21 (choices listed in §9) | PASS |
| N1 diagnostic | 7 | PASS |
| No independent re-execution of training, data preparation or intervention generation | 22 (and §9, §19) | PASS |
| Dataset licensing status | 23 | PASS: stated as unresolved |
| Unverified literature references | 24 | PASS: stated as unverified |
| H, OOD and efficiency not performed | 11, 12, 13; Appendix B | PASS |
| Other documented deviations | 25; Appendix A | PASS |

## 4. Quality-control checks

| Check | Method | Result |
|---|---|---|
| Numerical consistency | `check_manuscript_numbers.py`: 80 checks. The script recomputes each value from its tracked source and confirms the printed string. It covers Tables 1–7, the abstract, E2, E3, E4, BH counts, D1 counts, routing ranges, LR sweep, convergence G and parameter counts | **80 / 80 PASS** after the corrections in §5 |
| Other prose values | checked by hand from the sources: S1 shares (10–13%, 87–90%), S3 single-permutation range, E1b → E1d ratios, composition entropy (0.79–0.90), E5 counts (59 to 241,152), `cap_mid` β (0.040–0.064, q ≤ 1.7e-24), position r² ≈ 0 | PASS |
| Table references | Tables 1–7 are each defined once, in order | PASS |
| Figure references | Figures 1–9 are each cited once in the text and listed in Appendix E | PASS in the text. **NOT VERIFIED:** the figure files do not exist until Phase 6 |
| Section cross-references | every internal § reference resolves to a heading. §2.1 and §2.3 in Appendix C refer to sections of the external audit document | PASS |
| Equation notation | §5.2 unchanged from v0.2; the symbols s, p and g are used consistently | PASS |
| Statistical terminology | raw vs Holm-adjusted p; window-cluster bootstrap; BH q; Wald p no longer stated as 0 | PASS |
| Citation correctness and completeness | 45 reference entries; every one is cited, and every citation has an entry. 43 match the verified matrix | PASS. 2 † entries are **NOT VERIFIED** (§6) |
| Appendix consistency | Appendix A matches `prereg/deviations.md` D1–D7. The sources in Appendix C were checked to exist: all are tracked except two, which are marked as not in the repository | PASS |
| Reproducibility claims | §19 separates "recomputed" from "re-executed" and lists the known obstacles | PASS |
| Abstract vs conclusion | same PE-A range, same Q-B / D7 framing, same scope restriction | PASS |
| Unsupported causal language | Title changed to "Inference-Time Intervention Analysis". The scan for superior / outperform / efficiency / causal benefit / generalise / proves found only negated or scoped uses | PASS |
| Unqualified generalisations | every comparative statement is scoped "at this scale", or to one corpus | PASS |
| Placeholder search | `[PENDING]`, TODO, FIXME, TBD, XXX, `??`, `[citation`, `[ref`: none found | PASS |
| `strongly_supported` | not used; Appendix A describes it only as an unused label | PASS |

## 5. Inconsistencies found and resolved in this pass

| # | Finding | Investigation | Resolution |
|---|---|---|---|
| Q1 | Table 2, moa_s3: the S2 interval [0.16231, 0.16927] and the S3 interval [0.02833, 0.03001] did not match the frozen `secondary.csv`, which gives [0.16230, 0.16923] and [0.02829, 0.02999] | v0.2 had copied these cells from `results/final_independent_scientific_audit.md` lines 64–65, which come from an independent recomputation with a different bootstrap stream. All other cells come from `secondary.csv` | Corrected to `secondary.csv`. The changes are ≤ 4e-5, within Monte Carlo error, and no interpretation changes. Recorded in Appendix F |
| Q2 | §12.1 gave the dev Δ of swiglu_s1 as −0.0556 | The source value is −0.055547, which rounds to −0.0555, and Table 6 already printed −0.0555 | Corrected; Appendix F |
| Q3 | §7 described the LR grid as {2e-3, 4e-3, 8e-3}, but `results/lr_selection.json` holds four LRs | Plan line 51–53: "if the best is at a grid edge, add one point (×2 or ÷2) once". `results/lr_audit.md` marks 1e-3 as the one-time edge extension. 12 runs in total | No data conflict: v0.2 omitted the extension. §7 now states it, with the 1e-3 losses |
| Q4 | Appendix D said each run's checkpoint hashes are in `results/runs/<run>/manifest.json` | That manifest has no checkpoint-hash field. The hashes are in: the Q-A dev manifests (`final_pt_sha256`); the Q-A manifests (`provenance.fit_pt_sha256`); `results/final_execution_inventory.md`; and the Q-B and replication postflight records | Appendix D now names the actual locations |
| Q5 | Table 7's source | The Table 7 values, including the Δ and contaminated-only columns, come from `results/phase6_stage3/out/d1_independent.csv`, not from `d1_summary.json` | Appendix C and Appendix E now cite `d1_independent.csv` |

## 6. Items not verified

- **References † (Su et al., 2024; Zhang & Sennrich, 2019).** An attempt on 2026-12-11 to check them against the
  publisher and proceedings records (doi.org, Crossref, proceedings.neurips.cc) failed with connection errors. They
  stay marked †, and limitation 24 states this.
- **Dataset licence.** The dataset card was read at the pinned revision on 2026-12-11. Its metadata lists
  `cc-by-sa-3.0` and `gfdl`, and its "Licensing Information" section names CC BY-SA 4.0. The card is internally
  inconsistent, and no legal review was done. Limitation 23 states this.
- **Forward references.** The following do not exist yet:
  - Figures 1–9 (`paper/figures/`);
  - `paper/tables/INDEX.md`;
  - `reproducibility/`.

  Phases 6–7 produce them, and the cross-document check (Part 9) must confirm them. If a figure cannot be produced
  from verified data, the manuscript must be revised before release.

## 7. Integrity

- Frozen files were unchanged before and after the revision: `prereg/analysis_plan.md` `317bdbd9…`,
  `prereg/FROZEN.json` `b4769be3…` and `prereg/deviations.md` `1533c2f8…`.
- No experiment was run, no model was evaluated and no test-split data was read.
- The number check reads only aggregate result files that are already tracked.
