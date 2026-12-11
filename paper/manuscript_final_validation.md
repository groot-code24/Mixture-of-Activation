# Final paper validation report

**Validated documents:**
- `paper/manuscript_final.md` (preprint by Mani Pal and Kiran Pandey, 11 December 2026; revised 2026-12-12);
- `paper/industry_research_brief.md`.

**Base commit.** `6177509` (manuscript v0.4). The Phase 9 reports were staged but not committed when this report was
written.

**Validator.** `paper/scripts/check_manuscript_final.py`. It is read-only for results, prereg and manuscripts, and
writes only the claim matrix and its report. Command:

```
python paper/scripts/check_manuscript_final.py --claims paper/manuscript_final_claims.csv --out <report>
```

**Last run (2026-12-12, after the editorial revision below): 306 checks; 0 failed.**
- 1 check superseded: v0.4 section numbering.
- 1 check open: the author placeholders.

| Group | What it checks | Result |
|---|---|---|
| A | the 80 number checks of `check_manuscript_numbers.py`, redirected to the final paper (same code) | 80 PASS |
| B | the checks of `check_v04_additions.py`, redirected to the final paper (same code) | 22 PASS, 1 SUPERSEDED |
| C | statements new in the final paper, carried-over numbers not in A, decision rules, classifications, references, deviations, frozen hashes, wording corrections, forbidden phrases, figures, structure | 149 PASS, 1 OPEN |
| D | every number in the industry brief appears in the validated paper; forbidden phrases absent from the brief | 53 PASS |

**The superseded check.** It required the v0.4 headings "## 20. AI assistance" and "## 21. References". The final
paper uses §13 and an unnumbered References section, and group C checks for both.

**Existing suites, rerun at the same time:**
- `check_manuscript_numbers.py` on v0.4: 80/80.
- `check_v04_additions.py` on v0.4: 23/23.
- `validate_figures_tables.py`: 43/43 figure-vs-manuscript, 107/107 figure-vs-source, 30/30 table-vs-manuscript.
- `pytest`: 101 passed.

## 1. The twelve validation requirements

| # | Requirement | Status | Evidence and qualification |
|---|---|---|---|
| 1 | Every reported number validated against source files | **PASS, with a stated scope** | See the coverage note after this table. |
| 2 | Every citation validated | **PASS (metadata level)** | Each of the 50 reference entries is in the verified literature matrix, except two: Su et al. 2024 and Zhang & Sennrich 2019 were checked on 2026-12-11 against ScienceDirect and the NeurIPS 2019 records (§4 below). Every entry is cited in the text, and every author–year citation has an entry. Verification depth is mostly metadata and abstract; the matrix records it per entry. The Wang et al. 2026 acceptance is attributed to the arXiv comment, not a proceedings record. |
| 3 | Figures and tables validated | **PASS** | The figures are the Phase 6 files, unchanged; `validate_figures_tables.py` passes. Table rows in the final paper are the same strings as in v0.4 and pass group A. Tables are renumbered (D1 = Table 5, Q-B = Table 6, D7 = Table 7); Appendix E records the mapping to `paper/tables/INDEX.md`. All nine embedded figure links resolve. |
| 4 | Expected-vs-observed classifications | **PASS** | RQ1 is recomputed from `primary.json` with the plan §6 rule. RQ2 and RQ3 are recomputed from `secondary.csv` (sign, Holm p, all seeds; RQ2 also ratio < 0.5 as the judgement of "most"). Quoted plan wording is checked as exact substrings of the frozen plan. The expected column states only what the plan or the D7 protocol specified. |
| 5 | Deviation disclosures | **PASS** | All seven headings in `prereg/deviations.md` (D1–D7) appear in Appendix A with the same dates. The other disclosures from v0.4 Appendix A are kept. |
| 6 | Abstract and conclusion consistency | **PASS (manual comparison)** | The same quantities appear in both: PE-A range, lexical share and its layer-0 dominance, gain over composition, contamination robustness, SwiGLU lower in the pilot and in three paired seeds, and the dependence/benefit distinction. The D1 and layer-0 points were missing from the first draft of the abstract and were added in this pass. |
| 7 | AI-assistance disclosure | **OPEN, by design** | §13 has a contribution table and a draft statement. The human columns and the bracketed sentence must be written by the authors. The simulated review is stated not to be external review (status note, §10.1 item 25, §13). |
| 8 | Unresolved placeholders | **OPEN, listed** | 16 bracketed placeholders in the paper (15 in §13: contribution table, statement and declarations: corresponding author, competing interests, funding; §11.5 artifact availability) and 2 in the brief (artifacts, contact). All are author decisions. The software licence is no longer open: the repository is under the MIT License (`LICENSE.md`), added on 2026-12-12 at the authors' request. |
| 9 | Claims checked against the frozen plan | **PASS** | Hypotheses, decision rules, the P1 consequence and the Q-B "descriptive only" status are checked against `prereg/analysis_plan.md`. Frozen hashes are unchanged: 317bdbd9 (plan), b4769be3 (`FROZEN.json`), 1533c2f8 (deviations). |
| 10 | Manuscript consistency scripts run | **PASS** | See the existing suites above. |
| 11 | Claim-to-source matrix generated | **PASS** | `paper/manuscript_final_claims.csv`: 305 rows (group, section, claim, source artifact, verification method, status), written by the validator from the checks it actually ran. |
| 12 | Final validation report | this file | — |

**Coverage of requirement 1.** The validated numbers are of three kinds:
- **Scripted checks.** Every table row and every headline number (groups A and C) is read from its source file,
  formatted and found in the paper.
- **Carried-over numbers.** Numbers carried over from v0.4 outside group A were added to group C in this pass: split
  sizes, overlap fractions, ratios, entropy, E5 counts, N1, resume steps, convergence range and recomputation
  tolerances.
- **Remaining tokens.** A scan of the paper's body found no other decimal or thousands-separated number outside the
  claim strings, except:
  - section numbers;
  - software versions;
  - the 10,000-flip and bootstrap settings;
  - the 0.95 AdamW β;
  - the 8,192 vocabulary.

  These come from the plan or the environment record.

## 2. Accuracy findings in this pass

**F1–F3: wording corrections from the project analysis.** These are applied in the final paper. Manuscript v0.4 is
unchanged and remains historical.
- **F1.** Layer-0 lexicality is no longer stated to hold "by construction"; it is stated as an empirical finding. The
  only remaining use of the phrase is the negation in §7.2.
- **F2.** The dictionary is described accurately: ReLU and LeakyReLU are identical for x > 0, and GELU and SiLU differ
  from ReLU by up to 0.17 and 0.28, with r ≥ 0.998 on [−4, 4]. These values are recomputed by the validator from the
  function definitions.
- **F3.** Every statement about the gain-only control now says "on test", and §7.5, §8 and §9.2 add that it was
  slightly better on dev.

**F4: stale reproducibility sentence.** `reproducibility/08_reproduction_limitations.md` §5 has a dated update note
below the stale sentence. The original sentence is kept, as a record of the Phase 7 state.

**F5 and F6: new in this pass, rounding errors carried from v0.4.**
- **F5 (S1).** v0.4 said "0.016 nats" for the S1 residual in every seed (abstract, §10.2). Seed 2 is 0.01667, which
  rounds to 0.017.
- **F6 (S3).** v0.4 said "0.029 nats/token in every seed" for S3 (abstract, §10.2). Seed 2 is 0.02951, which rounds to
  0.030.
- **Correction.** The final paper says 0.016–0.017 and 0.029–0.030. Table 2 always gave the exact values. No result
  changed; v0.4 keeps the old wording.

**F7: new in this pass, a looser citation.** The first draft of §2.2 said that a mixture of nonlinearities "can
outperform" the best single one (Adlam et al., 2019). It was rewritten to the claim recorded in the literature
matrix: it can improve train and test error in random-feature regression.

**Checked and found consistent:**
- **N1 probe values.** The paper's "joint −0.096 to −0.137" matches `results/final_dev_validation_report.md` §6. The
  convergence JSON's −0.0852 is the moa_s3 *layer-0* value, not the joint value.
- **Resume bit-identity.** The swiglu_s1 and swiglu_s3 claims are confirmed in `results/final_QB_execution_report.md`
  and in the swiglu_s3 incident report.

## 3. Mandatory results (master prompt §5)

All mandatory results match their sources exactly:
- **PE-A** (`primary.json`):
  - 0.16801 [0.16527, 0.17071];
  - 0.12877 [0.12641, 0.13111];
  - 0.12210 [0.11983, 0.12434];
  - SESOI 0.005;
  - raw p 1/10,001 (the resolution floor);
  - Holm p 3/10,001;
  - verdict Supported under the plan §6 rule.
- **The non-preregistered label.** The extra `strongly_supported` field in `primary.json` is not used.
- **D7** (`pilot_losses.csv`, `rep_losses_devtest.csv`):
  - −0.0722, −0.0757 and −0.0819, mean −0.0766;
  - all three window intervals exclude 0;
  - labelled post hoc and exploratory wherever it appears.

## 4. References checked on 2026-12-11 outside the literature matrix

- **Su, J., Ahmed, M., Lu, Y., Pan, S., Bo, W., & Liu, Y. (2024).** RoFormer: enhanced transformer with rotary
  position embedding. *Neurocomputing*, 568, 127063, doi:10.1016/j.neucom.2023.127063.
  - Source: the ScienceDirect article record (https://www.sciencedirect.com/science/article/abs/pii/S0925231223011864)
    and the volume 568 listing.
  - One author's name is given as "Wen Bo" by ScienceDirect and "Bo Wen" by Semantic Scholar; the paper follows
    ScienceDirect.
- **Zhang, B., & Sennrich, R. (2019).** Root mean square layer normalization. NeurIPS 2019.
  - Source: the NeurIPS 2019 poster page (https://neurips.cc/virtual/2019/poster/14195) and the proceedings review
    pages, plus arXiv:1910.07467.

## 5. Not done, or not verifiable here

- **PDF.** Not produced. The repository has no document workflow for it, and no pandoc, LaTeX or Markdown converter is
  installed. Installing one was not authorised.
- **No re-execution.** No experiment was re-executed, and no test-split data or per-token outputs were read in this
  pass.
- **Article-level clustering, Benjamini–Yekutieli recount, nested bootstrap.** Not computed (class-B analyses that
  were not approved).
- **Stale artifact inventory.** `reproducibility/artifact_inventory.csv` does not list the final reports or these
  files. It is due to be refreshed in the cross-document QA.
- **No external review.** No person outside the project has read the paper.

## 6. Decisions for the authors (not resolved here)

1. **Author contributions and AI statement.** Complete the §13 table and the bracketed sentence.
2. **Software licence.** Resolved on 2026-12-12: MIT License (`LICENSE.md`), at the authors' request.
3. **Dataset licence.** The card at the pinned revision is internally inconsistent (CC BY-SA 3.0 and GFDL in its
   metadata; CC BY-SA 4.0 in its text). Not reviewed legally.
4. **Artifact deposition.** Whether to deposit the checkpoints and per-token outputs, and where.
5. **Contact details** in the industry brief.
6. **Anonymisation.** For a double-blind venue, the repository's git history records author identity; an anonymised
   copy would be needed.
7. **External feedback** before any submission.
8. **Class-B analyses.** Whether to approve article-level clustering or a Benjamini–Yekutieli recount (each needs
   separate approval; neither needs new training).

## 7. Editorial revision, 2026-12-12

Made at the authors' request after this report was first written. No number, interval, p-value, verdict, deviation
or limitation was added, removed or changed; the validator above was rerun afterwards (0 failed).
- **Authors named.** "Anonymous authors" is replaced by Mani Pal and Kiran Pandey in the paper and the brief.
- **Prose.** The abstract, §1.1–§1.4 and §12.1 are rewritten from bullet lists into paragraphs with the same
  content and numbers.
- **Licence.** §10.1 item 23, §11.5 and the brief now state the MIT License; the dataset exclusion is stated.
- **Declarations.** §13 gains placeholders for the corresponding author, competing interests and funding.
- **Wording.** Spelling made consistent (British "tokeniser" outside code); one ambiguous sentence in §7.3.5 and one
  awkward one in §11.6 reworded; "Phase 7" and "the requested sections" replaced by plain descriptions.
