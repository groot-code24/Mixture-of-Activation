# Final editorial audit: MoA-Causal research brief

**Documents:** `paper/MOA_Causal_Research_Brief.md` and `paper/MOA_Causal_Research_Brief.pdf` (authors Mani Pal and
Kiran Pandey). **Source:** `paper/manuscript_final.md`. **Date:** 2026-12-12.
**Baseline:** the brief as committed in `d746d69` (5 pages).

**Result.**
- The final PDF has **5 pages** (A4).
- The automated validator passes **92 of 92 checks**: `paper/scripts/check_research_brief.py`, whose output is
  `reports/RESEARCH_BRIEF_VALIDATION.md`.
- No experimental result, statistic, status label or conclusion was changed.
- The repository link supplied by the authors is inserted. The full-paper link remains a clearly marked
  placeholder.

**Scope.** This was an editorial revision, not new research writing:
- no new experiment was run, and no result file was read for anything except verification;
- the frozen preregistration files were not touched.

Passing these checks does not make the brief peer reviewed or ready to publish; the author decisions in §6 remain.

## 1. Modifications

### 1.1 Text (`paper/MOA_Causal_Research_Brief.md`)

| # | Location | Change | Reason (request item) |
|---|---|---|---|
| 1 | Header box | `[REPOSITORY_LINK_TO_BE_ADDED]` replaced by `https://github.com/groot-code24/Mixture-of-Activation` (renamed from `Mixture-of-Adaptation`; see the addendum) (clickable). `[FULL_PAPER_LINK_TO_BE_ADDED]` kept. | Link supplied by the authors (1) |
| 2 | Header box | New **Disclosures** paragraph: AI assistance (Claude, Anthropic; paper §13) and the simulated, internal review, which "is not external peer review". The review sentence was moved here from the box's opening paragraph. | Disclosure placement (6) |
| 3 | §1, source paper | "(Wang et al., 2026)" became "(Wang et al., 2026; arXiv v1, which our reimplementation follows)". | Version of the cited source (7) |
| 4 | §2, last sentence of "Architecture and gating" | "No official code exists" became "The source paper released no code, so we reimplemented MoA from its v1 text", matching paper §2.4. | Accuracy of a source claim (7) |
| 5 | Figure 1 caption | Rewritten to stand alone: the two branches, the six activations, the per-token sigmoid gates, W₃, and the gain/composition panel used by E3. | Captions (4) |
| 6 | Table 2 | Rows grouped under three group headings: preregistered endpoints (Q-A, frozen analysis plan); exploratory and descriptive analyses (not confirmatory); post hoc replication and untested items. The caption adds "grouped by evidential status". "SESOI = 0.005;" became "SESOI = 0.005." and "mean" became "Mean" (sentence starts). No cell content, number or label was changed. | Table readability (2) |
| 7 | Table 3 | Seed column centred and numeric columns right-aligned. No value changed. | Table alignment (4) |
| 8 | Figure 2 caption | Rewritten to describe both panels: (A) descriptive, one seed per arm; (B) paired SwiGLU − MoA for seeds 1–3 on test (filled) and dev (open), exploratory and post hoc. It also states that the bars are window-cluster 95% intervals covering evaluation-window uncertainty only. | Captions; interval scope (4, 10) |
| 9 | §4 Limitations, Reproducibility | "Checkpoints and per-token outputs are not yet publicly deposited" became "The per-token outputs are in the public repository; the trained model checkpoints are not public, and no artifact has an archival deposit with a persistent identifier." Sentence order was also changed to improve justification. | Factual correction after the push of `d746d69` (see §3.2) |
| 10 | §4 Limitations, AI bullet | "AI assistance" became "AI-assisted work and review". It keeps what the assistant did and adds the paper's limitation (§10.1 item 25): errors shared by the authors and the assistant would not have been caught by the simulated review. | Disclosure placement; limitation preserved (6, 10) |
| 11 | §5, Inspecting the work | Adds "the per-token outputs of the interventions (`results/qa/`)". | Accuracy (repository content verified) |
| 12 | §5, new Licence paragraph | "The code is released under the MIT License" became a scoped statement: code and documentation under MIT (`LICENSE.md`); WikiText-103 and third-party dependencies not covered. | Licence accuracy (8) |
| 13 | §5, resource lines | Full-paper placeholder, repository link and authors set as one compact block. | Page-5 balance (3) |
| 14 | §5, references | Wang et al. now carries the manuscript's full reference: "(v1 2026-05-26; v3 2026-11-04). The arXiv comment states acceptance at NeurIPS 2026; no proceedings record was checked." | Version and venue status (7) |

Kept unchanged:
- every number;
- the Supported verdict;
- the SwiGLU sentence fixed before training;
- every status label;
- the negative SwiGLU result;
- all limitations;
- all seven deviations, including the test-split contacts before the first test evaluation.

### 1.2 Layout and typography (`paper/scripts/build_research_brief_pdf.py`)

- **Equation (1)** is now set in MathML (Cambria Math): italic variables, upright "FFN", display summations with
  index k, and stretchy outer brackets only. The Markdown keeps the plain-Unicode form, so the text source is
  unchanged.
- **Table 2:**
  - fixed column widths (28 / 21 / 27 / 24%);
  - hairline rules between rows;
  - shaded group rows;
  - 8.05 pt type.
  
  The table now sits whole on page 3 instead of splitting across pages 2 and 3.
- **Figures:** maximum height raised from 62 mm to 70 mm. Figure 1 grew from about 148 mm to 167 mm wide and
  Figure 2 from about 152 mm to 172 mm (full text width), so the text inside both figures is about 13% larger.
- **Title:** balanced line breaks, and no break inside a hyphenated compound. The old layout broke "Feed- / Forward".
- **Placeholder highlight:** limited to the text height. The old highlight drew a stray grey rule under the line
  above it, visible under "gating in transformer feed-forward networks" in the Citation.
- **Repository link:** dark-blue, hairline-underlined and clickable. Tabular figures are used in all tables.

### 1.3 Validation (`paper/scripts/check_research_brief.py`, `paper/scripts/research_brief_validation_header.txt`)

- **Group D:** only the full-paper placeholder may be open, and the repository link must equal the configured git
  remote `origin`. This check runs offline.
- **Group E:** the only external links allowed are the two repository links (header box and §5).
- **New group G:** every result-type number in the brief must be in the claim-to-source matrix, or be listed with a
  reason.
- **New group H:** the licence statement must match `LICENSE.md`, and the source-paper versions and venue wording
  must match the manuscript.
- **Fix in group C:** the "no new references" check tested only the manuscript. It now also requires both references
  to appear in the brief.
- The report's narrative (§1, §3, §4) was updated for the inserted link, the push of `d746d69` and the artifact
  status.

## 2. Final PDF checks

| Requirement | Result | Evidence |
|---|---|---|
| Exactly 3–5 pages | **5 pages** | validator E; page numbers "1 / 5" … "5 / 5" |
| Page 5 vertical balance | Text ends 747 pt down an 842 pt page (bottom margin at 788 pt). Before: text ended at 415 pt, leaving the lower half of the page empty | measured from the text blocks |
| No clipping | 0 text blocks outside the page area; all fonts embedded | validator E |
| Readable figures | Figure 1: 167 × 70 mm at 340 dpi; Figure 2: 172 × 70 mm at 341 dpi; both above 150 dpi | validator E; image placement read from the PDF |
| Links or placeholders | Repository link clickable twice, URI exactly `https://github.com/groot-code24/Mixture-of-Activation` (renamed from `Mixture-of-Adaptation`; see the addendum). `[FULL_PAPER_LINK_TO_BE_ADDED]` highlighted in the header box, the §5 resource block and the Citation | validator D, E |
| Consistent numbers | Every number in the brief is in the manuscript (A). Key results recomputed from the result files (B). 68 of 74 result-type numbers are in the claim-to-source matrix; the other 6 are design constants or bibliographic numbers (G) | §4 below |
| Text identical in content to the Markdown | Every word of 4+ letters and every number appears in the PDF at least as often | validator E |
| Page transitions | Section 3 starts on page 3 with Table 2 whole. Table 3, its notes and the SwiGLU sentence end page 3. Figure 2 opens page 4. No heading is stranded at a page foot | visual inspection of all 5 pages at 100 dpi, with zoomed checks of the equation, the header box and the §5 resource block |

**Remaining layout notes (not defects):**
- Page 2 ends about 17 mm above the bottom margin, because Table 2 is kept whole on page 3.
- The labels inside Figure 1 are small at print size (about 6 pt), but the figure already fills the full text width.
- Inline symbols in the prose (for example y = W₁a) stay upright Unicode, while equation (1) is italic MathML.

## 3. Links

### 3.1 Repository link

The link supplied by the authors was checked on 2026-12-12:
- it equals `git remote get-url origin` without the `.git` suffix;
- an unauthenticated request returned HTTP 200, so the repository is public;
- `git ls-remote origin` shows `refs/heads/master` at `d746d69`, the same as local `master`;
- every path the brief cites under "Inspecting the work" is tracked in that commit: `prereg/analysis_plan.md`,
  `prereg/FROZEN.json`, `prereg/deviations.md`, `src/moa_causal/`, `results/qa/aggregate_test/`, `results/qb/`,
  `results/qb_swiglu_rep/`, `results/qa/` (per-token outputs), `paper/manuscript_final_claims.csv`, `reproducibility/`
  and `LICENSE.md`.

### 3.2 What the push changed

Commit `d746d69` (pushed by the authors) includes:
- 2,387 `.npy` / `.npz` arrays under `results/`;
- the gate tensors (`native_gates_fp16.pt`).

It includes no trained model checkpoints. The brief's old sentence "Checkpoints and per-token outputs are not yet
publicly deposited" had therefore become partly untrue, and it was corrected (item 9). The paper still carries the old
statement (see §6).

### 3.3 Full-paper link

Not supplied, so `[FULL_PAPER_LINK_TO_BE_ADDED]` is kept in all three places.

## 4. Numbers

- **A. Manuscript.** All 94 distinct numbers in the brief appear in `paper/manuscript_final.md`. The repository URL
  is excluded from the count, and the brief's own date is noted.
- **B. Result files.** These are recomputed at the precision the brief reports:
  - PE-A means, intervals, raw p and Holm p;
  - S1–S3;
  - the E1b/E1d ratios and the BH counts;
  - D1;
  - the Q-B differences and the paired SwiGLU − MoA differences and intervals;
  - parameter counts, the across-seed SD and the dependence-to-benefit ratio;
  - the layer-0 R².
- **G. Claim-to-source matrix.** 68 of 74 result-type numbers appear in `paper/manuscript_final_claims.csv`, which
  has 306 rows: 304 PASS, 1 SUPERSEDED, 1 OPEN (author decision), none FAIL. The six that do not appear are in the
  manuscript and are not result claims: B = 10,000, d_ff = 512, vocabulary 8,192, arXiv:2605.26647, and pages
  109233–109282.

No number was changed in this revision.

## 5. Source paper, licence, disclosures, integrity

### 5.1 Cited source paper

Wang et al. (2026) was checked against its arXiv record on 2026-12-12:
- title "More Expressive Feedforward Layers: Part I. Token-Adaptive Mixing of Activations";
- authors M. Wang, J. Wang, Y. Xia, K. Shen and S. Zhong;
- versions v1 26 May 2026, v2 28 Aug 2026 and v3 4 Nov 2026;
- comment "31 pages, accepted by NeurIPS 2026".

The record's abstract supports the brief's two claims about the paper:
- evaluation at 0.12B to 2B parameters;
- "lower terminal loss … than well-tuned baselines".

The brief's other source claims come from the manuscript:
- that the paper does not report what trained models do with their gates, from paper §1;
- that no code was released, from paper §2.4.

These two were not re-verified against the paper's full text. The manuscript's reference lists v1 and v3 but not v2.
The study followed v1, so v2 does not affect any claim. The venue is stated only as the arXiv comment, not as a
proceedings record.

Li & Janson (2024) was confirmed in the NeurIPS 2024 proceedings (vol. 37, pp. 109233–109282) and is cited exactly as
in the manuscript. No DOI, venue or reference was added.

### 5.2 Licence

`LICENSE.md` is the MIT License, "Copyright (c) 2026 Mani Pal and Kiran Pandey". Its scope section covers code,
scripts, configuration, tests and documentation. It excludes:
- WikiText-103, which is not redistributed (no `data/` files are tracked);
- third-party dependencies.

The brief now says exactly this. It does not state a licence for the result arrays now in the repository, because
`LICENSE.md` does not either (see §6).

### 5.3 Disclosures

- **Up front:** the AI assistance and the simulated, non-external review are in the header box on page 1, so a reader
  sees both before any result.
- **In the limitations:** the AI bullet is kept, phrased as its consequence for error detection (paper §10.1
  item 25).
- **What the brief does not claim:** it makes no claim about author contributions, because paper §13 leaves them to
  the authors.

### 5.4 Integrity checks

All of the following were confirmed:
- only PE-A is labelled confirmatory;
- the SwiGLU result uses the pre-specified sentence;
- the brief states that MoA did not outperform SwiGLU, and that this neither refutes the source paper nor shows MoA
  worse in general;
- there is no efficiency or throughput claim;
- statistical recomputation is not described as independent re-execution;
- the intervals are scoped to evaluation-window uncertainty;
- D1–D7 and all limitations are present (validator C).

The frozen files are unchanged:
- `prereg/analysis_plan.md`: sha256 317bdbd9…;
- `prereg/FROZEN.json`: b4769be3…;
- `prereg/deviations.md`: 1533c2f8….

codespell reports no errors in the brief or in this report's companion validation file.

## 6. Remaining author decisions

1. **Full-paper link.** Supply the URL to replace `[FULL_PAPER_LINK_TO_BE_ADDED]`, which appears 3 times in the brief.
2. **Repository name: resolved.** The authors renamed the repository to `Mixture-of-Activation` on 2026-12-12 (see
   the addendum below). The method name in the paper stays "Mixture of Activations" (plural), as in the source paper.
3. **The paper's artifact statements are now outdated.** `paper/manuscript_final.md` §10.1 item 23 (lines 1436–1438),
   the §11 note at line 1606, `paper/industry_research_brief.md` line 141 and the paper PDF still say the per-token
   outputs are not public. They should be updated if the pushed arrays are the intended release. These files were
   not edited here, because this task was limited to the brief.
4. **Licence for result data.** `LICENSE.md` covers code and documentation; it does not say whether the pushed result
   arrays and gate tensors are under MIT or another licence, such as CC BY 4.0 for data.
5. **Archival deposit.** No DOI or archival snapshot exists. A Zenodo or OSF release of commit `d746d69` or later
   would give the brief a citable artifact.
6. **Unchanged from the earlier validation:**
   - paper §13 placeholders (per-author contributions, AI-assistance sentence, corresponding author, competing
     interests, funding);
   - the choice between this brief and `paper/industry_research_brief.md`;
   - no external audit yet.
7. **Public history.** The pushed history includes the committer's e-mail address. This matters only if the authors
   intend double-blind submission.
8. **This revision is not committed.** These files are modified locally and were not committed, pushed or uploaded:
   - `paper/MOA_Causal_Research_Brief.md`;
   - `paper/MOA_Causal_Research_Brief.pdf`;
   - `paper/scripts/build_research_brief_pdf.py`;
   - `paper/scripts/check_research_brief.py`;
   - `paper/scripts/research_brief_validation_header.txt`;
   - `reports/RESEARCH_BRIEF_VALIDATION.md`;
   - this file.

## 7. Reproduce

From the repository root (needs markdown-it-py, pymupdf and Chrome or Edge):

```
python paper/scripts/build_research_brief_pdf.py --author "Mani Pal" --author "Kiran Pandey"
python paper/scripts/check_research_brief.py      # 92 checks; exit status 1 on any failure
```

## Addendum (2026-12-12): repository renamed

The authors renamed the GitHub repository from `Mixture-of-Adaptation` to `Mixture-of-Activation`. Changes made:
- both links in the brief now point to `https://github.com/groot-code24/Mixture-of-Activation`; the PDF was rebuilt
  (still 5 pages, same layout; text ends at 753, 740, 778, 767 and 747 pt on pages 1–5);
- `paper/scripts/check_research_brief.py` checks the new URL. Its git-remote check also accepts the former URL,
  because GitHub redirects it (HTTP 301, checked 2026-12-12) and the local remote `origin` still uses the former
  name. The validator passes 92 of 92 checks.

Checked on 2026-12-12: the new URL returns HTTP 200 without authentication, the old URL returns 301 to the new one,
and `git ls-remote` on the new URL shows `refs/heads/master` at `d746d69`.

Open: the local remote can be updated with
`git remote set-url origin https://github.com/groot-code24/Mixture-of-Activation.git`. This was not done because it
changes the authors' git configuration.

