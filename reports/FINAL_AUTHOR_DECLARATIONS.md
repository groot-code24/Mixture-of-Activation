# Final author declarations: draft for the authors

**Paper:** "Token-Adaptive Activation Gating in Transformer Feed-Forward Networks: An Inference-Time Intervention
Analysis", by Mani Pal and Kiran Pandey (`paper/manuscript_final.md`).
**Prepared:** 2026-12-12, for the authors.

**Status: DRAFT.** Nothing here is a statement by the authors until they confirm it. Each item that needs their
input is marked **BLOCKED**. The manuscript and its PDF have **not** been changed; they will be updated only after
the authors supply the blocked items.

## 1. What the current §13 contains, and the proposal

Current §13 (`paper/manuscript_final.md`, lines 1687–1724) contains:
- a 7-row contribution matrix comparing the human authors with the AI assistant; every human cell is a placeholder;
- a draft AI-disclosure statement;
- three declaration placeholders: corresponding author, competing interests and funding.

**Proposal:** replace §13 with the short section in §2 below, titled "Declarations". The detailed matrix is not
required by any of the three target platforms (see `reports/PREPRINT_PLATFORM_REQUIREMENTS.md`):

| Platform | What it asks for |
|---|---|
| Zenodo | Creators (authors) and a licence; no contribution statement |
| IndiaRxiv | "The contributions of all authors and conflict of interest statements are included explicitly and in specific sections" (author guidelines on its former host). A short statement satisfies this. |
| TechRxiv | Its pages could not be retrieved. IEEE's policy for IEEE publications asks for AI use to be disclosed in the **Acknowledgments**, naming the system, the sections and the level of use. |

The proposal keeps everything needed for accountability:
- the author names;
- each author's contribution;
- the statement that the authors take responsibility for the content;
- consent and approval by both authors;
- a corresponding author.

The matrix's AI column becomes the AI-assistance statement in §2.1. Its human column becomes the contribution
statement in §2.2, to be written by the authors.

## 2. Proposed replacement for §13

> ## 13. Declarations
>
> **13.1 AI assistance (acknowledgment).**
>
> This project used an AI coding assistant, Claude (Anthropic), under the authors' direction. The project's commit
> records name the model as Claude Opus 5.5. [**BLOCKED:** the authors to confirm whether any other model or
> version was used.] The assistant:
>
> - **Code.** Implemented and tested the model, intervention, evaluation and statistics code, and the analysis,
>   figure, table and PDF-build scripts.
> - **Training and evaluation.** Ran the training and evaluation jobs on the authors' computer. From 2026-12-08,
>   `results/EXECUTION_LEDGER.md` records an explicit approval by a researcher before each test-split evaluation and
>   each later training run. Earlier steps, including the MoA training runs, are logged in
>   `results/research_execution_log.md`.
> - **Statistics.** Implemented the preregistered analyses. It also recomputed the reported statistics from the
>   stored per-token outputs using separate implementations written within this project. These recomputations are
>   internal consistency checks, not independent or external verification. No other party has re-executed the
>   experiments.
> - **Figures and tables.** Generated all figures and tables from the stored results.
> - **Text.** Drafted and revised the text of this paper, in all sections, together with the research brief and the
>   repository documentation.
> - **Review.** Wrote an internal simulated review (`paper/review/`) that was used during revision. That review was
>   produced by the same assistant. It is not external peer review, and it would not catch errors shared by the
>   authors and the assistant.
>
> [**BLOCKED:** the authors to state what they reviewed and checked themselves, for example the code, the results,
> the text. Do not claim review that did not happen.]
>
> **13.2 Author contributions and approval.**
>
> - Mani Pal: [**BLOCKED:** contribution, written by the author.]
> - Kiran Pandey: [**BLOCKED:** contribution, written by the author.]
>
> [**BLOCKED:** "Both authors read and approved the final version and agree to be listed as authors. The authors
> take full responsibility for the content of this paper." Include only if both authors confirm it.]
>
> **13.3 Competing interests.** [**BLOCKED:** competing-interests statement from the authors. If there are none,
> the usual wording is "The authors declare no competing interests", but only if both authors confirm it.]
>
> **13.4 Funding.** [**BLOCKED:** funding statement from the authors. If there was none, the usual wording is "This
> research received no specific funding", but only if confirmed.]
>
> **13.5 Corresponding author.** [**BLOCKED:** name and contact e-mail of the corresponding author. Optional:
> ORCID iD and affiliation for each author.]
>
> **13.6 Data and code availability.**
>
> Code, configurations, aggregate results, per-token outputs and gate tensors are at
> https://github.com/groot-code24/Mixture-of-Activation (commit `d746d69`). [**BLOCKED:** Zenodo DOI, once
> deposited.] The trained model checkpoints are not public. The WikiText-103 dataset is not redistributed; it is
> downloaded from its original source at a pinned revision by `scripts/prepare_data.py`.
>
> Code is under the MIT License. [**BLOCKED:** licence for the paper, the research documents and the experimental
> outputs; see `reports/RESEARCH_ARTIFACT_LICENSE_MATRIX.md`.]

### Evidence for each AI-assistance statement

| Statement | Evidence in the repository |
|---|---|
| Model named as Claude Opus 5.5 | 40 of the 41 commits on `master` carry `Co-Authored-By: Claude Opus 5.5`; the exception is `d746d69`, made by the authors. Use in sessions before the first commit is not recorded. |
| Code implemented and tested | Commit history from `3c0d589` onward (scaffolding, models, interventions, statistics, tests) |
| Jobs run only after approval | `results/EXECUTION_LEDGER.md`, for example L3, L6, L11, L13, L19 and L23 ("the researcher replied 'yes'"). The ledger does not name which author gave each approval. |
| Statistics recomputed within the project | Paper §6.7 and §11; `results/final_independent_scientific_audit.md` |
| Figures and tables | `scripts/make_figures.py`, `paper/figures/MANIFEST.json`, `paper/tables/MANIFEST.json` |
| Drafting and revision | `paper/manuscript.md` history; Appendix H of the paper; ledger L25 and L29–L31 |
| Simulated review | `paper/review/simulated_reviews.md` and related files; ledger L28 |

**Not shown by the record:** who conceived the research questions, who wrote or approved the analysis plan before
it was frozen (`32d2051`), and which author gave each recorded approval. These belong in the authors' statements in
§13.1–13.2 and cannot be filled in from the repository.

## 3. Other places in the paper that change with §13

These are listed for the authors; none has been edited.

| Location | Current text | Needed change |
|---|---|---|
| Status box, lines 18–19 | "Bracketed placeholders (author contributions, AI-assistance statement, software licence, declarations, artifact availability)" | Remove or shorten once the declarations are final. The software licence is already resolved (MIT). |
| §10.1 item 23 (lines 1436–1438); §11, line 1606 | Per-token outputs "not deposited anywhere public" | Out of date since the push of `d746d69`. Restate as "per-token outputs and gate tensors are public in the repository; checkpoints are not" and add the Zenodo DOI. |
| §10.1 item 25 | AI-assisted implementation; simulated review | Keep. It is a limitation, not a declaration. |
| §11.5 licence line | MIT for code; WikiText-103 excluded | Add the licence chosen for the paper and the data (licence matrix). |
| Title block | Author names only | Add affiliations and ORCID iDs if the authors want them ([**BLOCKED:** optional author metadata]). |
| Repository URL in the paper | The paper does not cite the GitHub URL | Add the new URL and the Zenodo DOI under data and code availability. |

After the authors' input: update `paper/manuscript_final.md` §13 and the places above, then rerun
`paper/scripts/check_manuscript_final.py`. Its §13 placeholder count will change. Then rebuild
`paper/MOA_Research_Paper.pdf` with `paper/scripts/build_manuscript_pdf.py`, and record the change in Appendix H.
