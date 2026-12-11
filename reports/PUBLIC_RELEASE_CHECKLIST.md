# Public release checklist: Zenodo, IndiaRxiv, TechRxiv

**Prepared:** 2026-12-12, for Mani Pal and Kiran Pandey.

**Status key**

| Status | Meaning |
|---|---|
| DONE | Verified in the repository |
| BLOCKED | Needs an author decision or statement |
| TODO | Can be done once the blocked items above it are resolved |
| CHECK | Verify on the day of release |

Nothing in this checklist has been committed, pushed, uploaded or published.

Related reports:
- `reports/FINAL_AUTHOR_DECLARATIONS.md`: draft §13;
- `reports/RESEARCH_ARTIFACT_LICENSE_MATRIX.md`: licences;
- `reports/PREPRINT_PLATFORM_REQUIREMENTS.md`: platform rules;
- `reports/BRIEF_FINAL_EDITORIAL_AUDIT.md`: the brief.

## A. Scientific content (already in place)

| # | Item | Status |
|---|---|---|
| A1 | Results and verdicts unchanged since the frozen plan. Frozen files: `analysis_plan.md` sha256 317bdbd9…, `FROZEN.json` b4769be3…, `deviations.md` 1533c2f8… | DONE (checked 2026-12-12) |
| A2 | Paper claims checked: 306 checks, 0 failed (`paper/scripts/check_manuscript_final.py`, last run before this task) | DONE; rerun after §13 is edited |
| A3 | Brief checked: 92 of 92 (`paper/scripts/check_research_brief.py`), with the new repository URL | DONE |
| A4 | Negative SwiGLU result, limitations and deviations D1–D7 present in the paper and the brief | DONE |

## B. Author decisions and declarations

| # | Item | Status |
|---|---|---|
| B1 | Per-author contribution statements, written by each author | BLOCKED |
| B2 | Both authors approve the final version, consent to be listed, and accept responsibility for the content (IndiaRxiv requires consent from every listed author) | BLOCKED |
| B3 | Competing-interests statement | BLOCKED |
| B4 | Funding statement | BLOCKED |
| B5 | Corresponding author: name and e-mail. Optional: ORCID iDs and affiliations. | BLOCKED |
| B6 | AI statement: confirm the draft §2.1; confirm which models and versions were used; state what the authors checked themselves | BLOCKED |
| B7 | Who conceived the research questions and approved the analysis plan, and which author gave the recorded approvals (the ledger says only "the researcher") | BLOCKED |

## C. Licences

| # | Item | Status |
|---|---|---|
| C1 | Code under MIT (`LICENSE.md`) | DONE; keep unless the authors decide otherwise |
| C2 | Licence for the paper, briefs, figures and tables (recommended: CC BY 4.0) | BLOCKED |
| C3 | Licence for the experimental outputs (CC BY 4.0, CC BY-SA 4.0 or CC0), after the provenance check in the licence matrix §3 | BLOCKED |
| C4 | WikiText-103 not redistributed: no `data/` files tracked; no token ids or text in the arrays | DONE (verified for `d746d69`) |
| C5 | Record the chosen licences in `LICENSE.md` (scope section), on the paper and brief title pages, and in `CITATION.cff` (`repository-code`) | TODO after C2–C3 |

## D. Manuscript and documents

| # | Item | Status |
|---|---|---|
| D1 | Replace §13 with the concise Declarations (`FINAL_AUTHOR_DECLARATIONS.md` §2), filled with the B items | TODO after B1–B7 |
| D2 | Update the outdated artifact statements: paper §10.1 item 23 and line 1606, `paper/industry_research_brief.md` line 141 (per-token outputs are now public) | TODO; wording depends on C3 and the Zenodo DOI |
| D3 | Remove the "Open placeholders" bullet from the paper's status box once nothing is open | TODO |
| D4 | Add the repository URL and the Zenodo DOI to the paper, under data and code availability | TODO after F3 |
| D5 | Fill `[FULL_PAPER_LINK_TO_BE_ADDED]` in the brief, which appears 3 times | BLOCKED (link not supplied) |
| D6 | README: contact placeholder; repository name; licence section matching C2–C3 | TODO |
| D7 | Rerun both validators, rebuild `paper/MOA_Research_Paper.pdf` and the brief PDF, and record the changes in Appendix H | TODO after D1–D6 |
| D8 | If posting to IndiaRxiv: confirm whether the 12-point, single-spaced APA format applies, and prepare that variant if so | CHECK |

## E. Repository housekeeping

| # | Item | Status |
|---|---|---|
| E1 | Repository renamed to `Mixture-of-Activation`; public; `master` at `d746d69` | DONE (checked 2026-12-12) |
| E2 | Point the local remote at the new name: `git remote set-url origin https://github.com/groot-code24/Mixture-of-Activation.git`. GitHub redirects the old URL meanwhile. | TODO (author's git config) |
| E3 | Commit the local changes: brief revision, reports, scripts. Show the file list and get approval first. | BLOCKED (approval) |
| E4 | Public history contains the committer's e-mail. This matters only for double-blind review. | Author awareness |
| E5 | Tag a release, for example `v1.0-preprint`, at the commit to be archived | TODO after D7 and E3 |

## F. Zenodo

| # | Item | Status |
|---|---|---|
| F1 | Choose the record structure: Software (code, MIT) plus Dataset (outputs, licence C3), or one Software record with mixed licences | BLOCKED |
| F2 | Upload method: the GitHub release integration (one ZIP), or a `git archive` ZIP. The repository has 5,302 files against a 100-file limit per record. | TODO |
| F3 | Metadata: creators (family and given names, optional ORCID and affiliation), title, description, resource type, licence(s), publication date, related identifiers (the GitHub URL; the preprint, once posted) | TODO after B5 and C2–C3 |
| F4 | Reserve the DOI before publishing if it is to appear in the PDFs, then rebuild | TODO |
| F5 | Remember that files can be changed only for 45 days after publishing; later changes need a new version | CHECK |

## G. Preprint servers

| # | Item | Status |
|---|---|---|
| G1 | Choose the server(s) and their order. IndiaRxiv requires "not previously posted"; Zenodo invalidates its DOI for content that already has an external DOI. | BLOCKED |
| G2 | IndiaRxiv: confirm eligibility ("written by Indian researchers"); use the new host https://indiarxiv.org/index.php/ops; ask which licence applies (CC BY 4.0 or CC BY-NC-SA 4.0, since its pages disagree) | BLOCKED / CHECK |
| G3 | TechRxiv: read the current guidelines in a browser, which could not be retrieved automatically. In particular, check its policy on AI-generated content and on prior posting before submitting. | CHECK |
| G4 | Put the AI disclosure in an Acknowledgments-style section (IEEE rule), naming the system, the sections and the level of use; keep it complete | TODO after B6 |
| G5 | Only an author submits (TechRxiv, per search excerpt; good practice everywhere) | CHECK |

## H. Release-day final check

| # | Item | Status |
|---|---|---|
| H1 | No `[...]` placeholders left in the paper, brief, README or CITATION | TODO |
| H2 | PDFs open; fonts embedded; links resolve, including the new repository URL and the DOI | TODO |
| H3 | No dataset files, tokeniser or checkpoints in any uploaded archive | TODO |
| H4 | The status line still says preprint and not peer reviewed; the simulated review is labelled as internal | TODO |
| H5 | Frozen files unchanged (A1 hashes) | TODO |
