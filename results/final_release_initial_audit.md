# Final-release initial audit (Part 2 of the 2026-12-11 master prompt)

- **Date:** 2026-12-11, about 03:45 IST. Read-only, except for this file.
- **Scope:** repository state before Phases 6–9, the manuscript completion and the external research audit.
- **Method:** git inspection; frozen-hash check; full read of the manuscript's structure, placeholders, references,
  figure and table references and limitations; spot-check of the manuscript's numbers against their source files;
  existing scripts, environment files and tracked or untracked outputs; a scan of tracked files for secrets and
  machine-specific data; the full test suite.

## 1. Git state

- **Branch:** `master`. **HEAD:** `be46859`.
- **Recent commits, verified present with the expected contents:**
  - `b17c685`: D7 test comparison. Ledger L23, `REPLICATION_RESULTS.md`, `rep_losses_devtest.csv` with its manifest,
    and the console log. Five files.
  - `be46859`: status report `docs/STATUS_2026-12-10.md`. One file.
  - Earlier: `ec896c5` (D7 dev, L22), `97a1ac4` (evaluator), `bf69642` (literature review), `77f99d9` (D7 training
    records, L21), `57d4c0f` (D7 protocol).
- **Frozen hashes (unchanged):**
  - `prereg/analysis_plan.md` `317bdbd9c1eb1617…`;
  - `prereg/FROZEN.json` `b4769be324bcce67…`;
  - `prereg/deviations.md` `1533c2f812b938d9…` (D1–D7).
- **Tracked tree:** clean.
- **Untracked:**
  - `paper/manuscript.md`: draft v0.2, never committed;
  - this file;
  - per-run Q-A outputs under `results/qa/moa_s{1,2,3}/`;
  - archives under `results/qa_archive/`;
  - the array directories of Q-B and D7;
  - the D1 mask `.npy`.

  The large arrays and checkpoints are excluded by policy. See §8, item I3, for the small files among them.

## 2. Completed phases

| Phase | Status | Evidence |
|---|---|---|
| Training (moa_s1–s3; Q-B arms; D7 swiglu_s2/s3) | ✅ | ledger L1–L3, L14, L21; postflight records |
| Q-A test (Gate B), aggregation, statistical audit, D1 | ✅ | `results/final_test_statistical_audit.md`, `final_D1_sensitivity_report.md` |
| Q-B evaluation; P1 framing | ✅ | `results/final_QB_execution_report.md`, L15–L16 |
| Independent scientific audit (Phase 2) | ✅ | `results/final_independent_scientific_audit.md` |
| Optional-experiments decision (Phase 3) | ✅ | `results/optional_experiments_decision_memo.md` |
| Literature review (Phase 4) | ✅ | `research/` (`bf69642`) |
| D7 SwiGLU replication | ✅ | `results/qb_swiglu_rep/REPLICATION_RESULTS.md` |
| Manuscript (Phase 5) | 🟡 v0.2 drafted; not committed; see §5 | `paper/manuscript.md` |
| Phase 6 figures and tables | ⬜ | `paper/figures`, `paper/tables` and `paper/scripts` do not exist |
| Phase 7 reproducibility package | ⬜ | `reproducibility/` does not exist |
| Phase 8 simulated review | ⬜ | — |
| Phase 9 completion report | ⬜ | — |
| External research audit | ⬜ | `research_audit/` does not exist |

## 3. Missing deliverables

1. Nine figures and nine tables, with their generating scripts, a source inventory and a validation report.
2. The reproducibility package: README, checklist, environment file, artifact inventory and the line-ending note.
3. The simulated three-reviewer report, a consolidated report, a revision checklist, responses and unresolved
   concerns.
4. The final completion report.
5. The external research audit, with its independent verification checklist.
6. The final repository integrity report and cross-document consistency check.

## 4. Existing code relevant to Phase 6

- `scripts/make_figures.py` (`08b875d`) has **never been run**: status item 21. It is not the Phase 6 deliverable.
  - It produces 3 figures into `results/qa/aggregate_<split>/`, not 9 figures into `paper/figures/`.
  - It reads the per-run `summary.csv` files, which are untracked.
  - Its intervention-hierarchy figure gives E2 a point estimate that is the mean of the per-seed means, and an
    interval that is the envelope (min of `ci_low`, max of `ci_high`) of the per-permutation-seed intervals. That is
    not the D2 estimand: D2 averages the permutation seeds per token before inference. The envelope is not a 95%
    interval of any defined quantity.
  - **Decision:** do not reuse it for the paper figures. New scripts go in `paper/scripts/` and read the tracked
    aggregate outputs. `make_figures.py` stays unedited as history.
- **Tracked inputs for the figures and tables:**
  - `results/qa/aggregate_test/`: primary, secondary, exploratory_qa/all, e2_seed_realizations, e5, routing, d1;
  - `results/phase6_stage3/out/`;
  - `results/qb/pilot_losses.csv`;
  - `results/qb_swiglu_rep/rep_losses_devtest.csv`;
  - `prereg/FROZEN.json`;
  - `results/runs/*/manifest.json`;
  - the resolved configs.

  All nine planned figures and nine planned tables appear supportable from these files. Figures 1 and 2 are
  schematics, not data plots.

## 5. Manuscript (`paper/manuscript.md`, v0.2, about 9,100 words)

**Structure.**
- It covers all 20 required elements: title through appendices A–D.
- Q-B and D7 are §12.1 and §12.2.
- Related work is a summary that points to `research/`.

**Placeholders.**
- No `[PENDING]`, TODO, FIXME, TBD or `??` remains.
- Three forward references remain, to be resolved in Phases 6–7:
  - Figure 1 (§4) and Figure 9 (§11.5) point to Phase 6;
  - Appendix D says "Phase 7 adds a full table";
  - §18 points to `reproducibility/`, which does not exist yet.
- Figures 2–8 are never referenced, and no figure files exist.

**Tables.** Tables 1–7 are present and numbered in sequence. Phase 6 plans nine tables. Tables 1–7 are not yet
generated by script; their values are transcribed.

**References.** 45 entries.
- 43 match the verified matrix `research/related_work_matrix.csv`.
- 2 are marked † and are unverified: Su et al. (RoFormer) and Zhang & Sennrich (RMSNorm). They are standard, but they
  must be checked against a primary record before release, or kept marked as unverified.

**Numbers spot-checked against their sources (all match):**
- PE-A means and CIs, `primary.json`;
- raw p 9.999e-5 = 1/10,001 and Holm p 2.9997e-4 = 3/10,001;
- S1 0.01614, `secondary.csv`;
- D1 22,102 targets (6.87%), `d1_summary.json`;
- Table 6, `rep_losses_devtest.csv`.

A complete, script-based check is part of Phase 6.

**Issues found:**

| # | Location | Issue | Proposed resolution |
|---|---|---|---|
| M1 | Abstract l.29, Table 1, §10.2 | p-value wording; see §6, item S1 | needs your decision |
| M2 | §11.4, l.525 | "Wald tests have p = 0 to machine precision" states an exact zero | "p below double-precision resolution (computed as 0)" |
| M3 | Appendix C, PE-A row | "independently reproduced": the Phase 2 audit recomputed the statistics from the stored arrays; it did not re-run the experiment | "independently recomputed from the stored per-token arrays" |
| M4 | Appendix C, "No training-time benefit" row | still says "Q-B is single-seed", which predates D7 | "Q-B is single-seed except the post hoc SwiGLU replication" |
| M5 | §14 / §15 | missing limitations: the dataset licence status; no independent re-execution of training, data preparation or intervention generation; the two unverified references; the `contamination.py` test-id read (only partly covered in §15) | add them |
| M6 | §18 | "three independent verification scripts": these recompute statistics only; §18 must say what has not been re-executed | rewrite once Phase 7 exists |
| M7 | Appendix C | cites `results/qa/moa_s*/test/summary.csv` and `native_nll.npy`, and `data/processed/wikitext103/manifest.json`. All are untracked (the last is gitignored), so a reader of the repository cannot open them | see §8, item I3 |
| M8 | Versioning | v0.1 was revised in place into v0.2 while untracked, so no copy of v0.1 exists in the repository. v0.1 differed only in the `[PENDING]` markers and the D7 text. Disclosed here; not recoverable from git | commit v0.2 before any further change; see §9 |

## 6. Potential scientific inconsistencies

**S1. The p-value wording conflicts between the new master prompt and the recorded values.**
- The prompt asks for the PE-A permutation p-value floor to be reported as "p < 1e-4".
- The sign-flip test used 10,000 flips. Its floor is (0 + 1) / 10,001 = 9.999e-5, so **"raw p < 1e-4" is true**.
- The preregistered decision rule uses the **Holm-adjusted** p. That is 3/10,001 = 3.0e-4, which is **not** below
  1e-4.
- So "p < 1e-4" applied to Holm p, or used without saying which p, would be false.
- This was decision R2 (status report §6). It is still open, and the draft already uses "raw 1/10,001; Holm 3/10,001".
- **Proposed wording:** "raw p = 1/10,001 < 1e-4 (the resolution floor of 10,000 sign flips); Holm-adjusted p =
  3/10,001 ≈ 3.0e-4". No p is stated as exactly 0.

**S2.** The status report and the manuscript agree on every D7 and Q-B value checked. No other inconsistency was
found in this pass. The full cross-document check is part of Part 9.

## 7. Validation state

- **Test suite:** see §10.
- **Existing validation scripts:**
  - `results/final_audit/phase2_independent_checks.py`;
  - `results/phase6_stage2/stage2_verify.py` and `stage2_compare.py`;
  - `results/phase6_stage3/stage3_d1_verify.py`;
  - `scripts/compare_rerun_determinism.py`;
  - `scripts/validate_qa_pipeline.py`.

  **Do not run** `validate_qa_pipeline.py pipeline`: it rewrites the tracked `drive_refusal.json`.
- **Known open findings carried forward** (status report §5): items 21 (figures never generated), 28 (licence), 29
  (the † references) and the line-ending note (item 9).

## 8. Integrity and privacy findings

**I1. Secrets.** No credentials, API keys or tokens in the tracked files. The pattern matches were bootstrap `seed_token`
arguments.

**I2. Machine-specific paths.** 25 tracked files contain the absolute path `D:\cfamoa`. Most are historical provenance
records, which must not be edited. Four verification scripts in `results/phase6_stage2/` and `results/phase6_stage3/`
hard-code it, so they will not run in another checkout as they are. The reproducibility package must document this
rather than edit them. No user-profile path or name appears in the tracked files.

**I3. Small untracked files cited as evidence.** The manuscript cites these, but they are untracked:
- `results/qa/moa_s{1,2,3}/{dev,test}/{summary.csv, manifest.json, log.txt}`, 18 files, about 350 KB. They are not
  arrays. The test `manifest.json` files are the provenance records of the confirmatory runs.
- `data/processed/wikitext103/manifest.json`, which is gitignored with `/data/`. It holds the HF revision and the raw
  and processed file hashes. Its essential fields are already in the tracked `prereg/FROZEN.json`.

  Committing the 18 small files would make the confirmatory provenance inspectable. Arrays, checkpoints and
  `native_gates_fp16.pt` stay excluded. This needs your decision; see §9.

**I4. Git author metadata.** The commits carry the account's real email address. This matters only if the repository
is ever pushed or shared, which is not authorised. Before any external release, decide whether to share an export
without history, or with rewritten author metadata. That is a release decision; nothing is changed now.

**I5. Dataset licence.** Still unverified (status item 28). The data are `Salesforce/wikitext`, `wikitext-103-raw-v1`,
revision `b08601e0…`. Phase 7 will check the dataset card at that revision. The package will not redistribute data in
any case; it gives acquisition instructions only.

## 9. Recommended execution order and decisions needed

**Order** (as Part 12 of the prompt):
1. Manuscript: fix M2–M6, and M1 after your decision on S1. Save as v0.3.
2. Phase 6.
3. Phase 7.
4. Phase 8.
5. Revisions.
6. Phase 9.
7. External audit.
8. Cross-document audit.
9. Readiness assessment.

**Output paths, following the existing conventions and the earlier master prompt:**
- `paper/figures/`, `paper/tables/`, `paper/scripts/`;
- `reproducibility/`;
- `paper/external_review_simulation.md` plus `paper/review/` for the consolidated review, checklist and responses;
- `results/final_research_completion_report.md`, beside the other `results/final_*` reports;
- `research_audit/FINAL_EXTERNAL_RESEARCH_AUDIT.md`.

**Decisions needed:**
- **D-a: p-value wording (S1, open item R2).**
- **D-b: manuscript versioning.** Commit v0.2 now as the baseline, so that later versions (v0.3 and on) are kept in
  git history; or keep each version as a separate file.
- **D-c: small untracked evidence files (I3).** Commit the 18 per-run summary, manifest and log files, or leave them
  untracked and document them as available on request.

## 10. Test suite

`pytest -q` at `be46859`, tracked tree clean: **101 passed in 160.52s (0:02:40)**, exit 0. **Status of Part 2: PASS.** No
validation failure; three decisions are open (§9).

## 11. Researcher decisions (2026-12-11)

- **D-a (S1, closes R2):** report both values: "raw p = 1/10,001 < 1e-4 (the resolution floor of 10,000 sign flips);
  Holm-adjusted p = 3/10,001 ≈ 3.0e-4". No p-value is stated as exactly 0.
- **D-b (M8):** commit manuscript v0.2 unchanged as the baseline; later versions are committed to the same file so
  that git history keeps each version.
- **D-c (I3):** commit the 18 per-run `summary.csv`, `manifest.json` and `log.txt` files of `results/qa/moa_s{1,2,3}/
  {dev,test}/`. Checked before staging: no personal data, no absolute paths, not gitignored. The three test manifests
  record HEAD `11ba4c7`, dirty False. Arrays, `.pt` files and archives stay excluded.
