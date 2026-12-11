# Manuscript v0.4: quality-control report

- **Date:** 2026-12-11.
- **File:** `paper/manuscript.md`, draft v0.4.
- **Baseline:** v0.3.1 at commit `d61f698` (unchanged since; kept in git history under decision D-b).
- **Scope:** the revision planned in `paper/review/revision_checklist.md`, after a **simulated, internal** review
  (not external peer review). Ledger entry L29.

## 1. Checks run

| Check | Command | Result |
|---|---|---|
| Existing manuscript numbers against result files | `python paper/scripts/check_manuscript_numbers.py` | 80/80 PASS |
| Numbers and statements new in v0.4 against their sources | `python paper/scripts/check_v04_additions.py` | 23/23 PASS |
| Figures and tables against sources and manuscript | `python paper/scripts/validate_figures_tables.py` | 284 checks, 0 failed |
| Superseded wording ("MoA-Causal" in the title, "what carries", "context information", "is adapted to", "small fraction", "every reported statistic", "three independent") | `grep` | none left, except the record of the old title in Appendix F |
| The non-preregistered stronger verdict label from `primary.json` | `grep` | absent from the manuscript |
| Frozen files | SHA-256 | `317bdbd9…`, `b4769be3…`, `1533c2f8…`, all unchanged |

## 2. Checklist items

| # | Item | Status in v0.4 |
|---|---|---|
| 1 | Header-rule and Phase 7 hashing disclosure | done (§15 item 19, §16, Appendix A); no `deviations.md` entry, by decision |
| 2 | §19 overstatements | done |
| 3 | "Independent" qualified | done (§1.3, §9, §14.2, §15, §19, Appendix C) |
| 4 | AI-assistance statement | §20 drafted; **the bracketed sentence must be written by the authors** |
| 5 | Software licence; dataset licence | **placeholder in §19**; dataset licence stays disclosed as unresolved (§15 item 23) |
| 6 | Gain identity | done (§5.2, §10.2, §16, §17, §18) |
| 7 | S1 bound; S2 non-optimised replacements | done (§10.2) |
| 8 | Layer-0 qualifier | done (abstract, §10.2, §11.5, §17, §18) |
| 9 | Conditional intervals; across-seed range | done (abstract, Table 1 caption, §10.1) |
| 10 | Unsupported claims | done (§8, §10.1, §10.2, §16, §17, abstract) |
| 11 | Title | done (proposed title applied, by decision) |
| 12–20 | Priority 2 | done |
| 21–28 | Priority 3 | done (21 §12.1; 22 Appendix G; 23 §17; 24 §9; 25 §11; 26 §10.2; 27 §14.1; 28 §9) |
| 29 | Article-cluster bootstrap | not approved; not run; limitation stated (§16, §15 item 27) |
| 30 | Benjamini–Yekutieli recount | not approved; not run; limitation stated (§16) |
| 31 | Seed-level t-intervals | done (§10.1, §13), labelled post hoc, by decision |
| 32 | Artifact deposit | **placeholder in §19**; needs separate authorisation |

## 3. What did not change

No experimental result, interval, p-value or verdict. The only new numbers are the post hoc seed-level t-intervals,
computed from the published seed means, and ratios of existing values (lower bound / SESOI, 30M / 132M). Table T9
gained three rows because §15 gained three limitations; no other figure or table changed.

## 4. Open before any submission

- The bracketed sentence in §20, the software licence and the artifact-availability statement in §19.
- The two † references (§21) are still unverified against publisher records.
- `reproducibility/artifact_inventory.csv` is stale after this commit; it is refreshed in the final cross-document QA.
