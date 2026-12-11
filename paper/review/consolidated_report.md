# Consolidated report on the simulated review (Phase 8)

> **Simulated, internal review, not external peer review.** The three reviews in `simulated_reviews.md` were written
> by the AI assistant that helped carry out the study, so they are not independent of it (see §5). This report
> merges them and classifies every concern. It does not change any experimental result.

Reviewed: manuscript draft v0.3.1 and the repository at commit `d3c44df`, on 2026-12-11.

## 1. Recommendations

| Reviewer | Focus | Recommendation |
|---|---|---|
| 1 | Machine-learning methodology | Potentially suitable for workshop submission after revision |
| 2 | Statistics and causal inference | Minor revision |
| 3 | Reproducibility and empirical rigour | Major revision |

**Consolidated recommendation: major revision.** The realistic target after revision is a workshop. A main-venue
paper would need new experiments: at least one larger scale, per-layer and fitted lexical tables, and more training
seeds for the comparison arms.

The reviewers agree that:
- the confirmatory result (PE-A Supported) is statistically secure;
- the separation of inference-time dependence from training-time benefit is careful.

None of the concerns threatens the PE-A verdict. They concern four things:
- how far the secondary findings generalise or can be interpreted;
- what the reported uncertainty covers;
- statements that go further than the evidence;
- disclosure, licensing and the availability of artifacts.

## 2. Cross-cutting themes

1. **What the secondary findings show is narrower than the text suggests** (R1-M2, R1-M3, R1-M4, R1-M5, R2-M6,
   R2-m7).
   - **Gain.** Fixing the gain is exactly a per-token rescaling of the FFN output (R1-M4).
   - **Lexical share.** It is dominated by layer 0, where it is close to structural (R1-M2). It is also a lower
     bound, because the token table is a smoothed mean and λ sits at the edge of its grid (R1-M5, R2-M6).
   - **Composition.** The dictionary is redundant, so the low cost of fixing the composition may reflect the
     dictionary rather than activation selection in general (R1-M3).
   - **S3.** It measures non-lexical dependence, not necessarily contextual dependence (R2-m7).

   None of these changes a number. Each changes how a number should be described.

2. **The uncertainty covers less than a reader might assume** (R2-M1, R2-M2, R2-M5).
   - The intervals are conditional on each trained model and on the fitted replacements.
   - The across-seed spread is about ten times the within-seed interval half-width.
   - The test windows are nested in only 60 articles.

3. **Statements that go further than the evidence** (R3-M4, R3-M5, R2-m4, R1-m1, and the "unsupported claims" lists).
   - §19 says every statistic was independently recomputed, and that the hashes of all per-token arrays are recorded.
     Neither holds without exceptions.
   - "Independent" is not qualified as "written by the authors".
   - The convergence sentence implies an upper bound the audit does not provide.
   - Two general sentences in §17 claim more than one architecture at one scale can support.
   - "MoA-Causal" remains in the title.

4. **Disclosure, licensing and artifacts** (R3-M1, R3-M3, R3-M6, R3-M7).
   - One undisclosed contact with the test split: the article-header rule.
   - No AI-assistance statement.
   - No software licence.
   - An unresolved dataset licence.
   - The key artifacts (checkpoints and per-token outputs) are not available to outside readers.

5. **The paper's central point could be stated more strongly with data it already has** (R1-M6). In seed 1, removing
   MoA's adaptivity after training costs 0.168 nats, while training a static mixture from scratch costs only 0.040
   nats relative to MoA. This is single-seed and descriptive.

## 3. Where the reviewers differ

- **S2 (gain versus composition).** Reviewer 2 treats S2 as statistically secure, which it is: the window intervals
  are narrow and all nine secondary tests have Holm-adjusted p = 3/10,001. Reviewer 1 argues that its
  *interpretation* is narrow (R1-M3, R1-M4). Both views hold. The revision should keep the statistic and narrow the
  wording.
- **Severity.** Reviewer 2's "minor revision" reflects the statistics alone. Reviewer 3's "major revision" rests on
  disclosure, licence and artifact issues that must be fixed before any submission, whatever its venue.

## 4. Classification of every concern

Classes:
- **A**: text revision only. No new data or analysis; can go into manuscript v0.4.
- **B**: post hoc analysis of stored test outputs. No new model evaluation, but it is a new analysis touching the
  test split, so it needs the researcher's explicit approval.
- **C**: needs a new experiment (training or new evaluations). Future work unless explicitly authorised.
- **D**: needs a decision by the researcher: licence, disclosure wording, deviation-log entries, deposit or
  publication.
- **N**: no change, with the reason given in `response_to_reviewers.md`.

| ID | Short description | Class |
|---|---|---|
| R1-M1 | scale and training regime | A (sharper limitation) + C |
| R1-M2 | layer-0 lexicality is near-structural | A + C (per-layer token table) |
| R1-M3 | redundant activation dictionary | A + C (similarity analysis; other dictionaries) |
| R1-M4 | E3-gain = per-token output rescaling | A |
| R1-M5 | replacements of unequal quality (S1 bound; S2 non-comparable) | A + C (fitted replacements) |
| R1-M6 | significance given P1; dependence-without-benefit argument | A |
| R1-m1 | "MoA-Causal" in title | A |
| R1-m2 | token-matched, not FLOP-matched | A |
| R1-m3 | summarise R1–R7; v3 not checked | A |
| R1-m4 | E3-swap interpretation | A |
| R1-m5 | relate gain to GLU gating (no new references) | A |
| R1-m6 | "what carries that dependence" | A |
| R2-M1 | intervals conditional on each model; seed spread | A + D (optional post hoc seed-level t-interval from published means) |
| R2-M2 | windows nested in 60 articles | A (limitation) or B (article-cluster bootstrap) |
| R2-M3 | verdict rule uses the point estimate | A |
| R2-M4 | SESOI borrowed from a different quantity | A |
| R2-M5 | calibration-fitting uncertainty not propagated | A |
| R2-M6 | λ at grid edge | A + C |
| R2-m1 | Holm across seeds vs intersection–union | A |
| R2-m2 | p-value floor and BH ties | A |
| R2-m3 | BH under dependence; BY recount | B (optional) |
| R2-m4 | convergence sentence | A |
| R2-m5 | H-A2 has no threshold | A |
| R2-m6 | D1 mask is conservative (full train) | A |
| R2-m7 | S3 is non-lexical, not necessarily contextual | A |
| R2-m8 | d_z depends on window length | A |
| R3-M1 | artifacts not available | D (deposit is publication; licence) |
| R3-M2 | no re-execution; fresh-clone results missing from §19 | A + C |
| R3-M3 | undisclosed test-line reference; Phase 7 byte-hashing | A + D (deviation-log entry) |
| R3-M4 | two §19 overstatements | A |
| R3-M5 | "independent" = code by the authors | A |
| R3-M6 | no software licence; dataset licence | D |
| R3-M7 | no AI-assistance statement | D (wording) + A |
| R3-m1 | quoted hashes are CRLF forms | A |
| R3-m2 | deviation-log hash at submission | A |
| R3-m3 | destructive validation mode | A |
| R3-m4 | compute time for re-execution | A |
| R3-m5 | cross-platform bit-identity untested | A |
| R3-m6 | hard-coded paths | N (documented in `reproducibility/`; §19 already lists them) |
| R3-m7 | moved archive checksum paths | N (relevant only if the archive is released) |
| R3-m8 | commendation | N |

Counts: 41 concerns (19 major, 22 minor).
- 35 involve a text revision (class A).
- 2 offer an optional analysis of stored test outputs (class B).
- 6 point to future experiments (class C).
- 5 need a decision by the researcher (class D).
- 3 need no change (class N).

A concern can carry more than one class, so these counts overlap.

## 5. Limits of this simulated review

- **Not independent.** The reviewer persona had the same information as the authors and helped produce the work. An
  external reviewer may find problems this review cannot see, particularly in related work and novelty.
- **Literature not searched.** The literature check relies on the project's own non-systematic review. No new
  search for prior work on gate dependence was done for this review.
- **No domain specialist.** No reviewer brought specialist knowledge of the source paper's later versions (v3).
- **No real reviewer behaviour.** A real review would probably ask for experiments at larger scale. The simulation
  records that request, but it cannot judge how much weight a programme committee would give it.

Every factual statement in the reviews was checked against the repository at `d3c44df`. Among them:
- the layer-0 maximum in all 30 E4 contrasts;
- λ = 1 in all three dev manifests;
- the full-train source of the D1 mask;
- the 38-of-38 AI co-author trailers;
- the absence of a licence file;
- the seed-level t-intervals, computed from the published Table 1 and Table 6 values only.
