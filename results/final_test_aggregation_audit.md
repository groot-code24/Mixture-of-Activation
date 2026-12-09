# Stage 1 — Frozen test aggregation audit

- **Date:** 2026-12-09.
- **Protocol:** third master prompt, Stage 1.
- **Authorisation:** the researcher replied "yes" on 2026-12-09 to: "Do you authorise running those four
  aggregation commands on the three accepted test runs?"
- **HEAD:** `11ba4c7`.
- **Code identity:** the working-tree analysis code equals `0bf9fd0` (CODE_OK at 17:19:16).
- **Index:** empty.
- **Tracked tree:** the only modification is `results/EXECUTION_LEDGER.md` (ledger entries L4 and L5). The
  aggregation scripts do not record the working-tree state; they verify each run's own provenance
  (`aggregate_qa.py:124`).
- **Status:** **PASSED.** All four commands exited 0, the outputs validated, and the inputs were unchanged.
- **Next:** independent verification of these numbers is Stage 2 (not yet done). Interpretation comes in later
  stages.

## 1. Inputs

- **Runs:**
  - `results/qa/moa_s1/test`, prov `cb6141ab…`;
  - `results/qa/moa_s2/test`, prov `74721fcb…`;
  - `results/qa/moa_s3/test`, prov `945d9b18…`;
  - plus `results/qa/moa_s{1,2,3}/fit/fit.pt`.
- **Archived flagged runs:** not inputs. The code path reads only `results/qa/<run>/test`.
- **Checksums:** SHA-256 of all 1,026 input files was taken before Stage 1 (`results/phase6_stage1_inputs.SHA256SUMS`,
  itself `ac843efb…63ecf8`). `sha256sum -c` after Stage 1 gives **INPUTS_UNCHANGED**.

## 2. Commands executed (freeze record §3, verbatim, sequential)

| # | Command | Start | End | Exit code | stdout+stderr |
|---|---|---|---|---|---|
| 1 | `.venv/Scripts/python.exe scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test` | 17:19:28 | 17:26:12 | 0 | `results/phase6_stage1_aggregate_qa.log` (`5a24ad22…`) |
| 2 | `.venv/Scripts/python.exe scripts/analyze_e5.py --runs moa_s1 moa_s2 moa_s3 --split test` | 17:26:16 | 17:27:57 | 0 | `results/phase6_stage1_analyze_e5.log` (`737dcc9b…`) |
| 3 | `.venv/Scripts/python.exe scripts/exploratory_bh.py --split test` | 17:28:02 | 17:28:03 | 0 | `results/phase6_stage1_exploratory_bh.log` (`2e5256a7…`) |
| 4 | `.venv/Scripts/python.exe scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test` | 17:28:04 | 17:28:17 | 0 | `results/phase6_stage1_describe_routing.log` (`2da17942…`) |

- All times are +0530; the per-command start and end times are in `results/phase6_stage1_*.log.time`.
- No log contains "warn", "error" or "traceback".
- No other job ran concurrently, and `validate_qa_pipeline.py` was not run.

## 3. Outputs (`results/qa/aggregate_test/`, untracked, not staged)

| File | SHA-256 | Written by | Rows / content | Validation |
|---|---|---|---|---|
| `primary.json` | `da02c6e59a1b` | aggregate_qa | PE-A, 3 seeds | 3 per-seed entries; n_windows 1,256; n_tokens 321,536 |
| `secondary.csv` | `cd628f2d05d6` | aggregate_qa | 15 rows | per seed: S1, S2, S3 (Holm family), S1 ratio (CI only), S3 seed-0 sensitivity |
| `exploratory_qa.csv` | `0c9407c99005` | aggregate_qa | 420 | s1: 268 (76 + 192 dose); s2: 76; s3: 76. Equals freeze record §4. |
| `e2_seed_realizations.csv` | `1a04069ff2ff` | aggregate_qa | 120 | descriptive per-permutation-seed rows |
| `analysis_scope.json` | `85f874a4dc54` | aggregate_qa | scope | git `11ba4c7`; prereg `317bdbd9…`; tokenizer `fa6dbdb3…`; runs s1–s3; dose s1 only; n_windows 1,256 × 3; the three prov_ids |
| `e5_categories.csv` | `ad1257670f10` | analyze_e5 | 210 | 70 per seed = 5 interventions × 14 categories |
| `e5_category_counts.json` | `6b41089bbf83` | analyze_e5 | counts | min_tokens 50; none excluded. Frequency quintiles sum to 321,536. Position bins = 1,256 × {16, 48, 192}. |
| `d1_contamination_robustness.csv` | `e11ed6864120` | analyze_e5 | 15 | 5 interventions × 3 seeds. `frac_excluded` = 0.0687, identical across seeds (same test tokens). |
| `exploratory_all.csv` | `35dd2594e693` | exploratory_bh | 630 | Q-A 420 + E5 210 |
| `exploratory_family.json` | `52746f257f35` | exploratory_bh | family summary | n_tests 630; discoveries (global BH, q = 0.05) 551; classification differences against separate families: 0 |
| `routing_descriptives.csv` | `037bf57bcc27` | describe_routing | 24 | 3 seeds × 4 layers × 2 branches |
| `routing_composition.csv` | `52b6a914e80e` | describe_routing | 144 | descriptive |

The table shows the first 12 hex characters of each hash. The full hashes are in §6.

- **File set:** the same as `results/qa/aggregate_dev/`, minus two validation-only dev files
  (`d1_…_STUBBED_MASK_not_a_result.csv` and `exploratory_all_validation.csv`). These are not expected on test.
- **Seed coverage:** PE-A, S1–S3, E1/E2/E3-swap/E4 and E5 cover all three seeds. E3-dose covers moa_s1 only, as
  preregistered (plan §9, C1).

## 4. Headline values as emitted by the frozen scripts

These are **NOT YET INDEPENDENTLY VERIFIED** (Stage 2). The scripts' own verdict labels are reproduced and not
re-interpreted here.

**PE-A (CONFIRMATORY).** ΔNLL(E1d joint-fit constant gates, all layers) against native, in nats/token. The unit of
inference is the window, n = 1,256 per seed. SESOI is 0.005.

| Seed | Mean | 95% CI | p (sign-flip) | p (Holm, 3 seeds) | d_z | Exceeds SESOI | TOST-equivalent |
|---|---|---|---|---|---|---|---|
| moa_s1 | 0.16801 | [0.16527, 0.17071] | 9.999e-5 | 3.0e-4 | 3.36 | yes | no |
| moa_s2 | 0.12877 | [0.12641, 0.13111] | 9.999e-5 | 3.0e-4 | 3.06 | yes | no |
| moa_s3 | 0.12210 | [0.11983, 0.12434] | 9.999e-5 | 3.0e-4 | 2.97 | yes | no |

- The script's verdict is `"SUPPORTED"`, with `strongly_supported: true`.
- p = 9.999e-5 = 1 / (10,000 + 1) is the smallest p-value the sign-flip test can produce. It is a floor, not an
  exact value.

**Secondary S1–S3 (CONFIRMATORY secondary; Holm per seed).** Every Holm-family test has p_Holm = 3.0e-4 and exceeds
the SESOI, in every seed.

| Seed | S1 token-table ΔNLL | S2 gain − comp | S3 token-matched shuffle |
|---|---|---|---|
| moa_s1 | 0.01614 [0.01540, 0.01686] | 0.24728 [0.24296, 0.25165] | 0.02851 [0.02771, 0.02931] |
| moa_s2 | 0.01667 [0.01590, 0.01743] | 0.19271 [0.18896, 0.19646] | 0.02951 [0.02871, 0.03029] |
| moa_s3 | 0.01631 [0.01554, 0.01706] | 0.16576 [0.16230, 0.16923] | 0.02916 [0.02829, 0.02999] |

**Exploratory family (EXPLORATORY, one global BH family at q = 0.05, D4):** 630 tests, 551 discoveries. No
classification differs from the separate-family BH.

**D1 (EXPLORATORY deviation, CIs only):**

- 6.87% of scored target tokens are excluded as train-13-gram-contaminated.
- PE-A on clean tokens: 0.1679 (s1), 0.1283 (s2) and 0.1222 (s3), against 0.1680, 0.1288 and 0.1221 on all
  tokens.
- The full table is in the output file. It will be analysed in Stage 3.

**Routing descriptives (DESCRIPTIVE):** see `routing_descriptives.csv`. Not interpreted here.

## 5. Items to examine in Stage 2 (open questions only, no findings yet)

1. Check the `strongly_supported` flag against its plan definition, and confirm the verdict logic matches plan §6
   exactly.
2. Recompute PE-A and S1–S3 independently from the per-condition `.npz` arrays: window-level means, the bootstrap
   CI, the sign-flip p-value, TOST and Holm.
3. Recompute the global BH from `exploratory_all.csv` p-values.
4. Identify which aggregation the `analyze_e5.py` stdout category table shows, before quoting any of its values.
5. Check the E5 CR1 regressions against plan §7.

## 6. Full output hashes

```
85f874a4dc54218e9d4bb9d9841c66c2792a25e783bfee3cbb3ec26129d77f09  analysis_scope.json
e11ed6864120228fcfddfa0dfb41c3fe01093b127c75e1ab069f3bfa73c8cd6e  d1_contamination_robustness.csv
1a04069ff2ff7ec3b94eed82703a8755380c7b747f73f7ed1664944361e469e6  e2_seed_realizations.csv
ad1257670f100796a106ce16bacf3897ad62245d4d4be3c30012b4611a1d188f  e5_categories.csv
6b41089bbf83b692301755f9eb6508ed1aaac9b10912cf7a08b622f90ee71c75  e5_category_counts.json
35dd2594e693b9327129a8703b62f75bea0b4594671fb1e2249862f84752d914  exploratory_all.csv
52746f257f353650ec453f8a1e117085b12d76d59fcc509b397f4e70097d3b79  exploratory_family.json
0c9407c990057db6edd7fb6c1375036c7d0990668bf023ccbd1bdcc4ad6e5765  exploratory_qa.csv
da02c6e59a1b55fd1ac3ecf985f2ef0e6719c7d86d75f90305a39d39d056412e  primary.json
52b6a914e80eeeca7054287af5f9ec7c8780b5fb57571c59cf46a858605a72d4  routing_composition.csv
037bf57bcc276af2a1b92f013e15cc68492f5b12eac1f47c584b250f048af728  routing_descriptives.csv
cd628f2d05d6e6ee8e226bf12639e2e4db2d9c697306352ae634f8aea813517c  secondary.csv
```
