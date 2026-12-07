# Pre-test freeze record: Q-A evaluation on the test split

Prepared 2026-12-08, at the end of Phase 4. **Status: awaiting Gate B. Nothing in this file has been executed on
test.**

- No test file was opened or hashed to prepare this record.
- The test hashes below are copied from `prereg/FROZEN.json`. The driver re-checks them itself at launch
  (`require_frozen`).
- The basis is `results/final_dev_validation_report.md`.

## 1. Frozen inputs

### Preregistration

| Item | SHA-256 |
|---|---|
| `prereg/analysis_plan.md` | `317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41` (= FROZEN.json) |
| `prereg/FROZEN.json` | `b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b` (frozen_at 2026-12-05T08:01:28+0530) |

### Data

The data revision is `b08601e04326c79dfdd32d625aee71d232d685c3`.

| Item | SHA-256 |
|---|---|
| Tokenizer `bpe8192.json` | `fa6dbdb3942df57486f41eb64b2d2f6ecfa29d21029fa9723f5c0d8b93bf6a00` |
| Data `manifest.json` | `b24d6237afe21cb47393860562b3feb50c3b2bf35127501ab4425b8bc34e6ac6` |
| `calibration.u16` (2,476,069 tokens) | `323ba9d82a0c822e15619261786ae40666d53c3f1c3186c3c7898f79cbeac58c` |
| `dev.u16` (281,390 tokens) | `714a492c352bc78bd493d1709ba0a500046824ac4394eacedd41ba682af61fca` |
| `test.u16` (321,623 tokens, 60 articles) | `7bcb996a3a18c795dd9c020e4461c415a3f338adde259b458360aeed63fbb358` (from FROZEN.json; not re-hashed here) |

### Checkpoints and fits

The test driver **reuses** these fit artifacts. `run_qa.fit_stage` loads an existing `fit.pt` after the C2 check
that it was made from this checkpoint. Nothing is refitted, and λ is not re-chosen. λ was selected on dev:
1.0 for all seeds, from {1, 10, 100, 1000}.

| Run | Seed | `results/runs/<run>/final.pt` | `results/qa/<run>/fit/fit.pt` | λ |
|---|---|---|---|---|
| moa_s1 | 1 | `40cb6c46abc627a40253547de7cbc34c7660256569ba015b93611a2c2505537c` | `836c7df06f4e3dd4c1c1b3743991abeccf5449942ba52d0f89f7bfd5840dc02a` | 1.0 |
| moa_s2 | 2 | `f7c93c04cf1e08b29a6efa198df9d2e87c5c38c5d85819b9506a3d44765687bd` | `220a0a5ed9db8adacf094ea8de982939414664c941e69b5ac4be821bb04d12d5` | 1.0 |
| moa_s3 | 3 | `b3567ef7d6d4802cca5d6ddfe31ae7d46cbb07f7a42eae2ae8d7f9d6aabdc305` | `b39f3ad44c3af00c04daf7576324939ae0422c3b1ec93eb6449493932aa728db` | 1.0 |

The moa_s2 `fit.pt` is from the clean re-run of 2026-12-07/08. The archived dirty-flag copy is never used.

### Code

The dev evaluation ran at commit **`0bf9fd0ae8e3044f5bd611c8edcaf097a7ad9cd3`**. Test-time code must be
byte-identical to it. Executed files and their SHA-256 at `0bf9fd0`:

| File | SHA-256 |
|---|---|
| `scripts/run_qa.py` | `d00da60577081d1d3baf58b7e3611502ff160044912785dee781a72a40ba9a94` |
| `scripts/aggregate_qa.py` | `ea5dc5313c05be5e8a45cd275ee375cba29c1903e6a3723a6a60e8b65f60391f` |
| `scripts/analyze_e5.py` | `11e9f5b2a63d6c0ab74ed97d1b654d428a5087bed28336a272702da4d97e34cf` |
| `scripts/exploratory_bh.py` | `8f72d7991402065a725e0f9898c838d9acfe4ace0c17ca29fa93753c1a92fbc7` |
| `scripts/describe_routing.py` | `cd0ed6a5f1c0beca5bfd38c401868609b9e0ec39c066821c09021ffc1fda0593` |
| `scripts/contamination.py` | `8befa33f278904feccb5bcbbfb0d4a98c69bce9a1d60cf3b37c0d77ae1ebecf9` |
| `src/moa_causal/evaluation/qa_conditions.py` | `2dc69f5e5c628ba87dbddd5ad7055d94baef982da30725d097a3ce22556781f7` |
| `src/moa_causal/statistics/inference.py` | `12744541952f9ab57617c04ec2859bbcd970900787a914ae0d39111a5355549a` |

The whole `src/` tree at `0bf9fd0` is git tree `9d7a294da9b38a2fafba2ab082ca5da6d40dee55`.

Environment: Python 3.10.11, torch 2.11.0+cpu, numpy 2.2.6. The machine has 4 cores and 8 threads. Drivers use
`--threads 4`; determinism was verified at that setting.

## 2. Pre-launch checks (all must pass; otherwise stop)

```bash
cd /d/cfamoa
# (1) executed code and plan unchanged since the validated commit
git diff --quiet 0bf9fd0 HEAD -- src scripts/run_qa.py scripts/aggregate_qa.py scripts/analyze_e5.py \
    scripts/exploratory_bh.py scripts/describe_routing.py scripts/contamination.py prereg && echo CODE_OK
sha256sum prereg/analysis_plan.md   # 317bdbd9...3679d41
# (2) tracked tree clean (the driver records git dirty state; aggregate_qa refuses dirty runs)
test -z "$(git status --porcelain --untracked-files=no)" && echo TREE_CLEAN
# (3) checkpoints and fits as frozen above
sha256sum results/runs/moa_s{1,2,3}/final.pt results/qa/moa_s{1,2,3}/fit/fit.pt
# (4) no test output exists yet
ls -d results/qa/moa_s*/test 2>/dev/null | wc -l   # must be 0
```

While a test driver is running, nothing may modify a tracked file. That includes
`validate_qa_pipeline.py pipeline`, which rewrites `results/qa_validation/drive_refusal.json`.

## 3. Exact test commands (to be run only after explicit Gate B authorisation)

`validate_qa_pipeline.py drive` cannot be used, because its audit hook blocks every `test.*` file by design.
The driver is therefore called directly, with checkpoint hashes recorded before and after each run. Runs are
sequential, one seed at a time, using the default C1 schedule (no `--stages`, `--limit` or `--smoke`).

```bash
cd /d/cfamoa
for s in 1 2 3; do
  test ! -e results/phase5_drive_moa_s${s}_test.log || { echo "log exists s$s"; exit 1; }
  sha256sum results/runs/moa_s$s/final.pt results/qa/moa_s$s/fit/fit.pt > results/phase5_hashes_before_moa_s${s}.txt
  echo "start moa_s$s $(date '+%F %T')" >> results/phase5_test_queue.log
  .venv/Scripts/python.exe scripts/run_qa.py --run moa_s$s --split test --threads 4 \
      > results/phase5_drive_moa_s${s}_test.log 2>&1
  echo "end moa_s$s rc=$? $(date '+%F %T')" >> results/phase5_test_queue.log
  sha256sum results/runs/moa_s$s/final.pt results/qa/moa_s$s/fit/fit.pt > results/phase5_hashes_after_moa_s${s}.txt
done
```

If a run crashes, resume it with the identical command. The driver skips completed condition files and refuses
mismatched provenance (`check_resume`). Never delete outputs.

Analysis commands, after all three test drivers finish with rc = 0:

```bash
.venv/Scripts/python.exe scripts/aggregate_qa.py --runs moa_s1 moa_s2 moa_s3 --split test
.venv/Scripts/python.exe scripts/analyze_e5.py --runs moa_s1 moa_s2 moa_s3 --split test   # E5 + D1 (real mask: train scan)
.venv/Scripts/python.exe scripts/exploratory_bh.py --split test                           # global exploratory BH family (C5)
.venv/Scripts/python.exe scripts/describe_routing.py --runs moa_s1 moa_s2 moa_s3 --split test
```

## 4. Expected outputs (for post-run verification)

| Run | Output dir | Windows | Conditions | Dose |
|---|---|---|---|---|
| moa_s1 | `results/qa/moa_s1/test` | 1,256 | 296 (all + single + dose) | 192 rows on the first 128 windows |
| moa_s2 | `results/qa/moa_s2/test` | 1,256 | 104 (all + single) | none |
| moa_s3 | `results/qa/moa_s3/test` | 1,256 | 104 (all + single) | none |

- **Window count.** 1,256 = ⌊(321,623 − 1) / 256⌋, the rule `all_windows` applies on other splits:
  - dev: ⌊281,389 / 256⌋ = 1,099;
  - calibration: 9,672 windows = 2,476,032 tokens, as recorded in the fit artifacts.
- **Scored tokens.** 1,256 × 256 = 321,536 per run. The driver's own count governs.
- **Families:**
  - PE-A: Holm across the 3 seeds, frozen decision rule;
  - S1–S3: Holm per seed, with S3 = the average over 5 permutation seeds;
  - exploratory: 76 tests per seed + 192 dose = 420 Q-A tests, plus the E5 tests, in **one** global BH family.

## 5. Post-run checks

1. Run all three seeds before any statistic is looked at.
2. Confirm that each run has:
   - `rc = 0`;
   - checkpoint and fit hashes identical before and after, and equal to §1;
   - a manifest with git `dirty: False`, a single prov_id, the expected condition count, and n_windows = 1,256.
3. No change of method, threshold, family or decision rule after test outputs exist. Any proposed change goes
   through Gate C and is reported as a deviation.

## 6. Known items carried into the test phase

- **N1:** the moa_s3 layer-2 per-layer E1d fit did not improve on the calibration probe (+4.8e-6 nats). It affects
  only exploratory E4 E1d rows; report it as a diagnostic.
- **E1d convergence is not demonstrable** from the saved artifacts. A bias, if any, would be upward on PE-A.
- **D1 disclosure:** `contamination.py` reads test token ids for 13-gram overlap only.
- **Not implemented:** OOD and H (N2). Throughput (N3) is still pending.

**Authorisation required:** the test runs in §3 start only after the researcher's explicit Gate B approval.
