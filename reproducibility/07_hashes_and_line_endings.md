# G. Hashes and line endings

## The issue

The study ran on Windows. Many text files (JSON, CSV, Markdown, YAML, queue files, logs) were written with CRLF line
endings, and most SHA-256 values in the audit records were computed on those **CRLF bytes on disk**.

The repository's `.gitattributes` is `* text=auto eol=lf`. Git therefore stores every text file with **LF** line
endings, and a fresh clone checks them out as LF on every platform. The content is the same, but the bytes, and so
the SHA-256, differ for every file that was CRLF on the original disk.

In the original working tree, `git ls-files --eol` reports 247 tracked text files as CRLF, 184 as LF and 9 as mixed;
the other 2,129 tracked files are binary (1,057) or contain no line break at all (1,072, mostly single-line JSON
condition records), so their bytes are the same in a clone.

## Examples (verified in a fresh local clone)

| File | Recorded SHA-256 (original disk) | SHA-256 in a fresh clone |
|---|---|---|
| `prereg/analysis_plan.md` (LF on disk) | `317bdbd9c1eb…` | `317bdbd9c1eb…` (same) |
| `prereg/deviations.md` (LF on disk) | `1533c2f812b9…` | `1533c2f812b9…` (same) |
| `prereg/FROZEN.json` (CRLF on disk) | `b4769be324bc…` | `86d112e2c563…` |
| `configs/train/pilot_qb.queue` (CRLF on disk) | `eabcc70453ae…` | `5218cbc395e6…` |
| `results/qa/aggregate_test/primary.json` (CRLF on disk) | `da02c6e59a1b…` | `959466d49359…` |

The frozen analysis plan, the deviations log and the tokenizer and data-split hashes (binary files) are unaffected.

## How to validate the intended representation

A recorded hash of a CRLF file is reproduced by converting the clone's LF bytes to CRLF before hashing:

```bash
python -c "import hashlib,sys; b=open(sys.argv[1],'rb').read().replace(b'\r\n',b'\n').replace(b'\n',b'\r\n'); print(hashlib.sha256(b).hexdigest())" prereg/FROZEN.json
# b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b
```

`reproducibility/scripts/verify_hashes.py` does this for every entry of a checksum list. It reports, for each
recorded hash, whether it matches the bytes as they are (`MATCH`), the CRLF form (`MATCH-CRLF`) or the LF form
(`MATCH-LF`). It also reports three other cases:
- `CHANGED-LATER`: the file changed after the hash was recorded; the hash matches an earlier committed version, and
  the script names that commit.
- `MIXED-EOL`: the original bytes mixed CRLF and LF, so only the original working tree reproduces the hash (6 logs).
- `MISSING`: the file is not in git. In a fresh clone this is expected for arrays, checkpoints and archives.

```bash
python reproducibility/scripts/verify_hashes.py --frozen --all-tracked --summary
```

Results of that command (2026-12-11):

| Where | MATCH | MATCH-CRLF | CHANGED-LATER | MIXED-EOL | MISSING | SKIPPED | MISMATCH |
|---|---|---|---|---|---|---|---|
| original working tree (all untracked files present) | 1,003 | 0 | 4 | 0 | 0 | 722 | 0 |
| fresh local clone (`git clone`, no data, no untracked files) | 13 | 29 | 4 | 6 | 955 | 722 | 0 |

`SKIPPED` entries are dataset paths, which are never opened, and stored test-split output arrays. Those arrays are
hashed only with `--include-test-outputs`, and their values are never read. In the original working tree, an earlier
run of the script during this phase did hash the 1,008 stored test-output files listed in
`results/phase6_stage1_inputs.SHA256SUMS`: all matched. That run checked bytes only and analysed nothing; the default
was then changed to skip them.

`artifact_inventory.csv` gives, for every tracked file with a recorded hash, the column `recorded_match`
(`committed-LF`, `CRLF`, `on-disk-only` or `earlier-commit <hash>`).

## Consequences for running code from a fresh clone (tested)

| Check | Original tree | Fresh clone | Cause and remedy |
|---|---|---|---|
| `python -m pytest -q` | 101 passed | 100 passed, 1 failed (run with the original environment and `PYTHONPATH` set to the clone's `src/`) (`test_real_qb_queue_resolves_to_moa_s1_settings`) | `src/moa_causal/utils/qb_checks.py` pins the CRLF hash of `configs/train/pilot_qb.queue`. After rewriting that file and `prereg/FROZEN.json` with CRLF endings in the clone, `tests/unit/test_qb_safeguards.py` passed 40/40 |
| `python scripts/qb_launch.py preflight` | passes | would fail the FROZEN.json and queue hash checks (same pins) | same remedy; not run in the clone (it also needs data and checkpoints) |
| `paper/scripts/check_manuscript_numbers.py` | 80/80 | 80/80 | reads values only |
| `paper/scripts/validate_figures_tables.py` | 284/284 | 284/284 | made line-ending-aware in this phase; before that the clone gave 258/284 (26 source-hash checks) |
| `make_figures.py`, `make_tables.py` regenerated in the clone | — | all 9 PNGs, 7 figure-data CSVs and every table's content identical to the committed files | only the source hashes in `paper/figures/MANIFEST.json`, `paper/tables/MANIFEST.json` and `paper/tables/INDEX.md` change, to the LF hashes of the 26 CRLF sources |

Remedy, to be applied in a clone only (never commit it):

```bash
python - <<'EOF'
from pathlib import Path
for f in ["prereg/FROZEN.json", "configs/train/pilot_qb.queue"]:
    p = Path(f); b = p.read_bytes().replace(b"\r\n", b"\n"); p.write_bytes(b.replace(b"\n", b"\r\n"))
EOF
```

Git normalises these files back to LF on commit, so `git status` may show them as modified. Do not commit them.

## Other checksum-list caveats

- Archive checksum lists for the moa_s2 and moa_s3 test logs name the logs' paths before they were moved into
  `results/qa_archive/` (audit item F1). `verify_hashes.py` resolves them by file name inside the archive folder.
- `results/phase6_stage2.SHA256SUMS` and `results/phase6_stage3.SHA256SUMS` list `./out/...` paths relative to the
  folders `results/phase6_stage2/` and `results/phase6_stage3/`.
- The paths inside `data/processed/wikitext103/manifest.json` are absolute paths on the original machine; only its
  hashes are meaningful elsewhere.
