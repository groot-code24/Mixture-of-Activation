# C. Dataset

## Source

| Item | Value |
|---|---|
| Dataset | WikiText-103, raw variant (Merity et al., 2017) |
| Hugging Face repository | `Salesforce/wikitext`, configuration `wikitext-103-raw-v1` |
| Pinned revision | `b08601e04326c79dfdd32d625aee71d232d685c3` (`prereg/FROZEN.json`, `data_revision`) |
| Files downloaded | `wikitext-103-raw-v1/{train-00000-of-00002, train-00001-of-00002, validation-00000-of-00001, test-00000-of-00001}.parquet` |
| Downloaded file hashes | recorded in `data/processed/wikitext103/manifest.json` (gitignored; local only) |

SHA-256 of the downloaded parquet files, as recorded in that local data manifest:

| File | Bytes | SHA-256 |
|---|---|---|
| `train-00000-of-00002.parquet` | 156,987,808 | `74da360f23826045b3e6ac6375411fdb15f003030aa74f2596ed08b857cb9212` |
| `train-00001-of-00002.parquet` | 157,088,770 | `ba090ac30dbf5461e8dcbdd1a1b8e6f3cf9c2c756d64f0c1220450acd514f720` |
| `validation-00000-of-00001.parquet` | 657,209 | `204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c` |
| `test-00000-of-00001.parquet` | 732,610 | `5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91` |

## Licence and redistribution

**The data are not redistributed with this repository** (`/data/` is gitignored). Obtain them from Hugging Face at
the pinned revision; `scripts/prepare_data.py` does this.

The licence is **not resolved**. The dataset card at the pinned revision is internally inconsistent: its YAML
metadata lists `cc-by-sa-3.0` and `gfdl`, while its "Licensing Information" section says Creative Commons
Attribution-ShareAlike 4.0. Users must check the terms that apply to their own use. No licence statement in this
package should be read as legal advice or as a verified licence determination.

## Preparation procedure

`python scripts/prepare_data.py` calls `moa_causal.data.wikitext.prepare("data", vocab_size=8192)`:

1. **Download** the four parquet files at the pinned revision (`huggingface_hub`).
2. **Split into articles.** A line is an article header if it matches `^ = [^=].* = $` **and** the lines before and
   after it are blank. The blank-line condition exists because some in-paragraph equation lines also match the
   pattern. The code comment that explains this cites one such line in the **test** split's article "Constant k
   filter"; that is, the raw test text was inspected while this rule was written. This happened during data
   preparation (`wikitext.py` last modified 2026-12-05 07:33 +0530, before the plan freeze at 08:01 and before any
   model existed) and concerns article boundaries only, not any outcome. It is not recorded elsewhere in the
   project's disclosures; see `08_reproduction_limitations.md`.
3. **Calibration carve-out.** An official-train article with index `i` and title `t` goes to calibration if
   `int(sha256(t + "\0" + str(i)), 16) % 100 < 2`; otherwise to train. Calibration text is never trained on.
4. **Train the tokenizer** on the train split only (see below).
5. **Tokenise and pack** each split into one `uint16` stream: each article's tokens followed by one EOS token
   (`<|endoftext|>`). No detokenisation: the raw corpus keeps its ` @-@ ` artifacts. Article start offsets are saved
   as `<split>.starts.npy`.
6. **Write** `data/processed/wikitext103/manifest.json` with every file's SHA-256.

`src/moa_causal/data/wikitext.py` was not tracked by git when the main models were trained (a `.gitignore` pattern
excluded it). It was committed in `f8e52ca`; that commit's message records that the committed file is byte-identical
(SHA-256 `744909ad…`) to the working copy every run used. This identity rests on that record.

## Splits (article-disjoint)

| Split | Source | Articles | Tokens | SHA-256 of `<split>.u16` | Role |
|---|---|---|---|---|---|
| train | official train minus calibration | 27,929 | 132,262,726 | `4e69e24da1b5e260…` | training (each run uses 30M tokens) |
| calibration | official train, hash rule above | 543 | 2,476,069 | `323ba9d82a0c822e…` | gate statistics, fitted constants, token tables, frequency quintiles |
| dev | official validation | 60 | 281,390 | `714a492c352bc78b…` | LR and λ selection, debugging |
| test | official test | 60 | 321,623 | `7bcb996a3a18c795…` | final endpoints only |

Full hashes are in `prereg/FROZEN.json`. Article-disjointness follows from the construction: dev and test are the
official validation and test splits, and calibration and train partition the official train articles.

**Evaluation windows.** Non-overlapping windows of 256 input tokens plus 1 target from the start of each stream:
test 1,256 windows (321,536 scored targets), dev 1,099 (281,344), calibration fits 9,672 windows.

## Tokenizer

| Setting | Value |
|---|---|
| Model | byte-level BPE (`tokenizers`) |
| Normaliser | NFC |
| Pre-tokeniser | ByteLevel, `add_prefix_space=False`; initial alphabet = the 256 byte symbols |
| Special tokens | `<|endoftext|>` (EOS) |
| Vocabulary | 8,192 |
| Training text | train split only (calibration, dev and test excluded) |
| File | `data/processed/wikitext103/bpe8192.json`, SHA-256 `fa6dbdb3942df574…` (`prereg/FROZEN.json`) |

Whether a re-run of tokenizer training on another machine or library build reproduces this file byte for byte has
not been tested. Compare the hash: if it differs, the token streams and every downstream number may differ.

## Contamination analysis

`scripts/contamination.py` counts dev and test 13-grams (token IDs) that also occur in train or calibration:
6.899% of test 13-grams and 4.760% of dev 13-grams occur in train (`results/data_checks/contamination.json`). This
script read the test split's token IDs on 2026-12-05, before Gate B; it computed overlap counts only. The D1
sensitivity analysis excludes the 22,102 of 321,536 test targets (6.87%) whose preceding 13-gram occurs in train
(manuscript §14.1; `results/phase6_stage3/out/d1_summary.json`).
