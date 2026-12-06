"""WikiText-103 (raw) preparation: pinned download, article splitting, calibration carve-out,
BPE tokenizer (train split only), tokenisation to uint16 streams, integrity hashes.

Split protocol (prereg/analysis_plan.md, Section 3):
  train       official train articles with sha256(title NUL article_index) % 100 >= 2
  calibration official train articles with sha256(title NUL article_index) % 100 <  2
              (never trained on)
  dev         official validation split
  test        official test split (only touched after the prereg is frozen)
Each split is a packed stream: article tokens separated by one EOS token, no detokenisation
(the raw corpus keeps its ' @-@ ' artifacts, as is standard).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq

REPO = "Salesforce/wikitext"
CONFIG = "wikitext-103-raw-v1"
HEADER = re.compile(r"^ = [^=].* = \n?$")
EOS = "<|endoftext|>"


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def download(raw_dir: Path) -> dict:
    from huggingface_hub import HfApi, hf_hub_download

    api = HfApi()
    info = api.dataset_info(REPO)
    rev = info.sha
    files = sorted(f for f in api.list_repo_files(REPO, repo_type="dataset", revision=rev) if f.startswith(CONFIG + "/"))
    out = {"repo": REPO, "config": CONFIG, "revision": rev, "files": {}}
    for f in files:
        p = Path(hf_hub_download(REPO, f, repo_type="dataset", revision=rev, local_dir=raw_dir))
        out["files"][f] = {"path": str(p), "sha256": sha256_file(p), "bytes": p.stat().st_size}
    return out


def read_lines(paths: list[Path]) -> list[str]:
    lines: list[str] = []
    for p in paths:
        lines.extend(pq.read_table(p, columns=["text"]).column("text").to_pylist())
    return lines


def split_articles(lines: list[str]) -> list[tuple[str, str]]:
    """Return [(title, text)] where text is the concatenated article (header line included)."""
    arts: list[tuple[str, list[str]]] = []
    n = len(lines)
    for i, ln in enumerate(lines):
        # Article headers are surrounded by blank lines; in-paragraph equation lines such as
        # ' = 1 rad / s and a nominal impedance k = ' (test split, 'Constant k filter') are not.
        blank_prev = i == 0 or not lines[i - 1].strip()
        blank_next = i + 1 >= n or not lines[i + 1].strip()
        if HEADER.match(ln) and blank_prev and blank_next:
            arts.append((ln.strip().strip("=").strip(), [ln]))
        elif arts:
            arts[-1][1].append(ln)
        elif ln.strip():
            arts.append(("<preamble>", [ln]))
    return [(t, "".join(b)) for t, b in arts]


def is_calibration(title: str, idx: int) -> bool:
    key = f"{title}\x00{idx}".encode()
    return int(hashlib.sha256(key).hexdigest(), 16) % 100 < 2


def train_tokenizer(texts, vocab_size: int, out: Path):
    from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers, normalizers

    tok = Tokenizer(models.BPE())
    tok.normalizer = normalizers.NFC()
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=[EOS],
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
        show_progress=False,
    )
    tok.train_from_iterator(texts, trainer=trainer, length=len(texts))
    tok.save(str(out))
    return tok


def encode_stream(tok, texts: list[str]) -> tuple[np.ndarray, np.ndarray]:
    """Packed uint16 stream (EOS between articles) and article-start offsets."""
    eos = tok.token_to_id(EOS)
    chunks, starts = [], []
    pos = 0
    for i in range(0, len(texts), 512):  # bounded memory: never hold all ids as Python ints
        for enc in tok.encode_batch(texts[i : i + 512]):
            a = np.empty(len(enc.ids) + 1, dtype=np.uint16)
            a[:-1] = enc.ids
            a[-1] = eos
            starts.append(pos)
            chunks.append(a)
            pos += a.size
    arr = np.concatenate(chunks)
    assert tok.get_vocab_size() < 65535
    return arr, np.asarray(starts, dtype=np.int64)


def prepare(data_dir: Path, vocab_size: int = 8192) -> dict:
    raw = data_dir / "raw" / "wikitext103"
    proc = data_dir / "processed" / "wikitext103"
    proc.mkdir(parents=True, exist_ok=True)
    manifest = {"download": download(raw)}
    files = manifest["download"]["files"]
    by_split = {s: sorted(Path(v["path"]) for k, v in files.items() if Path(k).name.startswith(s)) for s in ("train", "validation", "test")}

    train_arts = split_articles(read_lines(by_split["train"]))
    tr, cal = [], []
    for i, (t, x) in enumerate(train_arts):
        (cal if is_calibration(t, i) else tr).append(x)
    splits = {
        "train": tr,
        "calibration": cal,
        "dev": [x for _, x in split_articles(read_lines(by_split["validation"]))],
        "test": [x for _, x in split_articles(read_lines(by_split["test"]))],
    }
    tok_path = proc / f"bpe{vocab_size}.json"
    tok = train_tokenizer(splits["train"], vocab_size, tok_path)
    manifest["tokenizer"] = {"path": str(tok_path), "sha256": sha256_file(tok_path), "vocab_size": tok.get_vocab_size()}
    manifest["splits"] = {}
    for name, texts in splits.items():
        arr, starts = encode_stream(tok, texts)
        p, ps = proc / f"{name}.u16", proc / f"{name}.starts.npy"
        arr.tofile(p)
        np.save(ps, starts)
        manifest["splits"][name] = {
            "articles": len(texts),
            "tokens": int(arr.size),
            "path": str(p),
            "sha256": sha256_file(p),
            "starts_sha256": sha256_file(ps),
        }
    (proc / "manifest.json").write_text(json.dumps(manifest, indent=2))
    return manifest


def load_split(data_dir: Path, name: str) -> np.ndarray:
    p = data_dir / "processed" / "wikitext103" / f"{name}.u16"
    return np.memmap(p, dtype=np.uint16, mode="r")
