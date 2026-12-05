"""Download WikiText-103 (pinned revision), build splits + tokenizer, write data manifest."""
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("HF_HOME", str(ROOT / ".hf_cache"))

from moa_causal.data.wikitext import prepare  # noqa: E402

if __name__ == "__main__":
    m = prepare(ROOT / "data", vocab_size=int(sys.argv[1]) if len(sys.argv) > 1 else 8192)
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "path"} for k, v in m["splits"].items()}, indent=2))
    print("revision", m["download"]["revision"], "tokenizer", m["tokenizer"]["sha256"][:16])
