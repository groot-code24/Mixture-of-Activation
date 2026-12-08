"""Run an analysis script on the dev split with every test.* data file refused (pre-test regeneration check).

  python scripts/run_guarded_dev.py <script.py> [args...]

Installs a Python audit hook that raises on any open of data/processed/wikitext103/test.*, refuses
'--split test', runs the script with runpy, and prints the data files it opened.
"""
import os
import runpy
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OPENED = []


def _guard(event, args):
    if event == "open" and args and isinstance(args[0], (str, bytes, os.PathLike)):
        p = os.fsdecode(args[0]).replace("\\", "/")
        if "/processed/wikitext103/" in p:
            name = p.rsplit("/", 1)[-1]
            OPENED.append(name)
            if name.startswith("test."):
                raise PermissionError(f"pre-test guard: refused {name}")


if __name__ == "__main__":
    script, argv = sys.argv[1], sys.argv[2:]
    if "test" in argv:
        raise SystemExit("refused: this wrapper is for dev only")
    sys.addaudithook(_guard)
    sys.path.insert(0, str(ROOT / "scripts"))
    sys.path.insert(0, str(ROOT / "src"))
    sys.argv = [script, *argv]
    try:
        runpy.run_path(script, run_name="__main__")
    finally:
        print(f"[guard] data files opened: {sorted(set(OPENED))}", flush=True)
