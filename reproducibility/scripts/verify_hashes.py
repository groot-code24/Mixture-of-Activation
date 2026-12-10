"""Verify recorded SHA-256 values, allowing for CRLF/LF line-ending differences (reproducibility package, G).

Many audit hashes in this repository were computed on a Windows working tree where text files were CRLF on disk.
Git stores those files with LF line endings (.gitattributes: `* text=auto eol=lf`), so a fresh clone gives LF bytes
and a different SHA-256. This script reports, for each recorded hash, which byte representation matches:

    MATCH        the file's bytes as they are on disk
    MATCH-CRLF   the file's bytes with every LF line ending written as CRLF (the original Windows bytes)
    MATCH-LF     the file's bytes with every CRLF written as LF
    CHANGED-LATER the file (tracked) has changed since; the recorded hash matches an earlier committed version
    MIXED-EOL    a tracked file whose original bytes mixed CRLF and LF (listed in artifact_inventory.csv as
                 recorded_match = on-disk-only): only the original working tree reproduces the recorded hash
    MISMATCH     none of the above
    MISSING      the file is not present (for example an untracked array in a fresh clone)
    SKIPPED      a dataset path under data/ (never opened), or a stored test-split output array (.npz/.npy/.pt
                 under a test/ directory), which is hashed only with --include-test-outputs

Usage (from the repository root):

    python reproducibility/scripts/verify_hashes.py results/final_audit/SHA256SUMS
    python reproducibility/scripts/verify_hashes.py --frozen          # the three preregistration files
    python reproducibility/scripts/verify_hashes.py --all-tracked     # every tracked SHA256SUMS-style list

Checksum files use the `sha256sum` format (`<hex>  <path>` or `<hex> *<path>`). A path is resolved against the
repository root first, then against the checksum file's own directory (some lists use `./out/...`).
A path is also tried against a directory named like the list without its `.SHA256SUMS` suffix, and, for archive
lists that name pre-move paths, by file name inside that directory.
Read-only: the script opens files only to hash them, writes nothing, and never opens anything under data/.
Exit status: 1 if any entry is MISMATCH, otherwise 0. MISSING is expected in a fresh clone for untracked files.
"""
from __future__ import annotations

import argparse
import hashlib
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LINE = re.compile(r"^([0-9a-f]{64}) [ *](.+)$")

# Recorded hashes of the preregistration files (prereg/FROZEN.json and the audit records).
FROZEN = {
    "prereg/analysis_plan.md": "317bdbd9c1eb16174f897bd92a0ff84c02b5cced65a3972985048e3da3679d41",
    "prereg/FROZEN.json": "b4769be324bcce67a61d45626689e23266d724c772a71fddb84b10c061d6d68b",
    "prereg/deviations.md": "1533c2f812b938d9a1ff0cc3ccd3af244bf35d9cdce11a7801e64ffbab5303e7",  # append-only; the value after entry D7
}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def variants(b: bytes) -> dict[str, str]:
    lf = b.replace(b"\r\n", b"\n")
    return {"MATCH": sha(b), "MATCH-CRLF": sha(lf.replace(b"\n", b"\r\n")), "MATCH-LF": sha(lf)}


def git_tracked(rel: str) -> bool:
    r = subprocess.run(["git", "ls-files", "--error-unmatch", rel], cwd=ROOT, capture_output=True)
    return r.returncode == 0


def history_match(rel: str, want: str, limit: int = 60) -> str | None:
    """For a tracked file that changed after the list was written: the commit whose version matches."""
    log = subprocess.run(["git", "log", f"-{limit}", "--format=%h", "--", rel], cwd=ROOT,
                         capture_output=True, text=True).stdout.split()
    for c in log:
        blob = subprocess.run(["git", "show", f"{c}:{rel}"], cwd=ROOT, capture_output=True).stdout
        if any(h.startswith(want) for h in variants(blob).values()):
            return c
    return None


def is_test_output(rel: str) -> bool:
    r = rel.replace("\\", "/")
    return "/test/" in f"/{r}" and r.endswith((".npz", ".npy", ".pt"))


def mixed_eol_paths() -> set[str]:
    """Tracked files whose recorded hash describes original bytes that mixed CRLF and LF (from the inventory)."""
    inv = ROOT / "reproducibility/artifact_inventory.csv"
    if not inv.exists():
        return set()
    import csv
    with inv.open(encoding="utf-8", newline="") as f:
        return {r["path"] for r in csv.DictReader(f) if r.get("recorded_match") == "on-disk-only"}


MIXED = mixed_eol_paths()


def check(rel: str, want: str, bases: list[Path], include_test_outputs: bool,
          by_name_only: bool = False) -> tuple[str, str]:
    rel = rel.strip()
    norm = rel.replace("\\", "/")
    while norm.startswith("./"):
        norm = norm[2:]
    if norm.startswith("data/"):
        return "SKIPPED", rel + "  (dataset path; never opened)"
    if is_test_output(norm) and not include_test_outputs:
        return "SKIPPED", rel + "  (test-split output array; use --include-test-outputs)"
    if by_name_only:
        # Archive log lists name the logs' pre-move paths (audit item F1): only the archived copy is meant.
        cands = [b / Path(norm).name for b in bases[1:]]
    else:
        cands = [ROOT / norm] + [b / norm for b in bases] + [b / Path(norm).name for b in bases[1:]]
    seen, present = set(), []
    for c in cands:
        if c.is_file() and c.resolve() not in seen:
            seen.add(c.resolve())
            present.append(c)
    if not present:
        return "MISSING", rel
    for p in present:
        shown = p.resolve().relative_to(ROOT.resolve()).as_posix()
        for label, h in variants(p.read_bytes()).items():
            if h.startswith(want):
                return label, shown
    shown = present[0].resolve().relative_to(ROOT.resolve()).as_posix()
    if shown in MIXED:
        return "MIXED-EOL", f"{shown}  (original bytes mixed CRLF and LF; not reproducible from git)"
    if git_tracked(shown):
        c = history_match(shown, want)
        if c:
            return "CHANGED-LATER", f"{shown}  (recorded hash = version at commit {c})"
    return "MISMATCH", shown


def read_list(path: Path) -> list[tuple[str, str]]:
    out = []
    for ln in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = LINE.match(ln.strip())
        if m:
            out.append((m.group(1), m.group(2)))
    return out


def tracked_lists() -> list[Path]:
    files = subprocess.run(["git", "ls-files"], cwd=ROOT, capture_output=True, text=True, check=True).stdout.split()
    keep = [f for f in files if f.endswith("SHA256SUMS") or re.search(r"phase5_hashes_.*\.txt$", f)]
    return [ROOT / f for f in keep]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("lists", nargs="*", help="checksum files in sha256sum format")
    ap.add_argument("--frozen", action="store_true", help="check the preregistration files")
    ap.add_argument("--all-tracked", action="store_true", help="check every tracked checksum list")
    ap.add_argument("--quiet", action="store_true", help="print only lines that are not MATCH")
    ap.add_argument("--summary", action="store_true", help="print only per-list counts")
    ap.add_argument("--include-test-outputs", action="store_true",
                    help="also hash stored test-split output arrays (bytes only; values are never read)")
    a = ap.parse_args()

    jobs: list[tuple[str, list[tuple[str, str]], list[Path]]] = []
    if a.frozen:
        jobs.append(("preregistration", [(h, p) for p, h in FROZEN.items()], [ROOT]))
    lists = [Path(x) for x in a.lists] + (tracked_lists() if a.all_tracked else [])
    for lst in lists:
        lst = lst if lst.is_absolute() else ROOT / lst
        # Bases: the list's directory, then a directory named like the list without its suffix
        # (results/phase6_stage2.SHA256SUMS lists ./out/... relative to results/phase6_stage2/).
        stem = re.sub(r"(\.logs)?\.SHA256SUMS$", "", lst.name)
        bases = [lst.parent] + ([lst.parent / stem] if stem != lst.name else [])
        jobs.append((lst.relative_to(ROOT).as_posix(), read_list(lst), bases))
    if not jobs:
        ap.error("give checksum files, --frozen or --all-tracked")

    total: dict[str, int] = {}
    for name, entries, bases in jobs:
        counts: dict[str, int] = {}
        lines = []
        for want, rel in entries:
            status, shown = check(rel, want, bases, a.include_test_outputs, name.endswith(".logs.SHA256SUMS"))
            counts[status] = counts.get(status, 0) + 1
            total[status] = total.get(status, 0) + 1
            if not a.summary and not (a.quiet and status == "MATCH"):
                lines.append(f"  {status:<13} {want[:12]}  {shown}")
        print(f"== {name} ({len(entries)} entries): " + ", ".join(f"{k} {v}" for k, v in sorted(counts.items())))
        print("\n".join(lines)) if lines else None
    print("== totals: " + ", ".join(f"{k} {v}" for k, v in sorted(total.items())))
    return 1 if total.get("MISMATCH") else 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
