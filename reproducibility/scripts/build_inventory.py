"""Build the artifact inventory of the reproducibility package (section F).

    python reproducibility/scripts/build_inventory.py            # writes reproducibility/artifact_inventory.csv
    python reproducibility/scripts/build_inventory.py --check    # rebuild in memory and compare with the file

One row per artifact. Bulk directories of per-condition outputs (`conds/`) are one row each. Columns:

    path, kind (file | directory), n_files, bytes (tracked files: committed size, LF; others: size on disk),
    category, purpose, type, provenance,
    committed (yes | no), excluded (empty, or why the artifact is not in git), required (see below),
    eol (tracked text files: line endings on disk, as `git ls-files --eol` reports them),
    sha256_git (tracked files: SHA-256 of the committed LF content, the bytes a fresh clone gives; computed from the
        git index, so run this after staging and before committing),
    sha256_recorded (the hash the project's own records give for this path, if any), recorded_in,
    recorded_match (tracked files only): which bytes the recorded hash describes --
        committed-LF (= sha256_git), CRLF (the committed content with CRLF line endings, as on the original Windows
        disk), on-disk-only (the original working-tree bytes, which mix CRLF and LF; not reproducible from git),
        earlier-commit <hash> (the file changed after the hash was recorded), or none

`required` is one of: reproduce (needed to re-run the pipeline), data (needed, obtained separately),
evidence (the recorded result or provenance a claim rests on), verification (independent or audit checks),
documentation, not-required.

Hashes of untracked artifacts are not recomputed here: the script copies the values the project recorded at the time
(run manifests, postflight records, checksum lists, FROZEN.json). Use verify_hashes.py to check them on a machine that
has the files. Nothing under data/ and no stored array is opened. Output paths are repository-relative.
The package's own folder (reproducibility/) is not inventoried; its README lists its files.
"""
from __future__ import annotations

import csv
import hashlib
import io
import json
import re
import subprocess
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "reproducibility/artifact_inventory.csv"
COLS = ["path", "kind", "n_files", "bytes", "category", "purpose", "type", "provenance", "committed", "excluded",
        "required", "eol", "sha256_git", "sha256_recorded", "recorded_in", "recorded_match"]


def git(*args: str, binary: bool = False):
    r = subprocess.run(["git", *args], cwd=ROOT, capture_output=True, check=True)
    return r.stdout if binary else r.stdout.decode("utf-8")


# (regex on the repository-relative path, category, purpose, required)
RULES: list[tuple[str, str, str, str]] = [
    (r"^prereg/analysis_plan\.md$", "preregistration", "frozen analysis plan v1.0", "reproduce"),
    (r"^prereg/FROZEN\.json$", "preregistration", "freeze record: plan, tokenizer and split hashes", "reproduce"),
    (r"^prereg/deviations\.md$", "preregistration", "append-only deviation log D1-D7", "evidence"),
    (r"^pyproject\.toml$", "environment", "package definition (moa_causal)", "reproduce"),
    (r"^requirements\.lock\.txt$", "environment", "pinned dependency versions (pip freeze)", "reproduce"),
    (r"^\.gitattributes$", "environment", "line-ending policy (text=auto eol=lf)", "reproduce"),
    (r"^\.gitignore$", "environment", "exclusions: data, checkpoints, caches", "documentation"),
    (r"^src/moa_causal/data/", "code", "data download, article split, tokenizer, packing", "reproduce"),
    (r"^src/moa_causal/models/", "code", "model and FFN variants", "reproduce"),
    (r"^src/moa_causal/train/", "code", "training loop", "reproduce"),
    (r"^src/moa_causal/interventions/", "code", "gate interventions", "reproduce"),
    (r"^src/moa_causal/evaluation/", "code", "Q-A conditions, runner, provenance", "reproduce"),
    (r"^src/moa_causal/statistics/", "code", "bootstrap, sign-flip, Holm, BH, TOST", "reproduce"),
    (r"^src/moa_causal/analysis/", "code", "E5 token categories", "reproduce"),
    (r"^src/moa_causal/utils/", "code", "manifests and Q-B provenance checks", "reproduce"),
    (r"^src/moa_causal/__init__\.py$", "code", "package", "reproduce"),
    (r"^scripts/(prepare_data|train|run_queue|select_lr|run_qa|aggregate_qa|exploratory_bh|analyze_e5|"
     r"describe_routing|contamination|eval_qb|qb_launch)\.py$", "code", "pipeline entry point", "reproduce"),
    (r"^scripts/(independent_dev_check|compare_rerun_determinism|validate_qa_pipeline|run_guarded_dev|"
     r"convergence_audit_e1d)\.py$", "verification", "validation or audit script", "verification"),
    (r"^scripts/make_figures\.py$", "code", "early figure script; never run on test outputs; superseded by "
     r"paper/scripts", "not-required"),
    (r"^scripts/(keep_awake\.py|monitor_training\.ps1)$", "code", "operational helper (Windows)", "not-required"),
    (r"^configs/train/base\.yaml$", "config", "base run spec (stale defaults; see docs/errata_2026-12-10)",
     "reproduce"),
    (r"^configs/train/.*\.queue$", "config", "run queue: run ids and overrides actually used", "reproduce"),
    (r"^configs/train/resolved/", "config", "resolved run spec written at launch", "evidence"),
    (r"^tests/", "verification", "test suite", "verification"),
    (r"^docs/", "documentation", "design decisions, status reports, erratum", "documentation"),
    (r"^research/", "documentation", "literature review and related-work matrix", "documentation"),
    (r"^paper/manuscript\.md$", "paper", "manuscript", "documentation"),
    (r"^paper/scripts/", "paper", "figure, table and number-check scripts", "verification"),
    (r"^paper/figures/", "paper", "figure or its plotted values", "documentation"),
    (r"^paper/tables/", "paper", "table generated from results", "documentation"),
    (r"^paper/", "paper", "manuscript QC or validation report", "documentation"),
    (r"^reproducibility/", "reproducibility", "this package", "documentation"),
    (r"^results/runs/[^/]+/(final|checkpoint)\.pt$", "checkpoint", "trained weights (final) or last resume "
     r"checkpoint", "reproduce"),
    (r"^results/runs/[^/]+/manifest\.json$", "run record", "training manifest: git, hashes, env, params", "evidence"),
    (r"^results/runs/[^/]+/train_log\.jsonl$", "run record", "per-step training log", "evidence"),
    (r"^results/runs/[^/]+/DONE$", "run record", "completion marker", "evidence"),
    (r"^results/qa/moa_s\d/fit/", "intervention input", "E1d fitted constants, calibration statistics, E1e "
     r"tables", "reproduce"),
    (r"^results/qa/moa_s\d/(dev|test)/conds/$", "per-token output", "per-condition per-token NLL arrays and "
     r"condition metadata", "evidence"),
    (r"^results/qa/moa_s\d/(dev|test)/native_", "per-token output", "native per-token NLL or native gates",
     "evidence"),
    (r"^results/qa/moa_s\d/(dev|test)/manifest\.json$", "run record", "Q-A run provenance (checkpoint and fit "
     r"hashes)", "evidence"),
    (r"^results/qa/moa_s\d/(dev|test)/(summary\.csv|log\.txt)$", "result", "per-run condition summary or log",
     "evidence"),
    (r"^results/qa/aggregate_test/", "result", "confirmatory, secondary and exploratory test results",
     "evidence"),
    (r"^results/qa/aggregate_dev", "result", "dev-split validation output", "verification"),
    (r"^results/qa/(smoke_moa|sweep_moa_lr0\.002)/", "pipeline test", "smoke-test output (never a result)",
     "not-required"),
    (r"^results/qa/aggregate_smoke_dev/", "pipeline test", "smoke-test aggregate (never a result)",
     "not-required"),
    (r"^results/qa_archive/", "archive", "superseded run kept for provenance (D6)", "evidence"),
    (r"^results/qa_validation", "verification", "pipeline validation outputs", "verification"),
    (r"^results/qb/pilot_losses_arrays/", "per-token output", "Q-B per-token NLL arrays", "evidence"),
    (r"^results/qb_swiglu_rep/rep_losses(_devtest)?_arrays/", "per-token output", "D7 per-token NLL arrays",
     "evidence"),
    (r"^results/qb(_swiglu_rep)?/provenance/", "run record", "launch, attempt and postflight records",
     "evidence"),
    (r"^results/qb(_swiglu_rep)?/", "result", "Q-B pilot or D7 replication output or report", "evidence"),
    (r"^results/phase6_stage[23]/out/d1_mask_independent\.npy$", "per-token output", "independent D1 mask",
     "verification"),
    (r"^results/(final_audit|phase6_stage[23])/", "verification", "independent statistical recomputation",
     "verification"),
    (r"^results/convergence_audit/", "verification", "E1d convergence diagnostic", "verification"),
    (r"^results/data_checks/", "result", "13-gram contamination record", "evidence"),
    (r"^results/phase7_qb_prep/", "verification", "Q-B pre-execution checks", "verification"),
    (r"^results/EXECUTION_LEDGER\.md$", "documentation", "execution ledger", "evidence"),
    (r"^results/lr_selection\.json$", "result", "LR sweep results and selection", "evidence"),
    (r"^results/.*\.(SHA256SUMS|txt)$", "run record", "checksum list", "evidence"),
    (r"^results/.*\.(log|err|time|csv)$", "run record", "console log or monitor trace", "evidence"),
    (r"^results/.*\.md$", "documentation", "report or audit", "documentation"),
    (r"^data/processed/wikitext103/test\.", "dataset", "tokenised test split", "data"),
    (r"^data/processed/", "dataset", "tokenised split, article starts, tokenizer or data manifest", "data"),
    (r"^data/raw/", "dataset", "downloaded WikiText-103 parquet (or HF cache metadata)", "data"),
]


def classify(path: str) -> tuple[str, str, str]:
    for rx, cat, purpose, req in RULES:
        if re.search(rx, path):
            return cat, purpose, req
    return "other", "", "not-required"


def ftype(path: str, kind: str) -> str:
    if kind == "directory":
        return "directory of .npz arrays and .json metadata"
    ext = Path(path).suffix.lower()
    return {".py": "Python", ".md": "Markdown", ".json": "JSON", ".jsonl": "JSON lines", ".csv": "CSV",
            ".yaml": "YAML", ".queue": "text (queue)", ".pt": "PyTorch tensor file", ".npy": "NumPy array",
            ".npz": "NumPy archive", ".u16": "uint16 token stream", ".parquet": "Parquet", ".png": "PNG image",
            ".log": "text log", ".txt": "text", ".toml": "TOML", ".ps1": "PowerShell"}.get(ext, ext or "file")


def recorded_hashes() -> dict[str, tuple[str, str]]:
    """path -> (sha256, where recorded), from the project's own records. Later sources do not overwrite earlier."""
    rec: dict[str, tuple[str, str]] = {}

    def put(path: str, h: str, where: str):
        path = path.replace("\\", "/")
        if re.fullmatch(r"[0-9a-f]{64}", h or "") and path not in rec:
            rec[path] = (h, where)

    fz = json.loads((ROOT / "prereg/FROZEN.json").read_text(encoding="utf-8"))
    put("prereg/analysis_plan.md", fz["analysis_plan_sha256"], "prereg/FROZEN.json")
    put("data/processed/wikitext103/bpe8192.json", fz["tokenizer_sha256"], "prereg/FROZEN.json")
    for s, v in fz["splits"].items():
        put(f"data/processed/wikitext103/{s}.u16", v["sha256"], "prereg/FROZEN.json")
    inv = "results/final_execution_inventory.md"
    for m in re.finditer(r"^\| `([^`]+)` \| `([0-9a-f]{64})` \|", (ROOT / inv).read_text(encoding="utf-8"), re.M):
        put(m.group(1), m.group(2), inv)
    for run in ["moa_s1", "moa_s2", "moa_s3"]:
        for split in ["test", "dev"]:
            mp = ROOT / f"results/qa/{run}/{split}/manifest.json"
            if mp.exists():
                prov = json.loads(mp.read_text(encoding="utf-8")).get("provenance", {})
                where = mp.relative_to(ROOT).as_posix()
                put(f"results/runs/{run}/final.pt", prov.get("train", {}).get("final_pt_sha256"), where)
                put(f"results/qa/{run}/fit/fit.pt", prov.get("fit_pt_sha256"), where)
    for pf in sorted(ROOT.glob("results/qb*/provenance/*.postflight.json")):
        arm = pf.name.split(".")[0]
        d = json.loads(pf.read_text(encoding="utf-8"))
        where = pf.relative_to(ROOT).as_posix()
        for k, v in d.items():
            if k.endswith("_sha256") and isinstance(v, str):
                put(f"results/runs/{arm}/{k[:-len('_sha256')]}", v, where)
    for mf, arrdir in [("results/qb/pilot_losses.manifest.json", "results/qb/pilot_losses_arrays"),
                       ("results/qb_swiglu_rep/rep_losses.manifest.json", "results/qb_swiglu_rep/rep_losses_arrays"),
                       ("results/qb_swiglu_rep/rep_losses_devtest.manifest.json",
                        "results/qb_swiglu_rep/rep_losses_devtest_arrays")]:
        d = json.loads((ROOT / mf).read_text(encoding="utf-8"))
        for name, h in (d.get("outputs", {}).get("arrays") or {}).items():
            put(f"{arrdir}/{name}", h if isinstance(h, str) else (h or {}).get("sha256"), mf)
    for lst in git("ls-files").split():
        if not (lst.endswith("SHA256SUMS") or re.search(r"phase5_hashes_.*\.txt$", lst)):
            continue
        p = ROOT / lst
        stem = re.sub(r"(\.logs)?\.SHA256SUMS$", "", p.name)
        base = p.parent / stem if stem != p.name else p.parent
        for ln in p.read_text(encoding="utf-8", errors="replace").splitlines():
            m = re.match(r"^([0-9a-f]{64}) [ *](.+)$", ln.strip())
            if not m:
                continue
            rel = m.group(2).strip()
            if p.name.endswith(".logs.SHA256SUMS"):
                # These lists name the logs' pre-move paths (audit item F1); the copies are in the archive folder.
                rel = (base / Path(rel).name).relative_to(ROOT).as_posix()
            elif rel.startswith("./") or not (ROOT / rel).exists() and (base / rel).exists():
                full = (base / rel).resolve()
                try:
                    rel = full.relative_to(ROOT.resolve()).as_posix()
                except ValueError:
                    continue
            put(rel, m.group(1), lst)
    return rec


def classify_recorded(path: str, want: str, git_sha: str) -> str:
    if not want:
        return ""
    if want == git_sha:
        return "committed-LF"
    blob = git("show", f":{path}", binary=True)
    if hashlib.sha256(blob.replace(b"\n", b"\r\n")).hexdigest() == want:
        return "CRLF"
    disk = ROOT / path
    if disk.exists() and hashlib.sha256(disk.read_bytes()).hexdigest() == want:
        return "on-disk-only"
    for c in git("log", "-60", "--format=%h", "--", path).split():
        b = git("show", f"{c}:{path}", binary=True)
        if want in (hashlib.sha256(b).hexdigest(), hashlib.sha256(b.replace(b"\n", b"\r\n")).hexdigest()):
            return f"earlier-commit {c}"
    return "none"


def main() -> int:
    check = "--check" in sys.argv[1:]
    rec = recorded_hashes()

    tracked = git("ls-files", "-z").split("\0")
    # The package's own files are not inventoried (the CSV cannot contain its own hash); README.md lists them.
    tracked = [t for t in tracked if t and not t.startswith("reproducibility/")]
    eol = {}
    for ln in git("ls-files", "--eol").splitlines():
        meta, _, path = ln.partition("\t")
        eol[path] = meta.split()[1].replace("w/", "") if meta.split()[0] != "i/-text" else "binary"
    last = {}
    for block in git("log", "--format=@%h", "--name-only").split("@")[1:]:
        lines = block.strip().splitlines()
        for f in lines[1:]:
            last.setdefault(f, lines[0])
    # LF (committed) content hashes via one cat-file batch.
    # Content as staged in the index (= the commit that will contain this inventory), so that files changed in the
    # same commit are described by their new content.
    proc = subprocess.run(["git", "cat-file", "--batch"], cwd=ROOT, input="".join(f":{t}\n" for t in tracked).encode(),
                          capture_output=True, check=True).stdout
    blob_sha, blob_size, i = {}, {}, 0
    for t in tracked:
        nl = proc.index(b"\n", i)
        size = int(proc[i:nl].split()[2])
        blob_sha[t] = hashlib.sha256(proc[nl + 1:nl + 1 + size]).hexdigest()
        blob_size[t] = size
        i = nl + 1 + size + 1
    staged = set(git("diff", "--cached", "--name-only").split())

    untracked = [u for u in git("ls-files", "--others", "--exclude-standard", "-z").split("\0") if u]
    ignored = [u for u in git("ls-files", "--others", "--ignored", "--exclude-standard", "-z").split("\0") if u]
    ignored = [u for u in ignored if u.startswith(("data/", "results/")) and "__pycache__" not in u]
    untracked = [u for u in untracked if u.startswith(("data/", "results/"))
                 and not u.startswith("reproducibility/")]

    rows = []
    groups: dict[str, list[tuple[str, bool]]] = defaultdict(list)

    def group_key(p: str) -> str | None:
        m = re.match(r"^(.*?/conds/)", p)
        return m.group(1) if m else None

    for t in tracked:
        g = group_key(t)
        if g:
            groups[g].append((t, True))
            continue
        cat, purpose, req = classify(t)
        h = rec.get(t, ("", ""))
        prov = ("changed in the commit that adds this inventory" if t in staged or t not in last
                else f"commit {last[t]}")
        rows.append({"path": t, "kind": "file", "n_files": 1, "bytes": blob_size[t], "category": cat,
                     "purpose": purpose, "type": ftype(t, "file"), "provenance": prov, "committed": "yes",
                     "excluded": "", "required": req, "eol": eol.get(t, ""), "sha256_git": blob_sha[t],
                     "sha256_recorded": h[0], "recorded_in": h[1],
                     "recorded_match": classify_recorded(t, h[0], blob_sha[t])})
    for u in sorted(set(untracked) | set(ignored)):
        g = group_key(u)
        if g:
            groups[g].append((u, False))
            continue
        if u.startswith("data/raw/wikitext103/.cache/"):
            continue
        cat, purpose, req = classify(u)
        size = (ROOT / u).stat().st_size
        is_ign = u in ignored
        if u.startswith("data/"):
            why = "dataset: obtain from Hugging Face at the pinned revision (licence; size)"
            prov = "scripts/prepare_data.py"
        elif u.endswith(".pt") and "/runs/" in u:
            why = "checkpoint (gitignored; size)"
            prov = "scripts/train.py via scripts/run_queue.py or scripts/qb_launch.py"
        elif u.endswith((".npy", ".pt", ".npz")):
            why = "stored array (repository policy: no large or per-token arrays in git)"
            prov = "scripts/run_qa.py" if "/qa" in u else ("scripts/eval_qb.py" if "/qb" in u else
                                                           "results/phase6_stage3/stage3_d1_verify.py")
        else:
            why = "archived superseded run (kept locally for provenance)"
            prov = "scripts/run_qa.py (archived, D6)"
        h = rec.get(u, ("", ""))
        rows.append({"path": u, "kind": "file", "n_files": 1, "bytes": size, "category": cat, "purpose": purpose,
                     "type": ftype(u, "file"), "provenance": prov, "committed": "no",
                     "excluded": why + (" [gitignored]" if is_ign else " [untracked]"), "required": req,
                     "eol": "", "sha256_git": "", "sha256_recorded": h[0], "recorded_in": h[1],
                     "recorded_match": "not recomputed" if h[0] else ""})
    for g, members in groups.items():
        committed = all(c for _, c in members)
        cat, purpose, req = classify(g)
        size = sum(blob_size[m] if c else (ROOT / m).stat().st_size for m, c in members)
        recs = [rec[m] for m, _ in members if m in rec]
        where = sorted({w for _, w in recs})
        digest = ""
        if committed:
            lines = "".join(f"{blob_sha[m]}  {m}\n" for m, _ in sorted(members))
            digest = hashlib.sha256(lines.encode()).hexdigest()
        rows.append({"path": g, "kind": "directory", "n_files": len(members), "bytes": size, "category": cat,
                     "purpose": purpose, "type": ftype(g, "directory"),
                     "provenance": "scripts/run_qa.py" + (" (archived, D6)" if "qa_archive" in g else ""),
                     "committed": "yes" if committed else "no",
                     "excluded": "" if committed else "stored arrays (repository policy: no per-token arrays in git) "
                                                      "[untracked]",
                     "required": req, "eol": "",
                     "sha256_git": (f"digest of member list {digest}" if digest else ""),
                     "sha256_recorded": f"{len(recs)} of {len(members)} files recorded" if recs else "",
                     "recorded_in": "; ".join(where), "recorded_match": "not recomputed" if recs else ""})
    rows.sort(key=lambda r: r["path"])

    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=COLS, lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
    text = buf.getvalue()
    if check:
        same = OUT.exists() and OUT.read_text(encoding="utf-8").replace("\r\n", "\n") == text
        print("inventory up to date" if same else "inventory differs from a fresh build")
        return 0 if same else 1
    OUT.write_text(text, encoding="utf-8", newline="\n")
    by = defaultdict(lambda: [0, 0])
    for r in rows:
        by[(r["category"], r["committed"])][0] += 1
        by[(r["category"], r["committed"])][1] += int(r["n_files"])
    print(f"wrote {OUT.relative_to(ROOT).as_posix()}: {len(rows)} rows")
    for (c, k), (n, nf) in sorted(by.items()):
        print(f"  {c:<20} committed={k:<3} rows={n:<5} files={nf}")
    print(f"  rows with a recorded hash: {sum(1 for r in rows if r['sha256_recorded'])}")
    rm = defaultdict(int)
    for r in rows:
        if r["recorded_match"]:
            rm[r["recorded_match"].split(" ")[0]] += 1
    print("  recorded_match: " + ", ".join(f"{k} {v}" for k, v in sorted(rm.items())))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    sys.exit(main())
