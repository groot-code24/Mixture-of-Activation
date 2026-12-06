"""Q-A pipeline validation on development data only (results/qa_validation_report.md).

A Python audit hook installed at import blocks every open() of data/processed/wikitext103/test.* in
this process, so nothing run from here -- including the real driver in ``drive`` mode -- can read the
test split. Every data file that is opened is logged.

  python scripts/validate_qa_pipeline.py drive -- --run R --split dev --limit 16 --smoke --threads 2
  python scripts/validate_qa_pipeline.py pipeline --run R --limit 16      # Step 3 + Step 5 checks
  python scripts/validate_qa_pipeline.py stats --run R --limit 16         # Step 4 checks
  python scripts/validate_qa_pipeline.py ckpt --runs moa_s1 moa_s2 moa_s3 # Step 1 checks
Phase 4 (final dev validation: real checkpoints, C1 schedule, provenance-checked outputs, whole dev split):
  python scripts/validate_qa_pipeline.py drive --tag moa_s1_dev -- --run moa_s1 --split dev --threads 4
  python scripts/validate_qa_pipeline.py pipeline --run moa_s1 --full [--sub 32]
  python scripts/validate_qa_pipeline.py stats --runs moa_s1 moa_s2 moa_s3 --limit 16
The PROMPT 3 version of this file (smoke outputs, pre-C1/C2 aggregation) is commit b22faf7.
Each mode writes results/qa_validation/<mode>[_<run>].json.
"""
from __future__ import annotations

import os
import sys

GUARD_LOG: list[str] = []


def _guard(event, args):
    if event != "open" or not args or isinstance(args[0], int):
        return
    try:
        p = os.fsdecode(os.fspath(args[0]))
    except TypeError:
        return
    norm = p.replace("\\", "/")
    if "/wikitext103/" in norm:
        name = norm.rsplit("/", 1)[-1]
        GUARD_LOG.append(name)
        if name.startswith("test."):
            raise PermissionError(f"validation guard: test-split access blocked: {p}")


sys.addaudithook(_guard)

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import itertools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUTV = ROOT / "results" / "qa_validation"
T = 256
DOSE_N_PREREG = 128  # E3-dose windows (prereg compute amendment)
CHECKS: list[dict] = []
EXPECTED_CFG = dict(vocab_size=8192, d_model=192, n_layers=4, n_heads=4, d_ff=512, max_seq_len=256, ffn="moa",
                    rope_theta=10000.0, norm_eps=1e-6)


def check(section, name, ok, detail=""):
    ok = bool(ok)
    CHECKS.append({"section": section, "check": name, "pass": ok, "detail": str(detail)})
    print(f"{'PASS' if ok else 'FAIL'} [{section}] {name}: {detail}", flush=True)
    return ok


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def save(tag: str, extra: dict | None = None):
    OUTV.mkdir(parents=True, exist_ok=True)
    rec = {"checks": CHECKS, "n_pass": sum(c["pass"] for c in CHECKS), "n_fail": sum(not c["pass"] for c in CHECKS),
           "data_files_opened": sorted(set(GUARD_LOG)), "time": time.strftime("%Y-%m-%dT%H:%M:%S")}
    if extra:
        rec.update(extra)
    (OUTV / f"{tag}.json").write_text(json.dumps(rec, indent=2))
    print(f"== {tag}: {rec['n_pass']} pass, {rec['n_fail']} fail; data files opened: {rec['data_files_opened']}")


def expected_conditions(L: int = 4, K2: int = 12, dose: bool = True) -> list[str]:
    """Condition list written from prereg Section 5 (independent of the driver's builders)."""
    n = ["E1a_global_mean", "E1b_layer_mean", "E1c_freq_weighted", "E1d_optimal_const", "E1e_token_table",
         "E3_gain_fixed", "E3_comp_fixed", "E3_swap_dominant"]
    n += [f"E2_{k}_{j}_s{s}" for k in ("across", "within", "position", "token") for j in ("joint", "indep")
          for s in range(5)]
    for l in range(L):
        for mode in ("total", "direct"):
            n += [f"E4_L{l}_{mode}_{x}" for x in ("E1b", "E1d", "E3gain", "E3comp")]
            n += [f"E4_L{l}_{mode}_E2across_s{s}" for s in range(3)]
    if dose:
        n += [f"E3dose_L{l}_k{k}_d{d:+.1f}" for l in range(L) for k in range(K2) for d in (-0.2, -0.1, 0.1, 0.2)]
    return n


# ============================================================================ drive
def mode_drive(tag: str, argv: list[str]):
    run = argv[argv.index("--run") + 1]
    ck = ROOT / "results/runs" / run / "final.pt"
    h0 = sha256(ck)
    sys.argv = [str(ROOT / "scripts/run_qa.py"), *argv]
    import runpy

    t, err = time.time(), None
    try:
        runpy.run_path(str(ROOT / "scripts/run_qa.py"), run_name="__main__")
    except SystemExit as e:
        err = f"SystemExit: {e}"
    except Exception as e:  # recorded, then re-raised
        err = f"{type(e).__name__}: {e}"
        raise
    finally:
        OUTV.mkdir(parents=True, exist_ok=True)
        rec = {"argv": argv, "final_pt_sha256_before": h0, "final_pt_sha256_after": sha256(ck), "exit": err,
               "data_files_opened": sorted(set(GUARD_LOG)), "seconds": round(time.time() - t, 1)}
        (OUTV / f"drive_{tag}.json").write_text(json.dumps(rec, indent=2))
        print(json.dumps(rec, indent=2))


# ============================================================================ pipeline (Steps 3 and 5)
def mode_pipeline(run: str, limit: int, threads: int, full: bool = False, sub: int = 32, test_out: str | None = None):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    from moa_causal.data.wikitext import load_split
    from moa_causal.evaluation import runner as R
    from moa_causal.interventions import gates as G
    from moa_causal.models.ffn import decompose
    from moa_causal.models.transformer import apply_rope
    from moa_causal.statistics.inference import cluster_bootstrap, paired_summary, sign_flip_p, window_sums

    qa = load_module("run_qa_v", ROOT / "scripts/run_qa.py")
    if full:  # Phase 4: real driver outputs on the whole dev split
        out, fitd, tag = ROOT / "results/qa" / run / "dev", ROOT / "results/qa" / run / "fit", f"{run}_dev"
    else:     # PROMPT 3: smoke outputs on the first `limit` dev windows
        out, fitd, tag = ROOT / "results/qa" / run / "smoke_dev", ROOT / "results/qa" / run / "fit_smoke", run
    if test_out:  # harness self-test only: full-mode code paths on a small output directory (never a result)
        out, fitd, tag = ROOT / "results/qa" / run / test_out, ROOT / "results/qa" / run / "fit_smoke", f"{run}_{test_out}"
    drive = json.loads((OUTV / f"drive_{tag}.json").read_text())
    model = R.load_run(ROOT / "results/runs" / run)
    rcfg = json.loads((ROOT / "results/runs" / run / "manifest.json").read_text())["config"]
    L, V, K = len(model.ffns), model.cfg.vocab_size, G.K
    stream = np.asarray(load_split(DATA, "dev"))
    win = R.all_windows(load_split(DATA, "dev"), T, None if full and not test_out else limit)
    N = win.shape[0]
    x, y = win[:, :-1], win[:, 1:]
    # Forward-pass recomputations (one pass per condition) use the first `ns` windows: one full driver batch
    # (32 windows), so the batch composition equals the driver's first batch. Array-level checks use all windows.
    ns = min(sub, N) if full else N
    xs, ys = x[:ns], y[:ns]
    # C1 (prereg compute amendment, D-log): E3-dose for MoA seed 1 only, on the first 128 windows;
    # smoke runs evaluate every stage
    dose = (not full) or (rcfg["model"]["ffn"] == "moa" and rcfg["seed"] == 1)
    DOSE_N = DOSE_N_PREREG

    def n_of(name):
        return min(DOSE_N, N) if name.startswith("E3dose") else N

    # ---------------------------------------------------------------- 3.1 inputs
    ref = np.stack([stream[n * T: n * T + T + 1] for n in range(N)]).astype(np.int64)
    check("3.1", "windows = consecutive non-overlapping (256+1)-token dev slices from the split start",
          np.array_equal(win.numpy(), ref), f"N={N}, shape={tuple(win.shape)}")
    check("3.1", "token ids within vocabulary", 0 <= int(win.min()) and int(win.max()) < V, f"max id {int(win.max())} < {V}")
    with torch.no_grad():
        logits = model(xs)
    nll32 = R.token_nll(logits, ys)
    nat_saved = torch.from_numpy(np.load(out / "native_nll.npy"))
    nat_s = nat_saved[:ns]
    check("3.1", f"driver native NLL bit-identical to an independent forward on the same windows (first {ns} of {N})",
          tuple(nat_saved.shape) == (N, T) and torch.equal(nat_s, nll32),
          f"shape {tuple(nat_saved.shape)}, max|diff|={(nat_s - nll32).abs().max().item():.2e}")

    # ---------------------------------------------------------------- 3.2 attention mask
    t0 = 100
    x2 = x[:4].clone()
    x2[:, t0 + 1:] = torch.randint(0, V, x2[:, t0 + 1:].shape, generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        l2 = model(x2)
    d_past = (l2[:, : t0 + 1] - logits[:4, : t0 + 1]).abs().max().item()
    d_fut = (l2[:, t0 + 1:] - logits[:4, t0 + 1:]).abs().max().item()
    check("3.2", "causal: changing tokens after t leaves logits at <= t unchanged", d_past <= 1e-5 and d_fut > 1e-2,
          f"max|d| past={d_past:.2e}, future={d_fut:.2f}")
    caps = {}
    hooks = [b.attn.register_forward_hook(lambda m, inp, o, i=i: caps.__setitem__(i, (inp[0], o)))
             for i, b in enumerate(model.blocks)]
    with torch.no_grad():
        model(x[:2])
    for h in hooks:
        h.remove()
    worst = 0.0
    with torch.no_grad():
        for i, b in enumerate(model.blocks):
            a, (xin, o) = b.attn, caps[i]
            B_, T_, D = xin.shape
            q, k, v = a.qkv(xin).split(D, dim=-1)
            q, k, v = (t.view(B_, T_, a.h, a.hd).transpose(1, 2) for t in (q, k, v))
            q, k = apply_rope(q, model.cos, model.sin), apply_rope(k, model.cos, model.sin)
            s = q @ k.transpose(-1, -2) / math.sqrt(a.hd)
            s = s.masked_fill(torch.triu(torch.ones(T_, T_, dtype=torch.bool), 1), float("-inf"))
            man = a.o((s.softmax(-1) @ v).transpose(1, 2).reshape(B_, T_, D))
            worst = max(worst, (man - o).abs().max().item())
    check("3.2", "SDPA(is_causal) equals explicit lower-triangular-mask attention in every layer", worst < 1e-5,
          f"max|diff|={worst:.2e}")

    # ---------------------------------------------------------------- 3.3 / 3.4 labels and NLL
    tgt = np.stack([stream[n * T + 1: n * T + T + 1] for n in range(N)]).astype(np.int64)
    check("3.3", "targets y[n,t] = stream[n*256+t+1] (inputs shifted by one)", np.array_equal(y.numpy(), tgt))
    ce = F.cross_entropy(logits.reshape(-1, V), ys.reshape(-1), reduction="none").reshape(ns, T)
    check("3.3", "native NLL equals cross-entropy against the next token", (ce - nat_s).abs().max() < 1e-5,
          f"max|diff|={(ce - nat_s).abs().max().item():.2e}")
    unshift = F.cross_entropy(logits.reshape(-1, V), xs.reshape(-1)).item()
    check("3.3", "negative control: unshifted labels give much higher NLL", unshift > nat_s.mean().item() + 1.0,
          f"shifted {nat_s.mean().item():.3f} vs unshifted {unshift:.3f}")
    nll64 = torch.cat([-F.log_softmax(logits[i:i + 4].double(), -1).gather(-1, ys[i:i + 4, :, None])[..., 0]
                       for i in range(0, ns, 4)])
    check("3.4", "float32 token NLL vs float64 reference", (nll64 - nat_s.double()).abs().max() < 1e-4,
          f"max|diff|={(nll64 - nat_s.double()).abs().max().item():.2e}; mean NLL {nll64.mean().item():.4f}")

    # ---------------------------------------------------------------- driver outputs
    fit = torch.load(fitd / "fit.pt", weights_only=False)
    st = fit["stats"]
    rec = R.record_native(model, win)
    check("3.1", f"driver native NLL (all {N} windows) equals a fresh native recording", torch.equal(rec["nll"], nat_saved))
    ids = x.numpy()
    g_saved = torch.load(out / "native_gates_fp16.pt")
    check("3.8", "saved native gates: shape [L, N, T, 2K] and equal to a fresh recording (fp16)",
          tuple(g_saved.shape) == (L, N, T, 2 * K) and torch.equal(g_saved, rec["gates"].half()),
          f"shape {tuple(g_saved.shape)}")
    check("3.8", "native gates strictly inside (0, 1) (sigmoid)",
          bool(((rec["gates"] > 0) & (rec["gates"] < 1)).all()),
          f"min {rec['gates'].min().item():.4f}, max {rec['gates'].max().item():.4f}")
    items = {}
    for n_, f_, s_ in (qa.build_all_layer(fit, rec["gates"], ids, L) + qa.build_single_layer(fit, rec["gates"], ids, L)
                       + (qa.build_dose(L) if dose else [])):
        items[n_] = (f_, s_)
    expected = expected_conditions(L, 2 * K, dose)
    check("3.10", "driver builds exactly the preregistered condition set", sorted(items) == sorted(expected),
          f"{len(items)} built, {len(expected)} expected; missing {sorted(set(expected) - set(items))[:5]}, "
          f"extra {sorted(set(items) - set(expected))[:5]}")

    # ---------------------------------------------------------------- 3.10 serialization
    import pandas as pd

    files = sorted(p.stem for p in (out / "conds").glob("*.json"))
    check("3.10", "one JSON + NPZ per condition, none missing or extra",
          sorted(files) == sorted(expected) and all((out / "conds" / f"{n}.npz").exists() for n in expected),
          f"{len(files)} json files")
    summ = pd.read_csv(out / "summary.csv")
    check("3.10", "summary.csv: one row per condition, unique names", len(summ) == len(expected)
          and summ.condition.is_unique and set(summ.condition) == set(expected), f"{len(summ)} rows")
    man = json.loads((out / "manifest.json").read_text())
    check("3.10", "manifest.json parses; records git SHA, split, lambda",
          bool(man["git"]["sha"]) and man["config"]["split"] == "dev" and man["lambda"] == fit["lambda"],
          f"git {man['git']['sha'][:7]} dirty={man['git']['dirty']}, lambda {man['lambda']}")
    if full:
        from moa_causal.evaluation.provenance import ProvenanceError, verify_outputs

        pv = man["provenance"]
        try:
            verify_outputs(out, ROOT / "results/runs" / run, fitd / "fit.pt")
            vo = "ok"
        except ProvenanceError as e:
            vo = str(e)
        check("C2", "provenance verified (manifest prov_id; final.pt and fit.pt on disk; prov_id of every condition)",
              vo == "ok", pv["prov_id"] if vo == "ok" else vo)
        pids = {json.loads((out / "conds" / f"{n_}.json").read_text()).get("prov_id") for n_ in expected}
        check("C2", "every condition JSON carries the manifest's prov_id (independent read)", pids == {pv["prov_id"]},
              f"{len(pids)} distinct")
        ec = pv["eval_config"]
        want = ["all", "dose", "single"] if dose else ["all", "single"]
        check("C1", "evaluated stages = preregistered schedule for this run (dose only for MoA seed 1)",
              ec["stages"] == want and ec["split"] == "dev" and ec["limit"] is None and not ec["smoke"],
              f"stages {ec['stages']}, split {ec['split']}, limit {ec['limit']}, smoke {ec['smoke']}")
        check("C2", "outputs record frozen plan/tokenizer/splits, the trained checkpoint and a clean git tree",
              all(pv["static"]["matches_frozen"].values()) and not pv["git"]["dirty"]
              and pv["train"]["final_pt_sha256"] == sha256(ROOT / "results/runs" / run / "final.pt")
              and fit["provenance"]["final_pt_sha256"] == pv["train"]["final_pt_sha256"] and not fit["provenance"]["smoke"],
              f"git {pv['git']['sha'][:7]} dirty {pv['git']['dirty']}, static {pv['static']['matches_frozen']}, "
              f"final.pt {pv['train']['final_pt_sha256'][:12]} (on disk "
              f"{sha256(ROOT / 'results/runs' / run / 'final.pt')[:12]}), fit final.pt "
              f"{fit['provenance']['final_pt_sha256'][:12]}, fit smoke {fit['provenance']['smoke']}")
        imp = fit.get("fit_improves_on_init")
        check("N1", "E1d fitted constants do not do worse than their layer-mean start (calibration probe; joint and per layer)",
              imp is not None and all(imp.values()), f"{imp}; probe NLL {fit.get('probe_nll')}")
        l3 = [f"E4_L{L - 1}_{{}}_{x_}" for x_ in ("E1b", "E1d", "E3gain", "E3comp")] + \
             [f"E4_L{L - 1}_{{}}_E2across_s{s}" for s in range(3)]
        l3_bad = [n_.format("") for n_ in l3 if not all(
            np.array_equal(np.load(out / "conds" / f"{n_.format('total')}.npz")[k],
                           np.load(out / "conds" / f"{n_.format('direct')}.npz")[k]) for k in ("dnll", "kl", "flip", "overlap"))]
        check("C4", f"last layer (L{L - 1}): total effect == direct effect bit-for-bit in every E4 intervention",
              not l3_bad, f"bad {l3_bad}")
    bad_npz, nonfinite, zero = [], [], []
    for n_ in expected:
        z = np.load(out / "conds" / f"{n_}.npz")
        ok = (set(z.files) == {"dnll", "kl", "flip", "overlap"} and all(z[k].shape == (n_of(n_), T) for k in z.files)
              and z["dnll"].dtype == np.float32 and z["kl"].dtype == np.float16 and z["flip"].dtype == np.uint8
              and z["overlap"].dtype == np.uint8 and int(z["overlap"].max()) <= 5)
        if not ok:
            bad_npz.append(n_)
        if not (np.isfinite(z["dnll"]).all() and np.isfinite(z["kl"]).all()):
            nonfinite.append(n_)
        if (z["dnll"] == 0).all() or (z["kl"] == 0).all():
            zero.append(n_)
    check("3.10", "every NPZ has dnll/kl/flip/overlap of shape [N, T] with the documented dtypes", not bad_npz,
          f"bad: {bad_npz[:5]}")
    check("5", "no NaN/inf in any per-token output", not nonfinite, f"non-finite: {nonfinite[:5]}")
    num = summ.select_dtypes("number").drop(columns=["d_z"], errors="ignore")
    check("5", "no NaN/inf in summary.csv numeric columns (d_z checked separately)",
          bool(np.isfinite(num.values).all()), "")
    check("5", "no condition has an identically zero effect (all dNLL == 0 or all KL == 0)", not zero,
          f"zero: {zero[:5]}")

    # ---------------------------------------------------------------- 3.5 aggregation (all conditions)
    agg_bad, unit_bad = [], []
    for n_ in expected:
        js = json.loads((out / "conds" / f"{n_}.json").read_text())
        d = np.load(out / "conds" / f"{n_}.npz")["dnll"]
        re_ = paired_summary(d)
        same = all((re_[k] == js[k]) or (isinstance(re_[k], float) and math.isnan(re_[k]) and math.isnan(js[k]))
                   for k in re_)
        if not same or abs(js["mean"] - d.astype(np.float64).mean()) > 1e-7:
            agg_bad.append(n_)
        if js["n_windows"] != n_of(n_) or js["n_tokens"] != n_of(n_) * T:
            unit_bad.append(n_)
    check("3.5", "JSON statistics reproduce exactly from the saved per-token dNLL; mean = token mean",
          not agg_bad, f"{len(expected) - len(agg_bad)}/{len(expected)} reproduce; bad {agg_bad[:5]}")
    check("3.5", "unit of analysis = window: n_windows = N and n_tokens = N*T in every condition", not unit_bad,
          f"N={N}, N*T={N * T}" + (f"; E3-dose N={min(DOSE_N, N)}" if dose else ""))
    d = np.load(out / "conds" / "E1d_optimal_const.npz")["dnll"].astype(np.float64)
    s_, c_ = window_sums(d)
    wm = s_ / c_
    boot = cluster_bootstrap(s_, c_)
    se_cl, se_iid = wm.std(ddof=0) / math.sqrt(N), d.std() / math.sqrt(d.size)
    check("3.5", "E1d: bootstrap SE matches the window-cluster plug-in SE (not the token-iid SE)",
          0.9 < boot.std() / se_cl < 1.1, f"boot SE {boot.std():.5f}, cluster SE {se_cl:.5f}, iid SE {se_iid:.5f} "
          f"(design effect {(se_cl / se_iid) ** 2:.1f})")
    mc = sign_flip_p(wm, c_)
    if N <= 20:
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=N)))
        exact = float((np.abs(signs @ wm) >= abs(wm.sum()) - 1e-12).mean())
        tol = 3 * math.sqrt(max(exact * (1 - exact), 1e-4) / 1e4) + 2e-4
        check("3.5", f"E1d: sign-flip p (10k Monte Carlo) agrees with exact enumeration over 2^{N} sign vectors",
              abs(mc - exact) <= tol, f"MC {mc:.4f} vs exact {exact:.4f}")
    else:  # 2^N sign vectors cannot be enumerated: independent 200k-draw Monte Carlo reference (other RNG)
        rr, hits, B_ = np.random.default_rng(20261206), 0, 200_000
        for _ in range(B_ // 10_000):
            sg = rr.choice([-1.0, 1.0], size=(10_000, N))
            hits += int((np.abs(sg @ wm) >= abs(wm.sum()) - 1e-12).sum())
        ref = (hits + 1) / (B_ + 1)
        tol = 3 * math.sqrt(max(ref * (1 - ref), 1e-4) * (1 / 1e4 + 1 / B_)) + 2e-4
        check("3.5", "E1d: sign-flip p (10k Monte Carlo) agrees with an independent 200k-draw Monte Carlo reference",
              abs(mc - ref) <= tol, f"MC {mc:.5f} vs reference {ref:.5f}")

    # ---------------------------------------------------------------- 3.6 / 3.7 metrics (independent float64)
    sel = ["E1a_global_mean", "E1c_freq_weighted", "E1d_optimal_const", "E1e_token_table", "E2_token_joint_s0",
           "E2_across_indep_s3", "E2_within_joint_s1", "E3_gain_fixed", "E3_comp_fixed", "E3_swap_dominant",
           "E4_L1_total_E1d", "E4_L2_direct_E3comp", "E4_L0_direct_E2across_s1", "E3dose_L3_k5_d-0.2"]
    sel = [n_ for n_ in sel if n_ in items]
    mrow = []
    for n_ in sel:
        spec = items[n_][1]
        spec = spec() if callable(spec) else spec
        with torch.no_grad(), G.Binder(model, spec) as b:
            b.set_batch(torch.arange(ns), xs)
            li = model(xs)
        zf = np.load(out / "conds" / f"{n_}.npz")
        z = {k: zf[k][:ns] for k in zf.files}
        js = json.loads((out / "conds" / f"{n_}.json").read_text())
        bit = np.array_equal((R.token_nll(li, ys) - nat_s).numpy(), z["dnll"])
        dn, kl, fl, ov, gap = [], [], [], [], []
        for i in range(0, ns, 4):
            lpn, lpi = F.log_softmax(logits[i:i + 4].double(), -1), F.log_softmax(li[i:i + 4].double(), -1)
            yy = ys[i:i + 4, :, None]
            dn.append((-lpi.gather(-1, yy) + lpn.gather(-1, yy))[..., 0])
            kl.append((lpn.exp() * (lpn - lpi)).sum(-1))
            fl.append(lpn.argmax(-1) != lpi.argmax(-1))
            tn, ti = lpn.topk(5, -1).indices, lpi.topk(5, -1).indices
            ov.append((tn[..., :, None] == ti[..., None, :]).any(-1).sum(-1))
            gp = [lp_.topk(6, -1).values for lp_ in (lpn, lpi)]
            gap.append(torch.stack([torch.minimum(v[..., 0] - v[..., 1], v[..., 4] - v[..., 5]) for v in gp]).min(0).values)
        dn, kl, fl, ov, gap = (torch.cat(a).numpy() for a in (dn, kl, fl, ov, gap))
        kl16 = z["kl"].astype(np.float64)
        fl_mis = (fl != z["flip"].astype(bool)) & (gap > 1e-4)
        ov_mis = (ov != z["overlap"]) & (gap > 1e-4)
        mrow.append(dict(cond=n_, bitexact=bit, dnll=float(np.abs(dn - z["dnll"]).max()),
                         kl_abs=float(np.abs(kl - kl16).max()), kl_ok=bool((np.abs(kl - kl16) <= 2e-3 * kl + 5e-5).all()),
                         # full mode: the JSON mean covers all windows, so it is compared with the stored per-token KL
                         kl_mean_abs=abs(js["kl_mean"] - (zf["kl"].astype(np.float64).mean() if full else kl.mean())),
                         kl_mean_ref=float(zf["kl"].astype(np.float64).mean() if full else kl.mean()),
                         kl_neg=float(kl16.min()), flip_mis=int(fl_mis.sum()), ov_mis=int(ov_mis.sum()),
                         flip_json=abs(js["flip_rate"] - zf["flip"].mean()), ov_json=abs(js["top5_overlap"] - zf["overlap"].mean() / 5)))
    check("3.1", "identical inputs/native across conditions: (independent NLL_int - saved native) == saved dNLL bitwise",
          all(r["bitexact"] for r in mrow), f"{sum(r['bitexact'] for r in mrow)}/{len(mrow)} conditions bit-exact")
    check("3.4", "per-token dNLL vs float64 recomputation", max(r["dnll"] for r in mrow) < 5e-5,
          f"max|diff|={max(r['dnll'] for r in mrow):.2e}")
    check("3.6", "KL(native || intervention): stored fp16 values match float64 recomputation (direction and value)",
          all(r["kl_ok"] for r in mrow), f"max|diff|={max(r['kl_abs'] for r in mrow):.2e}")
    check("3.6", "KL summary mean matches float64 recomputation; KL >= 0",
          all(r["kl_mean_abs"] <= 1e-6 + 1e-3 * r["kl_mean_ref"] for r in mrow) and min(r["kl_neg"] for r in mrow) >= -1e-5,
          f"max|diff| {max(r['kl_mean_abs'] for r in mrow):.1e}, min per-token KL {min(r['kl_neg'] for r in mrow):.1e}")
    check("3.7", "top-1 flips and top-5 overlap match recomputation (excluding exact near-ties)",
          all(r["flip_mis"] == 0 and r["ov_mis"] == 0 for r in mrow),
          f"flip mismatches {sum(r['flip_mis'] for r in mrow)}, overlap mismatches {sum(r['ov_mis'] for r in mrow)}")
    check("3.7", "summary flip_rate / top5_overlap equal the per-token arrays",
          max(max(r["flip_json"], r["ov_json"]) for r in mrow) < 1e-6, "")

    # ---------------------------------------------------------------- 3.8 routing statistics
    cal = R.all_windows(load_split(DATA, "calibration"), T, None if full and not test_out else 64)
    cids = cal[:, :-1].reshape(-1)
    cnt_v = torch.bincount(cids, minlength=V)
    seen = torch.nonzero(cnt_v > 0)[:15, 0].tolist()
    unseen = torch.nonzero(cnt_v == 0)[:5, 0].tolist()
    gsum, compsum = torch.zeros(L, 2 * K, dtype=torch.float64), torch.zeros(L, 2 * K, dtype=torch.float64)
    gainsum, dom = torch.zeros(L, 2, dtype=torch.float64), torch.zeros(L, 2 * K, dtype=torch.float64)
    vsum = {v: torch.zeros(L, 2 * K, dtype=torch.float64) for v in seen}
    ntok, nllsum = 0, 0.0
    for i in range(0, cal.shape[0], 256):  # streamed: the whole calibration split does not fit in memory as float64
        rc = R.record_native(model, cal[i:i + 256])
        g = rc["gates"].double().reshape(L, -1, 2 * K)
        gains = torch.stack([g[..., :K].sum(-1), g[..., K:].sum(-1)], -1)
        comps = torch.cat([g[..., :K] / gains[..., :1], g[..., K:] / gains[..., 1:]], -1)
        for lo in (0, K):
            am = comps[..., lo:lo + K].argmax(-1) + lo
            for l in range(L):
                dom[l] += torch.bincount(am[l], minlength=2 * K).double()
        gsum += g.sum(1)
        gainsum += gains.sum(1)
        compsum += comps.sum(1)
        ci = cal[i:i + 256, :-1].reshape(-1)
        for v in seen:
            m_ = ci == v
            if m_.any():
                vsum[v] += g[:, m_].sum(1)
        ntok += g.shape[1]
        nllsum += rc["nll"].double().sum().item()
    dom /= ntok
    mg, gmean = gainsum / ntok, gsum / ntok
    checks = {
        "layer_mean (E1b)": (st["layer_mean"], gmean),
        "global_mean (E1a)": (st["global_mean"], gmean.mean(0, keepdim=True).expand(L, -1)),
        "mean_gain": (st["mean_gain"], mg),
        "mean_comp": (st["mean_comp"], compsum / ntok),
        "dom_freq": (st["dom_freq"], dom),
        "freq_weighted (E1c)": (st["freq_weighted"], torch.cat([mg[:, :1] * dom[:, :K], mg[:, 1:] * dom[:, K:]], -1)),
    }
    for k_, (a_, b_) in checks.items():
        diff = (a_.double() - b_).abs().max().item()
        check("3.8", f"calibration statistic {k_} reproduces from raw recorded gates", diff < 1e-5, f"max|diff|={diff:.1e}")
    check("3.8", f"statistics use calibration tokens only (count = {cal.shape[0]} calibration windows x 256)",
          st["n_tokens"] == cal.shape[0] * T and abs(st["native_nll"] - nllsum / ntok) < 1e-4,
          f"n_tokens {st['n_tokens']}, native NLL {st['native_nll']:.4f}")
    check("3.8", "mean composition sums to 1 per branch; dominant-activation frequencies sum to 1 per branch",
          torch.allclose(st["mean_comp"][:, :K].sum(-1), torch.ones(L), atol=1e-5)
          and torch.allclose(st["dom_freq"][:, K:].sum(-1), torch.ones(L), atol=1e-6))
    lam, tt = fit["lambda"], fit["token_table"]
    tdiff = 0.0
    for v in seen + unseen:
        s_v = vsum.get(v, torch.zeros(L, 2 * K, dtype=torch.float64))
        ref_ = (s_v + lam * st["layer_mean"].double()) / (cnt_v[v].item() + lam)
        tdiff = max(tdiff, (tt[:, v].double() - ref_).abs().max().item())
    check("3.8", "E1e token table = (sum_v + lambda * layer_mean) / (n_v + lambda); unseen ids -> layer mean",
          tdiff < 1e-5 and tuple(tt.shape) == (L, V, 2 * K), f"max|diff|={tdiff:.1e}, lambda={lam}")
    check("3.8", "lambda = argmin of dev NLL over the preregistered grid {1, 10, 100, 1000}",
          sorted(fit["lambda_dev_nll"]) == [1.0, 10.0, 100.0, 1000.0]
          and lam == min(fit["lambda_dev_nll"], key=fit["lambda_dev_nll"].get), f"{fit['lambda_dev_nll']}")
    check("3.8", "E1d constants: [L, 2K], strictly inside (0, 1), finite",
          tuple(fit["c_joint"].shape) == (L, 2 * K) and tuple(fit["c_layer"].shape) == (L, 2 * K)
          and bool(((fit["c_joint"] > 0) & (fit["c_joint"] < 1)).all()) and bool(torch.isfinite(fit["c_layer"]).all()))

    # ---------------------------------------------------------------- 3.9 layer-specific behaviour (all 296)
    native = rec["gates"]

    def capture(spec):
        for f in model.ffns:
            f.record = True
        try:
            with torch.no_grad(), G.Binder(model, spec) as b:
                b.set_batch(torch.arange(ns), xs)
                model(xs)
            return [f.last_gates.clone() for f in model.ffns], [f.last_native_gates.clone() for f in model.ffns]
        finally:
            for f in model.ffns:
                f.record = False

    shuf = {}

    def shuffled(kind, s, joint):
        if (kind, s, joint) not in shuf:
            shuf.clear()  # one cached permutation at a time (memory)
            shuf[(kind, s, joint)] = G.shuffled_gates(native, ids, kind, s, joint)[:, :ns].clone()
        return shuf[(kind, s, joint)]

    def expected_at(name, l, nat_l):
        """Gate tensor the intervention must produce at layer l (from prereg definitions)."""
        if m := re.match(r"E2_(\w+?)_(joint|indep)_s(\d)$", name):
            return shuffled(m[1], int(m[3]), m[2] == "joint")[l]
        if m := re.match(r"E4_L\d_\w+_E2across_s(\d)$", name):
            return shuffled("across", int(m[1]), True)[l]
        const = {"E1a_global_mean": st["global_mean"], "E1b_layer_mean": st["layer_mean"], "E1c_freq_weighted":
                 st["freq_weighted"], "E1d_optimal_const": fit["c_joint"]}
        if name in const:
            return const[name][l].expand_as(nat_l)
        if name.endswith("_E1b"):
            return st["layer_mean"][l].expand_as(nat_l)
        if name.endswith("_E1d"):
            return fit["c_layer"][l].expand_as(nat_l)
        if name == "E1e_token_table":
            return tt[l][xs]
        gn, cp = decompose(nat_l)
        if name in ("E3_gain_fixed",) or name.endswith("_E3gain"):
            return torch.cat([st["mean_gain"][l, :1] * cp[..., :K], st["mean_gain"][l, 1:] * cp[..., K:]], -1)
        if name in ("E3_comp_fixed",) or name.endswith("_E3comp"):
            return torch.cat([gn[..., :1] * st["mean_comp"][l, :K], gn[..., 1:] * st["mean_comp"][l, K:]], -1)
        if name == "E3_swap_dominant":
            e = nat_l.clone()
            for lo in (0, K):
                br = e[..., lo:lo + K]
                imax, imin = br.argmax(-1, keepdim=True), br.argmin(-1, keepdim=True)
                vmax, vmin = br.gather(-1, imax), br.gather(-1, imin)
                br.scatter_(-1, imax, vmin)
                br.scatter_(-1, imin, vmax)
            return e
        if m := re.match(r"E3dose_L\d_k(\d+)_d([+-]\d\.\d)$", name):
            e = nat_l.clone()
            k_, dl = int(m[1]), float(m[2])
            e[..., k_] = (e[..., k_] + dl).clamp(0, 1)
            return e
        raise KeyError(name)

    fails = {"layers": [], "value": [], "upstream": [], "downstream": []}
    for name in expected:
        spec = items[name][1]
        spec = spec() if callable(spec) else spec
        if m := re.match(r"E4_L(\d)_(total|direct)_", name):
            tl, direct = [int(m[1])], m[2] == "direct"
        elif m := re.match(r"E3dose_L(\d)_", name):
            tl, direct = [int(m[1])], False
        else:
            tl, direct = list(range(L)), False
        if list(spec.layers) != tl or spec.direct_effect != direct:
            fails["layers"].append(name)
            continue
        post, pre = capture(spec)
        first = min(tl)
        for l in range(L):
            if l in tl:
                e = expected_at(name, l, pre[l])
                if not torch.allclose(post[l], e.to(post[l].dtype), atol=1e-6, rtol=1e-5):
                    fails["value"].append(f"{name}@L{l}")
            elif l < first and not torch.equal(post[l], native[l][:ns]):
                fails["upstream"].append(f"{name}@L{l}")
            elif l > first:
                same = torch.equal(post[l], native[l][:ns])
                if same != direct:
                    fails["downstream"].append(f"{name}@L{l}")
    nall = len(expected)
    check("3.9", "every condition targets the intended layers and total/direct mode", not fails["layers"],
          f"{nall - len(fails['layers'])}/{nall}; bad {fails['layers'][:3]}")
    check("3.9", "intervened layers receive exactly the preregistered gate values", not fails["value"],
          f"bad {fails['value'][:5]}")
    check("3.9", "layers before the intervened layer are bit-identical to native", not fails["upstream"],
          f"bad {fails['upstream'][:5]}")
    check("3.9", "after the intervened layer: direct effect = native gates (bit-exact); total effect = recomputed",
          not fails["downstream"], f"bad {fails['downstream'][:5]}")

    # ---------------------------------------------------------------- Step 5 failure conditions
    check("5", "checkpoint unchanged by the driver run (sha256 before == after == now)",
          drive["final_pt_sha256_before"] == drive["final_pt_sha256_after"] == sha256(ROOT / "results/runs" / run / "final.pt"),
          drive["final_pt_sha256_before"][:16])
    snap = {k: v.clone() for k, v in model.state_dict().items()}
    R.fit_constants(model, cal[:16], st["layer_mean"], range(L), steps=3, bs=4)
    check("5", "model weights unchanged and no gradients after an E1d fit", all(torch.equal(snap[k], v) for k, v in
          model.state_dict().items()) and all(p.grad is None for p in model.parameters()))
    a1 = R.fit_constants(model, cal[:16], st["layer_mean"], range(L), steps=3, bs=4, seed=0)[0]
    a2 = R.fit_constants(model, cal[:16], st["layer_mean"], range(L), steps=3, bs=4, seed=0)[0]
    a3 = R.fit_constants(model, cal[:16], st["layer_mean"], range(L), steps=3, bs=4, seed=1)[0]
    check("5", "E1d fit is seeded: same seed -> identical constants, different seed -> different",
          torch.equal(a1, a2) and not torch.equal(a1, a3))
    sg = [G.shuffled_gates(native, ids, "across", s, True) for s in (0, 0, 1)]
    check("5", "E2 permutations are seeded: same seed identical, different seed different",
          torch.equal(sg[0], sg[1]) and not torch.equal(sg[0], sg[2]))
    r2 = R.record_native(model, win)
    check("1/5", "native evaluation deterministic: two passes bit-identical (NLL and gates)",
          torch.equal(r2["nll"], rec["nll"]) and torch.equal(r2["gates"], rec["gates"]))
    check("5", "no test-split file opened by the driver run (audit log)",
          not any(f.startswith("test.") for f in drive["data_files_opened"]), f"opened: {drive['data_files_opened']}")
    check("5", "no test-split file opened by this validation process (audit log)",
          not any(f.startswith("test.") for f in GUARD_LOG), f"opened: {sorted(set(GUARD_LOG))}")
    tmp = Path(tempfile.mkdtemp()) / "wikitext103"
    tmp.mkdir()
    (tmp / "dummy.bin").write_bytes(b"\0\0")          # the guard also blocks writes, so write then rename
    os.rename(tmp / "dummy.bin", tmp / "test.u16")
    try:
        open(tmp / "test.u16", "rb").close()
        blocked = False
    except PermissionError:
        blocked = True
    GUARD_LOG[:] = [f for f in GUARD_LOG if f not in ("test.u16", "dummy.bin")]
    shutil.rmtree(tmp.parent)
    check("5", "positive control: the guard blocks a file named test.* (dummy file, not the real split)", blocked)
    r = subprocess.run([sys.executable, str(Path(__file__)), "drive", "--tag", "refusal", "--", "--run", run,
                        "--split", "test", "--smoke"], capture_output=True, text=True, cwd=ROOT)
    rr = json.loads((OUTV / "drive_refusal.json").read_text())
    check("5", "driver refuses --smoke on test before loading any data",
          "--smoke is not allowed on test" in (rr["exit"] or "") and rr["data_files_opened"] == [],
          f"exit: {rr['exit']}; data opened: {rr['data_files_opened']}")
    qa_dirs = sorted(str(p.relative_to(ROOT)) for p in (ROOT / "results/qa").glob("*/test*"))
    check("5", "no test-split Q-A outputs exist anywhere under results/qa", not qa_dirs, f"{qa_dirs}")
    save(f"pipeline_{run}" + ("_dev" if full else ""), {"run": run, "limit": None if full else limit, "n_windows": N,
                                                         "recompute_windows": ns, "dose": dose, "metric_rows": mrow})


# ============================================================================ stats (Step 4)
def holm_ref(p):
    p = np.asarray(p, float)
    m, idx = len(p), np.argsort(p, kind="stable")
    adj, prev = np.empty(m), 0.0
    for r in range(m):
        prev = max(prev, min(1.0, (m - r) * p[idx[r]]))
        adj[idx[r]] = prev
    return adj


def bh_ref(p):
    p = np.asarray(p, float)
    m = len(p)
    return np.array([min(1.0, min(m * p[j] / (np.sum(p <= p[j])) for j in range(m) if p[j] >= p[i])) for i in range(m)])


def cr1_ref(y, X, cl):
    n, k = X.shape
    beta = np.linalg.lstsq(X, y, rcond=None)[0]
    u = y - X @ beta
    bread = np.linalg.inv(X.T @ X)
    meat = np.zeros((k, k))
    groups = np.unique(cl)
    for g in groups:
        sg = X[cl == g].T @ u[cl == g]
        meat += np.outer(sg, sg)
    G = len(groups)
    V = (G / (G - 1)) * ((n - 1) / (n - k)) * bread @ meat @ bread
    return beta, np.sqrt(np.diag(V))


def mode_stats(runs: list[str], limit: int):
    from moa_causal.statistics.inference import (SESOI, bh, cluster_bootstrap, cluster_ols, holm, paired_summary,
                                                 sign_flip_p, window_sums)

    rng = np.random.default_rng(11)
    # bootstrap unit and SE
    d = rng.normal(0.01, 0.03, (200, 1)) + rng.normal(0, 0.2, (200, 64))
    s, c = window_sums(d)
    boot = cluster_bootstrap(s, c)
    se_cl, se_iid = (s / c).std() / math.sqrt(200), d.std() / math.sqrt(d.size)
    ps = paired_summary(d)
    # design: window effect sd 0.03, token noise sd 0.2, 64 tokens/window, 200 windows
    th_cl = math.sqrt((0.03 ** 2 + 0.2 ** 2 / 64) / 200)       # 0.00276: SE of the mean over windows
    th_iid = math.sqrt((0.03 ** 2 + 0.2 ** 2) / (200 * 64))   # 0.00179: SE if tokens were (wrongly) iid
    check("4", "cluster bootstrap SE = window-cluster SE (within 10%), near the theoretical cluster SE and "
          "away from the token-iid SE",
          0.9 < boot.std() / se_cl < 1.1 and abs(boot.std() / th_cl - 1) < 0.15 and boot.std() > 1.25 * th_iid,
          f"boot {boot.std():.5f}, empirical cluster {se_cl:.5f}, empirical iid {se_iid:.5f}; "
          f"theory cluster {th_cl:.5f}, theory iid {th_iid:.5f}")
    check("4", "95% percentile CI width ~ 2 x 1.96 x cluster SE",
          0.85 < (ps["ci_high"] - ps["ci_low"]) / (2 * 1.96 * se_cl) < 1.15,
          f"ratio {(ps['ci_high'] - ps['ci_low']) / (2 * 1.96 * se_cl):.3f}")
    # sign flip vs exact enumeration
    worst = 0.0
    for t in range(5):
        m = rng.normal(0.01 * t, 0.05, 12)
        signs = np.array(list(itertools.product([-1.0, 1.0], repeat=12)))
        exact = float((np.abs(signs @ m) >= abs(m.sum()) - 1e-12).mean())
        mc = sign_flip_p(m, np.ones(12), seed=t)
        worst = max(worst, abs(mc - exact) / (3 * math.sqrt(max(exact * (1 - exact), 1e-4) / 1e4) + 2e-4))
    check("4", "sign-flip p agrees with exact enumeration (5 cases, n=12; within 3 MC SE)", worst <= 1.0,
          f"worst |diff| / tolerance = {worst:.2f}")
    # TOST and SESOI decisions at known effects
    res = []
    for mu in (0.0, 0.004, -0.004, 0.006, -0.006, 0.02):
        dd = mu + rng.normal(0, 2e-4, (300, 1)) + rng.normal(0, 1e-3, (300, 16))
        r = paired_summary(dd, B=2000)
        res.append((mu, r["tost_equivalent"], r["exceeds_sesoi"]))
    check("4", "TOST: 90% CI inside +/-SESOI -> equivalent; 95% CI beyond SESOI -> exceeds",
          all(eq == (abs(mu) < SESOI) and ex == (abs(mu) > SESOI) for mu, eq, ex in res), f"{res}")
    # Holm / BH vs independent references (with ties)
    bad = 0
    for t in range(300):
        p = rng.uniform(0, 0.2, rng.integers(2, 25))
        if t % 3 == 0:
            p[: len(p) // 2] = p[0]
        bad += not (np.allclose(holm(p), holm_ref(p), atol=1e-12) and np.allclose(bh(p), bh_ref(p), atol=1e-12))
    check("4", "Holm and BH equal independent reference implementations (300 random p-vectors, with ties)", bad == 0,
          f"{bad} mismatches")
    # cluster OLS vs loop sandwich
    n_cl, per = 120, 30
    cl = np.repeat(np.arange(n_cl), per)
    X = np.column_stack([np.ones(n_cl * per), rng.normal(size=n_cl * per), rng.integers(0, 2, n_cl * per)])
    yv = X @ [0.5, 1.0, -0.3] + np.repeat(rng.normal(0, 1, n_cl), per) + rng.normal(0, 1, n_cl * per)
    b1, s1 = cluster_ols(yv, X, cl)
    b2, s2 = cr1_ref(yv, X, cl)
    naive = np.sqrt(np.diag(np.linalg.inv(X.T @ X)) * ((yv - X @ b2) ** 2).sum() / (len(yv) - 3))
    check("4", "cluster_ols = lstsq coefficients and CR1 loop sandwich (G/(G-1)*(n-1)/(n-k))",
          np.allclose(b1, b2, atol=1e-10) and np.allclose(s1, s2, rtol=1e-8),
          f"SE {np.round(s1, 4)} vs ref {np.round(s2, 4)}; iid SE {np.round(naive, 4)}")

    # ---------------------------------------------------------------- downstream scripts on the real dev outputs
    import pandas as pd

    from moa_causal.data.wikitext import load_split
    from moa_causal.evaluation import qa_conditions as qc
    from moa_causal.evaluation.provenance import build_provenance, sha256_file, static_provenance, training_provenance
    from moa_causal.evaluation.runner import all_windows

    sys.path.insert(0, str(ROOT / "scripts"))
    agg = load_module("aggregate_qa_v", ROOT / "scripts/aggregate_qa.py")
    Nd = int(all_windows(load_split(DATA, "dev"), T, None).shape[0])
    adir = agg.aggregate(runs, "dev", None, ROOT)
    prim = json.loads((adir / "primary.json").read_text())
    sec = pd.read_csv(adir / "secondary.csv")
    ex = pd.read_csv(adir / "exploratory_qa.csv")
    scope = json.loads((adir / "analysis_scope.json").read_text())
    ps = prim["per_seed"]
    check("4", "aggregate_qa: windows are the units (PE-A n_windows = N_dev, n_tokens = N_dev*T, all 3 seeds)",
          len(ps) == 3 and all(p["n_windows"] == Nd and p["n_tokens"] == Nd * T for p in ps), f"N_dev={Nd}")
    check("4", "PE-A: Holm across the 3 seeds equals the reference implementation",
          np.allclose(holm_ref(np.array([p["p_signflip"] for p in ps])), [p["p_holm"] for p in ps], atol=1e-12))
    sb = sec[sec.role == "secondary (Holm family)"]
    hol_ok = all(np.allclose(holm_ref(g_.p_signflip.values), g_.p_holm.values, atol=1e-12) for _, g_ in sb.groupby("run"))
    check("4", "secondary S1-S3: Holm within each seed (3 tests per seed) equals the reference",
          hol_ok and len(sb) == 9 and sb.groupby("run").size().eq(3).all(), f"{len(sb)} rows")
    ok3 = []
    for r in runs:  # C3 (D2): S3 = window-level mean over permutation seeds 0-4
        cd = ROOT / "results/qa" / r / "dev" / "conds"
        dd = np.mean([np.load(cd / f"E2_token_joint_s{s_}.npz")["dnll"].astype(np.float64) for s_ in range(5)], 0)
        row = sb[(sb.run == r) & (sb.test == "S3_token_matched_shuffle_dNLL_avg5")].iloc[0]
        ok3.append(abs(row["mean"] - dd.mean()) < 1e-9)
    check("C3", "S3 = mean over permutation seeds 0-4 of the per-token dNLL (independent recomputation, each seed)",
          all(ok3))
    # per seed: E1a-c (3) + E3 swap (1) + E2 averaged types without token-joint (7) + E4 effects (4 layers x 2 modes
    # x 5 interventions = 40) + total-minus-direct for layers 0-2 (3 x 5 = 15) + heterogeneity (2 modes x 5 = 10)
    per_seed = 3 + 1 + 7 + 4 * 2 * 5 + 3 * 5 + 2 * 5
    n_dose = 4 * 12 * 4
    per_run = ex.groupby("run").size().to_dict()
    want = {r: per_seed + (n_dose if r == "moa_s1" else 0) for r in runs}
    check("C1/C4", f"exploratory Q-A tests: {per_seed} per seed + {n_dose} E3-dose tests for moa_s1 only",
          per_run == want and set(ex[ex.analysis == "E3dose"].run) == {"moa_s1"} and scope["dose_runs"] == ["moa_s1"],
          f"{per_run}")
    check("C5", "separate-family BH q (sensitivity) equals the reference over the Q-A exploratory tests",
          np.allclose(ex.q_bh_qa_family.values, bh_ref(ex.p.values), atol=1e-12), f"{len(ex)} tests")

    # ---------------------------------------------------------------- PE-A decision rule on synthetic seeds
    def fake(root: Path, runs_means: list[float], sd_w: float, sd_t: float, nw: int = 200, nt: int = 16):
        """Provenance-complete synthetic Q-A tree (temp dir; nothing in the repo is touched)."""
        (root / "prereg").mkdir(parents=True)
        (root / "prereg/analysis_plan.md").write_text("synthetic plan\n")
        dd_ = root / "data/processed/wikitext103"
        dd_.mkdir(parents=True)
        for f_ in ("bpe8192.json", "manifest.json"):
            (dd_ / f_).write_text("{}")
        for sp in ("calibration", "dev"):
            (dd_ / f"{sp}.u16").write_bytes(sp.encode())
        (root / "prereg/FROZEN.json").write_text(json.dumps({
            "analysis_plan_sha256": sha256_file(root / "prereg/analysis_plan.md"),
            "tokenizer_sha256": sha256_file(dd_ / "bpe8192.json"),
            "splits": {sp: {"sha256": sha256_file(dd_ / f"{sp}.u16")} for sp in ("calibration", "dev")}}))
        for i, mu in enumerate(runs_means):
            run_, seed = f"fake{i}", i + 1
            rd = root / "results/runs" / run_
            rd.mkdir(parents=True)
            (rd / "final.pt").write_bytes(f"weights {i}".encode())
            (rd / "manifest.json").write_text(json.dumps({"config": {"model": {"ffn": "moa"}, "seed": seed, "lr": 0.002,
                                                                     "total_tokens": 30_000_000}, "config_hash": "x",
                                                          "git": {"sha": "abc", "dirty": False}}))
            (rd / "DONE").write_text("{}")
            fd = root / "results/qa" / run_ / "fit"
            fd.mkdir(parents=True)
            (fd / "fit.pt").write_bytes(f"fit {i}".encode())
            stages = qc.scheduled_stages("moa", seed)
            pv = build_provenance(training_provenance(rd), sha256_file(fd / "fit.pt"),
                                  static_provenance(root, ("calibration", "dev")), {"sha": "abc", "dirty": False},
                                  {"split": "dev", "limit": None, "smoke": False, "stages": sorted(stages)})
            od = root / "results/qa" / run_ / "dev"
            (od / "conds").mkdir(parents=True)
            (od / "manifest.json").write_text(json.dumps({"provenance": pv}))
            r_ = np.random.default_rng(100 + i)
            last = {}
            for cond in sorted(qc.expected_names(stages), key=lambda c: (c.startswith("E4_L3_direct_"), c)):
                if cond.startswith("E4_L3_direct_"):
                    dl = last[cond.replace("_direct_", "_total_")]
                else:
                    n_ = min(DOSE_N_PREREG, nw) if cond.startswith("E3dose") else nw
                    dl = (mu + r_.normal(0, sd_w, (n_, 1)) + r_.normal(0, sd_t, (n_, nt))).astype(np.float32)
                last[cond] = dl
                np.savez(od / "conds" / f"{cond}.npz", dnll=dl, kl=np.abs(dl).astype(np.float16),
                         flip=np.zeros(dl.shape, np.uint8), overlap=np.full(dl.shape, 5, np.uint8))
                (od / "conds" / f"{cond}.json").write_text(json.dumps({"condition": cond, "prov_id": pv["prov_id"]}))

    scen = [([0.03] * 3, 0.01, 0.05, "SUPPORTED"), ([0.0] * 3, 0.001, 0.01, "REDUNDANT"),
            ([0.03, 0.03, 0.0], 0.01, 0.05, "INCONCLUSIVE"), ([0.004] * 3, 5e-4, 2e-3, "REDUNDANT"),
            ([0.006] * 3, 5e-4, 2e-3, "SUPPORTED"), ([0.03, 0.03, -0.03], 0.01, 0.05, "INCONCLUSIVE")]
    got = []
    for means, sw, stt, want_v in scen:
        with tempfile.TemporaryDirectory() as td:
            fake(Path(td), means, sw, stt)
            od_ = agg.aggregate(["fake0", "fake1", "fake2"], "dev", None, Path(td))
            pr = json.loads((od_ / "primary.json").read_text())
            hp = holm_ref(np.array([p["p_signflip"] for p in pr["per_seed"]]))
            got.append((means, want_v, pr["verdict"], bool(np.allclose(hp, [p["p_holm"] for p in pr["per_seed"]]))))
    check("4", "PE-A decision rule (Holm across 3 seeds; mean > SESOI; all-seed TOST) on 6 synthetic scenarios",
          all(w_ == g_ and h_ for _, w_, g_, h_ in got), f"{[(m, w_, g_) for m, w_, g_, _ in got]}")

    # ---------------------------------------------------------------- E5 and the global BH family (real dev outputs)
    # contamination mask stubbed (D1 needs a 132M-token train scan); its D1 output is renamed so it cannot be mistaken
    e5 = load_module("analyze_e5_v", ROOT / "scripts/analyze_e5.py")
    e5.contamination_mask = lambda split, T_, n: np.zeros((n, T_), dtype=bool)
    sys.argv = ["analyze_e5.py", "--runs", *runs, "--split", "dev"]
    e5.main()
    d1p = adir / "d1_contamination_robustness.csv"
    d1p.replace(adir / "d1_contamination_robustness_STUBBED_MASK_not_a_result.csv")
    df = pd.read_csv(adir / "e5_categories.csv")
    from moa_causal.analysis.categories import freq_quintiles, token_categories, vocab_classes
    from tokenizers import Tokenizer

    tok = Tokenizer.from_file(str(DATA / "processed/wikitext103/bpe8192.json"))
    Vv = tok.get_vocab_size()
    calv = np.asarray(load_split(DATA, "calibration"))
    cnt = np.bincount(calv.astype(np.int64), minlength=Vv)
    lf = np.log((cnt + 1) / (cnt.sum() + Vv))
    w = all_windows(load_split(DATA, "dev"), T, None).numpy()
    cc = token_categories(w, vocab_classes(tok), freq_quintiles(calv, Vv), lf)
    sd_src = ROOT / "results/qa" / runs[0] / "dev"
    row = df[(df.run == runs[0]) & (df.condition == "E1d_optimal_const") & (df.category == "word_initial")].iloc[0]
    dd = np.load(sd_src / "conds/E1d_optimal_const.npz")["dnll"].astype(np.float64).ravel()
    nat = np.load(sd_src / "native_nll.npy").astype(np.float64).ravel()
    xi = cc["cats"]["word_initial"].ravel().astype(float)
    pb = cc["cov"]["pos_bin"].ravel()
    Xd = np.column_stack([np.ones_like(xi), xi, nat, cc["cov"]["log_freq"].ravel(), pb == 1, pb == 2]).astype(float)
    G = w.shape[0]
    if dd.shape[0] == G * T:
        b_, s_ = cr1_ref(dd, Xd, np.repeat(np.arange(G), T))
    else:
        b_ = s_ = np.full(2, np.nan)
    check("4", "E5 OLS: script coefficient and CR1 SE reproduce with clusters = windows (G = N_dev)",
          G == Nd and dd.shape[0] == G * T and abs(row.beta_adj - b_[1]) < 1e-8 and abs(row.se - s_[1]) < 1e-8,
          f"beta {row.beta_adj:.5f}/{b_[1]:.5f}, se {row.se:.5f}/{s_[1]:.5f}, G={G}, N_dev={Nd}, tokens {dd.shape[0]}")
    rows_e2 = df[df.condition == "E2_across_joint_avg5"]
    check("C3", "E5 uses E2-across-joint averaged over permutation seeds 0-4 (no single-seed E2 condition)",
          len(rows_e2) > 0 and not df.condition.str.match(r"^E2_.*_s\d$").any())
    check("C5", "E5 separate-family BH q (sensitivity) equals the reference", np.allclose(
        df.q_bh_e5_family.values, bh_ref(df.p.values), atol=1e-12), f"{len(df)} tests")
    xb = load_module("exploratory_bh_v", ROOT / "scripts/exploratory_bh.py")
    allr = xb.combine(ex, df)
    check("C5", "one exploratory BH family over all Q-A exploratory and E5 tests equals the reference",
          len(allr) == len(ex) + len(df) and np.allclose(allr.q_bh_global.values, bh_ref(allr.p.values), atol=1e-12)
          and not allr.test.isin(["S1_token_table_dNLL", "S2_gain_minus_comp", "S3_token_matched_shuffle_dNLL_avg5"]).any(),
          f"{len(allr)} tests; {int(allr.discovery_global.sum())} global vs {int(allr.discovery_separate.sum())} separate "
          f"discoveries at 0.05")
    allr.to_csv(adir / "exploratory_all_validation.csv", index=False)

    # D1 contamination alignment (dev vs calibration as a cheap reference; the script uses train)
    con = load_module("contam_v", ROOT / "scripts/contamination.py")
    real = (ROOT / "scripts/analyze_e5.py").read_text()  # e5.contamination_mask was stubbed: read the source on disk
    src = real[real.index("def contamination_mask"):real.index("def main")]
    ids = np.asarray(load_split(DATA, "dev"))
    hit = con.overlap(ids, "calibration")
    seen = np.zeros(len(ids), dtype=bool)
    seen[12: 12 + len(hit)] = hit
    tg = np.arange(limit)[:, None] * T + np.arange(T)[None, :] + 1
    msk = seen[tg]
    calb = calv.astype("<u2").tobytes()

    def occurs(gram):
        pat, i = gram.astype("<u2").tobytes(), 0
        while (i := calb.find(pat, i)) != -1:
            if i % 2 == 0:
                return True
            i += 1
        return False

    pos = np.argwhere(msk)[:10]
    negs = np.argwhere(~msk & (tg >= 12))
    neg = negs[:: max(1, len(negs) // 10)][:10]
    ok = all(occurs(ids[tg[n, t] - 12: tg[n, t] + 1]) for n, t in pos) and \
        not any(occurs(ids[tg[n, t] - 12: tg[n, t] + 1]) for n, t in neg)
    check("4", "D1 mask aligns with the 13-gram ending at the target token (brute-force byte search)",
          ok and "seen[12 : 12 + len(hit)] = hit" in src and "+ 1" in src,
          f"{len(pos)} flagged + {len(neg)} unflagged positions verified; flagged {msk.mean():.3f} of first {limit} windows")
    save("stats_" + "_".join(runs), {"runs": runs, "n_dev_windows": Nd, "aggregate_dir": str(adir.relative_to(ROOT))})


# ============================================================================ ckpt (Step 1)
def mode_ckpt(runs: list[str], threads: int):
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    from tokenizers import Tokenizer

    from moa_causal.data.wikitext import load_split
    from moa_causal.evaluation import runner as R
    from moa_causal.train.trainer import eval_windows, evaluate

    fz = json.loads((ROOT / "prereg/FROZEN.json").read_text())
    tokp = DATA / "processed/wikitext103/bpe8192.json"
    tok_sha = sha256(tokp)
    check("1", "tokenizer file sha256 = FROZEN.json", tok_sha == fz["tokenizer_sha256"], tok_sha[:16])
    Vt = Tokenizer.from_file(str(tokp)).get_vocab_size()
    devw = eval_windows(load_split(DATA, "dev"), 128, T)
    info, weights = {}, {}
    for run in runs:
        d = ROOT / "results/runs" / run
        S = f"1:{run}"
        if not check(S, "DONE and final.pt present", (d / "DONE").exists() and (d / "final.pt").exists()):
            continue
        man, done = json.loads((d / "manifest.json").read_text()), json.loads((d / "DONE").read_text())
        ck = torch.load(d / "final.pt", weights_only=False)
        check(S, "architecture = prereg Section 4 (checkpoint and manifest)",
              ck["model_config"] == EXPECTED_CFG and man["config"]["model_resolved"] == EXPECTED_CFG, ck["model_config"])
        c = man["config"]
        if run.startswith("moa_s"):
            check(S, "training config: lr 0.002, 30M tokens, seed from run id, 16,384 tok/step",
                  c["lr"] == 0.002 and c["total_tokens"] == 30_000_000 and c["seed"] == int(run[-1])
                  and c["micro_batch"] * c["grad_accum"] * c["seq_len"] == 16384,
                  f"lr {c['lr']}, tokens {c['total_tokens']}, seed {c['seed']}")
        check(S, "tokenizer compatible: vocab = model vocab; manifest tokenizer/data hashes = FROZEN.json",
              Vt == ck["model_config"]["vocab_size"] and man["data"]["tokenizer_sha256"] == fz["tokenizer_sha256"]
              and man["data"]["splits"] == {k: v["sha256"] for k, v in fz["splits"].items()}
              and man["data"]["revision"] == fz["data_revision"], f"vocab {Vt}")
        log = [json.loads(l_) for l_ in (d / "train_log.jsonl").read_text().splitlines()]
        steps = [r["step"] for r in log if "step" in r and "event" not in r]
        resumes = [r for r in log if r.get("event") == "resume"]
        check(S, "training complete: final step = DONE step = checkpoint step = planned steps",
              ck["step"] == done["step"] == man["total_steps"] == steps[-1],
              f"{ck['step']} steps; resumes: {len(resumes)}")
        check(S, "training log finite (loss, grad norm)",
              all(math.isfinite(r["loss"]) and math.isfinite(r["gnorm"]) for r in log if "loss" in r))
        check(S, "all weights finite", all(torch.isfinite(v).all() for v in ck["model"].values()))
        m = R.load_run(d)
        check(S, "loads strictly into the model class; parameter count = manifest",
              m.num_params() == man["n_params"], f"{m.num_params():,} params")
        dl = evaluate(m, devw)
        check(S, "final dev loss reproduces DONE (trainer's 128 dev windows)", abs(dl - done["final_dev_loss"]) < 1e-5,
              f"{dl:.6f} vs {done['final_dev_loss']:.6f}")
        w8 = R.all_windows(load_split(DATA, "dev"), T, 8)
        r1, r2 = R.record_native(m, w8), R.record_native(m, w8)
        check(S, "deterministic evaluation: two passes bit-identical; gates [L,N,T,12] in (0,1)",
              torch.equal(r1["nll"], r2["nll"]) and torch.equal(r1["gates"], r2["gates"])
              and tuple(r1["gates"].shape) == (4, 8, T, 12) and bool(((r1["gates"] > 0) & (r1["gates"] < 1)).all()))
        info[run] = {"sha256": sha256(d / "final.pt"), "final_dev_loss": done["final_dev_loss"], "steps": ck["step"],
                     "git": man["git"]}
        weights[run] = ck["model"]
    if len(weights) > 1:
        keys = list(weights)
        check("1", "seeds give different models", all(not torch.equal(weights[a]["emb.weight"], weights[b]["emb.weight"])
                                                       for a, b in itertools.combinations(keys, 2)))
    save("ckpt_" + "_".join(runs), {"runs": info})


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["drive", "pipeline", "stats", "ckpt"])
    ap.add_argument("--run")
    ap.add_argument("--runs", nargs="+")
    ap.add_argument("--limit", type=int, default=16)
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--tag")
    ap.add_argument("--full", action="store_true", help="Phase 4: validate the real driver outputs on the whole dev split")
    ap.add_argument("--sub", type=int, default=32, help="windows used for per-condition forward recomputation (--full)")
    ap.add_argument("--test-out", help="harness self-test only: output directory name under results/qa/<run>")
    argv = sys.argv[1:]
    rest = argv[argv.index("--") + 1:] if "--" in argv else []
    a = ap.parse_args(argv[:argv.index("--")] if "--" in argv else argv)
    if a.mode == "drive":
        mode_drive(a.tag or rest[rest.index("--run") + 1], rest)
    elif a.mode == "pipeline":
        mode_pipeline(a.run, a.limit, a.threads, a.full, a.sub, a.test_out)
    elif a.mode == "stats":
        mode_stats(a.runs, a.limit)
    else:
        mode_ckpt(a.runs, a.threads)


if __name__ == "__main__":
    main()
