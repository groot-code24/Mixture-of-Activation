"""Dev-only smoke test of the revised eval_qb.py harness on the real moa_s1 (no test-split access).

The check recomputes moa_s1 per-token NLL on all 1,099 dev windows at 4 threads with `eval_qb.per_token_nll` and
compares it with the accepted Q-A array results/qa/moa_s1/dev/native_nll.npy, which `qb_checks.verify_reference`
checks by hash, shape and Q-A manifest first. This is the same check eval_qb.py runs before evaluating any arm.
"""
import importlib.util, json, sys, time
from pathlib import Path
import numpy as np, torch
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
spec_ = importlib.util.spec_from_file_location("eval_qb", ROOT / "scripts/eval_qb.py")
ev = importlib.util.module_from_spec(spec_); spec_.loader.exec_module(ev)
from moa_causal.data.wikitext import load_split
from moa_causal.evaluation.runner import all_windows
from moa_causal.utils import qb_checks as qc
torch.set_num_threads(4); torch.use_deterministic_algorithms(True)
spec = qc.Spec()
t0 = time.time()
win = all_windows(load_split(ROOT / "data", "dev"), 256)
ref, rec, f = qc.verify_reference(spec, "dev", win.shape[0])
assert not f, f
x = ev.per_token_nll(spec.runs / spec.ref_run, win)
out = {"windows": int(win.shape[0]), "reference_checks": rec, "failures": f,
       "bit_identical": bool(np.array_equal(x, ref)),
       "max_abs_diff": float(np.abs(x.astype(np.float64) - ref.astype(np.float64)).max()),
       "mean_nll_recomputed": float(x.astype(np.float64).mean()), "mean_nll_accepted": float(ref.astype(np.float64).mean()),
       "tolerance": ev.DEV_REF_TOL, "threads": torch.get_num_threads(), "seconds": round(time.time() - t0, 1),
       "git": qc.git_state(ROOT)}
print(json.dumps(out, indent=2))
