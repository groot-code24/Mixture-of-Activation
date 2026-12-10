# Incident: SwiGLU replication queue interrupted by a manual power-off (2026-12-11)

Untracked note, written before the resume. It will be summarised in ledger entry L21 after the queue ends. Tracked
files are not edited while training runs.

- **Launch 1:** `results/qb_swiglu_rep/provenance/launch_20261210T194929_378438300.json`, HEAD `57d4c0f`, clean
  tree.
- **swiglu_s2:** attempt 1 completed with exit 0 in 192.48 min, ending 2026-12-10 23:02:03 IST.
  - Postflight recorded with `failures: []`.
  - final.pt `81c11b79…`; 1,831 steps; 3,344,064 parameters.
- **swiglu_s3:** attempt 1 started at 23:02 IST.
  - Its last train-log record is step 1,587 of 1,831; records 1–1,587 are contiguous.
  - The last checkpoint is step 1,500, written at 01:47 IST. All 30 model tensors are finite. SHA-256
    `69fd2d37…`.
  - There is no attempt-1 end record, because the process was killed.
- **Cause (Windows System log):**
  - User32 1074 at 01:56:37 and 01:56:48: Explorer.EXE initiated a power-off and then a restart on behalf of the
    user, reason "Other (Unplanned)";
  - Kernel-Power 109 at 01:56:57;
  - further user-initiated power-off and restart events at 01:58:48 and 02:05:50 (`netsh.exe`);
  - last boot at 02:11:05.

  This was not a battery event. At 02:15 the power line was online, with 88% charge.
- **Launcher exit:** the background shell reported exit status 4. The launcher's console log ends at "start
  swiglu_s3 attempt 1".
- **Frozen and reference hashes at 02:15 (unchanged):**
  - `analysis_plan.md` `317bdbd9…`;
  - `FROZEN.json` `b4769be3…`;
  - `deviations.md` `1533c2f8…`;
  - moa_s1–s3 final.pt `40cb6c46…` / `f7c93c04…` / `b3567ef7…`.

  The tracked tree is clean at `57d4c0f`.
- **Action:** re-run `scripts/qb_launch.py --profile swiglu_rep run` at the same HEAD. This is the same procedure as
  the swiglu_s1 incident, `results/qb/INCIDENT_20261210_battery_shutdown.md`. The launcher:
  - re-verifies swiglu_s2 against its postflight record;
  - resumes swiglu_s3 as attempt 2 from the step-1,500 checkpoint, restoring the model, optimiser, numpy RNG and
    torch RNG.

  The pre-shutdown records for steps 1,501–1,587 are kept, after the trainer's resume marker.
- **To verify after the run:** the recomputed steps 1,501–1,587 must match the superseded records bit for bit in
  lr, loss and gnorm.

## Outcome (appended 2026-12-11, after the run)

- **Launch 2:** `launch_20261211T021550_825519200.json` at `57d4c0f`, clean tree, on AC power. Its `.end.json`
  status is "complete", listing swiglu_s2 and swiglu_s3. The background shell exited 0.
  - swiglu_s2: re-verified against its postflight record ("skip swiglu_s2 (done, verified)").
  - swiglu_s3 attempt 2: resumed from the step-1,500 checkpoint (`{"event": "resume", "step": 1500}` at train-log
    line 1,588). Exit 0 in 31.53 min, ending 02:47:28 IST. `git_after` is `57d4c0f`, not dirty.
- **Resume check:** all 87 recomputed steps (1,501–1,587) match the superseded pre-shutdown records bit for bit in
  lr, loss and gnorm (0 mismatches). The post-resume records run contiguously to step 1,831. The interruption has no
  effect on the trained model.
- **Postflight:** `swiglu_s3.postflight.json` has `failures: []`, 1,831 expected steps, launch SHA `57d4c0f`.
  final.pt `7bcf33bb…`; 3,344,064 parameters.
- **Frozen and reference hashes after the run (unchanged):** `analysis_plan.md` `317bdbd9…`, `FROZEN.json`
  `b4769be3…`, `deviations.md` `1533c2f8…`, moa_s1–s3 final.pt `40cb6c46…` / `f7c93c04…` / `b3567ef7…`,
  swiglu_s2 final.pt `81c11b79…`.
