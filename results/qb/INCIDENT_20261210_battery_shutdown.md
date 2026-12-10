# Incident: Q-B queue interrupted by a critical-battery shutdown (2026-12-10)

Untracked note, written before the resume. It will be summarised in the ledger (L14) after the queue ends;
tracked files are not edited while training runs.

- **Launch 1:** `results/qb/provenance/launch_20261209T231350_064998500.json`, HEAD `8410bfe`, clean tree.
- **la_s1:** attempt 1 completed (exit 0, 309.24 min, 04:23:10 IST). Postflight recorded with no failures
  (final.pt `8c1f14c8…`, 1,831 steps, trainer dev loss 4.0856 on 128 windows).
- **swiglu_s1:** attempt 1 started at 04:23 IST. Its last train-log record is step 1,068 of 1,831. The last
  checkpoint is step 957, written 05:53 IST. There is no attempt-1 end record, because the process was killed
  by the shutdown.
- **Cause (Windows System log):**
  - Kernel-Power 524 "Critical Battery Trigger Met" at 06:03:51;
  - User32 1074: winlogon powered off the machine on behalf of SYSTEM at 06:03:58;
  - Kernel-Power 109 at 06:04:03;
  - boot at 06:32:59.

  The machine was running on battery. At 06:40 it was back on AC (PowerLineStatus Online) at 10% charge.
- **Launcher exit:** the background shell reported exit status 4. The launcher's console log ends at
  "start swiglu_s1 attempt 1".
- **Checkpoint check (read only):** step 957; all model tensors finite. The train log has 1,068 contiguous step
  records (1–1,068).
- **Action:** re-run `scripts/qb_launch.py run` at the same HEAD. The launcher:
  - re-verifies la_s1 against its postflight record;
  - resumes swiglu_s1 as attempt 2 from the step-957 checkpoint (the trainer restores the model, optimiser, numpy
    RNG and torch RNG);
  - leaves the pre-shutdown log records for steps 958–1,068 superseded but kept, after the trainer's
    `{"event":"resume"}` marker.
- **Precedent:** moa_s1 resumed at step 1,413 after a shutdown. The recomputed overlap steps were bit-identical
  (results/research_execution_log.md, lines 45–46 and 83).
- **To verify after the run:** the recomputed steps 958–1,068 match the superseded records bit for bit (loss,
  gnorm, lr).
