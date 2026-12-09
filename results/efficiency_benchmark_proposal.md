# Stage 6: efficiency benchmark proposal (PROPOSAL ONLY — nothing was run)

Date: 2026-12-09. HEAD `11ba4c7`. No benchmark, timing run, training or evaluation was performed for this
document. Labels: **FACT** (cited), **ESTIMATE**, **PROPOSAL**, **UNVERIFIED**, **OPEN**.

**Status.** The preregistration contains no efficiency question, endpoint or protocol (`results/final_source_of_truth_audit.md`
item 5). Every throughput number in the repository is a by-product of training or evaluation runs and is
preliminary. No statement that one arm is faster or slower than another is currently supported by a controlled
measurement. Any benchmark run under the protocol below would be a new **exploratory** measurement, specific to
this machine and implementation, and needs explicit authorisation first.

## 1. Existing throughput measurements (all preliminary)

| # | Measurement | Values | Source | Status |
|---|---|---|---|---|
| M1 | 40-step smoke runs, 8 threads | moa 1,816–1,844 tok/s; swiglu 2,472–2,545 tok/s (2 readings each); plan §9 rounds to ≈1,830 vs ≈2,540 | `results/runs/smoke_{moa,swiglu}/train_log.jsonl`; `prereg/analysis_plan.md` l. 126 | Preliminary: 2 readings, 40 steps, warm-up included |
| M2 | 3M-token LR-sweep runs, 8 threads, logged at steps 100 and 183 | moa 1,727–1,920; la 1,687–2,064 (plus one standby-throttled run at 55–98); swiglu 2,177–2,806 tok/s across LRs | `results/runs/sweep_*/train_log.jsonl` | Preliminary. The LR does not change the compute, yet swiglu varies by 29% across its 4 runs: this spread is machine noise |
| M3 | 3M-token sweep wall times | moa 26.5–28.3 min; la 24.5–29.8 min (+ one 511.7 min); swiglu 18.1–23.6 min | `results/sweep_queue.log`, `results/lr_extension_queue.log` | Preliminary; includes evaluation and checkpoint I/O |
| M4 | 30M-token moa training | median logged tok/s 1,548 (s1), 1,576 (s2), 1,865 (s3); minimum 889; wall 292.6 min (s2), 286.7 min (s3) | `results/runs/moa_s*/train_log.jsonl`, `results/main_qa_queue*.log` | Same architecture, three runs, 20% spread in median throughput: machine noise |
| M5 | Fused mixing kernel "2.8× slower" | — | plan §9 l. 127; `docs/IMPLEMENTATION_STATUS.md` l. 240 | **UNVERIFIED**: no code, log or raw timing in the repository |
| M6 | Evaluation cost per full-test condition | plan §9 says ≈78 s; measured at Gate B 84–109 s at 4 threads; dose conditions 8–10.5 s (128 windows); one batch took 5,879 s | plan l. 128; ledger L4–L5 | 78 s **UNVERIFIED** (no source); the 5,879 s stall's cause **UNVERIFIED** |
| M7 | Standby throttling | training dropped to ~55 tok/s under Windows Modern Standby (Kernel-Power 506/507, 2026-12-05) | `scripts/keep_awake.py` docstring | Documented cause of the 511.7-min run |

How `tok_per_s` is computed (FACT): `src/moa_causal/train/trainer.py:166`,
`tok_seen / (time.time() - t0)`, i.e. cumulative since the process (or resume) started. It includes the
128-window dev evaluation every 100 steps, checkpoint writes every 15 minutes, data loading and Python overhead.

## 2. Why these are not a controlled comparison

1. **Not designed as measurements.** They are side effects of training and evaluation, with no warm-up
   separation, no repetitions and no fixed measurement window.
2. **Contaminated metric.** Cumulative tok/s mixes forward/backward/optimizer time with evaluation, checkpoint
   I/O and startup.
3. **Uncontrolled machine state.** Runs happened at different times under different load, power and thermal
   states; standby throttling is documented (M7) and an unexplained stall exists (M6).
4. **Noise exceeds the effect of interest.** Identical-compute runs vary by 20–29% (M2, M4); the apparent
   moa/swiglu gap in M1 is of similar size.
5. **Thread oversubscription.** Training used 8 threads on 4 physical cores (SMT); evaluation used 4. Neither
   was varied systematically.
6. **Incomplete coverage.** `gain` and `comp` have never been run (no number at all); `la` only in sweeps.
7. **Implementation, not architecture.** The MoA mixing is an unfused reference implementation
   (`src/moa_causal/models/ffn.py`, `mix`). Timings describe this code on this CPU, not the architecture's
   intrinsic cost.
8. **Not preregistered.** No efficiency endpoint exists, so no number may be presented as a study result.

## 3. Proposed protocol (PROPOSAL)

### 3.1 Scope and question

Exploratory, descriptive: "On this machine and with this implementation, what are the forward (inference) and
training-step costs of the five FFN arms at the study's model size?" No hypothesis test. No claim about other
hardware, GPUs, larger models or optimised kernels.

### 3.2 Controls

| Control | Proposed setting |
|---|---|
| Hardware | This machine only; record CPU string, core/thread count, RAM, BIOS/power plan; AC power; lid open; `keep_awake.py` active; no other user workload; Windows Defender real-time scanning and indexing state recorded (ideally paused, OPEN) |
| Software | `.venv`: Python 3.10.11, torch 2.11.0+cpu, numpy 2.2.6 (from run manifests); record `torch.__config__.show()`, `torch.__config__.parallel_info()`, MKL/oneDNN versions, and env vars `OMP_NUM_THREADS`, `MKL_NUM_THREADS` |
| Code | One clean HEAD, recorded; benchmark script committed before running (authorisation needed) |
| Model | d = 192, L = 4, 4 heads, d_ff = 512, vocab 8192, tied embeddings: the study configuration for all five arms (`moa`, `la`, `gain`, `comp`, `swiglu`) |
| Weights | Primary: deterministic random init (seed 0) for all arms, so every arm is measured identically. Sanity check: `moa_s1/final.pt` vs random-init `moa` must time the same; a difference would point to denormals |
| Denormals | `torch.set_flush_denormal(True)` in both modes, recorded (OPEN: or measure both settings) |
| Precision | fp32 (the study's precision); no autocast, no quantisation |
| Determinism | Measure with `torch.use_deterministic_algorithms(True)` as in training; optionally also False, reported separately |
| Inputs | Synthetic token ids from a fixed RNG seed (no dataset access, no test split). CPU dense-compute cost does not depend on token identity |
| Batch / sequence | Inference: batch {1, 16, 64} × seq 256; plus seq {64, 128} at batch 16. Training step: micro-batch 16 × seq 256 (the study's micro-batch), forward + backward + AdamW step, gradient clipping on |
| Threads | `torch.set_num_threads` ∈ {1, 4, 8} with `set_num_interop_threads(1)`; 4 = physical cores, 8 = SMT, 1 = single-core baseline |
| Process isolation | Each (arm, mode, threads, shape) cell in a fresh process |
| Warm-up | 20 iterations discarded (oneDNN primitive creation, allocator warm-up); report the warm-up duration separately |
| Repetitions | 100 timed iterations per process (training: 30), timed individually with `time.perf_counter_ns()`; `torch.no_grad()` and `model.eval()` for inference |
| Replication | Each cell in ≥ 5 separate processes, arms interleaved in a randomised, balanced order (seeded) across rounds, so drift affects all arms equally |
| Cool-down | Fixed idle gap (e.g. 30 s) between processes; record CPU temperature or clock if available (UNVERIFIED that it can be read on this machine) |

### 3.3 Metrics

* **Throughput:** tokens/s = batch × seq / iteration time; per process the median over iterations; across
  processes the median and IQR of process medians.
* **Latency:** per-iteration time p50, p95, p99 (inference); per-step time for training.
* **Memory:** peak resident set size per process (Windows `GetProcessMemoryInfo` PeakWorkingSetSize, or
  `psutil` if installed — UNVERIFIED availability), and parameter + optimizer-state bytes computed analytically.
* **Variability:** within-process coefficient of variation, between-process spread, and the ratio of each arm to
  `swiglu` and to `moa` with a bootstrap interval over **processes** (not iterations, which are dependent).
* **Analytic cost:** matmul FLOPs per token per layer and the count of elementwise activation evaluations, so
  readers can separate arithmetic cost from implementation overhead. For orientation (FACT by arithmetic): the
  three projections cost 2 × 3 × 192 × 512 = 589,824 FLOPs per token per layer in every arm; MoA's gate adds
  2 × 192 × 12 = 4,608 (0.8%); the bi-sided arms evaluate 6 activations on each of 2 branches × 512 channels
  versus 1 SiLU for SwiGLU.
* **Profiler breakdown (optional):** `torch.profiler` table of top operators for one iteration per arm.

### 3.4 Comparison models

All five arms at identical configuration: `moa` (reference), `swiglu` (standard baseline), `la` (static mixture,
same 12-activation cost without the gate), `gain` and `comp` (controls). `la` vs `moa` isolates the gate's cost;
`swiglu` vs `la` isolates the multi-activation mixing cost.

### 3.5 Reporting format

1. Environment JSON (hardware, OS build, software versions, env vars, git sha, power plan, Defender state).
2. Raw CSV: one row per timed iteration (arm, mode, threads, batch, seq, process id, round, iteration, ns).
3. Summary table per (mode, threads, batch, seq): for each arm, median tok/s [IQR over processes], p50/p95
   latency, peak RSS, ratio to swiglu [bootstrap CI over processes], n processes × n iterations.
4. One figure: tok/s per arm by thread count, process medians as points.
5. Mandatory caption: "Exploratory, single machine (CPU, fp32), unfused reference implementation; not a
   property of the architecture on other hardware; not preregistered."

### 3.6 Estimated cost (ESTIMATE)

Inference cells: 5 arms × 3 thread counts × 5 shapes × 5 processes = 375 processes at ≈ 10–30 s each ≈ 1–3 h.
Training cells: 5 × 3 × 1 × 5 = 75 processes at ≈ 1–2 min each ≈ 1.5–2.5 h. Total ≈ 3–6 h including idle gaps.
Uncertain: single-thread cells are the slowest.

## 4. Limitations and noise sources

* CPU frequency scaling (turbo, thermal throttling), power plan and battery state.
* Windows background activity: Defender scans, search indexing, updates, other applications.
* SMT contention at 8 threads; OS scheduler placement (no core pinning is planned; OPEN whether to use affinity).
* Memory allocator behaviour and page faults; first-call oneDNN primitive creation (handled by warm-up).
* Denormal arithmetic with trained weights (handled by the flush setting and the sanity check).
* Timer resolution and Python/GC overhead at very short iterations (batch 1); report these cells with care.
* Results reflect this implementation; an optimised or fused kernel, or a GPU, could change rankings.
* Synthetic inputs exclude data-loading cost, which is not part of the architecture comparison.
* One machine: no claim of portability.

## 5. Decisions needed before any benchmark (OPEN)

1. Whether to run the benchmark at all, and whether before or after Q-B training (they must not overlap: a
   benchmark during training would corrupt both).
2. Approval of the grid (threads, shapes, repetitions), the weight choice and the denormal setting.
3. Whether to pause Defender/indexing and use CPU affinity.
4. Authorisation to add and commit a benchmark script (new code, separate from the frozen evaluation code).
5. Where results are reported: as an exploratory appendix, explicitly outside the preregistered study.
