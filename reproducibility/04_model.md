# D. Model

Code: `src/moa_causal/models/transformer.py` (backbone) and `src/moa_causal/models/ffn.py` (FFN variants). Choices the
source paper leaves open are recorded as decisions R1–R7 in `docs/architecture/reimplementation_decisions.md`. The
study reimplements MoA from the text of the source paper's v1; no code was released, and v3 of the paper was not read.

## Backbone (all arms)

| Setting | Value |
|---|---|
| Architecture | Llama-style decoder: pre-norm RMSNorm, rotary position embeddings (θ = 10,000), tied input/output embeddings |
| Layers | 4 |
| Model width d | 192 |
| Attention heads | 4 |
| FFN hidden width d_ff | 512 |
| Vocabulary | 8,192 |
| Context length | 256 |

## FFN variants (the only difference between arms)

For FFN input a = RMSNorm(h): y = W₁a and z = W₂a (both in ℝ^512), output W₃[·].

| Arm | FFN | Parameters |
|---|---|---|
| `moa` | bi-MoA: W₃[(Σₖ ρₖ(a) φₖ(y)) ⊙ (Σₖ πₖ(a) φₖ(z))], with ρₖ(a) = σ(vₖᵀa), πₖ(a) = σ(uₖᵀa): sigmoid gates without bias, one scalar per activation, per branch and per token | 3,353,280 |
| `la` | bi-LA: input-independent learned coefficients (init 1.0) | 3,344,112 |
| `gain` | static learned composition × per-token sigmoid gain per branch | 3,345,648 |
| `comp` | per-token softmax composition × static learned gain per branch (init K/2) | 3,353,288 |
| `swiglu` | SwiGLU with the same W₁, W₂, W₃ shapes | 3,344,064 |

Parameter counts are read from `n_params` in each training manifest. `gain` and `comp` are this study's controls, not
part of the source paper; their initial effective activation weights equal MoA's (0.5 each).

**Activation dictionary (K = 6):** GELU (exact), SiLU, ReLU², LeakyReLU (slope 0.01), tanh, ReLU.

**MoA gates:** gate input = FFN input; gate initialisation N(0, 0.02²); no weight decay on gate parameters. Each
token carries a gate vector g ∈ (0,1)¹² per layer (6 activations × 2 branches).

**Gain/composition decomposition** (used by interventions E3): per branch, gain s = Σₖ gₖ and composition p = g / s,
so g = s·p exactly.

## Training configuration (identical for all nine analysis runs)

| Setting | Value |
|---|---|
| Optimiser | AdamW, β = (0.9, 0.95), ε = 1e-8 |
| Weight decay | 0.1 on 2-D non-gating weights only |
| Learning rate | 0.002 for every arm (selection: `05_training_and_evaluation.md`) |
| Schedule | linear warm-up over 2% of steps, cosine decay to 0.05 × LR |
| Batch | 16 sequences × 4 accumulation steps × 256 tokens = 16,384 tokens per step |
| Budget | 30,000,000 tokens = 1,831 steps |
| Gradient clipping | 1.0 |
| Precision, threads | fp32, deterministic algorithms, 8 threads |
| Checkpointing | `checkpoint.pt` every 15 minutes of wall time and at the end; `final.pt` at the end |
| Dev monitoring | every 100 steps on 128 fixed dev windows |

The resolved configuration of each run is `configs/train/resolved/<run>.yaml`, written at launch from
`configs/train/base.yaml` plus the queue file's overrides. **`base.yaml` still lists `lr: 0.004` and
`total_tokens: 50000000`; these defaults were overridden by every queue file (LR 0.002, 30M tokens) and are documented
as stale in `docs/errata_2026-12-10_scale_defaults.md`.** The values a run actually used are in its resolved
configuration and its training manifest (`config`), and the Q-B launcher's postflight checks verified them.

| Run | Queue | Seed | FFN | Purpose |
|---|---|---|---|---|
| `moa_s1`, `moa_s2`, `moa_s3` | `main_qa.queue` | 1, 2, 3 | moa | Q-A (confirmatory) |
| `la_s1`, `swiglu_s1`, `gain_s1`, `comp_s1` | `pilot_qb.queue` | 1 | la, swiglu, gain, comp | Q-B pilot (descriptive) |
| `swiglu_s2`, `swiglu_s3` | `swiglu_rep.queue` | 2, 3 | swiglu | D7 replication (exploratory, post hoc) |
| `sweep_<arm>_lr<x>` (12 runs) | `lr_sweep.queue`, `lr_extension.queue` | 0 | moa, la, swiglu | LR selection, 3M tokens each |
| `smoke_moa`, `smoke_swiglu` | `smoke.queue` | 0 | moa, swiglu | pipeline smoke test; not analysed |
