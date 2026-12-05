# MoA-Causal — Preregistered Analysis Plan (v1.0)

Status: frozen before any evaluation on the **test** split. The SHA-256 of this file is recorded in
`prereg/FROZEN.json` and in every analysis manifest. Any later change is a *deviation* and is logged
in `prereg/deviations.md` with date and reason; results affected by a deviation are labelled.

## 1. Questions

* **Q-A (dependence, inference-time).** In a trained bi-MoA model, how much predictive dependence on
  the gates is token-specific beyond the best constant gates; how much of it is lexical (token
  identity) vs contextual; and is it carried by per-token **gain** or per-token **composition**?
* **Q-B (benefit, training-time; PILOT).** Do MoA, the static mixture (LA), a gain-only control, a
  composition-only control and SwiGLU differ in terminal loss at matched data/steps? Single seed per
  arm on CPU: **descriptive only, no inferential claim.**

Q-A and Q-B are never combined into one conclusion.

## 2. Hypotheses (to test, not assumed)

* H-A1: Δ_adapt (optimal constant gates vs native, all layers) exceeds SESOI.
* H-A2: a token-identity-conditional gate table recovers most, but not all, of the native loss
  (i.e. routing is substantially but not purely lexical).
* H-A3 (motivated by MoA v1 Table 2: softmax bi-MoA = bi-LA, sigmoid bi-MoA better): fixing the
  per-token gain hurts more than fixing the per-token composition (Δ_gain > Δ_comp).
* Null outcomes for each are reported with equal prominence.

## 3. Data

WikiText-103-raw-v1, HF `Salesforce/wikitext` revision `b08601e04326c79dfdd32d625aee71d232d685c3`
(CC BY-SA 3.0 / GFDL). Splits by article: train (official train minus calibration carve-out), calibration
(official-train articles with sha256(title NUL index) mod 100 < 2; never trained on), dev (official
validation), test (official test). Byte-level BPE, vocab 8192, trained on train only. Packed streams
with one EOS between articles. Evaluation windows: all non-overlapping windows of 256 input tokens
(+1 target) from the start of each split. File hashes: `data/processed/wikitext103/manifest.json`
(copied into `prereg/FROZEN.json`).

Roles: calibration = all gate statistics, optimal constants, token tables, frequency quintiles.
dev = LR selection, shrinkage λ selection, debugging. test = final endpoints only.

## 4. Models

Llama-style decoder, d=192, 4 layers, 4 heads, d_ff=512, vocab 8192, context 256, tied embeddings.
FFN arms: `moa` (bi-MoA, sigmoid gates, dictionary GELU/SiLU/ReLU²/LeakyReLU/tanh/ReLU), `la`
(bi-LA static), `gain` (static composition × per-token sigmoid gain per branch), `comp` (per-token
softmax composition × static learned gain per branch), `swiglu`. Reimplementation decisions R1–R5:
`docs/architecture/reimplementation_decisions.md`.

Training: AdamW (0.9, 0.95), wd 0.1 on 2-D non-routing weights, clip 1.0, warmup 2%, cosine to
lr/20, 16,384 tokens/step, fp32, deterministic algorithms, 8 threads.

LR selection: grid {2e-3, 4e-3, 8e-3} for `swiglu`, `la`, `moa` on 3M-token runs (seed 0); pick the
lowest final dev loss (on the trainer's fixed 128 dev windows); if two are within 0.005 nats pick the
lower LR; if the best is at a grid edge, add one point (×2 or ÷2) once. `gain` and `comp` use the
`moa` LR (their initial gate scale is matched to MoA). Main runs: 30M tokens (≈9 tokens/parameter
total, ≈17 per non-embedding parameter). Q-A models: `moa` seeds 1, 2, 3. Q-B pilot: `la`,
`swiglu`, `gain`, `comp` seed 1 (as compute allows, in that order). Order of execution: sweep →
`moa` s1–s3 → Q-A on test → `la`, `swiglu`, `gain`, `comp`.

## 5. Interventions (on gate tensors only; all constants from calibration)

| ID | Definition |
|---|---|
| E1a | global mean gate (all layers, tokens) |
| E1b | per-layer mean gate |
| E1c | per-layer mean gain × dominant-activation frequency |
| E1d | optimal constants c* = σ(θ) minimising calibration NLL, model frozen; fit jointly for all layers (Adam lr 0.05, 300 steps × 16 windows, seed 0) and separately per layer for E4 |
| E1e | token-ID-conditional mean of the *input* token at that position, shrunk to the layer mean with λ ∈ {1, 10, 100, 1000} chosen on dev |
| E2 | native gates permuted over positions: `across`, `within` (window), `position` (same t), `token` (same input id); `joint` (one permutation for all layers) vs `indep`; permutation seeds 0–4 (all-layer), 0–2 (single-layer) |
| E3-gain | keep composition p(a), fix gain to calibration mean gain |
| E3-comp | keep gain s(a), fix composition to calibration mean composition |
| E3-dose | gate coordinate k ← clip(g_k + δ, 0, 1), δ ∈ {−0.2, −0.1, +0.1, +0.2}, each layer × 12 coordinates, on the first 128 test windows; `moa` seed 1 only (exploratory) |
| E3-swap | within each branch swap largest and smallest gate |
| E4 | E1b, E1d (per-layer fit), E2-across, E3-gain, E3-comp applied to one layer at a time; total effect (downstream recomputed) and direct effect (downstream clamped to native) |
| H (exploratory) | freeze gates at c*, fine-tune all other weights on 1M train tokens at lr = 0.1×peak constant; control = native model fine-tuned identically |

## 6. Outcomes and statistics

Per-token outcome at (window n, position t) = prediction of token t+1. ΔNLL = NLL_int − NLL_native
(positive = worse). Also KL(native‖int), top-1 flip, top-5 overlap, final residual-norm ratio.

**SESOI = 0.005 nats/token** (half the smallest MoA improvement reported in v1).

Within a model: window-cluster bootstrap (B = 10,000, percentile 95% CI), two-sided sign-flip
randomisation test on window-level paired differences (10,000 flips), d_z on window means, TOST
(90% CI inside ±SESOI). Across models: each seed analysed separately; claims require agreement
across all three seeds.

**PE-A (primary, Q-A):** Δ_adapt = ΔNLL(E1d all-layer joint fit) on test. Holm across the 3 seeds.
* *Supported*: every seed Holm-p < 0.05 and mean > SESOI.
* *Redundant*: every seed TOST-equivalent within ±SESOI.
* *Inconclusive*: otherwise.

**Secondary family (Holm within family, per seed):**
* S1 lexical share: ΔNLL(E1e) and the ratio ΔNLL(E1e)/Δ_adapt (bootstrap CI).
* S2 gain vs composition: L(E3-gain) − L(E3-comp), paired (H-A3).
* S3 context alignment: ΔNLL(E2 `token`, joint) — does any context information survive token-matched shuffling?

**Exploratory (Benjamini–Hochberg FDR 0.05 across all remaining tests):** E1a–c, all other E2
variants, E3-dose/swap, E4 layer and total-vs-direct contrasts, E5 categories, OOD, H, Q-B pilot.

**PE-B (Q-B pilot):** final test loss differences between arms, single seed: reported with
token-bootstrap CIs that capture evaluation noise only; explicitly *not* evidence about training
variance. No hypothesis test is declared for Q-B.

## 7. Token categories (E5) — of the *target* token, fixed before test evaluation

`eos`; `number` (decoded token contains a digit); `punct` (all non-space chars are Unicode P* or S*);
`word_initial` (leading byte-level space, rest alphabetic); `continuation` (no leading space,
alphabetic); `cap_mid` (word-initial, first letter uppercase, previous token not in {'.', '!', '?',
EOS} and not a header '='); calibration-frequency quintiles by token mass (q1 = most frequent);
position bins t ∈ [0,16), [16,64), [64,256).

Analysis: for each intervention in {E1d, E1e, E2-across-joint, E3-gain, E3-comp}, OLS of per-token
ΔNLL on the category indicator + native NLL + log calibration frequency + position-bin dummies,
window-clustered (CR1) SEs; report β_category, BH across categories × interventions × seeds.
Categories are descriptive strata, not causal variables.

## 8. Fidelity / precondition checks (reported, not used to select results)

P1: does `moa` beat `swiglu` on dev/test at our scale (Q-B pilot)? If not, Q-A is still reported but
framed as "dependence of a model that does not benefit".
P2: native-patch reproduces native outputs bit-exactly (test suite).

## 9. Amendments made before freezing (no model results existed)

Measured CPU throughput (smoke runs, 40 steps): MoA ≈1,830 tok/s, SwiGLU ≈2,540 tok/s — below the
planning estimate (2,000–3,000). A fused mixing kernel was tried and was 2.8× slower, so it was not
adopted. Measured evaluation cost ≈78 s per condition on the full test split. To fit the 72-hour
window, following the planned fallback: main budget 50M → 30M tokens; sweep 5M → 3M tokens; E2
permutation seeds 10 → 5 (all-layer) and 5 → 3 (single-layer); dose grid 6 → 4 values on 128
windows, seed 1 only. Data preparation bug fixed before any training: in-paragraph equation lines
were mis-detected as article headers (test had 62 "articles" instead of 60); now 60/60.

## 10. Out of scope / will not be done

No selection of seeds, windows, or metrics after seeing test results. No test-split use for any
fitting or tuning. Test evaluation runs exactly once per (model, intervention, seed); reruns only
for crashes, logged.
