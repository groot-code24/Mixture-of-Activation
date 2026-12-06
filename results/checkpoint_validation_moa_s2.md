# Checkpoint validation: moa_s2

Date: 2026-12-06. Harness: `scripts/validate_qa_pipeline.py ckpt --runs moa_s2 --threads 1` (the same harness as for moa_s1). Machine-readable result: `results/qa_validation/ckpt_moa_s2.json`. Log: `results/qa_validation_ckpt_moa_s2.log`. Data files opened: `bpe8192.json`, `dev.u16` only (no test data).

**Result: 11 pass, 0 fail.**

| Check | Result | Detail |
|---|---|---|
| Tokenizer sha256 = FROZEN.json | PASS | fa6dbdb3942df574… |
| DONE and final.pt present | PASS | |
| Architecture = prereg Section 4 (checkpoint and manifest) | PASS | d=192, L=4, 4 heads, d_ff=512, vocab 8192, ctx 256, ffn moa |
| Training config | PASS | lr 0.002, 30,000,000 tokens, seed 2, 16,384 tokens/step |
| Tokenizer/data hashes in manifest = FROZEN.json | PASS | vocab 8192 |
| Training complete | PASS | final step = DONE step = checkpoint step = planned = 1831; 0 resumes |
| Training log finite | PASS | |
| All weights finite | PASS | |
| Loads strictly; parameter count = manifest | PASS | 3,353,280 parameters |
| Final dev loss reproduces DONE | PASS | 4.022983 vs 4.022983 |
| Deterministic evaluation, gate shape and range | PASS | two passes bit-identical; gates in (0, 1) |

## Provenance

- final.pt sha256: `f7c93c04cf1e08b29a6efa198df9d2e87c5c38c5d85819b9506a3d44765687bd`
- Training git: `2c3d62f19309fb8f201fac3e0d643ce898a0a124`, dirty: false
- DONE: `{"step": 1831, "final_dev_loss": 4.022982656955719}`
- Queue log: `end moa_s2 rc=0 292.6 min`. Uninterrupted (no resume). Wall-clock time is inflated by CPU sharing with the validation-harness self-test (afternoon of 2026-12-06); it does not affect the numerics.
