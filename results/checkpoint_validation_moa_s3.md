# Checkpoint validation: moa_s3

Date: 2026-12-07. Harness: `scripts/validate_qa_pipeline.py ckpt --runs moa_s3 --threads 4` (the same harness as for moa_s1 and moa_s2; 4 threads because training had ended). Machine-readable result: `results/qa_validation/ckpt_moa_s3.json`. Log: `results/qa_validation_ckpt_moa_s3.log`. Data files opened: `bpe8192.json`, `dev.u16` only (no test data).

**Result: 11 pass, 0 fail.**

| Check | Result | Detail |
|---|---|---|
| Tokenizer sha256 = FROZEN.json | PASS | fa6dbdb3942df574… |
| DONE and final.pt present | PASS | |
| Architecture = prereg Section 4 (checkpoint and manifest) | PASS | d=192, L=4, 4 heads, d_ff=512, vocab 8192, ctx 256, ffn moa |
| Training config | PASS | lr 0.002, 30,000,000 tokens, seed 3, 16,384 tokens/step |
| Tokenizer/data hashes in manifest = FROZEN.json | PASS | vocab 8192 |
| Training complete | PASS | final step = DONE step = checkpoint step = planned = 1831; 0 resumes |
| Training log finite | PASS | |
| All weights finite | PASS | |
| Loads strictly; parameter count = manifest | PASS | 3,353,280 parameters |
| Final dev loss reproduces DONE | PASS | 4.036029 vs 4.036029 |
| Deterministic evaluation, gate shape and range | PASS | two passes bit-identical; gates in (0, 1) |

## Provenance

- final.pt sha256: `b3567ef7d6d4802cca5d6ddfe31ae7d46cbb07f7a42eae2ae8d7f9d6aabdc305`
- Training git: `2c3d62f19309fb8f201fac3e0d643ce898a0a124`, dirty: false
- DONE: `{"step": 1831, "final_dev_loss": 4.036029100418091}`
- Queue log: `end moa_s3 rc=0 286.7 min`. Uninterrupted (no resume).
