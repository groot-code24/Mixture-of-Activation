# Checkpoint validation: moa_s1

Date: 2026-12-06. Harness: `scripts/validate_qa_pipeline.py ckpt --runs moa_s1 --threads 1`. Machine-readable result: `results/qa_validation/ckpt_moa_s1.json`. Log: `results/qa_validation_ckpt_moa_s1.log`. Data files opened: `bpe8192.json`, `dev.u16` only (no test data).

**Result: 11 pass, 0 fail.**

| Check | Result | Detail |
|---|---|---|
| Tokenizer sha256 = FROZEN.json | PASS | fa6dbdb3942df574… |
| DONE and final.pt present | PASS | |
| Architecture = prereg Section 4 (checkpoint and manifest) | PASS | d=192, L=4, 4 heads, d_ff=512, vocab 8192, ctx 256, ffn moa |
| Training config | PASS | lr 0.002, 30,000,000 tokens, seed 1, 16,384 tokens/step |
| Tokenizer/data hashes in manifest = FROZEN.json | PASS | vocab 8192 |
| Training complete | PASS | final step = DONE step = checkpoint step = planned = 1831; 1 resume |
| Training log finite | PASS | |
| All weights finite | PASS | |
| Loads strictly; parameter count = manifest | PASS | 3,353,280 parameters |
| Final dev loss reproduces DONE | PASS | 4.044254 vs 4.044254 |
| Deterministic evaluation, gate shape and range | PASS | two passes bit-identical; gates [4, 8, 256, 12] in (0, 1) |

## Provenance

- final.pt sha256: `40cb6c46abc627a40253547de7cbc34c7660256569ba015b93611a2c2505537c`
- Training git: `2c3d62f19309fb8f201fac3e0d643ce898a0a124`, dirty: false
- DONE: `{"step": 1831, "final_dev_loss": 4.044253945350647}`

## Interruption and resume

The run was interrupted by a machine shutdown on 2026-12-06 at 01:10 (log step 1434, last checkpoint step 1413), and resumed from the step-1413 checkpoint at 13:20 (`{"event": "resume", "step": 1413}` in `train_log.jsonl`). All 21 steps logged both before and after the resume (1414–1434) have bit-identical loss and gradient norm. The pre-interruption log covers steps 1–1434 contiguously; the post-resume log covers 1414–1831 contiguously. The resumed run is therefore numerically the same as an uninterrupted run, up to the precision of the logged values. Wall-clock training time is not comparable to the other seeds. Details: `results/research_execution_log.md` (Incident).
