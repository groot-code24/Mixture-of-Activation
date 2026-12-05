# Reimplementation decisions (MoA, arXiv 2605.26647)

No official code or checkpoints exist. Source: v1 HTML (26 May 2026). The current version (v3, 4 Nov
2026) could not be read as text; v1-derived details must be re-checked against v3.

| ID | Decision | Paper status |
|---|---|---|
| R1 | Gate input = FFN input a = RMSNorm(h) | Paper: gates take "x", the FFN input — consistent |
| R2 | sigmoid(u_kᵀa), no bias, one scalar per activation per token, shared across hidden channels | Eq. 9; sigmoid best (Table 2) |
| R3 | Dictionary GELU (exact erf), SiLU, ReLU², LeakyReLU (slope 0.01), tanh, ReLU on both branches; no identity | Table 1 "favor the largest dictionary"; Id membership for bi-sided ambiguous; LeakyReLU slope and GELU form unstated |
| R4 | Gate vectors N(0, 0.02²); LA coefficients init 1.0 | Stated |
| R5 | No weight decay on gate/mixing parameters | Unstated |
| R6 | Other weights N(0, 0.02²), residual-output projections N(0, (0.02/√(2L))²) | Unstated (GPT-2 convention) |
| R7 | Scale: d=192, L=4, ctx 256, 50M tokens on CPU fp32 | Paper: ≥0.12B, ctx 1024, batch 512×1024 — ~35× smaller model |

Controls (ours): `gain` and `comp` (see `src/moa_causal/models/ffn.py`). Their initial effective
activation weights equal MoA's at initialisation (0.5 each), unlike LA (1.0 each, as in the paper).
