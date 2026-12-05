"""Deterministic, resumable CPU trainer.

Optimiser (paper, dense): AdamW beta=(0.9, 0.95), weight decay 0.1, grad clip 1.0, linear warmup then
cosine decay to lr/20. Weight decay is applied to 2-D non-routing weights only (R5).
"""
from __future__ import annotations

import json
import math
import os
import time
from dataclasses import dataclass, asdict, field
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from ..models import LM, ModelConfig
from ..models.ffn import routing_param_names
from ..utils.manifest import build_manifest


@dataclass
class TrainConfig:
    run_id: str
    model: dict = field(default_factory=dict)
    seed: int = 0
    lr: float = 4e-3
    total_tokens: int = 50_000_000
    micro_batch: int = 16
    grad_accum: int = 4
    seq_len: int = 256
    warmup_frac: float = 0.02
    final_lr_frac: float = 0.05
    weight_decay: float = 0.1
    grad_clip: float = 1.0
    eval_every: int = 200
    eval_windows: int = 128
    ckpt_minutes: float = 15.0
    threads: int = 8
    data_dir: str = "data"
    out_dir: str = "results/runs"

    @property
    def tokens_per_step(self):
        return self.micro_batch * self.grad_accum * self.seq_len

    @property
    def total_steps(self):
        return max(1, self.total_tokens // self.tokens_per_step)


def lr_at(step: int, cfg: TrainConfig) -> float:
    warm = max(1, int(cfg.warmup_frac * cfg.total_steps))
    if step < warm:
        return cfg.lr * (step + 1) / warm
    prog = min(1.0, (step - warm) / max(1, cfg.total_steps - warm))
    lo = cfg.lr * cfg.final_lr_frac
    return lo + 0.5 * (cfg.lr - lo) * (1 + math.cos(math.pi * prog))


def make_optimizer(model: LM, cfg: TrainConfig):
    routing = routing_param_names(model)
    decay, no_decay = [], []
    for n, p in model.named_parameters():
        (decay if (p.dim() >= 2 and n not in routing) else no_decay).append(p)
    return torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg.weight_decay}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg.lr, betas=(0.9, 0.95), eps=1e-8,
    )


def eval_windows(stream: np.ndarray, n: int, T: int) -> torch.Tensor:
    """First n non-overlapping (T+1)-windows of a split (deterministic)."""
    n = min(n, (len(stream) - 1) // T)
    idx = np.arange(n)[:, None] * T + np.arange(T + 1)[None, :]
    return torch.from_numpy(stream[idx].astype(np.int64))


@torch.no_grad()
def evaluate(model: LM, windows: torch.Tensor, bs: int = 32) -> float:
    model.eval()
    tot, cnt = 0.0, 0
    for i in range(0, len(windows), bs):
        w = windows[i : i + bs]
        logits = model(w[:, :-1])
        tot += F.cross_entropy(logits.flatten(0, 1), w[:, 1:].flatten(), reduction="sum").item()
        cnt += w[:, 1:].numel()
    model.train()
    return tot / cnt


def train(cfg: TrainConfig) -> Path:
    torch.set_num_threads(cfg.threads)
    torch.use_deterministic_algorithms(True)
    out = Path(cfg.out_dir) / cfg.run_id
    out.mkdir(parents=True, exist_ok=True)
    ckpt_path = out / "checkpoint.pt"
    log_path = out / "train_log.jsonl"

    from ..data.wikitext import load_split

    train_stream = load_split(Path(cfg.data_dir), "train")
    dev = eval_windows(load_split(Path(cfg.data_dir), "dev"), cfg.eval_windows, cfg.seq_len)

    torch.manual_seed(cfg.seed)
    mcfg = ModelConfig(**cfg.model)
    model = LM(mcfg)
    opt = make_optimizer(model, cfg)
    rng = np.random.default_rng(cfg.seed + 1_000_003)
    step = 0

    if ckpt_path.exists():
        ck = torch.load(ckpt_path, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        rng.bit_generator.state = ck["np_rng"]
        torch.set_rng_state(ck["torch_rng"])
        step = ck["step"]
        print(f"resumed {cfg.run_id} at step {step}", flush=True)
        # log is append-only: records after this step from the crashed attempt are superseded
        with open(log_path, "a") as f:
            f.write(json.dumps({"event": "resume", "step": step}) + "\n")
    else:
        man = build_manifest(asdict(cfg) | {"model_resolved": mcfg.to_dict()},
                             {"n_params": model.num_params(), "total_steps": cfg.total_steps})
        (out / "manifest.json").write_text(json.dumps(man, indent=2))

    def save(final=False):
        ck = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
              "np_rng": rng.bit_generator.state, "torch_rng": torch.get_rng_state()}
        tmp = out / "checkpoint.tmp"
        torch.save(ck, tmp)
        os.replace(tmp, ckpt_path)
        if final:
            torch.save({"model": model.state_dict(), "model_config": mcfg.to_dict(), "step": step}, out / "final.pt")

    T, B = cfg.seq_len, cfg.micro_batch
    max_start = len(train_stream) - T - 1
    last_ck = time.time()
    t0, tok_seen = time.time(), 0
    model.train()
    while step < cfg.total_steps:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        loss_acc = 0.0
        for _ in range(cfg.grad_accum):
            starts = rng.integers(0, max_start, size=B)
            w = torch.from_numpy(train_stream[starts[:, None] + np.arange(T + 1)[None, :]].astype(np.int64))
            logits = model(w[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), w[:, 1:].flatten())
            (loss / cfg.grad_accum).backward()
            loss_acc += loss.item() / cfg.grad_accum
        if not math.isfinite(loss_acc):
            raise FloatingPointError(f"non-finite loss at step {step}")
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip).item()
        opt.step()
        opt.zero_grad(set_to_none=True)
        step += 1
        tok_seen += cfg.tokens_per_step
        rec = {"step": step, "lr": lr, "loss": loss_acc, "gnorm": gnorm}
        if step % cfg.eval_every == 0 or step == cfg.total_steps:
            rec["dev_loss"] = evaluate(model, dev)
            rec["tok_per_s"] = tok_seen / (time.time() - t0)
            print(json.dumps(rec), flush=True)
        with open(log_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        if time.time() - last_ck > cfg.ckpt_minutes * 60:
            save()
            last_ck = time.time()
    save(final=True)
    (out / "DONE").write_text(json.dumps({"step": step, "final_dev_loss": evaluate(model, dev)}))
    return out
