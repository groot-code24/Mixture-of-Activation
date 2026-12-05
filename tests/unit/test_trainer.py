"""Trainer: a crash + resume from checkpoint must reproduce the uninterrupted run bit-exactly;
different seeds must give different models; DONE only after a completed run."""
import json

import numpy as np
import pytest
import torch

from moa_causal.train import trainer as tr

MODEL = dict(vocab_size=97, d_model=32, n_layers=2, n_heads=4, d_ff=48, max_seq_len=16, ffn="moa")


@pytest.fixture
def data_dir(tmp_path):
    d = tmp_path / "data" / "processed" / "wikitext103"
    d.mkdir(parents=True)
    rng = np.random.default_rng(0)
    rng.integers(0, 97, 20_000).astype(np.uint16).tofile(d / "train.u16")
    rng.integers(0, 97, 2_000).astype(np.uint16).tofile(d / "dev.u16")
    return tmp_path / "data"


def cfg(data_dir, out, run_id, seed=1):
    return tr.TrainConfig(run_id=run_id, model=MODEL, seed=seed, lr=3e-3, micro_batch=4, grad_accum=2,
                          seq_len=16, total_tokens=4 * 2 * 16 * 12, eval_every=4, eval_windows=8,
                          ckpt_minutes=0.0, threads=2, data_dir=str(data_dir), out_dir=str(out))


def weights(path):
    return torch.load(path, weights_only=False)["model"]


def test_resume_is_bit_exact(data_dir, tmp_path, monkeypatch):
    out = tmp_path / "runs"
    ref = tr.train(cfg(data_dir, out, "ref"))

    real, calls = torch.nn.utils.clip_grad_norm_, {"n": 0}

    def crash_at_6(*a, **k):
        calls["n"] += 1
        if calls["n"] == 6:
            raise RuntimeError("simulated crash")
        return real(*a, **k)

    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", crash_at_6)
    with pytest.raises(RuntimeError):
        tr.train(cfg(data_dir, out, "crash"))
    assert not (out / "crash" / "DONE").exists() and not (out / "crash" / "final.pt").exists()
    monkeypatch.setattr(torch.nn.utils, "clip_grad_norm_", real)
    res = tr.train(cfg(data_dir, out, "crash"))

    a, b = weights(ref / "final.pt"), weights(res / "final.pt")
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert json.loads((ref / "DONE").read_text()) == json.loads((res / "DONE").read_text())
    log = [json.loads(line) for line in (res / "train_log.jsonl").read_text().splitlines()]
    assert {"event": "resume", "step": 5} in log


def test_seeds_differ(data_dir, tmp_path):
    out = tmp_path / "runs"
    a = weights(tr.train(cfg(data_dir, out, "s1", seed=1)) / "final.pt")
    b = weights(tr.train(cfg(data_dir, out, "s2", seed=2)) / "final.pt")
    assert not torch.equal(a["tok.weight"] if "tok.weight" in a else next(iter(a.values())),
                           b["tok.weight"] if "tok.weight" in b else next(iter(b.values())))
