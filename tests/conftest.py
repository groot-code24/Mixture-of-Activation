import pytest
import torch

from moa_causal.models import LM, ModelConfig


@pytest.fixture
def tiny_cfg():
    return dict(vocab_size=97, d_model=32, n_layers=3, n_heads=4, d_ff=48, max_seq_len=24)


@pytest.fixture
def make_model(tiny_cfg):
    def _make(ffn="moa", seed=0, **kw):
        torch.manual_seed(seed)
        return LM(ModelConfig(ffn=ffn, **(tiny_cfg | kw))).eval()

    return _make


@pytest.fixture
def batch(tiny_cfg):
    g = torch.Generator().manual_seed(123)
    return torch.randint(0, tiny_cfg["vocab_size"], (3, 20), generator=g)
