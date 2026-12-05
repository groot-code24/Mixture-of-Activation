"""Train one model from a YAML run spec: python scripts/train.py configs/train/<file>.yaml [key=value ...]"""
import sys
from pathlib import Path

import yaml

from moa_causal.train.trainer import TrainConfig, train

if __name__ == "__main__":
    spec = yaml.safe_load(Path(sys.argv[1]).read_text())
    for kv in sys.argv[2:]:
        k, v = kv.split("=", 1)
        spec[k] = yaml.safe_load(v)
    out = train(TrainConfig(**spec))
    print("done", out)
