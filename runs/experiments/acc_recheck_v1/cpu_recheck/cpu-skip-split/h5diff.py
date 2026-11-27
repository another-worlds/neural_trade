import sys
from pathlib import Path
import h5py
import neural_trade  # noqa: F401
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.training.artifacts import _pin_legacy_input

d = Path(sys.argv[1])
with h5py.File(d / "weights.h5", "r") as h:
    g = h["model_weights"] if "model_weights" in h else h
    saved = [n.decode() if isinstance(n, bytes) else n for n in g.attrs["layer_names"]]
    saved_w = [n for n in saved if len(g[n].attrs.get("weight_names", [])) > 0]
cfg = _pin_legacy_input(Config.from_yaml(d / "config.yaml"), d / "config.yaml")
m = Models.build(cfg.MODEL_NAME, cfg)
mine = [l.name for l in m.layers if l.weights]
print("saved with weights", len(saved_w))
print("model with weights", len(mine))
print("only saved:", [n for n in saved_w if n not in mine])
print("only model:", [n for n in mine if n not in saved_w])
print("saved order:", saved_w)
