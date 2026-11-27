import glob
import os
import sys

import h5py

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.registries.models import Models

cell = glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-96__s0")[0]
f = h5py.File(os.path.join(cell, "weights.h5"), "r")
saved = [n.decode() if isinstance(n, bytes) else n for n in f.attrs["layer_names"]]
withw = [n for n in saved if len(f[n].attrs["weight_names"])]
cfg = Config.from_yaml(os.path.join(cell, "config.yaml"))
model = Models.build(cfg.MODEL_NAME, cfg)
mine = [l.name for l in model.layers if l.weights]
print("saved with weights", len(withw))
print("model with weights", len(mine))
print("saved only:", [n for n in withw if n not in mine])
print("model only:", [n for n in mine if n not in withw])
print(sys.path[:3])
print(withw)
print(mine)
