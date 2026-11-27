"""NT-305 smoke check: the cell's stored predictions load; weights.h5 carries the frozen statistics."""
import json
import os
import sys
from pathlib import Path

os.environ["CUDA_VISIBLE_DEVICES"] = "-1"
import neural_trade  # noqa: F401
import numpy as np

from neural_trade.core.config import Config
from neural_trade.models.layers.trunk_input_norm import find_trunk_input_norm
from neural_trade.registries.models import Models

run = Path(sys.argv[1])
print("files:", sorted(p.name for p in run.iterdir()))
for f in sorted(run.glob("predictions*.npz")):
    z = np.load(f, allow_pickle=False)
    print(f.name, {k: z[k].shape for k in z.files})
cfg = Config.from_yaml(run / "config.yaml")
print("TRUNK_INPUT_NORM in config.yaml:", cfg.TRUNK_INPUT_NORM)
import h5py
with h5py.File(str(run / "weights.h5"), "r") as h:
    names = []
    h.visit(names.append)
    keys = [n for n in names if "trunk_input_norm" in n and isinstance(h[n], h5py.Dataset)]
    print("weights.h5 datasets of the norm layer:", keys)
    m = np.asarray(h[[k for k in keys if k.endswith("mean:0")][0]])
    s_ = np.asarray(h[[k for k in keys if k.endswith("std:0")][0]])
print("stored stats: channels", m.shape[0], "mean range", float(m.min()), float(m.max()),
      "std range", float(s_.min()), float(s_.max()), "identity?", bool(np.all(m == 0) and np.all(s_ == 1)))
rows = [json.loads(line) for line in (run / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
for r in rows:
    print("epoch", r.get("epoch"), "loss", r.get("loss"), "val_loss", r.get("val_loss"),
          "nonfinite_grad_steps", r.get("nonfinite_grad_steps"), "clip main/ind", r.get("grad_clip_steps_main"),
          r.get("grad_clip_steps_indicator"), "n_steps", r.get("n_steps"),
          "grad_norm_max main/ind", r.get("grad_norm_max_main"), r.get("grad_norm_max_indicator"))
res = run / "result.json"
if res.exists():
    d = json.loads(res.read_text(encoding="utf-8"))
    print("result.json keys:", sorted(d)[:20])
