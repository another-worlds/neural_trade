"""The initial DIRECTION_SKIP kernels: seed_everything(SEED) then Models.build(config) on the CPU (the trainer's
order, trainer.py:312-325, with only numpy data preparation in between), compared with the stored trained kernels."""
import json
import sys
from pathlib import Path

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries.models import Models
from neural_trade.training.artifacts import _pin_legacy_input
from neural_trade.utils.seeding import seed_everything

sys.path.insert(0, str(Path(__file__).parent))
from common import H, binance_cells, seed_cells, skip_kernels

out = []
for c in binance_cells() + seed_cells():
    d = c["dir"]
    cfg = _pin_legacy_input(Config.from_yaml(d / "config.yaml"), d / "config.yaml")
    tf.keras.backend.clear_session()
    seed_everything(int(cfg.SEED))
    m = Models.build(cfg.MODEL_NAME, cfg)
    init = {}
    for w in m.weights:
        if "_skip" in w.name and "kernel" in w.name:
            init[w.name.split("/")[0].replace("direction_", "").replace("_skip", "")] = w.numpy().reshape(-1).astype(float)
    K = skip_kernels(d)
    rec = dict(group=c["group"], fold=c["fold"], seed=c["seed"], cfg_seed=int(cfg.SEED), cell=d.name, h={})
    for h in H:
        k0, k1 = init[h], K[h]
        rec["h"][h] = dict(init=k0.tolist(), trained=k1.tolist(),
                           cos=float(k0 @ k1 / np.linalg.norm(k0) / np.linalg.norm(k1)),
                           norm_init=float(np.linalg.norm(k0)), norm_trained=float(np.linalg.norm(k1)),
                           norm_move=float(np.linalg.norm(k1 - k0)), max_abs_move=float(np.max(np.abs(k1 - k0))))
    print(rec["group"], rec["fold"], rec["seed"], " | ".join("%s cos %.3f |init| %.2f |move| %.3f maxmove %.3f" % (
        h, rec["h"][h]["cos"], rec["h"][h]["norm_init"], rec["h"][h]["norm_move"], rec["h"][h]["max_abs_move"]) for h in H),
        flush=True)
    out.append(rec)
json.dump(out, open(Path(__file__).parent / "initk.json", "w"), indent=1)
