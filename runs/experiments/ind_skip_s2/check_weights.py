"""Two things before the first cell, on the CPU: CUDA_VISIBLE_DEVICES=-1 NT_PREFLIGHT_WORKERS=1 python check_weights.py -> out/check_weights.json
1. check_plugin.py compared the two networks' weights by sorted name, but a second network in one process gets other layer names. Here every
network is built in a cleared session with the same seed: outside the skip the plug-in must not change a single starting weight.
2. The preflight's knob census of the study's configuration, computed once now instead of beside the first GPU cell."""
import json
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import numpy as np
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.experiments.scenario import Scenario
from neural_trade.models.registry import Models
from neural_trade.registries import load_all
from neural_trade.training import preflight as pf
from neural_trade.utils.seeding import seed_everything

HERE = Path(__file__).resolve().parent


def weights(cfg):
    tf.keras.backend.clear_session()
    seed_everything(0)
    net = Models.build(cfg.MODEL_NAME, cfg)
    return [(w.name, w.numpy()) for w in net.weights]


if __name__ == "__main__":
    out = {}
    cfg = Config.from_yaml(HERE.parents[2] / "configs/default.yaml")
    a, a2 = weights(cfg), weights(cfg)
    cfg.PLUGINS_DIR = str(HERE / "plugin")
    load_all(cfg, plugins_dir=cfg.PLUGINS_DIR, strict=True)
    b = weights(cfg)
    A, B = dict(a), dict(b)
    out["same_seed_twice_equal"] = all(np.array_equal(x, dict(a2)[k]) for k, x in a)
    out["names_equal"] = sorted(A) == sorted(B)
    out["shapes_that_differ"] = {k: [list(A[k].shape), list(B[k].shape)] for k in A if k in B and A[k].shape != B[k].shape}
    out["values_that_differ"] = [k for k in A if k in B and A[k].shape == B[k].shape and not np.array_equal(A[k], B[k])]
    print(json.dumps(out, indent=1), flush=True)
    json.dump(out, open(HERE / "out/check_weights.json", "w"), indent=1)
    for f in sys.argv[1:]:
        s = Scenario.from_yaml(f)
        for cell in s.cells():
            c, t0 = cell.config(), time.time()
            print("keys", pf.census_exact_key(c), pf.maths_key(c), "batch", c.BATCH_SIZE, c.PLUGINS_DIR, flush=True)
            r = pf.run_census(c)
            print(f"{Path(f).name}: {time.time() - t0:.0f} s, findings {len(r.get('findings') or [])}, error {r.get('census_error') or r.get('infrastructure_error')}", flush=True)
