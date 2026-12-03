"""NT-107 criterion 3 (D-018): the default per-step training path is unchanged.

Builds the DEFAULT gru_attention model (Config() with WINDOW_NORMALIZER window_relative) with a fixed seed on the CPU,
wraps it in CustomTrainModel as train_and_evaluate does, traces ``train_step`` on a fixed batch, and writes a signature:

* every layer of the model: name, class, output shape, weight names and shapes;
* the initial weights' sha256 and the outputs' sha256 on a fixed input;
* the traced train_step graph: every node (name, op) of the top-level graph and of every function in its library.

Run it on the base commit and on the head, in fresh processes, and compare the two JSON files:
    PYTHONPATH=<checkout>/src CUDA_VISIBLE_DEVICES=-1 python graph_signature.py OUT.json
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")
os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")
os.environ.setdefault("NT_PREFLIGHT_CENSUS", "skip")

import numpy as np  # noqa: E402

import neural_trade  # noqa: E402,F401  (before tensorflow)
import tensorflow as tf  # noqa: E402

from neural_trade.core.config import Config  # noqa: E402
from neural_trade.registries.models import Models  # noqa: E402
from neural_trade.training.custom_model import CustomTrainModel  # noqa: E402
from neural_trade.training.optim import build_optimizers  # noqa: E402
from neural_trade.utils.seeding import seed_everything  # noqa: E402


def _sha(arrays) -> str:
    h = hashlib.sha256()
    for a in arrays:
        a = np.ascontiguousarray(np.asarray(a))
        h.update(str(a.shape).encode())
        h.update(a.tobytes())
    return h.hexdigest()


def main(out_path: str) -> None:
    cfg = Config()
    assert cfg.WINDOW_NORMALIZER == "window_relative"
    seed_everything(0)
    base = Models.build(cfg.MODEL_NAME, cfg)
    layers = [{"name": ly.name, "class": type(ly).__name__, "output_shape": str(ly.output_shape),
               "weights": [[w.name, list(w.shape)] for w in ly.weights]} for ly in base.layers]
    init_sha = _sha([w.numpy() for w in base.weights])
    rng = np.random.default_rng(0)
    shape = [8] + [int(d) for d in base.inputs[0].shape[1:]]
    x = (np.cumsum(rng.normal(size=shape), axis=1) * 0.3).astype("float32")
    out_sha = _sha([o.numpy() for o in base(x, training=False)])

    pair = build_optimizers(cfg)
    model = CustomTrainModel(base_model=base, pred_scale=100.0, pred_mean=0.3, lambda_point=cfg.LAMBDA_POINT,
                             lambda_local_trend=cfg.LAMBDA_LOCAL_TREND, lambda_global_trend=cfg.LAMBDA_GLOBAL_TREND,
                             lambda_extended_trend=cfg.LAMBDA_EXTENDED_TREND, lambda_dir=cfg.LAMBDA_DIR, config=cfg,
                             indicator_optimizer=pair.indicator, inputs=base.inputs, outputs=base.outputs)
    model.compile(optimizer=pair.main)
    n_h = len(cfg.HORIZON_STEPS)
    spec = (tf.TensorSpec([None] + shape[1:], tf.float32), tf.TensorSpec([None, n_h], tf.float32),
            tf.TensorSpec([None, 1], tf.float32), tf.TensorSpec([None, len(cfg.EXTENDED_TREND_PERIODS)], tf.float32))
    concrete = tf.function(model.train_step).get_concrete_function(spec)
    gd = concrete.graph.as_graph_def()
    # function names carry a process-global counter suffix; the graphs are compared without it
    strip = re.compile(r"_\d+$")
    top = [[n.name, n.op] for n in gd.node]
    lib = sorted([[strip.sub("", f.signature.name), [[n.name, n.op] for n in f.node_def]] for f in gd.library.function],
                 key=lambda item: (item[0], len(item[1])))
    sig = {"layers": layers, "n_layers": len(layers), "init_weights_sha256": init_sha, "outputs_sha256": out_sha,
           "input_shape": shape[1:], "train_step_top_nodes": top, "train_step_library": lib,
           "train_step_top_sha256": hashlib.sha256(json.dumps(top).encode()).hexdigest(),
           "train_step_library_sha256": hashlib.sha256(json.dumps(lib).encode()).hexdigest(),
           "n_top_nodes": len(top), "n_library_functions": len(lib),
           "n_library_nodes": int(sum(len(f[1]) for f in lib))}
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(sig, f, indent=1)
    print(json.dumps({k: v for k, v in sig.items() if not isinstance(v, list)}, indent=1))


if __name__ == "__main__":
    main(sys.argv[1])
