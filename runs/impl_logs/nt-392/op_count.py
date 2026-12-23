"""NT-392 / NT-394 / NT-136: the indicator layer's graph size and CPU time, each switch off and on (D-018).

Traces the layer's forward pass and its forward + backward pass (the gradient of a loss on the output with respect to
every period logit and the input, as the training step takes it) at batch 256 on the default configuration, and counts
the operations of each graph. Run once with PYTHONPATH on this branch's src and once on the base commit's src
(562211e5, exported by ``git archive``): with every switch off the two graphs must be the same size. The CPU time is the
median of 20 calls of the compiled forward + backward after 3 warm-up calls: indicative only (the machine is shared).

Usage: python op_count.py <out.json>
"""
from __future__ import annotations

import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.indicators import num_learnable_logits
from neural_trade.models.layers import LearnableIndicators

CORNERS = {
    "off": {},
    "warmup_fill": {"INDICATOR_WARMUP": "fill"},
    "volume_floor": {"INDICATOR_VOLUME_FLOOR": 1e-3},
    "normalize": {"INDICATOR_NORMALIZE": True},
    "ratio_floor": {"INDICATOR_RATIO_FLOOR": 1e-4},
    "all_on": {"INDICATOR_WARMUP": "fill", "INDICATOR_RATIO_FLOOR": 1e-4, "INDICATOR_VOLUME_FLOOR": 1e-3,
               "INDICATOR_NORMALIZE": True},
}


def measure(kw, x, reps=20):
    cfg = Config(**kw)
    layer = LearnableIndicators(cfg)
    n = num_learnable_logits(cfg)
    meta = tf.zeros([x.shape[0], n])
    layer([x, meta])                                       # build the weights
    sig = [tf.TensorSpec([None, 60, 5], tf.float32), tf.TensorSpec([None, n], tf.float32)]

    @tf.function(input_signature=sig)
    def forward(xx, mm):
        return layer([xx, mm])

    @tf.function(input_signature=sig)
    def step(xx, mm):
        with tf.GradientTape() as tape:
            tape.watch(xx)
            loss = tf.reduce_mean(tf.square(layer([xx, mm]) / 100.0))
        return tape.gradient(loss, layer.trainable_variables + [xx])

    fwd = forward.get_concrete_function().graph.get_operations()
    stp = step.get_concrete_function().graph.get_operations()
    fwd_ops, step_ops = len(fwd), len(stp)
    # the op types in creation order: equal hashes mean the same graph, op for op (not only the same size)
    fwd_hash = hashlib.sha256("\n".join(o.type for o in fwd).encode()).hexdigest()[:16]
    step_hash = hashlib.sha256("\n".join(o.type for o in stp).encode()).hexdigest()[:16]
    for _ in range(3):
        step(x, meta)
    times = []
    for _ in range(reps):
        t = time.perf_counter()
        out = step(x, meta)
        _ = [o.numpy() for o in out[:1]]
        times.append(time.perf_counter() - t)
    return {"forward_ops": fwd_ops, "forward_backward_ops": step_ops,
            "forward_op_types_sha": fwd_hash, "forward_backward_op_types_sha": step_hash,
            "step_ms_median": round(1e3 * float(np.median(times)), 2),
            "step_ms_iqr": [round(1e3 * float(np.percentile(times, q)), 2) for q in (25, 75)]}


def main(out_path):
    rng = np.random.default_rng(0)
    close = np.cumsum(rng.normal(0.0, 0.15, (256, 60)), axis=1)
    close -= close[:, -1:]
    up, down = np.abs(rng.normal(0.0, 0.1, (2, 256, 60)))
    open_ = np.concatenate([close[:, :1], close[:, :-1]], axis=1)
    x = tf.constant(np.stack([open_, close + up, close - down, close, rng.lognormal(0, 0.5, (256, 60))],
                             axis=-1).astype(np.float32))
    fields = Config.field_specs()
    rows = {}
    for key, kw in CORNERS.items():
        if any(k not in fields for k in kw):
            continue                                        # the base commit has no such switch
        rows[key] = measure(kw, x)
        print(key, rows[key], flush=True)
    src = Path(neural_trade.__file__).resolve().parents[1]
    Path(out_path).write_text(json.dumps({"src": str(src), "batch": 256, "rows": rows}, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main(sys.argv[1])
