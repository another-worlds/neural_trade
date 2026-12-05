"""NT-369, D-018: the LearnableIndicators layer's forward + backward time with the ratio floor off (the default graph,
unchanged) and on (1e-4), on the CPU, default configuration (OHLCV, 14 families), batch 256, interleaved repeats.
Indicative only: the CPU is shared with other sessions' work.

Usage: python layer_timing.py <out.json>
"""
import json
import sys
import time

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.indicators import num_learnable_logits
from neural_trade.models.layers import LearnableIndicators

B, L, REPEATS, ITERS = 256, 60, 5, 10
rng = np.random.default_rng(0)
c = np.cumsum(rng.normal(0, 0.15, (B, L)), axis=1)
x = tf.constant(np.stack([np.concatenate([c[:, :1], c[:, :-1]], 1), c + 0.1, c - 0.1, c,
                          rng.lognormal(0, 0.5, (B, L))], -1).astype(np.float32))
steps = {}
for F in (0.0, 1e-4):
    cfg = Config(INDICATOR_RATIO_FLOOR=F)
    layer = LearnableIndicators(cfg)
    meta = tf.zeros([B, num_learnable_logits(cfg)])
    layer([x, meta])

    @tf.function
    def step(layer=layer, meta=meta):
        with tf.GradientTape() as tape:
            loss = tf.reduce_mean(tf.square(layer([x, meta]) / 100.0))
        return tape.gradient(loss, layer.trainable_variables)

    step()  # trace
    steps[F] = step
times = {F: [] for F in steps}
for _ in range(REPEATS):
    for F, step in steps.items():
        t0 = time.perf_counter()
        for _ in range(ITERS):
            step()
        times[F].append((time.perf_counter() - t0) / ITERS)
out = {f"F={F:g}": {"median_s": float(np.median(v)), "all_s": v} for F, v in times.items()}
out["ratio_on_over_off"] = out["F=0.0001"]["median_s"] / out["F=0"]["median_s"]
print(json.dumps(out, indent=1))
json.dump(out, open(sys.argv[1], "w"), indent=1)
