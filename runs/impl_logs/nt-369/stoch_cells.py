"""NT-369: why the floor binds on Stochastic cells of clean reference windows, and why it raises the Stochastic's noise
response there. The layer at its initial periods (meta_adjust 0) on the test block's first 3000 windows, floor off and
1e-4: the changed %K cells, with the window's soft range there and the bars' high / low / close in input units.

Usage: python stoch_cells.py <out.json>
"""
import json
import sys

import numpy as np

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.data.processor import split_arrays
from neural_trade.data.scaling import WindowNormalizer, fit_target_scaler
from neural_trade.data.variance_context import context_size
from neural_trade.indicators import Indicators, indicator_instances, num_learnable_logits
from neural_trade.indicators.base import shifted_alpha, soft_rolling_extremum
from neural_trade.models.layers import LearnableIndicators

base = Config()
B = split_arrays(base)
series = list(base.INPUT_SERIES)
ts = fit_target_scaler(B["train"]["y"])
norm = WindowNormalizer.fit(base.WINDOW_NORMALIZER, B["train"]["X_model"], ts, input_series=series,
                            n_context=context_size(base))
X = norm.transform(B["test"]["X_model"][:3000], B["test"]["last_close"][:3000])[..., :len(series)]
names = []
for name, insts in indicator_instances(base).items():
    fam = Indicators.get(name)
    names += [f"{name}[{i}].{ch.name}" for i in range(len(insts)) for ch in fam.channels]
names.append("close_raw")
n_logits = num_learnable_logits(base)
outs = {}
for F in (0.0, 1e-4):
    layer = LearnableIndicators(base.override(INDICATOR_RATIO_FLOOR=F))
    outs[F] = layer([tf.constant(X), tf.zeros([X.shape[0], n_logits])]).numpy()
hi, lo, ci = series.index("high"), series.index("low"), series.index("close")
rec = {"cells": []}
for ch in [k for k, n in enumerate(names) if n.endswith("stoch_k")]:
    inst = int(names[ch].split("[")[1].split("]")[0])
    k_period = float(base.INDICATOR_FAMILIES["stoch"][inst]["k_period"])
    d = np.abs(outs[0.0][..., ch] - outs[1e-4][..., ch])
    for w, t in zip(*np.nonzero(d > 0)):
        a = tf.constant(shifted_alpha(k_period, 0.0), tf.float32)
        hh = soft_rolling_extremum(tf.constant(X[w:w + 1, :, hi]), a, +1.0).numpy()[0, t]
        ll = soft_rolling_extremum(tf.constant(X[w:w + 1, :, lo]), a, -1.0).numpy()[0, t]
        rec["cells"].append({"channel": names[ch], "window": int(w), "bar": int(t), "off": float(outs[0.0][w, t, ch]),
                             "on": float(outs[1e-4][w, t, ch]), "soft_range": float(hh - ll),
                             "bars_hlc_upto_t": [[float(X[w, j, hi]), float(X[w, j, lo]), float(X[w, j, ci])]
                                                 for j in range(max(0, t - 3), t + 1)]})
rec["n_cells"] = len(rec["cells"])
rec["bars"] = sorted({c["bar"] for c in rec["cells"]})
rec["soft_range_quantiles"] = ({q: float(np.quantile([c["soft_range"] for c in rec["cells"]], q))
                                for q in (0.0, 0.5, 1.0)} if rec["cells"] else {})
print(json.dumps({k: v for k, v in rec.items() if k != "cells"}, indent=1))
for c in rec["cells"][:6]:
    print(json.dumps(c))
json.dump(rec, open(sys.argv[1], "w"), indent=1)
