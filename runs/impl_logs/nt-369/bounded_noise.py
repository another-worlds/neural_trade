"""NT-369 repair round 1: the floored channels' response to BOUNDED noise (uniform, |eps| <= 1e-6 per OHLC value)
over many seeds on the planted stretches of tests/test_indicator_ratio_floor.py, against the derived Lipschitz bounds
(100 * 2 eps0 / F where the floor binds; 100 * 4 eps0 / F for %K, %R, DI and DX just above the floor's edge; CCI
2 eps0 / (0.015 F)); and the flat window at a non-zero input level (float32 rounding / F).

Usage: python bounded_noise.py <out.json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
from tests.test_indicator_ratio_floor import FLOOR, GUARDED, PLANTS, _batch, _channel_names, _layer  # noqa: E402

import tensorflow as tf  # noqa: E402

EPS0, SEEDS, WINDOWS = 1e-6, 200, 8
cfg, layer, n_logits = _layer(FLOOR)
_, layer_off, _ = _layer(0.0)
names = _channel_names(cfg)


def run(lay, x):
    parts = [lay([tf.constant(x[i:i + 400]), tf.zeros([len(x[i:i + 400]), n_logits])]).numpy()
             for i in range(0, len(x), 400)]
    return np.concatenate(parts)


out = {"eps0": EPS0, "seeds": SEEDS, "windows": WINDOWS, "plants": {}}
for plant in sorted(PLANTS):
    x = _batch(plant, WINDOWS)
    base = run(layer, x)
    rep = np.repeat(x, SEEDS, axis=0)                                   # [WINDOWS * SEEDS, L, 5]
    noise = np.concatenate([np.random.default_rng(s).uniform(-EPS0, EPS0, x[..., :4].shape) for s in range(SEEDS)])
    noise = noise.reshape(SEEDS, WINDOWS, *x.shape[1:2], 4).transpose(1, 0, 2, 3).reshape(rep[..., :4].shape)
    rep = rep.copy()
    rep[..., :4] += noise.astype(np.float32)
    got = run(layer, rep).reshape(WINDOWS, SEEDS, *base.shape[1:])
    d = np.abs(got - base[:, None]).max(axis=(0, 1, 2))                # per channel
    fam = {}
    for k, n in enumerate(names):
        key = n.split("[")[0] + "." + n.split(".")[-1]
        fam[key] = max(fam.get(key, 0.0), float(d[k]))
    out["plants"][plant] = {k: v for k, v in fam.items() if k.split(".")[0] in GUARDED or k.startswith("bb.")}
    print(plant, json.dumps(out["plants"][plant]), flush=True)

# flat window at a non-zero level: floored values against the flat values, in float32 steps of the level / F
out["flat_levels"] = {}
for level in (0.0, -1.9, 3.7, -0.3):
    x = _batch("flat_window", 4)
    x[..., :4] = np.float32(level)
    on, off = run(layer, x), run(layer_off, x)
    ulp = float(np.spacing(np.float32(abs(level)))) if level else 0.0
    rec = {"ulp": ulp}
    for key, flat in (("stoch_k", 50.0), ("stoch_d", 50.0), ("willr", -50.0), ("cci", 0.0), ("rsi", 0.0),
                      ("adx", 0.0), ("plus_di", 0.0)):
        cols = [k for k, n in enumerate(names) if n.endswith("." + key)]
        rec[key] = {"on_max_dev": float(np.abs(on[..., cols] - flat).max()),
                    "off_max_dev": float(np.abs(off[..., cols] - flat).max())}
        if ulp:
            rec[key]["on_dev_in_100ulp_over_F"] = rec[key]["on_max_dev"] / (100.0 * ulp / FLOOR)
    out["flat_levels"][str(level)] = rec
    print(level, json.dumps(rec), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
