"""NT-369 repair round 1: the bounded-noise bound test of tests/test_indicator_ratio_floor.py, re-run with ten other
noise seeds (the test draws its noise from seed 11): the largest response per guarded channel and plant, against the
asserted bounds. Same plants, windows (4) and draws (200 per window) as the test; only the noise seed changes.

Usage: python bound_seed_check.py <out.json>
"""
import json
import sys

import numpy as np

sys.path.insert(0, ".")
import tests.test_indicator_ratio_floor as T  # noqa: E402

cfg, layer, n_logits = T._layer(T.FLOOR)
names = T._channel_names(cfg)


def responses(plant, seed, windows=4, draws=T.DRAWS):
    x = T._batch(plant, windows)
    base = T._run(layer, n_logits, x)
    rep = np.repeat(x, draws, axis=0)
    rep[..., :4] += np.random.default_rng(seed).uniform(-T.NOISE, T.NOISE, rep[..., :4].shape).astype(np.float32)
    got = np.concatenate([T._run(layer, n_logits, rep[i:i + 400]) for i in range(0, len(rep), 400)])
    diff = np.abs(got.reshape(windows, draws, *base.shape[1:]) - base[:, None]).max(axis=(0, 1, 2))
    out = {}
    for name, v in zip(names, diff.tolist()):
        key = name.split("[")[0] + "." + name.split(".")[-1]
        if key.split(".")[0] in T.GUARDED:
            out[key] = max(out.get(key, 0.0), v)
    return out


out = {"seeds": list(range(20, 30)), "bounds": {"bind": T.BOUND_BIND, "edge": T.BOUND_EDGE, "cci": T.BOUND_CCI},
       "max": {}}
for seed in out["seeds"]:
    for plant in sorted(T.PLANTS):
        for key, v in responses(plant, seed).items():
            k = f"{plant}/{key}"
            out["max"][k] = max(out["max"].get(k, 0.0), v)
for k in sorted(out["max"]):
    print(k, round(out["max"][k], 4))
json.dump(out, open(sys.argv[1], "w"), indent=1)
