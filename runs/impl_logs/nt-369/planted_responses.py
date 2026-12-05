"""NT-369: the largest response of every family's channels to N(0, (1e-6)^2) noise on the OHLC inputs, on the planted
flat stretches of tests/test_indicator_ratio_floor.py (8 windows per plant, the default configuration's layer at its
initial periods), for the floor off and for each candidate floor.

Usage: python planted_responses.py <out.json>
"""
import json
import sys

sys.path.insert(0, ".")
from tests.test_indicator_ratio_floor import PLANTS, _responses  # noqa: E402

out = {}
for F in (0.0, 1e-4, 3e-4, 1e-3):
    for plant in sorted(PLANTS):
        resp = _responses(F, plant)
        fam = {}
        for name, v in resp.items():
            key = name.split("[")[0] + "." + name.split(".")[-1]
            fam[key] = max(fam.get(key, 0.0), v)
        out[f"F={F:g}/{plant}"] = fam
        worst = max(fam, key=fam.get)
        print(f"F={F:g} {plant:12s} worst {worst} {fam[worst]:.4g} | "
              + " ".join(f"{k}={v:.3g}" for k, v in fam.items()
                         if k.split('.')[0] in ('rsi', 'cci', 'adx', 'stoch', 'willr')), flush=True)
json.dump(out, open(sys.argv[1], "w"), indent=1)
