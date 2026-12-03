"""NT-326 repair round 2: how far the default's shares move with the horizon count, on development draws, before any
v4 derivation (the evidence for the calibration rule 'horizons').

For each development case, every (term, group) share outside the reference default's own range over its 5 calibration
draws at N = 3 (calibration_v4, k = 0..4), with the factor by which it is outside.

    python dev_shift.py <calibration dir> <dev_oos dir>
"""
import json
import math
import sys
from pathlib import Path

CAL, DEV = Path(sys.argv[1]), Path(sys.argv[2])
index = json.loads((CAL / "configs.json").read_text(encoding="utf-8"))
dkey = next(k for k, v in index.items() if "configs/default.yaml" in v)


def shares(path):
    g = json.loads(path.read_text(encoding="utf-8"))["gradient"]
    return {(t, grp): rec["share"] for t, by in g["terms"].items() for grp, rec in by.items()}


base = [shares(CAL / "measurements" / f"{dkey}_d{k}.json") for k in range(5)]
rng = {}
for s in base:
    for key, v in s.items():
        lo, hi = rng.get(key, (math.inf, -math.inf))
        rng[key] = (min(lo, v), max(hi, v))
print(f"the default ({dkey}) at N = 3, calibration draws k = 0..4: its own share range per (term, group)")
for path in sorted((DEV / "measurements").glob("*.json")):
    r = json.loads(path.read_text(encoding="utf-8"))
    if "gradient" not in r:
        continue
    out = []
    for key, v in sorted(shares(path).items()):
        lo, hi = rng.get(key, (0.0, 0.0))
        if lo <= 0 or v == 0:
            continue
        f = v / hi if v > hi else (lo / v if v < lo else 1.0)
        if f > 1.0:
            out.append((f, f"{key[0]}/{key[1]} {v:.3g} vs [{lo:.3g}, {hi:.3g}] x{f:.2f}"))
    out.sort(reverse=True)
    worst = out[0][0] if out else 1.0
    print(f"{path.stem}: {len(out)} pairs outside, worst x{worst:.2f}: " + "; ".join(t for _, t in out[:4]))
