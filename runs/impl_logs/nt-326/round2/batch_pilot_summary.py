"""Summarise batch_pilot.py: per census batch size, the draw-to-draw spread of every (term, group) share and of the
NLL norms, and the cost per draw.

    python batch_pilot_summary.py <b12.json> <b64.json> ... > summary.txt
"""
import json
import math
import sys
from collections import defaultdict

import numpy as np

ZERO_BY_CONSTRUCTION = {("vac_overflow", "head"), ("inter_reg", "trunk"), ("inter_reg", "indicator")}
for path in sys.argv[1:]:
    rows = json.load(open(path, encoding="utf-8"))
    if not rows:
        continue
    batch = rows[0]["batch"]
    shares = defaultdict(list)
    nll = defaultdict(list)
    zero = defaultdict(int)
    for r in rows:
        for term, by in r["terms"].items():
            for grp, rec in by.items():
                if (term, grp) in ZERO_BY_CONSTRUCTION:
                    continue
                if rec["share"] > 0:
                    shares[(term, grp)].append(rec["share"])
                if term == "nll":
                    nll[grp].append(rec["norm"])
        for t in ("casimir", "vac_overflow", "coherence"):
            if r["values"].get(t, 0.0) == 0.0:
                zero[t] += 1
    sp = {k: math.log10(max(v) / min(v)) for k, v in shares.items() if len(v) >= 5}
    secs = [r["seconds"] for r in rows]
    grad = [r["timings"].get("gradient", 0) for r in rows]
    print(f"batch {batch}: {len(rows)} draws; seconds per draw median {np.median(secs):.1f} (gradient part "
          f"{np.median(grad):.1f}); casimir exactly 0 in {zero['casimir']} draws")
    print(f"  share spread (decades, max/min) over (term, group): median {np.median(list(sp.values())):.2f}, "
          f"max {max(sp.values()):.2f} ({max(sp, key=sp.get)})")
    print("  NLL norm spread (decades): " + ", ".join(f"{g} {math.log10(max(v) / min(v)):.2f}" for g, v in nll.items()))
    worst = sorted(sp.items(), key=lambda kv: -kv[1])[:6]
    print("  widest: " + ", ".join(f"{t}/{g} {s:.2f}" for (t, g), s in worst))
