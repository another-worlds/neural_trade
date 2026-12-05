"""NT-337 criterion 5: summarise timing_driver.sh's runs.

usage: timing_summary.py OUTDIR
Per cell (close, default) and arm (base, fix, fixoff): each run's median sec_per_step of epochs 2..E, the arm's median
over runs, and the ratio of each arm's median to base's, with the per-repeat ratios (a repeat's arms ran back to back).
"""
import glob
import json
import os
import re
import statistics
import sys

out = sys.argv[1]
runs = {}
for p in glob.glob(os.path.join(out, "*.json")):
    m = re.match(r"(close|default)_(base|fix|fixoff)_(\d+)\.json$", os.path.basename(p))
    if m:
        d = json.load(open(p))
        runs[(m.group(1), m.group(2), int(m.group(3)))] = d.get("median_2_on", d.get("median"))
for cell in ("close", "default"):
    arms = sorted({a for c, a, _ in runs if c == cell}, key=["base", "fix", "fixoff"].index)
    if not arms:
        continue
    print(f"== {cell}")
    med = {}
    for arm in arms:
        vals = [runs[k] for k in sorted(runs) if k[0] == cell and k[1] == arm]
        med[arm] = statistics.median(vals)
        print(f"   {arm:7s} sec/step per run: {[round(v, 4) for v in vals]}  median {med[arm]:.4f}")
    for arm in arms:
        if arm == "base":
            continue
        reps = sorted({r for c, a, r in runs if c == cell and a == arm})
        per = [runs[(cell, arm, r)] / runs[(cell, "base", r)] for r in reps if (cell, "base", r) in runs]
        print(f"   {arm}/base: median ratio {med[arm] / med['base']:.4f}; per repeat {[round(x, 4) for x in per]}")
