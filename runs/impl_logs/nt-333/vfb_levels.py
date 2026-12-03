"""NT-333 criterion 4: the healthy levels of val_far_below_baseline per thresholds file.

v1: replay of the committed fixture (all 166 healthy stored runs, tests/fixtures/monitor_healthy_runs.jsonl.gz).
v2: replay of the 18 healthy cells listed in runs/experiments/monitor_v2/calibration/healthy.json.
Prints the median over every evaluated epoch and the median over runs of each run's worst (largest) epoch.
"""
import gzip
import json
import sys
from pathlib import Path

import numpy as np

WT = Path(sys.argv[1])
sys.path.insert(0, str(WT / "scripts"))
import calibrate_monitor as cm  # noqa: E402

NAME = "val_far_below_baseline"


def levels(runs):
    allv, worst = [], []
    for ctx, rows in runs:
        v = [x for x in cm.replay(rows, ctx).get(NAME, []) if x is not None]
        if v:
            allv += v
            worst.append(max(v))
    return {"n_runs": len(worst), "n_epochs": len(allv), "epoch_median": float(np.median(allv)),
            "run_worst_median": float(np.median(worst)), "epoch_mean": float(np.mean(allv))}


fx = []
with gzip.open(WT / "tests" / "fixtures" / "monitor_healthy_runs.jsonl.gz", "rt", encoding="utf-8") as fh:
    for line in fh:
        if line.strip():
            d = json.loads(line)
            fx.append((d["context"], d["rows"]))
print("v1 fixture", json.dumps(levels(fx)))

healthy = json.loads((WT / "runs/experiments/monitor_v2/calibration/healthy.json").read_text(encoding="utf-8"))["healthy"]
cells = []
for name in healthy:
    d = WT / "runs" / "scenarios" / "monitor_v2_noprobe" / name
    cells.append((cm.run_context(d), cm.read_rows(d / "metrics.jsonl")))
print("v2 cells", json.dumps(levels(cells)))
cal = {v: json.loads((WT / p).read_text(encoding="utf-8"))["derived"][NAME]["median"] for v, p in
       (("v1", "runs/impl_logs/nt-327/calibration/calibration_thresholds.json"),
        ("v2", "runs/experiments/monitor_v2/calibration/calibration_thresholds.json"))}
print("calibration_thresholds.json per-run worst medians", cal)
