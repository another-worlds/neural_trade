"""NT-374 evidence 3: an ESTIMATE of each shard's CI wall time (not a measurement).

Method A (the lead's): the shard's local wall time (sharded.log, -n 8, with coverage) times the CI/local ratio of the
unsharded suite. The unsharded test step took 28-52 min on CI (five green runs before ae0a671e; about 36 min typical)
against 517 s locally (unsharded.log). Method B: the shard's share of the measured test seconds (shard_plan.txt) times
the unsharded CI test step. A shard's job adds checkout and install, about 3-5 min (the five runs' job time minus
their test-step time; an estimate), and the `coverage` job (about 1-2 min, an estimate) starts after the slowest shard.
"""
from __future__ import annotations

import re
from pathlib import Path

here = Path(__file__).parent
log = (here / "sharded.log").read_text(encoding="utf-8")
plan = (here / "shard_plan.txt").read_text(encoding="utf-8")
LOCAL_UNSHARDED_S = 517.42          # unsharded.log: "4116 passed, 1 skipped ... in 517.42s"
CI_STEP_MIN = {"typical": 36.0, "fastest": 28.0, "slowest": 52.0}
INSTALL_MIN = (3.0, 5.0)
COMBINE_MIN = (1.0, 2.0)

walls: dict[int, float] = {}
for k, w in re.findall(r"EXIT shard (\d+) 0 wall (\d+) s", log):
    walls[int(k)] = walls.get(int(k), 0.0) + float(w)
census = re.search(r"(\d+) passed, \d+ warnings in ([\d.]+)s\s*\nEXIT shard (\d+) census 0", log)
if census:
    walls[int(census.group(3))] += float(census.group(2))
shares = {int(k): float(p) / 100 for k, p in re.findall(r"shard (\d+)/\d+:.*\(\s*([\d.]+)% of", plan)}

print("ESTIMATE, not a measurement. Minutes per shard.")
print(f"{'shard':>5} {'local s':>8} | A: step typ / worst | B: step typ / worst | job worst (A + install)")
worst_job = 0.0
for k in sorted(walls):
    a_typ = walls[k] / LOCAL_UNSHARDED_S * CI_STEP_MIN["typical"]
    a_wst = walls[k] / LOCAL_UNSHARDED_S * CI_STEP_MIN["slowest"]
    b_typ = shares[k] * CI_STEP_MIN["typical"]
    b_wst = shares[k] * CI_STEP_MIN["slowest"]
    job = a_wst + INSTALL_MIN[1]
    worst_job = max(worst_job, job)
    print(f"{k:>5} {walls[k]:8.0f} | {a_typ:6.1f} / {a_wst:5.1f}      | {b_typ:6.1f} / {b_wst:5.1f}      | {job:5.1f}")
print(f"run's unit stage, worst (slowest shard job + coverage job): {worst_job + COMBINE_MIN[1]:.1f} min "
      f"(target 30; the shards' timeout 45)")
