"""NT-326 criterion 7 (repair round 1): the cold cost of the knob census plus the maths at configs/default.yaml.

Runs ``preflight.run_census`` with an empty cache (cold), then again (warm), ``repeats`` times, and prints the wall
seconds with the machine's CPU load sampled during each cold run (psutil), so a slow run on a busy machine shows as
such. Writes the last cold result to ``<out>``.

    PYTHONPATH=<worktree>/src python runs/impl_logs/nt-326/round1/cost.py <worktree> <scratch dir> <out.json> [repeats]
"""
import json
import os
import sys
import tempfile
import threading
import time

import psutil

import neural_trade  # noqa: F401  (CUDA dll path)
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

WT, SCRATCH, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
REPEATS = int(sys.argv[4]) if len(sys.argv) > 4 else 2
cfg = Config.from_yaml(os.path.join(WT, "configs", "default.yaml"))
os.environ.pop(pf.CENSUS_ENV, None)


def load_during(fn):
    samples, stop = [], threading.Event()

    def sample():
        psutil.cpu_percent(None)
        while not stop.wait(1.0):
            samples.append(psutil.cpu_percent(None))
    t = threading.Thread(target=sample, daemon=True)
    t.start()
    t0 = time.perf_counter()
    res = fn()
    wall = time.perf_counter() - t0
    stop.set()
    t.join()
    return res, wall, (sum(samples) / len(samples)) if samples else float("nan")


psutil.cpu_percent(None)
time.sleep(3.0)
print(f"load before: {psutil.cpu_percent(None):.0f} % of {psutil.cpu_count()} logical CPUs")
for i in range(REPEATS):
    os.environ[pf.CACHE_ENV] = tempfile.mkdtemp(prefix="nt326_cost_", dir=SCRATCH)
    res, cold, load = load_during(lambda: pf.run_census(cfg))
    t1 = time.perf_counter()
    res2 = pf.run_census(cfg)
    warm = time.perf_counter() - t1
    viol = [f for f in res["findings"] if f.get("level", "violation") == "violation"]
    m = res.get("maths", {})
    print(json.dumps({"run": i + 1, "cold_s": round(cold, 2), "mean_cpu_load_pct_during_cold": round(load, 1),
                      "warm_s": round(warm, 4), "warm_cached": res2.get("cached"), "status": res["status"],
                      "knob_workers": res.get("workers"), "knob_census_s": res.get("seconds"), "violations": len(viol),
                      "maths_timings_s": m.get("timings"), "maths_seconds": m.get("seconds"),
                      "thresholds_sha256": m.get("thresholds_sha256")}), flush=True)
with open(OUT, "w", encoding="utf-8") as fh:
    json.dump(res, fh, default=str)
