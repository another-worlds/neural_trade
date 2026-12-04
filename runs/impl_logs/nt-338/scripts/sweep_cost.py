"""NT-338 criterion 3: a sweep's measured census cost. The preflight of each trial of a small continuous sweep at the
reference config (configs/default.yaml): LR x1, x2, x0.5 and LAMBDA_HD x3, in that order, each through run_census as
the gate calls it (calibrated, the maths included), with a fresh cache directory. Run with PYTHONPATH set to the tree
under test. Usage: python sweep_cost.py <tag> <checkout> [maths: 1|0]
"""
import json
import os
import shutil
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

tag, checkout = sys.argv[1], Path(sys.argv[2])
maths = (sys.argv[3] if len(sys.argv) > 3 else "1") == "1"
cache = Path(__file__).resolve().parent / f"sweep_cache_{tag}"
if cache.exists():
    shutil.rmtree(cache)
os.environ[pf.CACHE_ENV] = str(cache)
os.environ.pop(pf.CENSUS_ENV, None)


def load():
    try:
        import psutil
        return f"{psutil.cpu_percent(interval=1.0):.0f}%"
    except ImportError:
        return "n/a"


base = Config.from_yaml(checkout / "configs" / "default.yaml")
trials = [("LR x1", base), ("LR x2", base.copy(LR=base.LR * 2)), ("LR x0.5", base.copy(LR=base.LR * 0.5)),
          ("LAMBDA_HD x3", base.copy(LAMBDA_HD=base.LAMBDA_HD * 3))]
print(f"[{tag}] {pf.__file__}; maths={maths}; CPU load before: {load()}", flush=True)
total = 0.0
rows = []
for label, cfg in trials:
    t0 = time.perf_counter()
    kwargs = {"calibrated": True} if maths else {"maths": False}
    res = pf.run_census(cfg, **kwargs)
    wall = time.perf_counter() - t0
    total += wall
    viol = [f for f in res["findings"] if f.get("level", "violation") == "violation"]
    rows.append({"trial": label, "wall_s": round(wall, 2), "status": res["status"], "cached": res.get("cached"),
                 "cached_parts": res.get("cached_parts"), "shared_from": sorted(res.get("shared_from") or {}),
                 "violations": len(viol), "slowest_shard_s": res.get("seconds")})
    print(json.dumps(rows[-1]), f"load after: {load()}", flush=True)
print(f"[{tag}] total {total:.1f} s over {len(trials)} trials; mean per trial after the first "
      f"{sum(r['wall_s'] for r in rows[1:]) / (len(rows) - 1):.1f} s")
