"""NT-326 repair round 2: the horizon-count variants of the reference default in the v4 calibration set.

Every shipped configuration and every healthy stored run in the calibration set has three horizons, but the preflight
must accept any number (D-022; round 1's regression was a false block of every 4-horizon configuration). On the
development draws (``dev_oos/``, seeds k <= 10, before any v4 derivation; ``dev_shift.log``) the default's shares of
non-hinge terms left its own range over its 5 calibration draws at N = 3 by up to x6.9 under new seeds at N = 3, by up
to x11.8 at N = 4 (t_perp to the indicators, k = 6) and by up to x2 at N = 2 and 5. So the set gets the reference
default at N = 2, 4 and 5 (``configs/default.yaml`` with HORIZON_STEPS and EXTENDED_TREND_PERIODS
[10, 20], [10, 15, 20, 30], [10, 15, 20, 30, 40]), each under the same 5 census seeds as every configuration
(``scripts/calibrate_preflight.py`` ``horizon_variants``, which lists them for the derivation). The lead's target
(seeds k >= 61) is untouched.

This measures their draws into the calibration folder while the main measurement runs (the same ``--one`` path and
seeds as ``run_all``; the keys are ``census_values_key`` of the variants, so ``run_all`` finds them measured).

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python calib_horizons.py <worktree> <calibration dir> [workers]
"""
import json
import os
import sys
from pathlib import Path

WT, CAL = Path(sys.argv[1]), Path(sys.argv[2])
WORKERS = int(sys.argv[3]) if len(sys.argv) > 3 else 2
VARIANTS = ([10, 20], [10, 15, 20, 30], [10, 15, 20, 30, 40])

import neural_trade  # noqa: E402,F401
from neural_trade.core.config import Config  # noqa: E402

sys.path.insert(0, str(WT / "scripts"))
import calibrate_preflight as cp  # noqa: E402

default = Config.from_yaml(WT / "configs" / "default.yaml")
seeds = json.loads((CAL / "draws.json").read_text(encoding="utf-8"))["seeds"]
assert seeds == cp.draw_seeds(cp.DRAWS), seeds
jobs = []
for hz in VARIANTS:
    cfg = default.copy(HORIZON_STEPS=list(hz), EXTENDED_TREND_PERIODS=list(hz))
    key = cp.census_values_key(cfg)
    cfg_path = CAL / "cfg" / f"{key}.json"
    cfg_path.write_text(json.dumps(cfg.to_dict(), default=str), encoding="utf-8")
    print(f"configs/default.yaml at N = {len(hz)} {hz}: key {key}", flush=True)
    for k, seed in enumerate(seeds):
        out = CAL / "measurements" / f"{key}_d{k}.json"
        if cp.needs_measuring(out):
            jobs.append((f"{key}_d{k}", cfg_path, out, seed))
env = dict(os.environ, CUDA_VISIBLE_DEVICES="-1", TF_CPP_MIN_LOG_LEVEL="2", PYTHONIOENCODING="utf-8",
           PYTHONPATH=str(WT / "src") + os.pathsep + os.environ.get("PYTHONPATH", ""))
print(f"{len(jobs)} draws to measure, {WORKERS} workers", flush=True)
print(f"re-runs after an infrastructure failure: {cp.run_measurements(jobs, WORKERS, env, CAL / 'reruns_horizons.jsonl')}")
