"""NT-326 repair round 2, development: does a larger census batch make the gradient shares robust to the draw?

For one configuration, measures the gradient census (spec 3: train_step's forward, the weights the first training step
uses) under census seeds CENSUS_SEED + 7919 k for k in [k0, k1] (development seeds, all below 61: the round-2 target
set is k >= 61 and is never used here), at one census batch size, and writes every per-term, per-group norm and share
and the timings. Run once per batch size; stat_candidates.py-style spreads are computed by batch_pilot_summary.py.

    PYTHONPATH=<worktree>/src CUDA_VISIBLE_DEVICES=-1 python batch_pilot.py <worktree> <out.json> <batch> <k0> <k1> [N]
"""
import json
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf

from neural_trade.core.config import Config
from neural_trade.registries import load_all
from neural_trade.training import preflight as pf
from neural_trade.training import preflight_maths as pm

WT, OUT, BATCH, K0, K1 = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5])
NH = int(sys.argv[6]) if len(sys.argv) > 6 else 3
assert K1 < 61, "development seeds only: the round-2 target set is k >= 61"
cfg = Config.from_yaml(WT / "configs" / "default.yaml")
if NH == 4:
    cfg = cfg.copy(HORIZON_STEPS=[10, 15, 20, 30], EXTENDED_TREND_PERIODS=[10, 15, 20, 30])
load_all(cfg, strict=False)
rows = json.loads(OUT.read_text(encoding="utf-8")) if OUT.exists() else []
done = {r["k"] for r in rows}
for k in range(K0, K1 + 1):
    if k in done:
        continue
    t0 = time.perf_counter()
    m = pm.measure(cfg, steps=0, parts=("gradient",), seed=pf.CENSUS_SEED + 7919 * k, batch=BATCH)
    g = m["gradient"]
    rows.append({"k": k, "batch": BATCH, "N": NH, "seconds": round(time.perf_counter() - t0, 2),
                 "timings": m["timings"], "values": g["values"], "parts": g["parts"],
                 "terms": g["terms"], "group_share": g["group_share"], "weights": m["weights"]["trained"]})
    OUT.write_text(json.dumps(rows), encoding="utf-8")
    print(f"batch {BATCH} k={k}: {rows[-1]['seconds']} s (gradient {m['timings'].get('gradient')} s)", flush=True)
    tf.keras.backend.clear_session()
