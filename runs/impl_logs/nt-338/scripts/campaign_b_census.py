"""NT-338 repair round 1, point 2c: the knob census of every configuration of the screen campaign's block B
(configs/screens/campaign_l1/B_loss_weights.yaml: its one grid point, the base, and 40 LHS points of the 13 loss
weights in [0.1x, 10x]), each computed unshared (in this process: pf.census never reads the cache) with every knob,
then qa-deep's "total-observed weights x 0.01" variant and the block B corner. A finding here is a false no_effect (or
a stale declaration): every configuration is a healthy network. The configurations come from the spec's own points,
in build_trials' order (the grid point first, then the sample), without its DATA_END check (the census never reads
data; slices and seeds are not census inputs). A point's first trial index is its position x 8 (4 slices x 2 seeds),
as in qa-deep's campaign_b.log: trials 200 and 312 (its false LAMBDA_DIR no_effect) are sample points 24 and 38.
Usage: python campaign_b_census.py <checkout>
"""
import sys
import time
from pathlib import Path

import neural_trade  # noqa: F401
import tensorflow as tf
from neural_trade.core.config import Config
from neural_trade.experiments.screen import ScreenSpec, _grid_points, _sample_points, _snap
from neural_trade.training import preflight as pf

checkout = Path(sys.argv[1])
spec = ScreenSpec.from_yaml(checkout / "configs" / "screens" / "campaign_l1" / "B_loss_weights.yaml")
base = spec.base()
specs = Config.field_specs()
knobs = [n for n, s in specs.items() if s.is_knob]
ref = Config.from_yaml(checkout / "configs" / "default.yaml")
per_point = len(spec.slices) * len(spec.seeds)
points = [("grid", p) for p in _grid_points(spec.axes)] + [("sample", p) for p in _sample_points(spec.sample)]
configs = []
for i, (source, point) in enumerate(points):
    label = (f"B {source} point {i - (source == 'sample') * len(_grid_points(spec.axes)):2d} "
             f"(trial {i * per_point:3d})")
    configs.append((label, base.copy(**{k: _snap(k, v, specs) for k, v in point.items()})))
total_obs = ["LAMBDA_COHERENCE", "LAMBDA_CRPS", "LAMBDA_DIR", "LAMBDA_DIR_OUTER", "LAMBDA_NLL_OUTER", "LAMBDA_VAR"]
configs.append(("total-observed weights x0.01", ref.copy(**{n: getattr(ref, n) * 0.01 for n in total_obs})))
configs.append(("B corner", ref.copy(LAMBDA_DIR=0.1, LAMBDA_DIR_OUTER=0.1, LAMBDA_CRPS=10.0, LAMBDA_VAR=10.0,
                                     LAMBDA_NLL_OUTER=10.0, LAMBDA_POINT=10.0, LAMBDA_SHORT=10.0, LAMBDA_LONG=10.0)))
keys = {}
bad = 0
t_all = time.perf_counter()
for label, cfg in configs:
    t0 = time.perf_counter()
    res = pf.census(cfg, fields=knobs)
    findings = [(f["kind"], f["field"]) for f in res["findings"]]
    bad += bool(findings)
    keys.setdefault(pf.census_key(cfg), []).append(label)
    dirrow = res["fields"]["LAMBDA_DIR"]
    print(f"{label:30s} {time.perf_counter() - t0:5.1f} s DIR {cfg.LAMBDA_DIR:.3g} DIR_OUTER {cfg.LAMBDA_DIR_OUTER:.3g} "
          f"-> LAMBDA_DIR {dirrow['status']}@{dirrow.get('stage')}; statuses "
          f"{sorted({r['status'] for r in res['fields'].values()})}; findings {findings}", flush=True)
    tf.keras.backend.clear_session()
print(f"{bad} of {len(configs)} configurations with a finding; {len(keys)} distinct census keys "
      f"({[len(v) for v in keys.values()]} configurations each); {time.perf_counter() - t_all:.0f} s")
