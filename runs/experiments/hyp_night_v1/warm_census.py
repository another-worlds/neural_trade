"""Compute the preflight's knob census and maths of a cell's configuration once, on the CPU, before the cell needs the GPU:
inside a cell the census runs beside the GPU process and adds its own gigabytes. python warm_census.py <config.yaml> ..."""
import sys
import time

import neural_trade  # noqa: F401
from neural_trade.core.config import Config
from neural_trade.training import preflight as pf

for f in sys.argv[1:]:
    cfg = Config.from_yaml(f)
    t0 = time.time()
    print("keys", pf.census_exact_key(cfg), pf.census_key(cfg), pf.maths_key(cfg), flush=True)
    res = pf.run_census(cfg)
    print(f"{f}: {time.time() - t0:.0f} s, findings {len(res.get('findings') or [])}, error {res.get('census_error') or res.get('infrastructure_error')}",
          [k for k in res if not isinstance(res[k], (list, dict))], flush=True)
