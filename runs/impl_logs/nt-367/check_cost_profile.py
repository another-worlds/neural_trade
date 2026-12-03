import time
import neural_trade  # noqa
from neural_trade.core.config import Config
from neural_trade.data import processor
from neural_trade.experiments import scorer
from neural_trade.experiments.rescore import select_cells
from neural_trade.experiments.scenario import Scenario
from neural_trade.experiments.store import RunStore
real = processor.split_arrays
n = {"c": 0, "t": 0.0}
def wrapped(cfg, *a, **k):
    t = time.perf_counter(); r = real(cfg, *a, **k); n["c"] += 1; n["t"] += time.perf_counter() - t; return r
processor.split_arrays = wrapped
for spec in ("configs/scenarios/funnel_night_v1_confirm.yaml", "configs/scenarios/acc_recheck_h1.yaml"):
    cells, _, _ = select_cells(Scenario.from_yaml(spec), RunStore("runs"))
    n.update(c=0, t=0.0); t0 = time.perf_counter()
    for c in cells:
        c.load()
    print(spec, "cells", len(cells), "order", [c.fold for c in cells], "rebuilds", n["c"], "rebuild s %.1f" % n["t"], "total load s %.1f" % (time.perf_counter() - t0))
