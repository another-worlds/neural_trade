"""NT-170 (3): the look-ahead guard's time for every registered strategy, as in
tests/test_backtest.py::test_no_lookahead_all_strategies, with the new default probes (every order bar) and with
the probe list of the code before NT-170 (passed explicitly), and the number of probes of each."""
from __future__ import annotations

import sys
import time

import numpy as np

sys.path.insert(0, sys.argv[1])          # the worktree root, for tests.test_backtest's _frame

from neural_trade.strategy import SignalFrame, Strategies, assert_no_lookahead, build_strategy, run_backtest, var_scale_from  # noqa: E402
from neural_trade.strategy.backtest import _default_probes  # noqa: E402
from tests.test_backtest import _frame  # noqa: E402


def old_probes(base, n, count):
    asked = sorted({int(d["bar"]) for d in base.decisions} | {int(r["bar"]) for r in base._trace}
                   | {int(d["bar"]) for d in base.targets})
    asked = [t for t in asked if t < n - 1]
    picks = [asked[int(i)] for i in np.linspace(0, len(asked) - 1, min(count, len(asked)))] if asked else []
    grid = [int(i) for i in np.linspace(n // 8, n - 2, 4)] if n > 8 else []
    return sorted(set(picks) | set(grid))


f, bars = _frame(500, seed=3)
vs = var_scale_from(f)
cal = SignalFrame.build(_frame(500, seed=11)[0], vs)
tot_new = tot_old = 0.0
print(f"{'strategy':<26} {'orders':>6} {'probes new':>10} {'probes old':>10} {'s new':>7} {'s old':>7}")
for name in sorted(Strategies.list_names()):
    make = lambda name=name: build_strategy(name, calibration=cal)  # noqa: E731
    base = run_backtest(SignalFrame.build(f, vs), bars, make())
    pn, po = _default_probes(base, len(f), 24), old_probes(base, len(f), 24)
    t0 = time.perf_counter()
    assert_no_lookahead(f, bars, make, var_scale=vs)
    t1 = time.perf_counter()
    assert_no_lookahead(f, bars, make, var_scale=vs, probes=po)
    t2 = time.perf_counter()
    tot_new += t1 - t0
    tot_old += t2 - t1
    print(f"{name:<26} {len(base.decisions):>6} {len(pn):>10} {len(po):>10} {t1 - t0:7.2f} {t2 - t1:7.2f}")
print(f"{'total':<26} {'':>6} {'':>10} {'':>10} {tot_new:7.2f} {tot_old:7.2f}")
