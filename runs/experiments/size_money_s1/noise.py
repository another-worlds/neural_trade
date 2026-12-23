"""size_money_s1, after the independent check of 11:59 (exploratory): is the higher return of the wildest days more than noise, what does choosing the days cost with its interval, and does D1
depend on how the returns inside a day are added up? Intervals: moving blocks of 20 days, resampled 4000 times. python noise.py -> out/noise.json"""
import json

import numpy as np
from run import COST, HERE, REPS, TARGET, account, bars, forecasts, positions, sharpe

B = bars("bitstamp")
n, o, W = len(B["open"]), B["open"], B["year"] >= 2019
last, _, F = forecasts(B)
rng, ci = np.random.default_rng(0), lambda g: [float(np.percentile(g, 2.5)), float(np.percentile(g, 97.5))]
blocks = lambda N: (rng.integers(0, N - 19, (REPS, N // 20))[:, :, None] + np.arange(20)).reshape(REPS, -1)  # noqa: E731

i = np.flatnonzero((B["year"][last] >= 2019) & np.isfinite(F["har"]))[:-2]
ret = o[last[i + 1] + 1] / o[last[i] + 1] - 1.0                       # the day after the forecast, open to open, as in run.py
wild = F["har"][i] > np.quantile(F["har"][i], .8)
diff = lambda r, w: float(r[w].mean() - r[~w].mean())  # noqa: E731
top = dict(wildest_bps=1e4 * float(ret[wild].mean()), others_bps=1e4 * float(ret[~wild].mean()), diff_bps=1e4 * diff(ret, wild), interval_bps=[1e4 * v for v in ci([diff(ret[j], wild[j]) for j in blocks(len(ret))])])
print(f"the wildest fifth of the days {top['wildest_bps']:+.0f} bps, the others {top['others_bps']:+.0f}: difference {top['diff_bps']:+.0f} [{top['interval_bps'][0]:+.0f}, {top['interval_bps'][1]:+.0f}]")

day = B["b"][W] // 96
start = np.flatnonzero(np.diff(day, prepend=day[0] - 1))
r = np.zeros(n)
r[:-2] = o[2:] / o[1:-1] - 1.0
p = positions(F["har"], last, n, TARGET)
m, w = np.add.reduceat(r[W], start), np.add.reduceat(p[W], start) / np.diff(np.append(start, len(day)))
cov = lambda j: float(np.mean((w[j] - w[j].mean()) * m[j]) * 365.25)  # noqa: E731
timing = dict(a_year=cov(np.arange(len(m))), interval=ci([cov(j) for j in blocks(len(m))]))
print(f"choosing the days: {timing['a_year']:+.1%} a year [{timing['interval'][0]:+.1%}, {timing['interval'][1]:+.1%}]")

x, h = account(p, o, COST)[W], account(np.ones(n), o, COST)[W]
d1 = {}
for name, f in (("summed inside the day (the rule's)", lambda v: np.add.reduceat(v, start)), ("compounded inside the day", lambda v: np.multiply.reduceat(1.0 + v, start) - 1.0)):
    a, b = f(x), f(h)
    J = blocks(len(a))
    d1[name] = dict(diff=float(sharpe(a) - sharpe(b)), interval=ci(sharpe(a[J]) - sharpe(b[J])))
    print(f"D1, returns {name}: {d1[name]['diff']:+.2f} [{d1[name]['interval'][0]:+.2f}, {d1[name]['interval'][1]:+.2f}]")
json.dump(dict(wildest=top, timing=timing, D1=d1), open(HERE / "out/noise.json", "w"), indent=1)
