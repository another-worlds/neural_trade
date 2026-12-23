"""size_money_s1, after the results (exploratory): the same average share of bitcoin held constantly, and what the sizing term and the timing term are
worth. python extra.py -> out/extra.json"""
import json
import math

import numpy as np

from run import COST, HERE, TARGET, account, bars, forecasts, positions, sharpe, stats

B = bars("bitstamp")
n, o, W = len(B["open"]), B["open"], B["year"] >= 2019
last, rv, F = forecasts(B)
r = np.zeros(n)
r[:-2] = o[2:] / o[1:-1] - 1.0
out = {}
for name, var, tg in (("har, 50%", F["har"], .5), ("naive, 50%", F["naive"], .5), ("har, 30%", F["har"], .3)):
    p = positions(var, last, n, tg)
    x, c = account(p, o, COST)[W], float(p[W].mean())
    s, k = stats(x, p[W]), stats(c * r[W])                      # the constant share, put back at every bar without costs
    day = (B["b"][W] - B["b"][W][0]) // 96
    m, w = np.bincount(day, r[W]), np.bincount(day, p[W]) / np.bincount(day)
    cov = float(np.mean((w - w.mean()) * m)) * 365.25           # what choosing the days added to the mean return, a year
    down = float((w * m).std() / (w.mean() * m.std()))
    out[name] = dict(sized=s, constant=k, share=c, timing_a_year=cov, risk_against_constant=down)
    print(f"{name:11s} share {c:.2f}: a year {s['cagr']:+.1%}, Sharpe {s['sharpe']:.2f}, drawdown {s['max_dd']:.0%} | the same share held constantly: {k['cagr']:+.1%}, {k['sharpe']:.2f}, {k['max_dd']:.0%}"
          f" | choosing the days: {cov:+.1%} a year, risk {down:.2f} of the constant share's")
hold = np.bincount((B["b"][W] - B["b"][W][0]) // 96, r[W])
out["hold"] = dict(mean_a_year=float(hold.mean() * 365.25), sharpe=float(sharpe(hold)), vol=float(hold.std() * math.sqrt(365.25)))
print("hold: mean of the daily returns a year", f"{out['hold']['mean_a_year']:+.1%}", "target", TARGET)
json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
