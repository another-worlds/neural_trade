"""size_money_s1: hold less bitcoin on days that are forecast to be wild. Rules in SPEC.md. python run.py -> out/report.json, a printed table"""
import json
import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slow_money_s1"))
from engine import account, bars, stats  # noqa: E402

TARGET, BAND, COST, REPS = .50, .10, 10e-4, 4000


def forecasts(B):
    """Per UTC day: its last bar, its realised variance, and two forecasts of the next day's variance made at its end."""
    day = B["b"] // 96
    last = np.flatnonzero(np.diff(day, append=day[-1] + 1) > 0)
    r = np.diff(np.log(B["close"]), prepend=math.log(B["close"][0]))
    rv = np.maximum(np.add.reduceat(r * r, np.concatenate([[0], last[:-1] + 1])), 1e-7)
    n = len(rv)
    mean = lambda k: np.array([rv[max(0, i - k + 1):i + 1].mean() for i in range(n)])  # noqa: E731
    X = np.column_stack([np.ones(n), np.log(rv), np.log(mean(7)), np.log(mean(30))])
    y = np.log(rv)
    d0 = int(np.searchsorted(B["year"][last], 2014))
    A, b, yy, m, har = np.zeros((4, 4)), np.zeros(4), 0.0, 0, np.full(n, np.nan)
    for i in range(d0 + 1, n):
        x = X[i - 1]                                                      # what was known a day ago, and what followed
        A += np.outer(x, x)
        b += x * y[i]
        yy += y[i] ** 2
        m += 1
        if m > 365:
            w = np.linalg.solve(A, b)
            s2 = max((yy - w @ b) / (m - 4), 0.0)
            har[i] = math.exp(X[i] @ w + s2 / 2)
    return last, rv, dict(har=har, naive=mean(30))


def positions(var, last, n, target):
    """The share of the account, decided at the last bar of each day; it changes only when the new target is ``BAND`` away from the last one."""
    p, held = np.zeros(n), 0.0
    for i, t in enumerate(last):
        if np.isfinite(var[i]):
            q = min(1.0, target / math.sqrt(var[i] * 365.25))
            if abs(q - held) >= BAND or (q == 1.0 and held > 1.0 - BAND):
                held = q
        p[t:(last[i + 1] if i + 1 < len(last) else n)] = held
    return p


def sharpe(d):
    return d.mean(-1) / d.std(-1) * math.sqrt(365.25)


def main():
    B = bars("bitstamp")
    n, o, last_day = len(B["open"]), B["open"], B["b"] // 96
    last, rv, F = forecasts(B)
    W = B["year"] >= 2019
    P = dict(hold=np.ones(n), **{k: positions(v, last, n, TARGET) for k, v in F.items()})
    dd = last_day[W] - last_day[W][0]
    daily = lambda x: np.bincount(dd, x[W])  # noqa: E731
    X = {k: {c: account(p, o, c * 1e-4) for c in (0, 10)} for k, p in P.items()}
    D = {k: {c: daily(x) for c, x in v.items()} for k, v in X.items()}
    N, rng = len(D["hold"][10]), np.random.default_rng(0)
    pick = (rng.integers(0, N // 20, (REPS, N // 20))[:, :, None] * 20 + np.arange(20)).reshape(REPS, -1)
    out = dict(days=N, rows={}, tests={}, by_year={}, targets={})
    for k in P:
        out["rows"][k] = {f"cost {c}": stats(X[k][c][W], P[k][W]) for c in (0, 10)}
        s, z = out["rows"][k]["cost 10"], out["rows"][k]["cost 0"]
        print(f"{k:6s} a year {s['cagr']:+.1%} (before costs {z['cagr']:+.1%})  Sharpe {s['sharpe']:.2f} ({z['sharpe']:.2f})  volatility {s['vol']:.0%}  drawdown {s['max_dd']:.0%}  exposure {s['exposure']:.2f}  turnover a year {s['turnover']:.1f}")
    for t, a, b, eff in (("D1", "har", "hold", .10), ("D2", "har", "naive", 0.0), ("naive - hold", "naive", "hold", None)):
        x, y = D[a][10], D[b][10]
        g = sharpe(x[pick]) - sharpe(y[pick])
        v = dict(a=a, b=b, diff=float(sharpe(x) - sharpe(y)), lo=float(np.percentile(g, 2.5)), hi=float(np.percentile(g, 97.5)), se=float(g.std()), corr=float(np.corrcoef(x, y)[0, 1]))
        if eff is not None:
            v["passed"] = bool(v["diff"] >= eff and v["lo"] > 0)
        out["tests"][t] = v
        print(f"{t:12s} {a} - {b}: Sharpe {v['diff']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}], daily correlation {v['corr']:.3f}" + ("" if eff is None else f" -> {'passes' if v['passed'] else 'does not pass'}"))
    yr = B["year"][last][np.searchsorted(last_day[last], last_day[W][0]):]
    out["by_year"] = {int(q): {k: dict(ret=float(np.prod(1 + X[k][10][B["year"] == q]) - 1), sharpe=float(sharpe(D[k][10][yr == q]))) for k in P} for q in range(2019, 2026)}
    print("by year (return, Sharpe):", {q: {k: f"{v['ret']:+.0%} {v['sharpe']:.2f}" for k, v in r.items()} for q, r in out["by_year"].items()})
    for tg in (.30, .70):
        p = positions(F["har"], last, n, tg)
        out["targets"][f"{tg:.0%}"] = stats(account(p, o, COST)[W], p[W])
        s = out["targets"][f"{tg:.0%}"]
        print(f"har, target {tg:.0%}: a year {s['cagr']:+.1%}, Sharpe {s['sharpe']:.2f}, drawdown {s['max_dd']:.0%}, exposure {s['exposure']:.2f}")
    # the days after each fifth of the forecast, open to open
    i = np.flatnonzero((B["year"][last] >= 2019) & np.isfinite(F["har"]))[:-2]
    day_ret = o[last[i + 1] + 1] / o[last[i] + 1] - 1.0
    q = np.searchsorted(np.quantile(F["har"][i], (.2, .4, .6, .8)), F["har"][i])
    out["fifths"] = [dict(vol=float(np.sqrt(F["har"][i][q == k].mean() * 365.25)), ret_bps=1e4 * float(day_ret[q == k].mean()), se=1e4 * float(day_ret[q == k].std() / math.sqrt((q == k).sum())), realised=float(day_ret[q == k].std() * math.sqrt(365.25))) for k in range(5)]
    print("fifths of the forecast:", [f"{r['vol']:.0%} -> {r['ret_bps']:+.0f} bps a day (se {r['se']:.0f}), realised {r['realised']:.0%}" for r in out["fifths"]])
    out["forecast_corr"] = {k: float(np.corrcoef(np.sqrt(v[i]), np.sqrt(rv[i + 1]))[0, 1]) for k, v in F.items()}
    print("correlation of predicted and realised daily volatility", {k: round(v, 2) for k, v in out["forecast_corr"].items()})
    out["curve"] = dict(day=np.arange(N)[::7].tolist(), **{k: np.round(np.cumprod(1 + D[k][10])[::7], 4).tolist() for k in P})
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
