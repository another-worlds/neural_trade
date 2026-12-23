"""timing_null_s1, after the results: does the test of SPEC.md raise false alarms? Markets without any trend to find: every day of the real market keeps its moves
and its volatility, but its direction is drawn at random around the real mean return. Three simple strategies with one decision a day are judged by the same shifts:
trend (long above the 20, 50, 100 and 200 day average) scaled to 40% volatility, the same without the scaling, and the scaling alone. Two scores: the Sharpe ratio (SPEC.md)
and the mean return. python size_check.py <markets> -> prints, out/size_check.json"""
import json
import sys

import numpy as np
from run import B, COST, DAY, HERE, MIN_SHIFT, W, shifted, table
from scipy.signal import lfilter

N = int(sys.argv[1]) if len(sys.argv) > 1 else 4000


def strategy(d, trend=True, scale=True):
    """The position of every day from closed days only; ``d``: log returns of the days."""
    price = np.concatenate([[0.0], np.cumsum(d)])[:-1]
    up = [price > lfilter([a], [1, a - 1], price) for a in (2.0 / (n + 1) for n in (20, 50, 100, 200))]
    c1, c2 = (np.concatenate([[0.0], np.cumsum(x)]) for x in (d, d * d))
    i = np.arange(len(d))
    j = np.maximum(i - 20, 0)
    n = np.maximum(i - j, 1)
    v = np.sqrt(np.maximum((c2[i] - c2[j]) / n - ((c1[i] - c1[j]) / n) ** 2, 1e-12) * 365.25)
    return (np.mean(up, 0) if trend else 1.0) * (np.where(i >= 20, np.minimum(1.0, 0.4 / v), 0.0) if scale else np.ones(len(d)))


def p_value(p, R):
    """The test of run.py for a position that changes once a day, for all shifts at once (three circular correlations)."""
    f, n = COST * np.abs(np.diff(p, prepend=p[-1])), len(p)
    c = lambda a, b: np.fft.irfft(np.fft.rfft(b) * np.conj(np.fft.rfft(a)), n) / n  # noqa: E731
    mean, square = c(p, R) - f.mean(), c(p * p, R * R) - 2 * c(p * f, R) + np.mean(f * f)
    s = mean / np.sqrt(square - mean ** 2)
    p_of = lambda a: float((1 + np.sum(a[MIN_SHIFT:n - MIN_SHIFT + 1] >= a[0])) / (n - 2 * MIN_SHIFT + 2))  # noqa: E731
    return p_of(s), p_of(mean), float(s[0] * 365.25 ** .5), s


if __name__ == "__main__":
    r = B["r"][W]
    r = r[: len(r) // DAY * DAY].reshape(-1, DAY)
    R, m, d0, out = r.sum(1), r.mean(), np.log1p(r).sum(1), dict(markets=N, strategies={})
    p = strategy(d0)
    X = shifted(table(np.repeat(p, DAY), r.ravel()))
    print(f"the fast form equals run.py to {np.abs(X.mean(1) / X.std(1) - p_value(p, R)[3]).max():.0e}", flush=True)
    for name, kw in (("trend, scaled to volatility", {}), ("trend", dict(scale=False)), ("scaling alone", dict(trend=False))):
        rng, real, P = np.random.default_rng(5), p_value(strategy(d0, **kw), R), []
        for _ in range(N):
            x = m + rng.choice([-1.0, 1.0], len(r))[:, None] * (r - m)
            P.append(p_value(strategy(np.log1p(x).sum(1), **kw), x.sum(1))[:3])
        P, o = np.array(P), {}
        for j, score in enumerate(("sharpe", "mean return")):
            o[score] = dict(p_real=real[j], markets_with_a_smaller_p=float(np.mean(P[:, j] <= real[j])), false_alarms={str(a): float(np.mean(P[:, j] < a)) for a in (.0005, .001, .005, .0125, .0136, .025, .05, .1)})
            print(f"{name:28s} by {score:12s} real p {real[j]:.4f}, reached by {o[score]['markets_with_a_smaller_p']:.1%} of {N} markets without a trend; false alarms " + "  ".join(f"p<{a} {v:.1%}" for a, v in o[score]["false_alarms"].items()), flush=True)
        o["sharpe_real"], o["sharpe_there"] = real[2], [float(q) for q in np.percentile(P[:, 2], [5, 50, 95])]
        out["strategies"][name] = o
    json.dump(out, open(HERE / "out/size_check.json", "w"), indent=1)
