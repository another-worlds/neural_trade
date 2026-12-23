"""timing_null_s1, N3 and N4 of the addendum in SPEC.md. The whole yearly search of slow_money_s1 (188 rules, chosen on earlier years) on markets without a trend:
every day keeps its moves and its volatility, its direction is drawn at random around the mean return of its period. python search_null.py <processes> <markets>
-> prints, out/search_null.json"""
import ctypes
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "slow_money_s1"))
from engine import bars, pnl, stats  # noqa: E402
from rules import D, signals, vol_scale  # noqa: E402

TOPS, YEARS, START = (1, 5, 20), range(2019, 2026), 200 * D


def market(M, seed):
    """The bars of ``M`` with the direction of every day drawn at random; seed None: the real market, rebuilt by the same code."""
    before = np.concatenate([[M["open"][0]], M["close"][:-1]])
    o, h, l, c = (np.log(M[k] / before) for k in ("open", "high", "low", "close"))  # noqa: E741
    day = M["b"] // D
    s = np.ones(day[-1] - day[0] + 1) if seed is None else np.random.default_rng([11, seed]).choice([-1.0, 1.0], day[-1] - day[0] + 1)
    s, scored = s[day - day[0]], M["year"] >= YEARS[0]
    mu = np.where(scored, c[scored].mean(), c[~scored].mean())
    c2, o2 = np.where(s > 0, c, 2 * mu - c), s * o
    h2, l2 = np.maximum(np.where(s > 0, h, -l), np.maximum(o2, c2)), np.minimum(np.where(s > 0, l, -h), np.minimum(o2, c2))
    close = M["open"][0] * np.exp(np.cumsum(c2))
    b2 = np.concatenate([[M["open"][0]], close[:-1]])
    X = dict(M, open=b2 * np.exp(o2), high=b2 * np.exp(h2), low=b2 * np.exp(l2), close=close)
    X["r"] = np.zeros(len(close))
    X["r"][:-2] = X["open"][2:] / X["open"][1:-1] - 1.0
    return X


def search(M):
    """rules.walk for the best 1, 5 and 20 rules by the same criterion, without keeping 188 series in memory."""
    S = {k: v.astype(np.int8) for k, v in signals(M).items()}
    w = {"": np.ones(len(M["r"]))} | {f" @{t}": vol_scale(M, t) for t in (0.4, 0.6)}
    rule = lambda k: (S[k.split(" @")[0]] if not k.startswith("hold") else (np.arange(len(M["r"])) >= START)) * w[" @" + k.split(" @")[1] if " @" in k else ""]  # noqa: E731
    names = [*S, *(q for t in (0.4, 0.6) for q in [*(f"{k} @{t}" for k in S), f"hold @{t}"])]
    end = [int(np.searchsorted(M["year"], y)) for y in YEARS]
    score = np.empty((len(names), len(end)))
    for i, k in enumerate(names):
        x = pnl(rule(k), M["r"])[START:]
        full = np.add.reduceat(x, np.arange(0, len(x), D))
        for j, e in enumerate(end):
            n = (e - START) // D
            d = np.append(full[:n], x[n * D:e - START].sum()) if (e - START) % D else full[:n]
            score[i, j] = d.mean() / (d.std() + 1e-12)
    out, pick = {t: np.zeros(len(M["r"])) for t in TOPS}, {}
    for j, y in enumerate(YEARS):
        best, here = [names[i] for i in np.argsort(-score[:, j], kind="stable")[: max(TOPS)]], M["year"] == y
        pick[y] = best[:5]
        for t in TOPS:
            out[t][here] = np.mean([rule(k)[here] for k in best[:t]], 0)
    return out, pick


def figures(M, P):
    W = M["year"] >= YEARS[0]
    r = M["r"][W]
    res = dict(hold=stats(r)["sharpe"])
    for t, p in P.items():
        q = p[W]
        res[t] = dict(moments=float((np.mean(q * r) - q.mean() * r.mean()) * D * 365.25), sharpe=stats(pnl(p, M["r"])[W])["sharpe"], exposure=float(q.mean()))
    return res


def one(seed):
    if seed is not None:
        ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    M = market(bars("bitstamp"), seed)
    P, pick = search(M)
    return figures(M, P), pick


if __name__ == "__main__":
    procs, N = int(sys.argv[1]), int(sys.argv[2])
    real, pick = one(None)
    old = json.load(open(HERE.parent / "slow_money_s1/rules.json"))
    for t in TOPS:
        assert abs(real[t]["sharpe"] - old["walk"][f"manual search, best {t}"]["sharpe"]) < 1e-6, (t, real[t]["sharpe"])
    assert all(pick[y] == old["picks"]["5"][str(y)] for y in YEARS), "other picks than slow_money_s1"
    print("the real market reproduces slow_money_s1:", {t: round(real[t]["sharpe"], 4) for t in TOPS}, "from the moments a year:", {t: f"{real[t]['moments']:+.1%}" for t in TOPS}, flush=True)
    if not N:
        raise SystemExit
    with ProcessPoolExecutor(procs) as ex:
        L = [a for a, _ in ex.map(one, range(N))]
    p_of = lambda a, b: float((1 + np.sum(np.asarray(b) >= a)) / (1 + len(b)))  # noqa: E731
    q = lambda b: [float(x) for x in np.percentile(b, [5, 50, 95])]  # noqa: E731
    out = dict(markets=N, real={str(k): v for k, v in real.items()}, rows={})
    for t in TOPS:
        o = {}
        for name, f in (("moments", lambda a, t=t: a[t]["moments"]), ("sharpe", lambda a, t=t: a[t]["sharpe"]), ("sharpe minus hold", lambda a, t=t: a[t]["sharpe"] - a["hold"])):
            b = [f(a) for a in L]
            o[name] = dict(real=f(real), p=p_of(f(real), b), without_a_trend=q(b))
            print(f"best {t:2d}, {name:18s} real {f(real):+.3f}, without a trend {o[name]['without_a_trend'][1]:+.3f} [{o[name]['without_a_trend'][0]:+.3f}, {o[name]['without_a_trend'][2]:+.3f}], p {o[name]['p']:.4f}", flush=True)
        out["rows"][t] = o
    p3 = out["rows"][5]["moments"]["p"]
    out["N3"] = dict(p=p3, passed=p3 < .025)
    print(f"N3 the best five on {N} markets without a trend, return from the moments: p {p3:.4f} {'PASSES' if p3 < .025 else 'fails'}")
    json.dump(out, open(HERE / "out/search_null.json", "w"), indent=1)
