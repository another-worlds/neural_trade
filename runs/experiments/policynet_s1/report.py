"""policynet_s1: the tests of README.md on the fits of run.py. python report.py [arms] -> out/result.json"""
import json
import math
import sys

import numpy as np

import data
import policy
from engine import pnl, stats

ARMS = sys.argv[1].split(",") if len(sys.argv) > 1 else ["learned", "frozen", "prod"]
YEARS, BAND, BLOCK = range(2019, 2026), 0.15, 20
H, B = data.hourly("bitstamp")
W = B["year"] >= 2019
S1 = data.HERE.parent / "slow_money_s1"


def band(p, b=BAND):
    out, cur = np.empty(len(p)), 0.0
    for i, x in enumerate(p):
        if abs(x - cur) > b:
            cur = x
        out[i] = cur
    return out


def ensemble(arm, l2=None, seeds=range(8)):
    """The hourly target of the walk-forward and the penalty used in each year (chosen on the unseen blocks unless given)."""
    fits = json.load(open(data.HERE / f"out/fits_{arm}.json"))
    P = np.load(data.CACHE / f"pos_{arm}.npz")
    p, used = np.zeros(len(H["r"])), {}
    for y in YEARS:
        sc = {}
        for f in fits:
            if f["year"] == y:
                sc.setdefault(f["l2"], []).append(f["oob_sharpe"])
        best = l2 if l2 is not None else max(sc, key=lambda k: np.mean(sc[k]))
        n = next(f["start"] for f in fits if f["year"] == y)
        q = np.mean([P[f"{arm}|{y}|{best}|{s}"] for s in seeds], axis=0)
        p[n:n + len(q)] = q
        used[y] = (best, round(float(np.mean(sc[best])), 2))
    return p, used, fits


def overlay(core):
    """Bar returns of the crash overlay (tail_reversal_s1), paid from the cash the core leaves free."""
    with np.load(S1.parent / "tail_reversal_s1/out/walk_forward.npz") as w:
        tm, gross, hold = w["minute"], w["gross"], w["hold"]
    x = np.zeros(len(core))
    for i, g, h in zip(np.searchsorted(B["b"], tm // 15), gross, hold):
        n = max(int(h // 15), 1)
        x[i + 1:i + 1 + n] += (1.0 - core[i]) * (g - 20e-4) / n
    return x


day = np.arange(W.sum()) // 96
daily = lambda x: np.bincount(day, x[W])  # noqa: E731
sh = lambda d: d.mean() / d.std() * math.sqrt(365.25)  # noqa: E731


def diff(a, b, reps=4000, seed=0):
    """Difference of annual Sharpe ratios a - b of daily returns: mean, 95% block-bootstrap interval, share of repeats above 0."""
    rng, nb = np.random.default_rng(seed), len(a) // BLOCK
    D = np.empty(reps)
    for k in range(reps):
        i = (rng.integers(0, nb, nb)[:, None] * BLOCK + np.arange(BLOCK)).ravel()
        D[k] = sh(a[i]) - sh(b[i])
    lo, hi = np.percentile(D, [2.5, 97.5])
    return dict(diff=float(sh(a) - sh(b)), lo=float(lo), hi=float(hi), above0=float((D > 0).mean()))


if __name__ == "__main__":
    z = np.load(S1 / "out_rules_pos.npz")
    rows, X, out = {}, {}, dict(rows={}, tests={}, used={}, by_year={}, periods={})
    for k in ("buy and hold", "hold @0.4", "manual search, best 1", "manual search, best 5", "manual search, best 20"):
        rows[k] = z[k].astype(float)
    for a in ARMS:
        p, used, fits = ensemble(a)
        rows[a] = data.to_bars(H, B, band(p))
        out["used"][a] = used
        if a != "frozen":
            last = [f for f in fits if f["year"] == 2025 and f["l2"] == used[2025][0]]
            out["periods"][a] = {k: np.median([f["periods"][k] for f in last], axis=0).round(1).tolist() for k in last[0]["periods"]}
    show = lambda s: "  ".join(f"{k} {v:+.2f}" for k, v in s.items() if k != "total")  # noqa: E731
    for k, p in rows.items():
        x = pnl(p, B["r"])
        X[k] = daily(x)
        c = p.copy()
        o = x + overlay(c)
        out["rows"][k] = dict(net=stats(x[W], p[W]), gross=stats(pnl(p, B["r"], 0.0)[W]), with_overlay=stats(o[W]))
        out["by_year"][k] = {int(y): round(stats(x[B["year"] == y])["total"], 3) for y in YEARS}
        print(f"{k:24s} {show(out['rows'][k]['net'])}\n{'':24s} cost 0: {show(out['rows'][k]['gross'])}\n{'':24s} with the crash overlay: {show(out['rows'][k]['with_overlay'])}")
        print(f"{'':24s} by year {out['by_year'][k]}")
    pairs = dict(P1=("learned", "manual search, best 5", 0.2), P2=("learned", "frozen", 0.1), P3=("prod", "learned", 0.1),
                 x1=("prod", "manual search, best 5", 0.2), x2=("learned", "buy and hold", 0.2), x3=("prod", "buy and hold", 0.2),
                 x4=("frozen", "manual search, best 5", 0.2), x5=("learned", "manual search, best 20", 0.2))
    for t, (a, b, e) in pairs.items():
        if a in X and b in X:
            d = diff(X[a], X[b])
            d["dd"] = out["rows"][a]["net"]["max_dd"] - out["rows"][b]["net"]["max_dd"]
            d["lead"] = bool(d["diff"] >= e and d["lo"] > 0 and d["dd"] <= 0.05)
            out["tests"][t] = dict(a=a, b=b, effect=e, **d)
            print(f"{t}: {a} - {b}: Sharpe {d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}], above 0 in {d['above0']:.0%}, drawdown {d['dd']:+.2f} -> {'LEAD' if d['lead'] else 'not shown'}")
    print("penalty and its unseen-block Sharpe by year:", out["used"])
    print("periods (hours), 2025 networks, medians:", out["periods"], "start:", policy.INIT)
    np.savez_compressed(data.CACHE / "rows.npz", **{k.replace(" ", "_").replace(",", ""): v.astype(np.float32) for k, v in rows.items()})
    json.dump(out, open(data.HERE / "out/result.json", "w"), indent=1)
