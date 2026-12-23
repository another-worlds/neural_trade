"""tail_reversal_s1: the whole walk-forward, the yearly choice among the 225 rules included, repeated under worse fills; the recent
years on their own; the account against buy and hold. Asked for by the independent check. python fills.py -> out/fills.json

Fills, always against the trader: a long is bought at the entry minute's high and sold at the exit minute's low; a short is the mirror."""
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from run import HERE, HS, LS, QS, SIDES, boot, market, thresholds, trades, tstat

COST = 20e-4
MODES = {"open in, open out": (0, ("o", "o", "o", "o")),
         "open, one minute late": (1, ("o", "o", "o", "o")),
         "open, three minutes late": (3, ("o", "o", "o", "o")),
         "close of the entry minute": (0, ("c", "o", "c", "o")),
         "worst price in, open out": (0, ("h", "o", "l", "o")),
         "worst price in and out": (0, ("h", "l", "l", "h")),
         "worst price in and out, one minute late": (1, ("h", "l", "l", "h"))}


def singles(p):
    v = p[np.random.default_rng(0).integers(0, len(p), (4000, len(p)))].mean(1)
    return [round(1e4 * float(np.percentile(v, q)), 1) for q in (2.5, 97.5)]


def summary(p, mon=None):
    x = p - COST
    d = dict(n=len(p), net_bps=round(1e4 * float(x.mean()), 1), t=round(float(tstat(x)), 2), break_even_per_side=round(1e4 * float(p.mean()) / 2, 1), ci_trades=singles(x))
    if mon is not None:
        d["ci_months"] = [round(1e4 * v, 1) for v in boot(x, mon)]
    return d


def walk(mode):
    delay, fill = MODES[mode]
    B, N = market("bitstamp"), market("binance")
    grid, late = {}, 1 + delay
    TH = {L: thresholds(B, L) for L in LS}
    for L in LS:
        r, a, T = TH[L]
        for iq, q in enumerate(QS):
            for H in HS:
                for s in SIDES:
                    grid[(L, q, H, s)] = trades(B, r, a, T[B["day"], iq], H, s, delay, fill)
    done = {k: B["year"][v[0] + late + k[2]] for k, v in grid.items()}
    score = lambda k, w: tstat(grid[k][1][w] - COST) if w.sum() >= 40 else -99  # noqa: E731
    T_, P_, S_, rule = [], [], [], {}
    for Y in range(2019, 2026):
        k = max(grid, key=lambda k: score(k, done[k] < Y))
        t, p = grid[k]
        w = B["year"][t] == Y
        rule[Y] = list(k)
        T_.append(t[w]), P_.append(p[w]), S_.append(TH[k[0]][0][t[w]] < 0)
    t, p, long = np.concatenate(T_), np.concatenate(P_), np.concatenate(S_)
    mon, y = B["m"][t] // 43200, B["year"][t]
    out = dict(rules=rule, all=summary(p, mon), longs=summary(p[long]), shorts=int((~long).sum()),
               by_year={int(k): dict(n=int((y == k).sum()), net_bps=round(1e4 * float((p[y == k] - COST).mean()), 1), account=round(float(np.prod(1 + p[y == k] - COST) - 1), 4),
                                     buy_hold=round(float(B["o"][np.flatnonzero(B["year"] == k)[-1]] / B["o"][np.flatnonzero(B["year"] == k)[0]] - 1), 4)) for k in range(2019, 2026)})
    out["account"] = float(np.prod(1 + p - COST) - 1)
    out["buy_hold"] = float(B["o"][-1] / B["o"][np.searchsorted(B["year"], 2019)] - 1)
    # Binance: the rule chosen on everything before it (60 days of threshold history, the file is one year long)
    k = max(grid, key=lambda k: score(k, np.ones(len(grid[k][0]), bool)))
    r, a, T = thresholds(N, k[0], days=60)
    tb, pb = trades(N, r, a, T[N["day"], QS.index(k[1])], k[2], k[3], delay, fill)
    out["binance"] = dict(rule=list(k), dates=[str(np.datetime64(int(N["m"][i]), "m"))[:16] for i in tb], **(summary(pb) if len(pb) > 2 else dict(n=len(pb))))
    rec = np.concatenate([p[y >= 2022], pb])
    out["since_2022_with_binance"] = summary(rec)
    out["since_2022"] = summary(p[y >= 2022])
    # episodes: trades less than 3 days apart; without the ten that earned most
    e = np.cumsum(np.concatenate([[True], np.diff(B["m"][t]) > 3 * 1440])) - 1
    s = np.bincount(e, p - COST)
    out["episodes"] = int(e[-1] + 1)
    out["episode_mean"] = dict(net_bps=round(1e4 * float((s / np.bincount(e)).mean()), 1), t=round(float(tstat(s / np.bincount(e))), 2))
    out["without_10_best_episodes"] = summary(p[~np.isin(e, np.argsort(s)[::-1][:10])])
    out["in_market"] = float(sum(rule[int(q)][2] for q in y) / ((B["m"][-1] - B["m"][np.searchsorted(B["year"], 2019)])))
    return mode, out


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 4) as ex:
        out = dict(ex.map(walk, MODES))
    json.dump(out, open(HERE / "out/fills.json", "w"), indent=1)
    for k, v in out.items():
        a, r, w = v["all"], v["since_2022_with_binance"], v["without_10_best_episodes"]
        print(f"{k:42s} {a['n']:3d} trades {a['net_bps']:+6.1f} t {a['t']:.2f} months {a['ci_months']} trades {a['ci_trades']} break-even {a['break_even_per_side']:.0f} | since 2022 + Binance {r['n']} {r['net_bps']:+.1f} t {r['t']:.2f}"
              f" | without 10 episodes {w['n']} {w['net_bps']:+.1f} t {w['t']:.2f} | Binance {v['binance'].get('n')} {v['binance'].get('net_bps')}")
    v = out["open in, open out"]
    print("rules", v["rules"], "shorts", v["shorts"], "longs", v["longs"], "episodes", v["episodes"], v["episode_mean"], "in market", round(v["in_market"], 4))
    print("account", round(v["account"], 3), "buy and hold", round(v["buy_hold"], 2), "| by year", v["by_year"])
    print("Binance dates", v["binance"]["dates"])
    assert math.isfinite(v["account"])
