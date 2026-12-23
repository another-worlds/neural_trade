"""tail_reversal_s1, follow-up (exploratory, the same history): the ladder with orders that already rest in the book.

REPORT.md, section B: a market order into the spike loses today's edge. A resting order does not chase: for every look-back and every one
of the five trailing quantiles a limit order waits at close[t - L] * exp(-quantile), moved once a minute. It fills when the minute trades
through it by ``eps``, at the limit or at the open if that is lower. A slice is sold ``H`` minutes after its level was last touched, at
the open or, as the worst case, at that minute's low. 10 bps per side on every slice. python resting.py -> out/resting.json"""
import json

import numpy as np

from ladder import stats
from run import HERE, QS, market, thresholds
import prep  # noqa: E402  (run.py puts it on the path)

COST = 10e-4


def slices(M, px, TH, Ls, H, eps, wicks=True):
    """Every filled order: (first touch e, fill price, exit minute x), one entry per slice and episode. ``wicks`` False: an order is filled only
    in a minute that also closes below its level, as if the queue missed every spike that came back within its minute."""
    lo, o = px
    out = []
    for L in Ls:
        lvl0 = np.full(len(o), np.nan)
        lvl0[L:] = np.where(M["closed"][:-L], np.nan, M["lc"][:-L])
        for i in range(len(QS)):
            lvl = np.exp(lvl0 - TH[L][2][M["day"], i])
            hit = np.flatnonzero((lo < lvl * (1 - eps)) & M["ok"] & (wicks | (M["c"] < lvl)))
            if not len(hit):
                continue
            new = np.concatenate([[True], np.diff(hit) > H])
            first, last = hit[new], hit[np.concatenate([new[1:], [True]])]
            keep = last + H + 2 < len(o)
            first, last = first[keep], last[keep]
            keep = ~M["closed"][last + H + 1] & ~M["closed"][first + 1]
            first, last = first[keep], last[keep]
            out.append((first, np.minimum(o[first], lvl[first]), last + H + 1))
    return out


def daily(M, S, o, px_exit, cost=COST):
    """Daily returns on the capital: the slices weigh equally; every slice holds its coins, marked at the opens."""
    nd = int(M["day"][-1]) + 1
    d, w = np.zeros(nd), 1.0 / N_SLICES
    pos, coins = np.zeros(len(o) + 1), np.zeros(len(o) + 1)
    for e, p, x in S:
        np.add.at(pos, e + 1, w)
        np.add.at(pos, x, -w)
        np.add.at(coins, e + 1, w / p)
        np.add.at(coins, x, -w / p)
        np.add.at(d, M["day"][e], w * (o[e + 1] / p - 1.0 - cost))
        np.add.at(d, M["day"][x], w / p * (px_exit[x] * (1.0 - cost) - o[x]))
    pos, coins = np.cumsum(pos)[:-1], np.cumsum(coins)[:-1]
    r = np.zeros(len(o))
    r[:-1] = np.diff(o)
    d += np.bincount(M["day"], np.where(pos > 1e-9, coins * r, 0.0), minlength=nd)
    return d, pos


if __name__ == "__main__":
    B, N = market("bitstamp"), market("binance")
    out = {}
    PX = {k: prep.load(k)[0] for k in ("bitstamp", "binance")}
    LOW, OPEN = ({k: PX[k][c].to_numpy(float) for k in PX} for c in ("low", "open"))
    usd = PX["bitstamp"]["volume"].to_numpy(float) * B["c"]
    dy = np.array([B["year"][np.searchsorted(B["day"], k)] for k in range(int(B["day"][-1]) + 1)])
    TH, TN = {L: thresholds(B, L) for L in (120, 240)}, {L: thresholds(N, L, days=60) for L in (120, 240)}
    q = lambda s: f"{s['cagr']:+.1%} Sh {s['sharpe']:.2f} DD {s['max_dd']:.0%}"  # noqa: E731
    for name, Ls in (("4 h", (240,)), ("2 + 4 h", (120, 240))):
        for H in (240, 60):
            for eps, wicks in ((2e-4, True), (10e-4, True), (25e-4, True), (10e-4, False)):
                N_SLICES = 5 * len(Ls)
                S = slices(B, (LOW["bitstamp"], OPEN["bitstamp"]), TH, Ls, H, eps, wicks)
                row = {}
                for lab, px in (("sold at the open", OPEN["bitstamp"]), ("sold at the low", LOW["bitstamp"])):
                    d, pos = daily(B, S, OPEN["bitstamp"], px)
                    row[lab] = dict(since2018=stats(d[dy >= 2018]), since2023=stats(d[dy >= 2023]), by_year={int(y): round(float(np.prod(1 + d[dy == y]) - 1), 3) for y in range(2018, 2026)})
                e, fill = np.concatenate([a for a, _, _ in S]), np.concatenate([b for _, b, _ in S])
                p = np.concatenate([OPEN["bitstamp"][x] for _, _, x in S]) / fill - 1.0 - 2 * COST
                yr, wick = B["year"][e], (B["c"][e] > fill) & (OPEN["bitstamp"][e] > fill)          # opened and closed above its level
                net = lambda w: [int(w.sum()), round(1e4 * float(p[w].mean()), 1) if w.any() else None]  # noqa: E731,B023
                Sn = slices(N, (LOW["binance"], OPEN["binance"]), TN, Ls, H, eps, wicks)
                dn, _ = daily(N, Sn, OPEN["binance"], LOW["binance"])
                row.update(orders=int(len(p)), in_market=float(pos.mean()), binance_worst=float(np.prod(1 + dn) - 1), binance_orders=int(sum(len(a) for a, _, _ in Sn)),
                           net={str(y): dict(all=net(yr >= y), wicks=net((yr >= y) & wick), others=net((yr >= y) & ~wick), under_50k_usd=round(float((usd[e] < 5e4)[yr >= y].mean()), 3)) for y in (2018, 2023)})
                out[f"{name}, held {H}, through {1e4 * eps:.0f} bps" + ("" if wicks else ", no wicks")] = row
                n = row["net"]
                print(f"{name:8s} H {H:3d} eps {1e4 * eps:3.0f} {'' if wicks else 'NO WICKS'} | 2018+: open {q(row['sold at the open']['since2018'])}; low {q(row['sold at the low']['since2018'])} | 2023+: open {q(row['sold at the open']['since2023'])}; "
                      f"low {q(row['sold at the low']['since2023'])} | Binance worst {row['binance_worst']:+.1%} on {row['binance_orders']} | {n}", flush=True)
    json.dump(out, open(HERE / "out/resting.json", "w"), indent=1)
