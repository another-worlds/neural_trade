"""tail_reversal_s1: see README.md (the pass rule). Run: python run.py  -> out/results.json and a printed table.

Corrected on 2026-12-23 after an independent check (REPORT.md, "Corrections"): the thresholds and the look-backs no longer read the
never-scored Binance blocks, and the yearly choice uses only trades that are closed before 1 January."""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
import prep  # noqa: E402

LS, QS, HS = (15, 30, 60, 120, 240), (.99, .995, .998, .999, .9995), (60, 240, 1440)
SIDES = ("both", "long", "short")
CLOSED = [("2025-12-17", "2025-12-29"), ("2026-06-21", "2026-07-02"), ("2026-07-22", "2026-08-02"), ("2026-08-22", "2026-09-02"),
          ("2026-09-22", "2026-10-13")]


def market(name):
    df, miss = prep.load(name)
    m = df["m"].to_numpy()
    lc = np.log(df["close"].to_numpy(float))
    o = df["open"].to_numpy(float)
    day = (m - m[0]) // 1440
    closed = np.zeros(len(m), bool)                      # the never-scored blocks: no price inside them is read
    if name == "binance":
        for a, b in CLOSED:
            lo, hi = (int(pd.Timestamp(x).value // 60_000_000_000) for x in (a, b))
            closed |= (m >= lo) & (m < hi)
    return dict(m=m, lc=lc, o=o, h=df["high"].to_numpy(float), l=df["low"].to_numpy(float), c=df["close"].to_numpy(float), day=day, ok=~miss & ~closed,
                closed=closed, year=pd.to_datetime(m * 60, unit="s").year.to_numpy())


def thresholds(M, L, days=180):
    """|r_L| and, per minute, its quantiles over the 180 days that ended the day before (sampled every 5 minutes).

    Moves that begin or end inside a closed block are left out of the quantiles and give no signal."""
    r = np.zeros(len(M["lc"]))
    r[L:] = M["lc"][L:] - M["lc"][:-L]
    hidden = M["closed"].copy()
    hidden[L:] |= M["closed"][:-L]
    r[hidden] = 0.0
    a = np.abs(r)
    seen = None if not hidden.any() else ~hidden[::5]
    nd = int(M["day"][-1]) + 1
    T = np.full((nd, len(QS)), np.inf)
    s5 = a[::5]
    d5 = M["day"][::5]
    st = np.searchsorted(d5, np.arange(nd + 1))
    for d in range(days, nd):
        w = s5[st[d - days]:st[d]]
        if seen is not None:
            w = w[seen[st[d - days]:st[d]]]
        T[d] = np.quantile(w, QS)
    return r, a, T


def trades(M, r, a, thr, H, side, delay=0, fill=("o", "o", "o", "o")):
    """Non-overlapping trades: (signal minute index, signed simple return of the hold).

    ``fill``: the price of the minute (o, h, l, c) at which a long is bought and sold, and a short is sold and bought back."""
    lb, ls, ss, sb = (M[k] for k in fill)
    trig = a >= thr
    if side == "long":
        trig &= r < 0
    elif side == "short":
        trig &= r > 0
    trig &= M["ok"]
    idx = np.flatnonzero(trig)
    n = len(a)
    T, P, last = [], [], -1
    k = 0
    while k < len(idx):
        t = idx[k]
        e, x = t + 1 + delay, t + 1 + delay + H
        if x >= n:
            break
        if M["ok"][x] and M["m"][x] - M["m"][t] == 1 + delay + H:
            T.append(t)
            P.append(ls[x] / lb[e] - 1.0 if r[t] < 0 else 1.0 - sb[x] / ss[e])
            last = x
            k = np.searchsorted(idx, last)
        else:
            k += 1
    return np.array(T, int), np.array(P)


def tstat(p):
    return p.mean() / (p.std(ddof=1) / math.sqrt(len(p))) if len(p) > 2 and p.std() > 0 else -9.0


def boot(p, month, n=4000, seed=0):
    """Bootstrap over months of the mean profit per trade."""
    g = [p[month == k] for k in np.unique(month)]
    r = np.random.default_rng(seed)
    S, N = np.array([x.sum() for x in g]), np.array([len(x) for x in g])
    i = r.integers(0, len(g), (n, len(g)))
    v = S[i].sum(1) / N[i].sum(1)
    return [float(np.percentile(v, q)) for q in (2.5, 97.5)]


def main():
    t0 = time.time()
    B = market("bitstamp")
    grid = {}
    TH = {}
    for L in LS:
        r, a, T = thresholds(B, L)
        TH[L] = (r, a, T)
        for iq, q in enumerate(QS):
            thr = T[B["day"], iq]
            for H in HS:
                for s in SIDES:
                    grid[(L, q, H, s)] = trades(B, r, a, thr, H, s)
    print(f"grid of {len(grid)} rules in {time.time() - t0:.0f} s", flush=True)
    yr = lambda t: B["year"][t]  # noqa: E731
    done = {k: B["year"][v[0] + 1 + k[2]] for k, v in grid.items()}       # the year in which each trade is closed
    cost = 20e-4
    chosen, wf_t, wf_p, wf_key = {}, [], [], []
    for Y in range(2019, 2026):
        best = max(grid, key=lambda k: tstat(grid[k][1][done[k] < Y] - cost) if (done[k] < Y).sum() >= 40 else -99)
        t, p = grid[best]
        w = yr(t) == Y
        old = done[best] < Y
        chosen[Y] = dict(rule=list(best), before_t=round(tstat(p[old] - cost), 2), before_net_bps=round(1e4 * float(p[old].mean() - cost), 1),
                         n=int(w.sum()), net_bps=round(1e4 * float(p[w].mean() - cost), 1) if w.any() else None)
        wf_t.append(t[w])
        wf_p.append(p[w])
        wf_key += [best] * int(w.sum())
        print(Y, chosen[Y], flush=True)
    T_, P_ = np.concatenate(wf_t), np.concatenate(wf_p)
    mon = B["m"][T_] // (1440 * 30)
    out = dict(chosen=chosen, n=len(P_), gross_bps=1e4 * float(P_.mean()), net_bps={}, ci={}, by_year={})
    for c in (0, 2, 5, 10):
        x = P_ - 2e-4 * c
        out["net_bps"][c] = 1e4 * float(x.mean())
        out["ci"][c] = [1e4 * v for v in boot(x, mon)]
    # delay
    dp = []
    for (t, k) in zip(T_, wf_key):
        r = TH[k[0]][0]
        e = t + 2
        dp.append(-np.sign(r[t]) * (B["o"][min(e + k[2], len(B["o"]) - 1)] / B["o"][e] - 1.0))
    out["delay1_net_bps"] = 1e4 * float(np.mean(dp) - cost)
    # random entries: the same months, holds, random side
    rng = np.random.default_rng(1)
    usable = np.flatnonzero(B["ok"][: len(B["ok"]) - 1500])
    um = B["m"][usable] // (1440 * 30)
    st = {k: np.flatnonzero(um == k) for k in np.unique(mon)}
    Hh = np.array([k[2] for k in wf_key])
    nul = []
    for _ in range(1000):
        t = np.array([usable[rng.choice(st[k])] for k in mon]) if len(mon) < 4000 else usable[rng.integers(0, len(usable), len(mon))]
        s = rng.choice([-1, 1], len(t))
        nul.append(np.mean(s * (B["o"][t + 1 + Hh] / B["o"][t + 1] - 1.0)) - cost)
    out["null_net_bps"] = [1e4 * float(np.percentile(nul, q)) for q in (5, 50, 95)]
    # equity of the walk-forward, compounding, against buy and hold
    eq = np.prod(1 + P_ - cost)
    out["walk_forward_total"] = float(eq - 1)
    a0, a1 = np.searchsorted(B["year"], 2019), len(B["o"]) - 1
    out["buy_hold_total"] = float(B["o"][a1] / B["o"][a0] - 1)
    # the whole grid, all years and by period
    rows = []
    for k, (t, p) in grid.items():
        rows.append([*k, len(p)] + [round(1e4 * float(p[w].mean() - cost), 1) if w.sum() >= 5 else None
                                    for w in (np.ones(len(p), bool), yr(t) <= 2020, (yr(t) >= 2021) & (yr(t) <= 2022), yr(t) >= 2023)] + [round(tstat(p - cost), 2)])
    out["grid"] = rows
    # Binance, the rule chosen on everything to 2025-07
    best = max(grid, key=lambda k: tstat(grid[k][1] - cost) if len(grid[k][1]) >= 40 else -99)
    N = market("binance")
    fw = {}
    for name, k in (("chosen", best), ("last_year_rule", tuple(chosen[2025]["rule"]))):
        r, a, T = thresholds(N, k[0], days=60)          # the file starts on 2025-10-01: 60 days of history instead of 180
        t, p = trades(N, r, a, T[N["day"], QS.index(k[1])], k[2], k[3])
        fw[name] = dict(rule=list(k), n=len(p), gross_bps=1e4 * float(p.mean()) if len(p) else None, net_bps=1e4 * float(p.mean() - cost) if len(p) else None,
                        t=tstat(p - cost))
    out["binance"] = fw
    json.dump(out, open(HERE / "out/results.json", "w"), indent=1)
    np.savez(HERE / "out/walk_forward.npz", minute=B["m"][T_], gross=P_, hold=Hh)
    print({k: v for k, v in out.items() if k not in ("grid", "chosen")})
    G = pd.DataFrame(rows, columns=["L", "q", "H", "side", "n", "all", "to2020", "2021-22", "2023+", "t"])
    print(G.sort_values("t", ascending=False).head(15).to_string(index=False))
    print("share of the 225 rules with net > 0:", {c: round(float((G[c].astype(float) > 0).mean()), 2) for c in ("all", "to2020", "2021-22", "2023+")})
    print(G.groupby("H")[["all", "to2020", "2021-22", "2023+"]].mean().round(1).to_string())
    print(G.groupby("side")[["all", "to2020", "2021-22", "2023+"]].mean().round(1).to_string())
    print(G.groupby("q")[["all", "to2020", "2021-22", "2023+"]].mean().round(1).to_string())
    print(f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
