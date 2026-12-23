"""The second look (see "Second look" in SPEC.md): the formula that learns the sign, on the days where nobody has scored it yet at these horizons. python second.py -> out/second.{json,txt}"""
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("beside", HERE / "beside.py")
B = importlib.util.module_from_spec(s)
s.loader.exec_module(B)
m, np, HS, YEARS, DAY = B.m, B.np, B.HS, B.YEARS, B.DAY


def ratio(day, value, weight, level):
    """Mean per call and its interval, runs of 30 days."""
    D = m.daily(day, value, weight)
    q = m.summed(D, m.runs(len(D)))
    return dict(mean=float(D[:, 0].sum() / D[:, 1].sum()), ci=m.interval(q[:, 0] / np.maximum(q[:, 1], 1e-9), level))


def corr(day, a, b, level):
    D = m.daily(day, np.ones(len(a)), a, b, a * b, a * a, b * b)
    c = lambda q: (q[..., 3] / q[..., 0] - q[..., 1] * q[..., 2] / q[..., 0] ** 2) / np.sqrt((q[..., 4] / q[..., 0] - (q[..., 1] / q[..., 0]) ** 2) * (q[..., 5] / q[..., 0] - (q[..., 2] / q[..., 0]) ** 2))  # noqa: E731
    return dict(mean=float(c(D.sum(0))), ci=m.interval(c(m.summed(D, m.runs(len(D)))), level))


def single(w, sign, move, h):
    """One trade at a time: enter at the first strict call while flat, hold h minutes. Index and gross bps of every trade."""
    k, out, step = 0, [], h // m.GRID
    at = np.flatnonzero(w)
    while True:
        j = np.searchsorted(at, k)
        if j == len(at):
            return np.array(out, int), (sign * move)[np.array(out, int)]
        out.append(at[j])
        k = at[j] + step


def main():
    t0 = time.time()
    _, r, p = m.R.ME.setup()
    b, q = m.market(p, "bit"), m.market(p, "bin")
    n, root = len(b["lc"]), np.sqrt(HS)
    start = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in YEARS} | {2026: n - max(HS) - 1, "bin": n}
    one, X, line, T = m.PEN.index(1.0), [], {}, []
    for y in (*YEARS, "bin"):
        G = B.Sign(b, np.arange(m.WARM, start[y] - DAY - max(HS) - 1, m.STEP))
        line[y] = np.quantile(np.abs(G.bps(b, np.arange(start[y] - 365 * DAY, start[y], 60))[:, :, one]), .9, 0)
        if y == "bin":
            far = {k: np.arange(s, s + m.OOS - m.GRID - 1, m.GRID) for k, s in r.C.blocks()[0]}
            far = {k: (t, G.bps(q, t)[:, :, one]) for k, t in far.items()}
        else:
            t = np.arange(start[y], start[y + 1], m.GRID)
            X.append(G.bps(b, t)[:, :, one])
            T.append(t)
        print(y, f"{time.time() - t0:.0f} s", flush=True)
    year, t, X = np.concatenate([np.full(len(t), y) for t, y in zip(T, YEARS)]), np.concatenate(T), np.concatenate(X)
    M, S = m.moves(b, t)
    unit, day = 1e4 * b["u"][t][:, None] * root, b["minute"][t] // DAY
    Y, bar = np.clip(M / unit, -3, 3), np.array([line[y] for y in YEARS])[year - YEARS[0]]
    fresh, new, J, L, lev = year < 2021, year >= 2021, {}, [], 1 - .05 / 4
    c = np.exp(q["lc"])
    f = lambda q, k=1: f"{q['mean']:+.{k}f} [{q['ci'][0]:+.{k}f}, {q['ci'][1]:+.{k}f}]"  # noqa: E731
    L.append(f"fresh days: 2019 and 2020 on Bitstamp ({len(np.unique(day[fresh]))} days), 23 Binance blocks; interval of the rules {100 * lev:.2f}% from 240 minutes on, 95% elsewhere")
    for j, h in enumerate(HS):
        lv, x, sg = lev if h >= 240 else .95, X[:, j], np.sign(X[:, j])
        w = np.abs(x) > bar[:, j]
        J[h] = o = {}
        for name, g in (("fresh", fresh), ("since 2021", new), ("all", year > 0)):
            k, drift = w & g, float(M[g, j].mean())
            o[name] = dict(corr=corr(day[g], x[g] / unit[g, j], Y[g, j], lv), gross=ratio(day[g], (w * sg * M[:, j])[g], w[g].astype(float), lv), share=float(w[g].mean()), bought=float((sg[k] > 0).mean()), drift=drift,
                           buys=float(M[k & (sg > 0), j].mean()), sales=float(-M[k & (sg < 0), j].mean()), no_drift=float((sg * (M[:, j] - drift))[k].mean()), days=int(len(np.unique(day[k]))))
        o["years"] = {y: float((sg * M[:, j])[w & (year == y)].mean()) for y in YEARS}
        v, a, z = [], [], []
        for tt, say in far.values():
            s0 = int(tt[0])
            end = tt + 1 + h
            ok = end < s0 + m.OOS
            mv = np.where(ok, 1e4 * (c[np.minimum(end, s0 + m.OOS - 1)] / c[tt + 1] - 1), 0.0)
            g = ok & (np.abs(say[:, j]) > line["bin"][j])
            un = 1e4 * q["u"][tt] * h ** .5
            v.append((float((np.sign(say[:, j]) * mv)[g].sum()), int(g.sum())))
            a.append(float(np.corrcoef((say[:, j] / un)[ok], np.clip(mv / un, -3, 3)[ok])[0, 1]))
        v, a = np.array(v), np.array(a)
        mean = v[:, 0].sum() / max(v[:, 1].sum(), 1)
        e = 2.074 * np.sqrt(((v[:, 0] - mean * v[:, 1]) ** 2).sum() * 23 / 22) / max(v[:, 1].sum(), 1)
        z = m.R.student(a, .95)
        o["binance"] = dict(gross=dict(mean=float(mean), ci=[float(mean - e), float(mean + e)]), calls=int(v[:, 1].sum()), corr=dict(mean=z["mean"], ci=[z["lo"], z["hi"]]), up=z["up"])
        i, g = single(w, sg, M[:, j], h)
        o["trades"] = {}
        for name, k in (("fresh", year[i] < 2021), ("since 2021", year[i] >= 2021)):
            d = day[i][k] - day[fresh if name == "fresh" else new].min()
            D = np.column_stack([np.bincount(d, x, len(np.unique(day[fresh if name == "fresh" else new]))) for x in (g[k] - 2 * m.COST, np.ones(k.sum()))])
            u = m.summed(D, m.runs(len(D)))
            o["trades"][name] = dict(n=int(k.sum()), net=dict(mean=float((g[k] - 2 * m.COST).mean()), ci=m.interval(u[:, 0] / np.maximum(u[:, 1], 1), .95)), a_year=float((g[k] - 2 * m.COST).sum() / 100 / len(D) * 365))
        A, C = o["fresh"], o["since 2021"]
        o["S1"], o["S2"] = A["corr"]["ci"][0] > 0, "PAYS" if A["gross"]["ci"][0] > 20 else "does not pay" if A["gross"]["ci"][1] < 20 else "cannot be said"
        L.append(f"{h:5} min | FRESH 2019-20: correlation {f(A['corr'], 3)}{' HOLDS' if o['S1'] else ''}; strictest tenth {f(A['gross'])} -> {o['S2']}; without the drift {A['no_drift']:+.1f}; buys {A['buys']:+.1f}, sales {A['sales']:+.1f} | Binance: correlation {f(o['binance']['corr'], 3)}, {f(o['binance']['gross'])}")
        L.append(f"          | known, since 2021: correlation {f(C['corr'], 3)}; {f(C['gross'])}; without the drift {C['no_drift']:+.1f}; buys {C['buys']:+.1f}, sales {C['sales']:+.1f} ({100 * C['bought']:.0f}% buys), {C['days']} days; by year " + " ".join(f"{y}: {v:+.0f}" for y, v in o["years"].items()))
        L.append("          | one trade at a time, 20 bps a round trip: " + "; ".join(f"{k}: {v['n']} trades, net {f(v['net'])}, {v['a_year']:+.0f}% a year" for k, v in o["trades"].items()))
    # the algorithm with the better learner: a promise = score x the slope of the outcome on the score in the tested years before
    slope = lambda w, j: float(((X[w, j] / unit[w, j]) * Y[w, j]).sum() / ((X[w, j] / unit[w, j]) ** 2).sum())  # noqa: E731
    Z = np.stack([X[:, j] * np.array([0.0] + [max(slope(year < y, j), 0) for y in YEARS[1:]])[year - YEARS[0]] for j in range(len(HS))], 1)
    hold = m.daily(day[new], S[new])[:, 0] / 1e4
    J["account"] = {}
    for name, short in (("with short sales", True), ("coins or cash", False)):
        for cost in (0.0, 1.0, 2.0, 5.0, 10.0):
            net, pos, turn = m.account(Z[new], S[new], cost, short)
            D = m.daily(day[new], net, turn, pos * S[new])
            x, sr = D[:, 0] / 1e4, lambda v: float(v.mean() / v.std() * 365 ** .5)
            u = m.summed(np.column_stack([x, x * x, hold, hold * hold]), m.runs(len(x)))
            nn = 30 * m.runs(len(x)).shape[1]
            J["account"][f"{name}, {cost}"] = o = dict(year=float(365 * x.mean()), ci=m.interval(365 * u[:, 0] / nn, .95), sharpe=sr(x), more=sr(x) - sr(hold), more_ci=m.interval(m.sharpe(u[:, 0] / nn, u[:, 1] / nn) - m.sharpe(u[:, 2] / nn, u[:, 3] / nn), .95),
                                                       trips=float(365 * D[:, 1].mean() / 2), gross_trip=float(D[:, 2].sum() / max(D[:, 1].sum() / 2, 1)), years={int(y): float(net[year[new] == y].sum() / 100) for y in YEARS[2:]}, invested=float(np.abs(pos).mean()))
            L.append(f"  {name:16} {cost:4} bps a side: {100 * o['year']:+.0f}% a year [{100 * o['ci'][0]:+.0f}, {100 * o['ci'][1]:+.0f}] | Sharpe {o['sharpe']:+.2f}, against holding {o['more']:+.2f} [{o['more_ci'][0]:+.2f}, {o['more_ci'][1]:+.2f}] | {o['trips']:.0f} round trips a year, {o['gross_trip']:+.1f} bps gross each, invested {100 * o['invested']:.0f}% | " + " ".join(f"{y}: {v:+.0f}%" for y, v in o["years"].items()))
    (HERE / "out/second.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/second.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print("\n".join(L))


if __name__ == "__main__":
    main()
