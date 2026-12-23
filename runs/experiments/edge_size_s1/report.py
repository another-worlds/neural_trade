"""edge_size_s1: the rules of SPEC.md. python report.py -> prints, out/report.json. Written before the first score of the study was read."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

COSTS, TOPS, REPS = (0, 1, 2, 3, 5, 7.5, 10), (5, 1, .2, .05), 10000
OUT = dict(tests={}, year={}, side={}, account={}, cost={}, strict={}, worst={}, binance={})


def resample(groups, parts):
    """Means of several sets over resampled months: ``parts`` is a list of (values, group of each value)."""
    ids = np.unique(groups)
    pick, out = np.random.default_rng(0).integers(0, len(ids), (REPS, len(ids))), []
    for v, g in parts:
        k = np.searchsorted(ids, g)
        s, n = np.bincount(k, v, len(ids)), np.bincount(k, minlength=len(ids))
        out.append(s[pick].sum(1) / np.maximum(n[pick].sum(1), 1))
    return out


def summary(net, month, groups):
    if not len(net):
        return dict(n=0, mean=None, lo=None, hi=None, p=1.0)
    d = resample(groups, [(net, month)])[0]
    return dict(n=len(net), mean=float(net.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)), p=float(np.mean(d <= 0)), right=float(np.mean(net > 0)))


def fmt(r):
    return "no trades" if not r["n"] else f"{r['n']:5d} trades, {r['mean']:+7.1f} bps [{r['lo']:+.1f}, {r['hi']:+.1f}], p {r['p']:.4f}"


def main():
    R.quiet()
    B = {k: v for k, v in np.load(R.OUT / "bitstamp.npz").items()}
    M, names = R.load("bitstamp"), B["names"]
    i, month = B["i"], B["month"]
    assert (np.diff(i) > 0).all()
    year, all_months = np.array([int(str(m)[:4]) for m in names])[month], np.unique(month)
    years = (i[-1] - i[0]) / 1440 / 365.25
    P = R.module(R.EXP / "deep_history_s1/prep.py", "deep_prep")
    df = P.load("bitstamp")[0]
    high, low = df["high"].to_numpy(float), df["low"].to_numpy(float)
    crash = {str(d)[:10] for d, *_ in json.load(open(R.EXP / "hyp_night_v1/curves.json"))["trades"]["both"]}
    print(f"{len(i)} tested minutes, {len(all_months)} months, {years:.2f} years")

    for j, h in enumerate(R.H):
        e, name = B["exp"][:, j].astype(float), f"{h} min"
        p = R.trades(i, e, R.COST, h)
        r, side = 1e4 * R.move(M, i[p], h)[0], np.sign(e[p])
        net = side * r - R.COST
        t = summary(net, month[p], all_months)
        since = year[p] >= 2022
        t["since 2022"] = summary(net[since], month[p][since], all_months[np.array([int(str(names[m])[:4]) for m in all_months]) >= 2022])
        t["promised"] = float(np.abs(e[p]).mean()) if len(p) else None
        OUT["tests"][name] = t
        OUT["year"][name] = {int(y): dict(n=int((year[p] == y).sum()), net=float(net[year[p] == y].mean()) if (year[p] == y).any() else None) for y in np.unique(year)}
        OUT["side"][name] = {k: summary(net[side == s], month[p][side == s], all_months) for k, s in (("purchases", 1), ("sales", -1))}
        a, b = i[p] + 1, i[p] + 1 + h
        inn, out = np.where(side > 0, high[a], low[a]), np.where(side > 0, low[b], high[b])
        OUT["worst"][name] = summary(1e4 * side * (out / inn - 1) - R.COST, month[p], all_months)
        day = np.array([str(np.datetime64(int(M["minute"][q]), "m"))[:10] for q in i[p]])
        OUT["account"][name] = dict(total=float(np.prod(1 + net / 1e4) - 1), hold=float(M["c"][i[-1]] / M["c"][i[0]] - 1), on_crash_days=float(np.mean([d in crash for d in day])) if len(p) else None, days=len(set(day)))
        OUT["cost"][name] = {}
        for c in COSTS:
            q = R.trades(i, e, 2 * c, h)
            x = np.sign(e[q]) * 1e4 * R.move(M, i[q], h)[0] - 2 * c
            w = year[q] >= 2022
            late_years = years - 3.0
            OUT["cost"][name][str(c)] = dict(n_year=len(q) / years, net=float(x.mean()) if len(q) else None, percent_year=float(x.sum() / 100 / years), n_year_late=float(w.sum() / late_years), net_late=float(x[w].mean()) if w.any() else None,
                                             percent_year_late=float(x[w].sum() / 100 / late_years), interval=summary(x, month[q], all_months))
        OUT["strict"][name] = {}
        r_all = 1e4 * R.move(M, i, h)[0]
        fin = np.isfinite(r_all)                                                             # the last minutes of the file have no later move
        for top in TOPS:
            row = {}
            for k, v in (("expected move", e), ("confidence", B["conf"][:, j].astype(float))):
                w = fin & (np.abs(v) >= np.quantile(np.abs(v[fin]), 1 - top / 100))
                row[k] = (np.sign(v[w]) * r_all[w], month[w], year[w])
            d = resample(all_months, [row[k][:2] for k in row])
            OUT["strict"][name][str(top)] = {k: dict(gross=float(v[0].mean()), lo=float(np.percentile(z, 2.5)), hi=float(np.percentile(z, 97.5)), since_2022=float(v[0][v[2] >= 2022].mean()) if (v[2] >= 2022).any() else None,
                                                     months=len(np.unique(v[1]))) for (k, v), z in zip(row.items(), d)}
            OUT["strict"][name][str(top)]["difference"] = dict(mean=float(row["expected move"][0].mean() - row["confidence"][0].mean()), lo=float(np.percentile(d[0] - d[1], 2.5)), hi=float(np.percentile(d[0] - d[1], 97.5)))

    keys = [f"{h} min" for h in R.H]
    order, alive = sorted(keys, key=lambda k: OUT["tests"][k]["p"]), True
    for n, k in enumerate(order):
        t = OUT["tests"][k]
        alive = alive and t["n"] >= 30 and t["mean"] > 0 and t["p"] < .025 / (3 - n)
        t["passes"], t["judged"] = bool(alive), t["n"] >= 30
        t["lead"] = bool(alive and t["since 2022"]["n"] and t["since 2022"]["mean"] > 0)
    print("\nE1 to E3: net per trade at 20 bps a round trip")
    for k in keys:
        t = OUT["tests"][k]
        print(f"  {k:8s} {fmt(t)} | since 2022 {fmt(t['since 2022'])} | promised {t['promised'] or 0:.0f} bps -> " + ("not judged" if not t["judged"] else "PASSES, a lead" if t["lead"] else "PASSES, paid once" if t["passes"] else "fails"))
        print("     by year:", {y: (v["n"], None if v["net"] is None else round(v["net"])) for y, v in OUT["year"][k].items()})
        print("     purchases:", fmt(OUT["side"][k]["purchases"]), "| sales:", fmt(OUT["side"][k]["sales"]))
        print("     worst prices:", fmt(OUT["worst"][k]), "| account", {q: None if v is None else round(v, 3) for q, v in OUT["account"][k].items()})
    d = OUT["strict"]["15 min"]["1"]["difference"]
    OUT["tests"]["E4"] = dict(d, passes=d["lo"] > 0 and d["mean"] > 0)
    print(f"\nE4: strictest 1% at 15 minutes, by expected move - by confidence: {d['mean']:+.2f} bps [{d['lo']:+.2f}, {d['hi']:+.2f}] -> " + ("PASSES" if OUT["tests"]["E4"]["passes"] else "fails"))
    print("\ngross bps of the strictest minutes, by expected move | by confidence | difference")
    for k in keys:
        for top, q in OUT["strict"][k].items():
            f = lambda z: f"{z['gross']:+6.1f} [{z['lo']:+.1f}, {z['hi']:+.1f}] (since 2022 {z['since_2022'] or 0:+.1f}, {z['months']} months)"  # noqa: E731
            print(f"  {k:8s} top {top:>4s}% {f(q['expected move'])} | {f(q['confidence'])} | {q['difference']['mean']:+.1f} [{q['difference']['lo']:+.1f}, {q['difference']['hi']:+.1f}]")
    print("\nthe same rule at other costs, bps per side: trades a year, net bps per trade, net % a year (since 2022)")
    for k in keys:
        for c, q in OUT["cost"][k].items():
            print(f"  {k:8s} {c:>4s}: {q['n_year']:8.0f}, {q['net'] or 0:+7.2f} [{q['interval']['lo'] or 0:+.2f}, {q['interval']['hi'] or 0:+.2f}], {q['percent_year']:+8.1f}%   ({q['n_year_late']:.0f}, {q['net_late'] or 0:+.2f}, {q['percent_year_late']:+.1f}%)")

    V = {k: v for k, v in np.load(R.OUT / "binance.npz").items()}
    N = R.load("binance")
    print("\nBinance, 23 open blocks")
    for j, h in enumerate(R.H):
        k, OUT["binance"][f"{h} min"] = f"{h} min", {}
        for c in COSTS:
            idx, blocks_ = [], []
            for b in np.unique(V["month"]):
                w = np.flatnonzero(V["month"] == b)
                q = w[R.trades(V["i"][w], V["exp"][w, j].astype(float), 2 * c, h, stop=V["stop"][w[0]])]
                idx.append(q)
                blocks_.append(np.full(len(q), b))
            q, g = np.concatenate(idx), np.concatenate(blocks_)
            x = np.sign(V["exp"][q, j]) * 1e4 * R.move(N, V["i"][q], h)[0] - 2 * c
            OUT["binance"][k][str(c)] = dict(summary(x, g, np.unique(V["month"])), n_year=len(q) / (23 * 14851 / 1440 / 365.25), percent_year=float(x.sum() / 100 / (23 * 14851 / 1440 / 365.25)))
            print(f"  {k:8s} {c:>4} bps per side: {fmt(OUT['binance'][k][str(c)])}, {OUT['binance'][k][str(c)]['percent_year']:+.1f}% a year")
    json.dump(OUT, open(HERE / "out/report.json", "w"), indent=1)


if __name__ == "__main__":
    main()
