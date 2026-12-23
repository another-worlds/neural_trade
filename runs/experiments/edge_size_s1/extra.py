"""edge_size_s1, written after the results of report.py were read: why so few trades, and does the choice by expected move help the project's own network? python extra.py -> prints, out/extra.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402

REP = R.module(HERE / "report.py", "edge_report")              # another study's report.py is first on the path
resample, summary = REP.resample, REP.summary

OUT = {}
fmt = lambda r: "none" if not r["n"] else f"{r['n']:4d}: {r['mean']:+7.1f} [{r['lo']:+.1f}, {r['hi']:+.1f}]"  # noqa: E731


def promised(i, e, r, month, all_months):
    """What the forecast promised and what came, by the size of the promise (15 minutes)."""
    out, edges = [], [0, .5, 1, 2, 3, 5, 7.5, 10, 15, 1e9]
    for a, b in zip(edges, edges[1:]):
        w = (np.abs(e) >= a) & (np.abs(e) < b)
        s = summary(np.sign(e[w]) * r[w], month[w], all_months)
        out.append(dict(lo=a, hi=None if b > 1e8 else b, promised=float(np.abs(e[w]).mean()), minutes=int(w.sum()), months=len(np.unique(month[w])), got=s))
    return out


def main():
    R.quiet()
    B = {k: v for k, v in np.load(R.OUT / "bitstamp.npz").items()}
    M, names, i, month = R.load("bitstamp"), B["names"], B["i"], B["month"]
    r = 1e4 * R.move(M, i, 15)[0]
    fin, all_months = np.isfinite(r), np.unique(month)
    year, e = np.array([int(str(m)[:4]) for m in names])[month], B["exp"][:, 0].astype(float)
    print("15 minutes, Bitstamp 2019 to 2025-07: promised and got, gross bps")
    OUT["promised"] = {}
    for lab, w in (("all", fin), ("since 2022", fin & (year >= 2022))):
        OUT["promised"][lab] = promised(i[w], e[w], r[w], month[w], np.unique(month[w]))
        for q in OUT["promised"][lab]:
            print(f"  {lab:10s} {q['lo']:>4} to {q['hi']}: {q['minutes']:8d} minutes in {q['months']:3d} months, promised {q['promised']:6.2f}, got {q['got']['mean']:+7.2f} [{q['got']['lo']:+.2f}, {q['got']['hi']:+.2f}]")

    P = R.module(R.EXP / "deep_history_s1/prep.py", "deep_prep")
    df = P.load("bitstamp")[0]
    high, low, c = df["high"].to_numpy(float), df["low"].to_numpy(float), M["c"]
    crash = {str(d)[:10] for d, *_ in json.load(open(R.EXP / "hyp_night_v1/curves.json"))["trades"]["both"]}
    print("\ntrades of 15 minutes when at least 10 bps are promised, net of 20 bps")
    p = R.trades(i, e, 10, 15)
    s, a, b = np.sign(e[p]), i[p] + 1, i[p] + 16
    day = np.array([str(np.datetime64(int(M["minute"][q]), "m"))[:10] for q in i[p]])
    net = s * r[p] - 20
    ep = np.concatenate([[0], np.cumsum(np.diff(i[p]) > 1440)])                                # trades less than a day apart are one episode
    late = s * 1e4 * (c[b + 1] / c[a + 1] - 1) - 20
    worst = s * 1e4 * (np.where(s > 0, low[b], high[b]) / np.where(s > 0, high[a], low[a]) - 1) - 20
    rows = {"all": np.ones(len(p), bool), "since 2022": year[p] >= 2022, "purchases": s > 0, "sales": s < 0, "on days of the crash rule": np.isin(day, list(crash)), "other days": ~np.isin(day, list(crash))}
    OUT["ten"] = dict(episodes=int(ep[-1] + 1), days=len(set(day)))
    for k, w in rows.items():
        OUT["ten"][k] = summary(net[w], month[p][w], all_months)
        print(f"  {k:26s} {fmt(OUT['ten'][k])}")
    OUT["ten"].update({"one minute later": summary(late, month[p], all_months), "worst prices of both minutes": summary(worst, month[p], all_months), "episodes as the unit": summary(net, ep, np.unique(ep))})
    for k in ("one minute later", "worst prices of both minutes", "episodes as the unit"):
        print(f"  {k:26s} {fmt(OUT['ten'][k])}")
    OUT["ten"]["by year"] = {int(y): [int((year[p] == y).sum()), float(net[year[p] == y].mean())] for y in np.unique(year[p])}
    print("  by year", {y: (n, round(v)) for y, (n, v) in OUT["ten"]["by year"].items()}, "| episodes", OUT["ten"]["episodes"], "| days", OUT["ten"]["days"])

    print("\nthe strictest minutes of each Binance block, gross bps of the 15-minute move in the direction of the forecast")
    V, N = {k: v for k, v in np.load(R.OUT / "binance.npz").items()}, R.load("binance")
    D, HP = R.module(R.EXP / "delay_s1/run.py", "delay_run"), R.module(R.EXP / "har_plus_s1/run.py", "har_plus_run")
    J = HP.blocks()[0]
    OUT["binance"] = {}
    for top in (5, 1, .2):
        rows = {"this study's model": [], "the default network": []}
        for k, (key, st) in enumerate(J):
            w = V["month"] == k
            ii, size, y = V["i"][w], V["size"][w, 0].astype(float), 1e4 * R.move(N, V["i"][w], 15)[0]
            nets = [np.log(z / (1 - z))[:, 1] for z in (np.clip(q[ii - st], 1e-6, 1 - 1e-6) for q in D.stored(key, st)["network"])]
            for name, Z in (("this study's model", [V["conf"][w, 0].astype(float)]), ("the default network", [z - np.median(z) for z in nets])):
                got = []
                for z in Z:
                    pick = lambda v: float(np.mean((np.sign(v) * y)[np.abs(v) >= np.quantile(np.abs(v), 1 - top / 100)]))  # noqa: E731,B023
                    got.append((pick(z * size), pick(z)))
                rows[name].append(np.mean(got, 0))
        for name, v in rows.items():
            v = np.array(v)
            g = np.arange(len(v))
            d = resample(g, [(v[:, 0], g), (v[:, 1], g), (v[:, 0] - v[:, 1], g)])
            OUT["binance"][f"{name}, top {top}%"] = q = {k: dict(mean=float(x.mean()), lo=float(np.percentile(z, 2.5)), hi=float(np.percentile(z, 97.5))) for k, x, z in zip(("expected move", "confidence", "difference"), (v[:, 0], v[:, 1], v[:, 0] - v[:, 1]), d)}
            q["up"] = int((v[:, 0] > v[:, 1]).sum())
            print(f"  {name:20s} top {top:>3}%: " + " | ".join(f"{k} {x['mean']:+.2f} [{x['lo']:+.2f}, {x['hi']:+.2f}]" for k, x in q.items() if k != "up") + f", better in {q['up']} of 23")
    print("\n15 minutes at small costs per side, the cost as the threshold: net per trade, % a year")
    OUT["fine"], span = {}, {"since 2019": (i[-1] - i[0]) / 1440 / 365.25, "since 2022": (i[-1] - i[np.argmax(year >= 2022)]) / 1440 / 365.25, "Binance": 23 * 14851 / 1440 / 365.25}
    for c in (0, .1, .25, .5, .75, 1, 1.5, 2):
        q = R.trades(i, e, 2 * c, 15)
        x, row = np.sign(e[q]) * r[q] - 2 * c, {}
        for k, w in (("since 2019", np.ones(len(q), bool)), ("since 2022", year[q] >= 2022)):
            row[k] = dict(summary(x[w], month[q][w], np.unique(month[year >= 2022]) if k == "since 2022" else all_months), percent_year=float(x[w].sum() / 100 / span[k]), n_year=float(w.sum() / span[k]))
        net, g = [], []
        for k in range(23):
            w = np.flatnonzero(V["month"] == k)
            q = w[R.trades(V["i"][w], V["exp"][w, 0].astype(float), 2 * c, 15, stop=V["stop"][w[0]])]
            net.append(np.sign(V["exp"][q, 0]) * 1e4 * R.move(N, V["i"][q], 15)[0] - 2 * c)
            g.append(np.full(len(q), k))
        net, g = np.concatenate(net), np.concatenate(g)
        row["Binance"] = dict(summary(net, g, np.arange(23)), percent_year=float(net.sum() / 100 / span["Binance"]), n_year=len(net) / span["Binance"])
        OUT["fine"][str(c)] = row
        print(f"  {c:>4}: " + " | ".join(f"{k} {v['mean']:+.2f} [{v['lo']:+.2f}, {v['hi']:+.2f}], {v['n_year']:.0f} trades, {v['percent_year']:+.1f}%" for k, v in row.items()))
    print("\nminutes whose expected move is larger than 20 bps, and the trades they became")
    OUT["beyond"] = {}
    for j, h in enumerate(R.H):
        w, q = np.abs(B["exp"][:, j].astype(float)) > R.COST, R.trades(i, B["exp"][:, j].astype(float), R.COST, h)
        OUT["beyond"][f"{h} min"] = dict(minutes=int(w.sum()), trades=len(q), days=len({int(M["minute"][x]) // 1440 for x in i[w]}), minutes_since_2022=int((w & (year >= 2022)).sum()))
        print(f"  {h} min:", OUT["beyond"][f"{h} min"])
    print("\n15 minutes: % of the account by year, by the cost per side")
    OUT["by_year"] = {}
    for c in REP.COSTS:
        q = R.trades(i, e, 2 * c, 15)
        x = np.sign(e[q]) * r[q] - 2 * c
        OUT["by_year"][str(c)] = row = {int(y): float(x[year[q] == y].sum() / 100) for y in np.unique(year)}
        print(f"  {c:>4}:", {y: round(v, 1) for y, v in row.items()}, f"| until 2021 {sum(v for y, v in row.items() if y < 2022):+.1f} of {sum(row.values()):+.1f}")
    print("\n15 minutes: what the account itself does in a year, % (every trade with the whole account, reinvested), beside the plain sum of the trades")
    OUT["account"] = {}
    for c in (0, .25, .5, 1, 2, 3, 5, 7.5, 10):
        q = R.trades(i, e, 2 * c, 15)
        x, row = np.sign(e[q]) * r[q] - 2 * c, {}
        for k, w in (("since 2019", np.ones(len(q), bool)), ("since 2022", year[q] >= 2022)):
            row[k] = dict(sum=float(x[w].sum() / 100 / span[k]), account=100 * float(np.expm1(np.log1p(x[w] / 1e4).sum() / span[k])))
        net = []
        for k in range(23):
            w = np.flatnonzero(V["month"] == k)
            q = w[R.trades(V["i"][w], V["exp"][w, 0].astype(float), 2 * c, 15, stop=V["stop"][w[0]])]
            net.append(np.sign(V["exp"][q, 0]) * 1e4 * R.move(N, V["i"][q], 15)[0] - 2 * c)
        net = np.concatenate(net)
        row["Binance"] = dict(sum=float(net.sum() / 100 / span["Binance"]), account=100 * float(np.expm1(np.log1p(net / 1e4).sum() / span["Binance"])), n=len(net))
        OUT["account"][str(c)] = row
        print(f"  {c:>4}: " + " | ".join(f"{k} account {v['account']:+.1f}%, sum {v['sum']:+.1f}%" for k, v in row.items()))
    f0 = np.sign(e[p20 := R.trades(i, e, R.COST, 15)]) * r[p20] - R.COST                         # E1, by days instead of months and without its best trades
    days = np.array([int(M["minute"][x]) // 1440 for x in i[p20]])
    OUT["E1"] = dict(by_days=summary(f0, days, np.unique(days)), months=len(np.unique(month[p20])), median=float(np.median(f0)), without_best_three=float(np.sort(f0)[:-3].mean()), by_year={int(y): int((year[p20] == y).sum()) for y in np.unique(year[p20])})
    print("\nE1:", OUT["E1"])
    json.dump(OUT, open(HERE / "out/extra.json", "w"), indent=1)


if __name__ == "__main__":
    main()
