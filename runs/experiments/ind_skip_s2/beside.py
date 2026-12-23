"""ind_skip_s2, written after the verdict (13:50) and deciding nothing: the default strategy's trades with both networks (D-084's material line), and what the same change of
inputs does on days that took no part in choosing the indicators, at the level of the logistic that the network starts from (stored scores).
python beside.py <checkout with funnel_night_v1's cells> -> out/beside.{json,txt}"""
import glob
import json
import sys
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
EXP, WT, MAIN = HERE.parent, HERE.parents[2], Path(sys.argv[1])
load = lambda p: json.load(open(p, encoding="utf-8"))  # noqa: E731


def ci(x):
    x = np.asarray(x, float)
    h = student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    return dict(mean=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), up=int((x > 0).sum()), n=len(x))


def runs(x, run=12, n=10000):
    """Neighbouring blocks: runs of 12 are resampled."""
    x = np.asarray(x, float)
    s = np.random.default_rng(0).integers(0, len(x) - run + 1, (n, -(-len(x) // run)))
    m = x[(s[:, :, None] + np.arange(run)).reshape(n, -1)[:, :len(x)]].mean(1)
    return dict(mean=float(x.mean()), lo=float(np.percentile(m, 2.5)), hi=float(np.percentile(m, 97.5)), up=int((x > 0).sum()), n=len(x))


def cells(pattern, tag):
    out = {}
    for d in sorted(glob.glob(str(pattern))):
        r = load(d + "/result.json") if Path(d + "/result.json").exists() else {}
        if r.get("status") == "done":
            t = tag or Path(d).name.split("-ind_skip_")[1][0]
            out.setdefault(t + d.split("__f")[1].split("__")[0], []).append(r["scores"])
    return out


ctl = {**cells(MAIN / "runs/scenarios/funnel_night_v1_screen/*-hygiene__*", "A"), **cells(MAIN / "runs/scenarios/funnel_night_v1_confirm/*-hygiene__*", "B")}
new = cells(WT / "runs/scenarios/ind_skip_s2/*-ind_skip_*", None)
K = [k for k in ctl if k in new]
assert len(K) == 14
v = lambda S, k, q: float(np.mean([s["backtest/" + q] for s in S[k]]))  # noqa: E731
money = {}
for name, S in (("control", ctl), ("ind_skip", new)):
    n, g = np.array([v(S, k, "n_trades") for k in K]), np.array([v(S, k, "gross_edge_per_trade_bps") for k in K])
    money[name] = dict(trades_a_day=float(n.mean() / (14851 / 1440)), gross_per_round_trip_bps=float((n * g).sum() / n.sum()), breakeven_per_side_bps=float((n * g).sum() / n.sum() / 2),
                       growth_at_zero_cost=float(np.mean([v(S, k, "total_return") for k in K])), buy_and_hold=float(np.mean([v(S, k, "buy_and_hold/total_return") for k in K])),
                       rank_among_random_entries=float(np.mean([v(S, k, "random_same_freq/percentile_total_return") for k in K])))
money["difference of growth per block at zero cost"] = ci([v(new, k, "total_return") - v(ctl, k, "total_return") for k in K])
money["difference of gross per round trip, bps"] = ci([v(new, k, "gross_edge_per_trade_bps") - v(ctl, k, "gross_edge_per_trade_bps") for k in K])

U, F = load(EXP / "unseen_days_s2/out/report.json")["blocks"], load(EXP / "freshness_s1/out/blocks.json")
G = [k for k in U if k[0] == "G"]
d = {q: float(np.mean(b["layout"]["ind"]) - np.mean(b["layout"]["ret"])) for q, b in F.items()}
year = np.array([int(q[:4]) for q in d])
x = np.array(list(d.values()))
other = {"nine Binance blocks not used in the choice: 19 indicators - 8 returns": ci([np.mean(U[k]["auc"]["layout"]) - np.mean(U[k]["auc"]["skip8"]) for k in G]),
         "the same blocks: the default network - the logistic on 8 returns": ci([np.mean(U[k]["auc"]["net"]) - np.mean(U[k]["auc"]["skip8"]) for k in G]),
         "261 Bitstamp blocks, 2018-03 to 2025-07": runs(x), "of them since 2021": runs(x[year >= 2021]), "by year": {int(y): float(x[year == y].mean()) for y in np.unique(year)}}
json.dump(dict(money=money, other_days=other), open(HERE / "out/beside.json", "w", encoding="utf-8"), indent=1)
s = lambda c, k=4: f"{c['mean']:+.{k}f} [{c['lo']:+.{k}f}, {c['hi']:+.{k}f}] up {c['up']}/{c['n']}"  # noqa: E731
L = [f"{a:10} " + ", ".join(f"{k} {b:.4g}" for k, b in m.items()) for a, m in money.items() if "trades_a_day" in m] + [f"{a}: {s(m)}" for a, m in money.items() if "mean" in m] + [""]
L += [f"{a}: {s(m)}" for a, m in other.items() if "mean" in m] + ["by year: " + ", ".join(f"{y} {b:+.4f}" for y, b in other["by year"].items())]
(HERE / "out/beside.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
