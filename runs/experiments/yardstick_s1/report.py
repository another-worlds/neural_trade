"""yardstick_s1: the tables and verdicts of SPEC.md. python report.py -> prints, out/verdicts.json"""
import json
from itertools import combinations
from pathlib import Path

import numpy as np

HERE, PRICE = Path(__file__).resolve().parent, ("buy_and_hold", "ta_ma_cross", "ta_rsi", "ta_bollinger")
ranks = lambda x: np.argsort(np.argsort(-np.asarray(x)))  # noqa: E731


def table(R, t):
    G = {}
    for r in R:
        if r["set"] == t:
            G.setdefault((r["arm"], r["strategy"]), []).append(r)
    rows = [dict(arm=k[0], strategy=k[1], blocks=len(v), a=float(np.mean([q["0"]["sharpe"] for q in v])), b=float(np.mean([q["10"]["sharpe"] for q in v])),
                 money=float(np.mean([q["10"]["growth"] for q in v])), n=float(np.mean([q["0"]["n"] for q in v]))) for k, v in G.items()]
    return [r for r in rows if r["n"] > 0], [f"{r['arm']} {r['strategy']}" for r in rows if r["n"] == 0]


def judge(rows):
    fc, lose = [r for r in rows if r["strategy"] not in PRICE], [r for r in rows if r["money"] < 0]
    P = list(combinations(lose, 2))
    wrong = [(x, y) for x, y in P if (x["b"] - y["b"]) * (x["money"] - y["money"]) < 0]
    order, first = sorted(lose, key=lambda r: -r["money"]), max(lose, key=lambda r: r["b"]) if lose else None
    rho = float(np.corrcoef(ranks([r["a"] for r in rows]), ranks([r["money"] for r in rows]))[0, 1])
    share = len(wrong) / len(P) if P else 0.0
    return dict(rows=len(rows), forecast_rows=len(fc), forecast_rows_that_earn=sum(r["money"] > 0 for r in fc), rows_that_earn=[f"{r['arm']} {r['strategy']}" for r in rows if r["money"] > 0], losers=len(lose),
                wrong_pairs=share, first_loser_by_b=f"{first['arm']} {first['strategy']}" if first else None, its_place_by_money=order.index(first) + 1 if first else None, rank_corr_a_money=rho,
                Y1=sum(r["money"] > 0 for r in fc) >= 3, Y2=bool(P) and share <= .05 and order.index(first) < 3, Y3=rho > 0)


if __name__ == "__main__":
    R, out = json.load(open(HERE / "out/rows.json")), {}
    for t in "AB":
        rows, idle = table(R, t)
        v = out[t] = judge(rows) | dict(idle=idle)
        pa, pb, pm = (ranks([r[k] for r in rows]) + 1 for k in ("a", "b", "money"))
        print(f"\nset {t}: {len(rows)} rows; no trade: {idle}\n{'arm':10s} {'strategy':24s} trades/block  Sharpe at 0 (place)  Sharpe at 10 (place)  account after 10 bps per block (place)")
        for i in np.argsort(pm):
            r = rows[i]
            print(f"{r['arm']:10s} {r['strategy']:24s} {r['n']:10.0f} {r['a']:12.2f} ({pa[i]:2d}) {r['b']:14.2f} ({pb[i]:2d}) {100 * np.expm1(r['money']):16.1f}% ({pm[i]:2d})")
        print({k: (round(x, 3) if isinstance(x, float) else x) for k, x in v.items()})
    json.dump(out, open(HERE / "out/verdicts.json", "w"), indent=1)
