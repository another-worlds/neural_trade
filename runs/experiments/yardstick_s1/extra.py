"""yardstick_s1, after the verdicts (exploratory): who stands first under each rule and what that row earns; what the net Sharpe ratio measures among losers. python extra.py -> out/extra.json"""
import json

import numpy as np
from report import HERE, PRICE, ranks, table

rho = lambda x, y: float(np.corrcoef(ranks(x), ranks(y))[0, 1])  # noqa: E731
name = lambda r: f"{r['arm']} {r['strategy']}"  # noqa: E731

if __name__ == "__main__":
    R, out = json.load(open(HERE / "out/rows.json")), {}
    for t in "AB":
        rows, _ = table(R, t)
        cand = [r for r in rows if r["strategy"] != "buy_and_hold"]                       # holding is a baseline, not a candidate
        pick = dict(a=max(cand, key=lambda r: r["a"]), b=max(cand, key=lambda r: r["b"]), c=max((r for r in cand if r["money"] > 0), key=lambda r: r["a"], default=None))
        o = out[t] = {k: r and dict(row=name(r), sharpe0=r["a"], sharpe10=r["b"], percent_per_block=100 * float(np.expm1(r["money"])), trades=r["n"]) for k, r in pick.items()}
        lose = [r for r in rows if r["money"] < 0]
        o["hold_percent_per_block"] = next(100 * float(np.expm1(r["money"])) for r in rows if r["strategy"] == "buy_and_hold")
        o["losers"] = dict(sharpe10_with_few_trades=rho([r["b"] for r in lose], [-r["n"] for r in lose]), sharpe10_with_money=rho([r["b"] for r in lose], [r["money"] for r in lose]),
                           sharpe10_with_sharpe0=rho([r["b"] for r in lose], [r["a"] for r in lose]),
                           money_with_few_trades=rho([r["money"] for r in lose], [-r["n"] for r in lose]))
        d = [r for r in rows if r["strategy"] == "calibrated_quantile"]
        if len(d) > 3:
            o["default_strategy_six_networks"] = dict(sharpe10_with_few_trades=rho([r["b"] for r in d], [-r["n"] for r in d]), sharpe10_with_sharpe0=rho([r["b"] for r in d], [r["a"] for r in d]))
        blocks = {}
        for r in R:
            if r["set"] == t and f"{r['arm']} {r['strategy']}" == o["a"]["row"]:
                blocks[r["fold"]] = round(100 * float(np.expm1(r["10"]["growth"])), 1)
        o["first_by_a_every_block_percent"] = blocks
        print(t, json.dumps(o, indent=1, ensure_ascii=False))
    json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
    assert set(PRICE)
