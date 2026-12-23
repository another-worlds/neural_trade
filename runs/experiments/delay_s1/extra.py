"""delay_s1: not planned, written after the tests were read. The models of the study against each other on the Binance blocks, today's metric; the 14 blocks that earlier studies of the
night chose on and the 9 of unseen_days_s2 apart; and how far the next open lies from the last price. python extra.py -> prints, out/extra.json"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from report import interval, skill

HERE = Path(__file__).resolve().parent
N = json.load(open(HERE / "out/binance.json"))
SETS = {"23 blocks": list(N), "14 seen": [k for k in N if k[0] != "G"], "9 newer": [k for k in N if k[0] == "G"]}
PAIRS = (("years, +1", "years, close"), ("years, +1", "network"), ("years, +1", "deep"), ("years, +1", "19 indicators"), ("19 indicators", "network"), ("years, close", "deep"), ("deep", "network"))
out = {}
for lab, K in SETS.items():
    S = {a: skill([N[k] for k in K], a)["close"] for a in N[K[0]]["arms"]}
    out[lab] = dict(auc={a: float(.5 + v.mean()) for a, v in S.items()}, pairs={})
    print(lab, {a: round(v, 4) for a, v in out[lab]["auc"].items()})
    for a, b in PAIRS:
        d = S[a] - S[b]
        q = out[lab]["pairs"][f"{a} - {b}"] = dict(interval(d, None, 1), up=int((d > 0).sum()))
        t = d.mean() / (d.std(ddof=1) / len(d) ** .5)
        print(f"  {a:14s} - {b:14s} {q['value']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] up in {q['up']} of {q['n']}, t {t:.1f}")
print("by block, years +1 - years close:", {k: round(float(np.mean(N[k]["arms"]["years, +1"]["auc"]["close"]) - np.mean(N[k]["arms"]["years, close"]["auc"]["close"])), 4) for k in N})
import run as R  # noqa: E402  (after ``report``: it puts other studies' folders on the path)

out["jump_bps"] = {}
for name in ("binance", "bitstamp"):
    M = R.load(name)
    g = 1e4 * np.abs(np.asarray(M["open"][1:], float) / np.asarray(M["close"][:-1], float) - 1)
    year = pd.to_datetime(np.asarray(M["minute"][:-1]) * 60, unit="s").year.to_numpy()
    out["jump_bps"][name] = {int(y): dict(mean=float(g[year == y].mean()), over_1=float((g[year == y] > 1).mean())) for y in np.unique(year) if y >= 2018}
    print(f"the jump from the last price to the next open, {name}, mean in bps and share of minutes beyond 1 bp:", {y: (round(q["mean"], 3), round(q["over_1"], 2)) for y, q in out["jump_bps"][name].items()})
json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
