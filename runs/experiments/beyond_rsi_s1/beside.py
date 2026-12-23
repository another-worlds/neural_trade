"""beyond_rsi_s1, beside the rules (written after report.py had been read; decides nothing): the models against today's network and the night's best ones, by set of blocks and by year.
python beside.py -> prints, out/beside.txt"""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
L = []


def say(x):
    L.append(x)
    print(x)


def ci(x):
    n, w = len(x), student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    q = x.mean() / w
    return f"{x.mean():+.4f} [{x.mean() - w:+.4f}, {x.mean() + w:+.4f}] up {(x > 0).sum()} of {n}" + (f", above zero up to a common correlation of {(q * q - 1) / (q * q + n - 1):.2f}" if q > 1 else "")


if __name__ == "__main__":
    B = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))["blocks"]
    bi, bit = [q for q in B if q["market"] == "bin"], [q for q in B if q["market"] == "bit"]
    one = {q["block"]: q for q in json.load(open(EXP / "one_indicator_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bin"}
    deep = json.load(open(EXP / "prior_s1/out/beside.json", encoding="utf-8"))["blocks"]                 # without the last ten minutes of a block
    get = lambda a, t: np.array([q["auc"][a][t] for q in bi])  # noqa: E731
    base = {"today's network": [np.array([np.mean(one[q["block"]]["network"][t]) for q in bi]) for t in (0, 1)],
            "deep, years (one network)": [np.array([deep[q["block"]]["later"][s] for q in bi]) for s in ("close", "+1")],
            "five deep and the linear model": [np.array([deep[q["block"]]["later + linear, later"][s] for q in bi]) for s in ("close", "+1")]}
    say("23 Binance blocks, 95% intervals")
    for a in ("depends", "trees", "rsi + depends", "rsi + trees"):
        for n, b in base.items():
            say(f"  {a:14} - {n:32} today {ci(get(a, 0) - b[0])}; later {ci(get(a, 1) - b[1])}")
    net = base["today's network"][0]
    for s in "ABG":
        i = [j for j, q in enumerate(bi) if q["block"][0] == s]
        say(f"  set {s}: depends - RSI 30 {ci((get('depends', 0) - get('rsi', 0))[i])};  depends - network {ci((get('depends', 0) - net)[i])}")
    folds = json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8"))
    s0 = [q for q in folds if q["block"] == 108][0]["oos"] - 108 * 14851
    year = np.array([int(str(np.datetime64("2016-12-31T19:00") + np.timedelta64(int(s0 + q["block"] * 14851), "m"))[:4]) for q in bit])
    for y in np.unique(year):
        i = year == y
        d = {a: np.array([q["auc"][a][0] - q["auc"]["rsi"][0] for q in bit])[i] for a in ("depends", "trees")}
        say(f"  {y}, {i.sum()} Bitstamp blocks: RSI 30 {np.mean([q['auc']['rsi'][0] for q, k in zip(bit, i) if k]):.4f}; depends - RSI 30 {d['depends'].mean():+.4f}, up {(d['depends'] > 0).sum()}; trees - RSI 30 {d['trees'].mean():+.4f}, up {(d['trees'] > 0).sum()}")
    S = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))["settings"]
    for n, q in S.items():
        say(f"  settings on 2019 and 2020, {n}: " + " ".join(f"{k} {v:.4f}" for k, v in q.items()))
    (HERE / "out/beside.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
