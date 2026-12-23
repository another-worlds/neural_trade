"""planted_indicator_v1, beside the rules: how far the network moved its learnable periods by the epoch it serves. python periods.py -> prints, periods.json"""
import csv
import glob
import json
import os
import re
from math import exp, log
from pathlib import Path

HERE = Path(__file__).resolve().parent
STORES = (("planted", HERE.parents[1] / "scenarios/planted_indicator_v1", r"default_(\w+)__f(-\d+)"), ("real market, 2021 to 2025", HERE.parents[1] / "scenarios/other_years_s3", r"-\w*?(b\d+)()_"))


def far(now, start):
    """The typical change of a period: the geometric mean of the factors, whatever their direction."""
    return exp(sum(abs(log(now[c] / start[c])) for c in start) / len(start)) - 1


def cell(d):
    start = json.load(open(d + "/period_init.json", encoding="utf-8"))["periods"]
    served = json.load(open(d + "/status.json", encoding="utf-8"))["weights_epoch"]
    rows = list(csv.DictReader(open(d + "/indicator_params_history.csv", encoding="utf-8")))
    start = {c: v for c, v in start.items() if c in rows[0]}
    now = {c: float(rows[served - 1][c]) for c in start}
    last = {c: float(rows[-2 if len(rows) > served else -1][c]) for c in start}                              # the last row holds the restored weights
    factor = {c: abs(log(now[c] / v)) for c, v in start.items()}
    most = max(factor, key=factor.get)
    return dict(epoch=served, epochs=len(rows) - 1, periods=len(start), typical=far(now, start), most=[most, start[most], now[most]], rsi=[now[f"rsi_period_{i}"] for i in range(3)], before_the_end=far(last, start))


OUT = {}
for name, store, pattern in STORES:
    for d in sorted(glob.glob(str(store / "*"))):
        if os.path.exists(d + "/result.json") and json.load(open(d + "/result.json", encoding="utf-8"))["status"] == "done":
            m = re.search(pattern, Path(d).name)
            OUT[f"{name} | {''.join(m.groups()) if m else Path(d).name[-20:]}"] = cell(d)
json.dump(OUT, open(HERE / "periods.json", "w", encoding="utf-8", newline="\n"), indent=0)
for a, q in OUT.items():
    print(f"{a:40} served epoch {q['epoch']} of {q['epochs']}: {q['periods']} periods, typical change {100 * q['typical']:.1f}%, largest {q['most'][0]} {q['most'][1]:.0f} -> {q['most'][2]:.1f}; RSI 9 14 21 -> {' '.join(f'{x:.1f}' for x in q['rsi'])}; at the last epoch {100 * q['before_the_end']:.1f}%")
for g in ("planted", "real"):
    v = [q for a, q in OUT.items() if a.startswith(g)]
    if v:
        print(g, len(v), "cells: typical change at the served epoch", f"{100 * sum(q['typical'] for q in v) / len(v):.1f}%,", "at the last epoch", f"{100 * sum(q['before_the_end'] for q in v) / len(v):.1f}%,", "RSI periods served from", f"{min(min(q['rsi']) for q in v):.1f} to {max(max(q['rsi']) for q in v):.1f}")
