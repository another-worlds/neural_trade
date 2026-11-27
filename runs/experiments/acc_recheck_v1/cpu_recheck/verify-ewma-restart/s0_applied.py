"""Median over the 5 capacity_v1 control cells of the p50 / p95 applied period per parameter
(from each cell's eval_report_dev.json), written as family instances for s2."""
import glob
import json
import sys

import numpy as np

import neural_trade  # noqa: F401
from neural_trade.indicators import Indicators

CELLS = sorted(glob.glob("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1/*control__f-9*__s0"))
FAM = {"ma": 3, "macd": 3, "rsi": 3, "bb": 3, "atr": 3, "stoch": 3, "willr": 3, "keltner": 3,
       "obv": 3, "vwap": 3, "mfi": 3, "adx": 3, "cci": 3, "donchian": 3}


def find(o):
    if isinstance(o, dict):
        if "applied_periods" in o:
            return o["applied_periods"]
        for v in o.values():
            x = find(v)
            if x is not None:
                return x
    return None


aps = [find(json.load(open(c + "/eval_report_dev.json"))) for c in CELLS]
summary = {}
for q in ("p50", "p95"):
    fams = {}
    for fam, n in FAM.items():
        family = Indicators.get(fam)
        insts = []
        for i in range(n):
            inst = {}
            for p in family.params:
                key = family.learned_name(i, p.name)
                vals = [ap[key][q] for ap in aps]
                inst[p.name] = float(np.median(vals))
                summary.setdefault(key, {})[q] = [round(v, 1) for v in vals]
            insts.append(inst)
        fams[fam] = insts
    json.dump(fams, open(f"applied_{q}.json", "w"), indent=1)
json.dump(summary, open("applied_summary.json", "w"), indent=1)
for k, v in summary.items():
    print(f"{k:22s} p50 {v['p50']}  p95 {v['p95']}")
