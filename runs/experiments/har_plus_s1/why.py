"""har_plus_s1: not planned, written after the tests were read. Why do the extra columns lose on two Binance blocks when they are fitted on three weeks?
python why.py -> prints, out/why.json"""
import json
import sys

import numpy as np
import pandas as pd
from run import EXP, HERE, OOS, blocks, crps, fit, fit_k, load, moves, quiet, raw, rows

sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
quiet()
M, out = load("binance"), {}
J = dict(blocks()[0])
for key in ("G-9", "G-5"):
    s = J[key]
    te, ca = rows(M, s, s + OOS), rows(M, s - 30079, s - 79)
    Rt, Rc, y, yc = raw(M, te), raw(M, ca), moves(M, te)[:, 1], moves(M, ca)[:, 1]
    day = pd.to_datetime(np.asarray(M["minute"][te]) * 60, unit="s").strftime("%m-%d %a").to_numpy()
    sg = {}
    for a in ("har", "short", "volume", "all"):
        f = fit(a, M, ca, Rc)
        sg[a] = fit_k(yc, f(Rc)[:, 1]) * f(Rt)[:, 1]
    # the same `short` with the weekend column switched off
    Qc, Qt = dict(Rc, weekend=0 * Rc["weekend"]), dict(Rt, weekend=0 * Rt["weekend"])
    f = fit("short", M, ca, Qc)
    sg["short, no weekend"] = fit_k(yc, f(Qc)[:, 1]) * f(Qt)[:, 1]
    L = {a: crps(y, v) for a, v in sg.items()}
    c0 = float(np.mean(crps(y, np.full(len(y), yc.std()))))
    D = pd.DataFrame({a: (L["har"] - L[a]) / c0 for a in L if a != "har"}).groupby(day, sort=False).sum() / len(te)
    D["move of the day, %"] = [100 * (np.exp(M["lc"][te[day == d][-1]] - M["lc"][te[day == d][0]]) - 1) for d in D.index]
    print(key, pd.Timestamp(int(M["minute"][te[0]]) * 60, unit="s"), "to", pd.Timestamp(int(M["minute"][te[-1]]) * 60, unit="s"))
    print("  spread of the 15-minute moves, calibration and block, bps:", round(1e4 * yc.std(), 1), round(1e4 * y.std(), 1))
    print("  gain over har in CRPSS:", {a: round(float(v), 4) for a, v in D.drop(columns="move of the day, %").sum().items()})
    print((D.assign(**{k: (1e4 * D[k]).round(1) for k in D if "move" not in k})).round(1).to_string())
    out[key] = dict(gain={a: float(v) for a, v in D.drop(columns="move of the day, %").sum().items()}, days={d: r.round(6).to_dict() for d, r in D.iterrows()})
json.dump(out, open(HERE / "out/why.json", "w"), indent=1)
