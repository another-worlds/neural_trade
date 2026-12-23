"""har_plus_s1: not planned, written after why.py. Every arm that is fitted on three weeks again without the weekend column, on both markets, and what the column does to the
weight of the daily variance. python no_weekend.py -> prints, out/no_weekend.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))                  # other studies have a run.py too
from run import DEEP, EXP, HERE, H, OOS, blocks, crps, design, fit, floors, load, module, moves, quiet, raw, rows, score  # noqa: E402

ARMS = ("har", "short", "range", "volume", "sign", "all")


def text(r):
    return f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  up in {r['up']} of {r['n']}"


def flat(R):
    return dict(R, weekend=0.0 * R["weekend"])


def long_history(s):
    M = load("bitstamp")
    te, ca = rows(M, s, s + OOS), rows(M, s - 30079, s - 79)
    if len(te) < .8 * OOS or len(ca) < .8 * 30000:
        return None
    Rt, Rc, y, yc = flat(raw(M, te)), flat(raw(M, ca)), moves(M, te), moves(M, ca)
    c0 = [float(np.mean(crps(y[:, j], np.full(len(y), yc[:, j].std())))) for j in range(3)]
    return {a: score((g := fit(a, M, ca, Rc))(Rc), g(Rt), yc, y, np.ones(len(y)), c0)["crpss"][1] for a in ARMS}


def new_market(a):
    key, s = a
    M = load("binance")
    close = np.asarray(M["close"], float)
    te, ca, tr = rows(M, s, s + OOS), rows(M, s - 30079, s - 79), np.arange(s - 103437, s - 103437 + 43200)
    Rt, Rc, y, yc, last = flat(raw(M, te)), flat(raw(M, ca)), moves(M, te), moves(M, ca), close[te]
    c0 = []
    for j, h in enumerate(H):
        d = close[tr + h] - close[tr]
        c0.append(float(np.mean(crps(y[:, j] * last - d.mean(), np.full(len(te), d.std())))))
    out = {q: score((g := fit(q, M, ca, Rc))(Rc), g(Rt), yc, y, last, c0)["crpss"][1] for q in ARMS}
    # the weight of the last day's variance in the forecast of the log variance, with the weekend column and without
    t = np.log(np.asarray(M["r2"][ca + 16] - M["r2"][ca + 1]) + .01 * float(np.mean(M["r2"][ca + 16] - M["r2"][ca + 1])))
    w = []
    for R in (raw(M, ca), Rc):
        w.append(np.linalg.lstsq(design("short", R, floors(R)), t, rcond=None)[0][4])
    return key, out, w


if __name__ == "__main__":
    sys.path += [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]                       # behind this folder: they have a report.py of their own
    from transfer_report import paired
    runs = module(EXP / "shape_s1/report.py", "shape_report").runs
    quiet()
    m = np.load(DEEP / "bitstamp/minute.npy", mmap_mode="r")
    m0, end = int(m[0]), int(m[-1])
    s0 = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - m0
    J = blocks()[0]
    with ProcessPoolExecutor(6, initializer=quiet) as ex:
        N = list(ex.map(new_market, J))
        B = [r for r in ex.map(long_history, range(s0, end - m0 - 260 - OOS, OOS), chunksize=2) if r]
    out = dict(binance={}, bitstamp={}, day_weight={k: w for k, _, w in N})
    for a in ARMS[1:]:
        r = out["binance"][a] = paired([n[a] - n["har"] for _, n, _ in N], .002)
        q = out["bitstamp"][a] = runs(np.array([b[a] - b["har"] for b in B]), np.random.default_rng(0))
        print(f"{a:7s} without the weekend column, against har: Binance {text(r)} | Bitstamp {text(q)}")
    w = np.array([w for _, _, w in N])
    print(f"weight of the last day's variance over the 23 blocks: {w[:, 0].mean():.2f} with the column, {w[:, 1].mean():.2f} without; in G-9 {out['day_weight']['G-9'][0]:.2f} and {out['day_weight']['G-9'][1]:.2f}, "
          f"in G-5 {out['day_weight']['G-5'][0]:.2f} and {out['day_weight']['G-5'][1]:.2f}")
    json.dump(out, open(HERE / "out/no_weekend.json", "w"), indent=1)
