"""shape_s1, addendum of 10:37 (SPEC.md): do the intervals hold in calm and wild minutes, and at every hour? python conditional.py -> prints, out/conditional.json"""
import glob
import json
import math

import numpy as np
from extra import DF, HERE, J, R
from scipy.optimize import minimize_scalar
from scipy.special import ndtri, stdtrit

SESSIONS = ("0-5 UTC", "6-11 UTC", "12-17 UTC", "18-23 UTC")
GROUPS = tuple(f"sigma fifth {i}" for i in range(1, 6)) + SESSIONS
ARMS = ("t, one scale", "Gaussian, one scale", "Gaussian, as served")


def cover(yc, sc, y, s, hour):
    """The share of minutes inside the central 90% and 99% intervals, by group and arm."""
    zc, z = yc / sc, y / s
    k = R.FR.fit_k(zc, np.ones(len(zc)))
    few = zc[::5]
    st = math.exp(minimize_scalar(lambda x: math.exp(x) * float(np.mean(R.crps_t(few * math.exp(-x), DF))), bounds=(-4, 4), method="bounded", options=dict(xatol=1e-5)).x)
    half = {p: dict(zip(ARMS, (st * stdtrit(DF, .5 + p / 2), k * ndtri(.5 + p / 2), ndtri(.5 + p / 2)))) for p in (.9, .99)}
    fifth = np.searchsorted(np.quantile(sc, [.2, .4, .6, .8]), s)
    masks = [fifth == i for i in range(5)] + [hour // 6 == i for i in range(4)]
    return {g: {f"{int(100 * p)}": {a: float(np.mean(np.abs(z[m]) <= h)) for a, h in half[p].items()} for p in half} | dict(n=int(m.sum())) for g, m in zip(GROUPS, masks) if m.sum() >= 300}


def net(d):
    o, c = np.load(d + "/predictions_oos.npz"), np.load(d + "/predictions_cal.npz")
    so, sc = (np.sqrt(q[f"variance_scaled__h{J}"]) * float(c["pred_scale"]) for q in (o, c))
    return cover(c["y"][:, J], sc, o["y"][:, J], so, np.array([int(t[11:13]) for t in o["extra__anchor_timestamp"]]))


def bit(M, s):
    te, ca = R.rows(M, s, s + R.OOS), R.rows(M, s - 30079, s - 79)
    if len(te) < .8 * R.OOS or len(ca) < .8 * 30000:
        return None
    sc, so = R.har_sigma(M, ca, te)
    return cover(np.asarray(M["fut"][ca, J], float), sc[:, J], np.asarray(M["fut"][te, J], float), so[:, J], (np.asarray(M["minute"][te]) // 60) % 24)


if __name__ == "__main__":
    ck = "D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_"
    cells = [d for s in ("screen", "confirm") for d in sorted(glob.glob(f"{ck}{s}/*-hygiene__*"))]
    cells += [d for k in range(2, 11) for d in sorted(glob.glob(f"D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f-{k}__s*"))]
    M = R.FR.load("bitstamp")
    m = M["minute"]
    s0 = int(np.datetime64("2018-03-01", "m").astype(np.int64)) - int(m[0])
    D = {"Binance, the network's sigma": [net(d) for d in cells], "Bitstamp, HAR's sigma": [r for r in (bit(M, s) for s in range(s0, int(m[-1]) - int(m[0]) - 260 - R.OOS, 3 * R.OOS)) if r]}
    out, ok = {}, {"99": True, "90": True}
    for name, L in D.items():
        out[name] = dict(blocks=len(L), groups={})
        print(f"\n{name}, {len(L)} blocks or cells{'':14s}99% interval holds{'':34s}90% interval holds\n{'':16s}" + "  ".join(f"{a:>20s}" for a in ARMS * 2))
        for g in GROUPS:
            row = {p: {a: float(np.mean([r[g][p][a] for r in L if g in r])) for a in ARMS} for p in ("99", "90")}
            out[name]["groups"][g] = row | dict(blocks=sum(g in r for r in L))
            ok["99"] &= .98 <= row["99"][ARMS[0]] <= .995
            ok["90"] &= .87 <= row["90"][ARMS[0]] <= .93
            print(f"{g:16s}" + "  ".join(f"{100 * row[p][a]:19.1f}%" for p in ("99", "90") for a in ARMS))
    # after the independent check of 11:28: how far single blocks are from these means, and the Binance means with every block counted once (the 42 cells are fewer blocks, some with several seeds)
    block = [str(np.load(d + "/predictions_oos.npz")["extra__anchor_timestamp"][0])[:10] for d in cells]
    for name, L in D.items():
        print(f"\n{name}, single blocks, {ARMS[0]}: share outside the band, the lowest and the highest")
        for g in GROUPS:
            row = out[name]["groups"][g]
            for p, lo, hi in (("99", .98, .995), ("90", .87, .93)):
                v = np.array([r[g][p][ARMS[0]] for r in L if g in r])
                row[p]["single"] = dict(outside=float(np.mean((v < lo) | (v > hi))), low=float(v.min()), high=float(v.max()))
                if len(L) == len(cells):
                    once = {}
                    for b, r in zip(block, L):
                        if g in r:
                            once.setdefault(b, []).append(r[g][p][ARMS[0]])
                    row[p]["each_block_once"] = dict(mean=float(np.mean([np.mean(q) for q in once.values()])), blocks=len(once))
            print(f"{g:16s}" + "   ".join(f"{p}%: {100 * row[p]['single']['outside']:3.0f}% outside, {100 * row[p]['single']['low']:.1f} to {100 * row[p]['single']['high']:.1f}%"
                                          + (f", each of {row[p]['each_block_once']['blocks']} blocks once {100 * row[p]['each_block_once']['mean']:.2f}%" if "each_block_once" in row[p] else "") for p in ("99", "90")))
    out["V1"], out["V2"] = ok["99"], ok["90"]
    print("\nV1 (99%, all nine groups on both):", "passes" if ok["99"] else "fails", "  V2 (90%):", "passes" if ok["90"] else "fails")
    json.dump(out, open(HERE / "out/conditional.json", "w"), indent=1)
