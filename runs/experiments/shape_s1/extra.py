"""shape_s1, after the results (exploratory): what the CRPS scale does to sigma, and whether one fixed shape is enough. Every 3rd Bitstamp block and the
23 Binance blocks, 15 minutes. python extra.py <processes> [checkout with the funnel_night cells] -> prints, out/extra.json"""
import glob
import importlib.util
import json
import math
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import ndtri, stdtrit

HERE = Path(__file__).resolve().parent
_s = importlib.util.spec_from_file_location("shape_run", HERE / "run.py")
R = importlib.util.module_from_spec(_s)
_s.loader.exec_module(R)
DF, J = 4.5, 1


def arms(zc, z, s, c0):
    k, rms = R.FR.fit_k(zc, np.ones(len(zc))), float(np.sqrt(np.mean(zc ** 2)))
    few = zc[::5]
    st = math.exp(minimize_scalar(lambda x: math.exp(x) * float(np.mean(R.crps_t(few * math.exp(-x), DF))), bounds=(-4, 4), method="bounded", options=dict(xatol=1e-5)).x)
    skill = lambda c: 1.0 - float(np.mean(s * c)) / c0  # noqa: E731
    hold = lambda h: float(np.mean(np.abs(z) <= h))  # noqa: E731
    one = np.ones(len(z))
    return dict(k=k, rms=rms, ratio=k / rms, t_sd=st * math.sqrt(DF / (DF - 2)) / rms, crpss=dict(as_served=skill(R.FR.crps(z, one)), crps_scale=skill(R.FR.crps(z, k * one)), rms_scale=skill(R.FR.crps(z, rms * one)), t_fixed=skill(st * R.crps_t(z / st, DF)), emp=skill(R.Emp(zc).crps(z))),
                hold99=dict(as_served=hold(ndtri(.995)), crps_scale=hold(k * ndtri(.995)), rms_scale=hold(rms * ndtri(.995)), t_fixed=hold(st * stdtrit(DF, .995))),
                hold90=dict(as_served=hold(ndtri(.95)), crps_scale=hold(k * ndtri(.95)), rms_scale=hold(rms * ndtri(.95)), t_fixed=hold(st * stdtrit(DF, .95))))


def bit(s):
    M = R.FR.load("bitstamp")
    te, ca = R.rows(M, s, s + R.OOS), R.rows(M, s - 30079, s - 79)
    if len(te) < .8 * R.OOS or len(ca) < .8 * 30000:
        return None
    (sc, so), y, yc = R.har_sigma(M, ca, te), np.asarray(M["fut"][te, J], float), np.asarray(M["fut"][ca, J], float)
    return arms(yc / sc[:, J], y / so[:, J], so[:, J], float(np.mean(R.FR.crps(y, np.full(len(y), yc.std())))))


def net(d):
    o, c = np.load(Path(d) / "predictions_oos.npz"), np.load(Path(d) / "predictions_cal.npz")
    so, sc = (np.sqrt(q[f"variance_scaled__h{J}"]) * float(c["pred_scale"]) for q in (o, c))
    y, yc = o["y"][:, J], c["y"][:, J]
    return arms(yc / sc, y / so, so, float(np.mean(R.FR.crps(y, np.full(len(y), yc.std())))))


if __name__ == "__main__":
    ck = Path(sys.argv[2] if len(sys.argv) > 2 else "D:/Разобрать/nt/neural_trade")
    m = np.load(R.FR.DATA / "bitstamp/minute.npy", mmap_mode="r")
    s0 = int(np.datetime64("2018-03-01", "m").astype(np.int64)) - int(m[0])
    cells = [d for s in ("screen", "confirm") for d in sorted(glob.glob(str(ck / f"runs/scenarios/funnel_night_v1_{s}/*-hygiene__*")))]
    cells += [d for k in range(2, 11) for d in sorted(glob.glob(f"D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f-{k}__s*"))]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        A = {"Bitstamp, HAR": [r for r in ex.map(bit, range(s0, int(m[-1]) - int(m[0]) - 260 - R.OOS, 3 * R.OOS)) if r], "Binance, network": list(ex.map(net, cells))}
    out = {}
    for name, L in A.items():
        g = lambda *k, L=L: float(np.mean([r[k[0]] if len(k) == 1 else r[k[0]][k[1]] for r in L]))  # noqa: E731
        out[name] = dict(n=len(L), **{k: g(k) for k in ("k", "rms", "ratio", "t_sd")}, **{q: {a: g(q, a) for a in L[0][q]} for q in ("crpss", "hold90", "hold99")})
        o = out[name]
        print(f"{name}, {o['n']} blocks or cells: CRPS scale {o['k']:.3f}, root mean square {o['rms']:.3f}, ratio {o['ratio']:.3f}; standard deviation of the fixed t over the RMS {o['t_sd']:.3f}")
        for q in ("crpss", "hold90", "hold99"):
            print(f"   {q}: " + "  ".join(f"{a} {v:.4f}" for a, v in o[q].items()))
    json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
