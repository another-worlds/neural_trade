"""shape_s1: see SPEC.md. python run.py <processes> [checkout with the funnel_night cells] -> out/bitstamp.json, out/binance.json; python run.py test"""
import glob
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.optimize import minimize  # noqa: E402
from scipy.special import beta, gammaln, ndtri, stdtr, stdtrit  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / k) for k in ("freshness_s1", "seriesnet_s1", "unseen_days_s2", "deep_history_s1")]
import run as FR  # noqa: E402  (freshness_s1/run.py: load, the block grid, crps, fit_k)

if FR.__file__ and Path(FR.__file__).parent != HERE.parent / "freshness_s1":           # this file is also called run.py
    import importlib.util
    _s = importlib.util.spec_from_file_location("fresh_run", HERE.parent / "freshness_s1/run.py")
    FR = importlib.util.module_from_spec(_s)
    _s.loader.exec_module(FR)
H, OOS, CENTRAL = (10, 15, 20), 14851, (.5, .9, .99)
CLOSED = [("2025-12-17T21:41", "2025-12-28T05:12"), ("2026-06-21T12:59", "2026-07-01T20:30"), ("2026-07-22T11:32", "2026-08-01T19:03"), ("2026-08-22T10:05", "2026-09-01T17:36"),
          ("2026-09-22T08:38", "2026-10-13T00:00")]


def crps_t(z, v):
    """CRPS of a standard Student t with ``v`` > 1 degrees of freedom (Jordan, Krueger, Lerch 2019)."""
    f = np.exp(gammaln((v + 1) / 2) - gammaln(v / 2) - .5 * math.log(v * math.pi) - (v + 1) / 2 * np.log1p(z * z / v))
    return z * (2 * stdtr(v, z) - 1) + 2 * f * (v + z * z) / (v - 1) - 2 * math.sqrt(v) / (v - 1) * beta(.5, v - .5) / beta(.5, v / 2) ** 2


class Emp:
    """The mirrored standardised moves of the calibration block as a distribution with equal weights; its exact CRPS."""

    def __init__(self, z):
        self.q = np.sort(np.r_[z, -z])
        self.M, self.c = len(self.q), np.r_[0.0, np.cumsum(self.q)]
        self.G = 2.0 * float(np.sum((2 * np.arange(1, self.M + 1) - self.M - 1) * self.q)) / self.M ** 2

    def crps(self, z):
        k = np.searchsorted(self.q, z, side="right")
        return (z * (2 * k - self.M) - 2 * self.c[k] + self.c[-1]) / self.M - self.G / 2

    def half(self, p):
        return float(np.quantile(self.q, .5 + p / 2))


def nll_t(z, s, v):
    return -gammaln((v + 1) / 2) + gammaln(v / 2) + .5 * math.log(v * math.pi) + math.log(s) + (v + 1) / 2 * np.log1p((z / s) ** 2 / v)


def shapes(zc, z, s, c0):
    """``zc``, ``z``: moves over sigma on the calibration and the scored rows; ``s``: sigma on the scored rows (unit of ``c0``). Every arm's figures."""
    one, few = np.ones(len(zc)), zc[::5]
    k, e = FR.fit_k(zc, one), Emp(zc)
    fit = lambda f, x0: minimize(f, x0, method="Nelder-Mead", options=dict(xatol=1e-3, fatol=1e-7, maxiter=200)).x  # noqa: E731
    a = fit(lambda x: math.exp(x[0]) * float(np.mean(crps_t(few * math.exp(-x[0]), 1.01 + math.exp(x[1])))), [math.log(k * .85), math.log(3.0)])
    st, vt = math.exp(a[0]), 1.01 + math.exp(a[1])
    skill = lambda c: 1.0 - float(np.mean(s * c)) / c0  # noqa: E731
    r = {"gauss": skill(FR.crps(z, k * np.ones(len(z)))), "t": skill(st * crps_t(z / st, vt)), "emp": skill(e.crps(z))}
    cover = lambda half: [float(np.mean(np.abs(z) <= h)) for h in half]  # noqa: E731
    r["cover"] = {"gauss": cover([k * ndtri(.5 + p / 2) for p in CENTRAL]), "t": cover([st * stdtrit(vt, .5 + p / 2) for p in CENTRAL]), "emp": cover([e.half(p) for p in CENTRAL])}
    kn = float(np.sqrt(np.mean(zc ** 2)))
    b = fit(lambda x: float(np.mean(nll_t(few, math.exp(x[0]), 1.01 + math.exp(x[1])))), a)
    r["nll t - gauss"] = float(np.mean(nll_t(z, math.exp(b[0]), 1.01 + math.exp(b[1]))) - np.mean(.5 * math.log(2 * math.pi) + math.log(kn) + .5 * (z / kn) ** 2))
    r["k"], r["t scale"], r["t df"] = float(k), st, vt
    return r


def har_sigma(M, ca, te):
    X = lambda i: np.column_stack([np.ones(len(i)), np.asarray(M["lvar"][i], float)[:, 1:5], np.asarray(M["clock"][i], float)])  # noqa: E731
    v, A, T = np.asarray(M["futrv"][ca], float)[:, :3], X(ca), X(te)
    B = np.linalg.lstsq(A, np.log(v + 1e-2 * v.mean(0)), rcond=None)[0]
    return np.exp(A @ B / 2), np.exp(T @ B / 2)


def rows(M, a, b):
    i = np.arange(max(a, 1500), b)
    return i[M["ok"][i] > 0]


def bitstamp(s):
    M = FR.load("bitstamp")
    te, ca = rows(M, s, s + OOS), rows(M, s - 30079, s - 79)
    if len(te) < .8 * OOS or len(ca) < .8 * 30000:
        return None
    (sc, so), y, yc = har_sigma(M, ca, te), np.asarray(M["fut"][te], float)[:, :3], np.asarray(M["fut"][ca], float)[:, :3]
    R = [shapes(yc[:, j] / sc[:, j], y[:, j] / so[:, j], so[:, j], float(np.mean(FR.crps(y[:, j], np.full(len(y), yc[:, j].std()))))) for j in range(3)]
    return dict(day=str(pd.Timestamp(int(M["minute"][s]) * 60, unit="s").date()), n=len(te), h=R)


def binance(a):
    key, s, cells = a
    M = FR.load("binance")
    m0, close = int(M["minute"][0]), np.asarray(M["close"], float)
    day = lambda q: int(np.datetime64(q, "m").astype(np.int64)) - m0  # noqa: E731
    assert all(s + OOS <= day(p) or s >= day(q) for p, q in CLOSED), f"{key} touches a closed block"
    tr, out = np.arange(s - 103437, s - 103437 + 43200), dict(net=[], start=s)
    c0 = lambda y, h: float(np.mean(FR.crps(y - (close[tr + h] - close[tr]).mean(), np.full(len(y), (close[tr + h] - close[tr]).std()))))  # noqa: E731
    for d in cells:
        o, c = np.load(Path(d) / "predictions_oos.npz"), np.load(Path(d) / "predictions_cal.npz")
        assert o["extra__anchor_bar"][0] == s and len(o["y"]) == OOS, (key, d)
        v = []
        for j, h in enumerate(H):
            so, sc = (np.sqrt(q[f"variance_scaled__h{j}"]) * float(c["pred_scale"]) for q in (o, c))
            v.append(shapes(c["y"][:, j] / sc, o["y"][:, j] / so, so, c0(o["y"][:, j], h)))
        out["net"].append(v)
    te, ca = rows(M, s, s + OOS), rows(M, s - 30079, s - 79)
    (sc, so), y, yc = har_sigma(M, ca, te), np.asarray(M["fut"][te], float)[:, :3], np.asarray(M["fut"][ca], float)[:, :3]
    out["har"] = [[shapes(yc[:, j] / sc[:, j], y[:, j] / so[:, j], so[:, j] * close[te], c0(y[:, j] * close[te], H[j])) for j in range(3)]]
    return key, out


def self_test():
    r = np.random.default_rng(0)
    z = np.linspace(-6, 6, 25)
    for v in (1.5, 3.0, 8.0):                                                             # against the integral of (F - 1{x >= z})^2
        x = np.concatenate([-np.geomspace(1e4, 1e-6, 60000), np.geomspace(1e-6, 1e4, 60000)])
        num = np.array([np.trapz((stdtr(v, x) - (x >= q)) ** 2, x) for q in z])
        print(f"t, {v} df: largest error {np.abs(num - crps_t(z, v)).max():.1e}")
    e, x = Emp(r.normal(size=200000)), r.normal(size=4000)
    print(f"empirical against the Gaussian formula: {np.abs(e.crps(x) - FR.crps(x, np.ones(4000))).max():.1e}")
    q, w = Emp(np.array([.5, 2.0])), np.array([.7])                                        # atoms -2 -.5 .5 2, by hand
    print("by hand:", float(q.crps(w)[0]), np.mean(np.abs(q.q - .7)) - .5 * np.mean(np.abs(q.q[:, None] - q.q[None])))


if __name__ == "__main__":
    if sys.argv[1] == "test":
        sys.exit(self_test())
    t0, CK = time.time(), Path(sys.argv[2] if len(sys.argv) > 2 else "D:/Разобрать/nt/neural_trade")
    m = np.load(FR.DATA / "bitstamp/minute.npy", mmap_mode="r")
    m0, last = int(m[0]), int(m[-1])
    s0 = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - m0
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
    J = []
    for t, study in (("A", "funnel_night_v1_screen"), ("B", "funnel_night_v1_confirm")):
        J += [(t + f, b["oos"][0], sorted(glob.glob(str(CK / f"runs/scenarios/{study}/*-hygiene__f{f}__s*")))) for f, b in F[t].items()]
    from plan import BLOCKS  # noqa: E402  (unseen_days_s2)
    J += [(k, s, sorted(glob.glob(f"D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{k[1:]}__s*"))) for k, s in BLOCKS.items() if k[0] == "G"]
    assert len(J) == 23 and all(c for *_, c in J), [(k, len(c)) for k, _, c in J]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        R = [r for r in ex.map(bitstamp, range(s0, last - m0 - 260 - OOS, OOS), chunksize=4) if r]
        json.dump(R, open(HERE / "out/bitstamp.json", "w"))
        print(len(R), f"Bitstamp blocks, {time.time() - t0:.0f} s", flush=True)
        json.dump(dict(ex.map(binance, J)), open(HERE / "out/binance.json", "w"))
        print(len(J), f"Binance blocks, {time.time() - t0:.0f} s", flush=True)
