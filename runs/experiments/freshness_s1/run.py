"""freshness_s1: see SPEC.md. python run.py <processes> -> out/blocks.json (long history) and out/binance.json (the 14 seen blocks)"""
import ctypes
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "learned_periods_s1"), str(HERE.parent / "seriesnet_s1")]
from run_s1 import auc, crps, fit_k  # noqa: E402

DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep")
OOS, TRAIN, LAG, CAL, D, H, DB = 14851, 43200, 60237, 30000, 1440, np.array([10, 15, 20]), 5e-4   # LAG: minutes from the training block's end to the scored block
ARMS = {"layout": (LAG + TRAIN, LAG, 2), "refit": (LAG + TRAIN, 80, 2), "fresh": (TRAIN + 80, 80, 2),
        **{f"gap_{g}": (g * D + TRAIN, g * D, 2) for g in (10, 21, 90, 180, 365)}, "long_90": (90 * D + 80, 80, 6), "long_365": (365 * D + 80, 80, 24)}


def load(name):
    return {k: np.load(DATA / name / f"{k}.npy", mmap_mode="r") for k in ("ind", "lvar", "clock", "fut", "futrv", "ok", "close", "minute")}


def newton(f, w, steps=25):
    """Damped Newton on a convex f(w) -> (value, gradient, hessian)."""
    v, g, h = f(w)
    for _ in range(steps):
        d, s = np.linalg.solve(h + 1e-10 * np.eye(len(w)), g), 1.0
        while s > 1e-4 and f(w - s * d, True) > v:
            s *= 0.5
        w = w - s * d
        n, g, h = f(w)
        if v - n < 1e-9:
            break
        v = n
    return w


def logit(X, y, l2=1e-3):
    A = np.column_stack([X, np.ones(len(X))])
    pen = np.r_[np.full(X.shape[1], 2 * l2), 0.0]

    def f(w, only=False):
        z = A @ w
        v = float(np.mean(np.logaddexp(0, z) - y * z) + .5 * np.sum(pen * w * w))
        if only:
            return v
        p = 1 / (1 + np.exp(-z))
        return v, A.T @ (p - y) / len(y) + pen * w, (A * (p * (1 - p))[:, None]).T @ A / len(y) + np.diag(pen)

    w = np.zeros(A.shape[1])
    w[-1] = np.log(y.mean() / (1 - y.mean()))
    return newton(f, w)


def qlike(X, t, l2=1e-5):
    A = np.column_stack([X, np.ones(len(X))])
    pen = np.r_[np.full(X.shape[1], 2 * l2), 0.0]

    def f(w, only=False):
        z = A @ w
        e = t * np.exp(-np.clip(z, -30, 30))
        v = float(np.mean(z + e) + .5 * np.sum(pen * w * w))
        return v if only else (v, A.T @ (1 - e) / len(t) + pen * w, (A * e[:, None]).T @ A / len(t) + np.diag(pen))

    return newton(f, np.linalg.lstsq(A, np.log(t + 1e-2 * t.mean()), rcond=None)[0])


def block(args):
    """One scored block [s, s + n): every arm's AUC (two inputs) and CRPSS."""
    name, s, n, key = args
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    M = load(name)
    rows = lambda a, b, k=1: (lambda i: i[M["ok"][i] > 0])(np.arange(max(a, 0), b, k))  # noqa: E731
    te, ca = rows(s, s + n), rows(s - 30079, s - 79, 5)
    if len(te) < 0.8 * n:
        return key, None
    close = np.asarray(M["close"][max(s - 420 * D, 0):s + n], float)
    lc, o0 = np.log(close), max(s - 420 * D, 0)

    def feats(i):
        r8 = np.column_stack([lc[i - o0] - lc[i - o0 - k] for k in (1, 5, 10, 15, 20, 30, 59)] + [0.5 * np.asarray(M["lvar"][i, 2], float)])
        return dict(ind=np.asarray(M["ind"][i], float), ret=r8, var=np.column_stack([np.asarray(M["lvar"][i], float), np.asarray(M["clock"][i], float)]))

    Xt, Xc = feats(te), feats(ca)["var"]
    y, yc = np.asarray(M["fut"][te], float)[:, :3], np.asarray(M["fut"][ca], float)[:, :3]
    c0 = [float(np.mean(crps(y[:, j], np.full(len(te), y[:, j].std())))) for j in range(3)]
    out = dict(minute=int(M["minute"][s]), n=len(te))
    for arm, (a, b, k) in ARMS.items():
        i = rows(s - a, s - b, k)
        if s - a < 1500 or len(i) < 0.8 * (a - b) / k:
            continue
        X, f, v = feats(i), np.asarray(M["fut"][i], float)[:, :3], np.maximum(np.asarray(M["futrv"][i], float)[:, :3] * 1e6, 1e-6)
        r = {}
        for m in ("ind", "ret"):
            mu, sd = X[m].mean(0), X[m].std(0) + 1e-9
            A, T = np.clip((X[m] - mu) / sd, -4, 4), np.clip((Xt[m] - mu) / sd, -4, 4)
            r[m] = []
            for j in range(3):
                q = np.abs(f[:, j]) > DB
                w = logit(A[q], (f[q, j] > 0).astype(float))
                r[m].append(auc(y[:, j], T @ w[:-1]))
        mu, sd = X["var"].mean(0), X["var"].std(0) + 1e-9
        A, T, C = (X["var"] - mu) / sd, (Xt["var"] - mu) / sd, (Xc - mu) / sd
        r["size"], r["k"] = [], []
        for j in range(3):
            w = qlike(A, v[:, j])
            so, sc = (np.sqrt(np.exp(np.clip(Z @ w[:-1] + w[-1], -30, 30)) * 1e-6) for Z in (T, C))
            q = fit_k(yc[:, j], sc)
            r["size"].append(1 - float(np.mean(crps(y[:, j], q * so))) / c0[j])
            r["k"].append(float(q))
        out[arm] = r
    return key, out


if __name__ == "__main__":
    t0 = time.time()
    m0, last = (int(np.load(DATA / "bitstamp/minute.npy", mmap_mode="r")[i]) for i in (0, -1))
    s0 = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - m0
    J = [("bitstamp", s, OOS, str(pd.Timestamp((m0 + s) * 60, unit="s").date())) for s in range(s0, last - m0 - 260 - OOS, OOS)]
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
    J2 = [("binance", b["oos"][0], b["oos"][1], t + f) for t in "AB" for f, b in F[t].items()]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for f, jobs in (("binance", J2), ("blocks", J)):
            if (HERE / f"out/{f}.json").exists():
                continue
            json.dump({k: v for k, v in ex.map(block, jobs, chunksize=2) if v}, open(HERE / f"out/{f}.json", "w"))
            print(f, len(jobs), f"blocks, {time.time() - t0:.0f} s", flush=True)
