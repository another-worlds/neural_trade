"""Stage 1 of ind_skip_s2, the size head (CPU): what a fitted start of the network's own variance head can earn on the 14 seen folds.
The head is softplus(b + context @ w) on 7 standardised context features (15, 60, 240, 1440 minute volatility, time of day, weekend).
CRPSS at 10, 15, 20 minutes in the project's metric (seriesnet_s1). python stage1_size.py -> out/stage1_size.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "seriesnet_s1"))
from run_s1 import crps, fit_k  # noqa: E402

CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
H = (10, 15, 20)
sp = lambda x: np.logaddexp(0, x)  # noqa: E731
lg = lambda x: 1 / (1 + np.exp(-x))  # noqa: E731


def fit(X, t, link, l2=1e-5):
    """min mean(ln v + t / v) + l2 |w|^2 with v = softplus(z) or exp(z)."""
    A = np.hstack([X, np.ones((len(X), 1))])
    m = t.mean()

    def f(th):
        z = A @ th
        if link == "softplus":
            v = sp(z) + 1e-9
            dz = (1 / v - t / v ** 2) * lg(z)
        else:
            z = np.clip(z, -12, 12)
            v = np.exp(z)
            dz = 1 - t / v
        return float(np.mean(np.log(v) + t / v) + l2 * (th[:-1] ** 2).sum()), A.T @ dz / len(t) + 2 * l2 * np.append(th[:-1], 0)

    x0 = np.zeros(A.shape[1])
    x0[-1] = np.log(np.expm1(m)) if link == "softplus" else np.log(m)
    return minimize(f, x0, jac=True, method="L-BFGS-B", options=dict(maxiter=400)).x


def fold(a):
    tag, f, b = a
    s0 = max(b["train"][0] - 1600, 0)
    df = pd.read_csv(CSV, usecols=["timestamp", "high", "low", "close"], skiprows=range(1, s0 + 1), nrows=b["oos"][0] + b["oos"][1] - s0 + 60)
    c = df["close"].to_numpy(float)
    r2 = np.diff(np.log(c), prepend=np.log(c[0])) ** 2
    pk = np.log(df["high"].to_numpy(float) / df["low"].to_numpy(float)) ** 2 / (4 * np.log(2))
    S = np.concatenate([[0.0], np.cumsum(r2)])
    ts = pd.to_datetime(df["timestamp"])
    ang = 2 * np.pi * (ts.dt.hour + ts.dt.minute / 60).to_numpy() / 24
    roll = lambda x, w: pd.Series(x).rolling(w).mean().to_numpy()  # noqa: E731
    lr = lambda x: np.log(x + 1e-12)  # noqa: E731
    clock = [np.sin(ang), np.cos(ang), (ts.dt.dayofweek >= 5).to_numpy(float)]
    ctx = np.column_stack([lr(roll(r2, w)) for w in (15, 60, 240, 1440)] + clock)
    rich = np.column_stack([ctx] + [lr(roll(r2, w)) for w in (5, 30, 120)] + [lr(roll(pk, w)) for w in (5, 15, 60, 240)] + [np.sin(2 * ang), np.cos(2 * ang), np.sin(3 * ang), np.cos(3 * ang)])
    at = {k: np.arange(b[k][0], b[k][0] + b[k][1]) - s0 for k in ("train", "cal", "oos")}
    out = {}
    y = {k: np.column_stack([c[i + q] / c[i] - 1 for q in H]) for k, i in at.items()}
    rv = np.column_stack([S[at["train"] + q + 1] - S[at["train"] + 1] for q in H])
    last = c[at["oos"]]
    c0 = []
    for j, q in enumerate(H):
        d = c[at["train"] + q] - c[at["train"]]
        c0.append(np.mean(crps(y["oos"][:, j] * last - d.mean(), np.full(len(last), d.std()))))
    for name, X, link, on in (("context 7, softplus, on RV", ctx, "softplus", "rv"), ("context 7, softplus, on y^2", ctx, "softplus", "y"), ("context 7, exp, on RV", ctx, "exp", "rv"),
                              ("rich 18, softplus, on RV", rich, "softplus", "rv"), ("rich 18, exp, on RV", rich, "exp", "rv")):
        m, s = X[at["train"]].mean(0), X[at["train"]].std(0) + 1e-6
        Z = {k: (X[i] - m) / s for k, i in at.items()}
        res = []
        for j in range(3):
            t = rv[:, j] if on == "rv" else y["train"][:, j] ** 2
            u = np.mean(y["train"][:, j] ** 2)                                # the head works in units of the training block's variance
            th = fit(Z["train"], t / u, link)
            v = {k: (sp(Z[k] @ th[:-1] + th[-1]) if link == "softplus" else np.exp(np.clip(Z[k] @ th[:-1] + th[-1], -12, 12))) for k in ("cal", "oos")}
            so, sc = np.sqrt(v["oos"] * u), np.sqrt(v["cal"] * u)
            res.append(1 - float(np.mean(crps(y["oos"][:, j] * last, fit_k(y["cal"][:, j], sc) * so * last)) / c0[j]))
            res.append(1 - float(np.mean(crps(y["oos"][:, j] * last, so * last)) / c0[j]))
        out[name], out[name + ", no scale fit"] = res[::2], res[1::2]
    return tag, f, out


if __name__ == "__main__":
    J = [(t, f, b) for t in "AB" for f, b in F[t].items()]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        R = {f"{t}{f}": r for t, f, r in ex.map(fold, J)}
    old = {f"{t}{f}": v["res"]["var"] for t in "AB" for f, v in json.load(open(HERE.parent / f"seriesnet_s1/out/{t.lower()}1.json", encoding="utf-8")).items()}
    for k in R:
        R[k]["default network"], R[k]["HAR (cal block)"] = old[k]["net"], old[k]["har_cal"]
        if "V120" in old[k]:
            R[k]["_V120"] = old[k]["V120"]
    json.dump(R, open(HERE / "out/stage1_size.json", "w"), indent=1)
    q = student.ppf(.975, len(R) - 1)
    N = np.array([R[k]["default network"][1] for k in R])
    for n in [n for n in R["A-10"] if not n.startswith("_")]:
        v = np.array([R[k][n][1] for k in R])
        d = v - N
        print(f"{n:44s} CRPSS h1 {v.mean():.4f} (A {v[:9].mean():.4f}, B {v[9:].mean():.4f}) - default network {d.mean():+.4f} [{d.mean() - q * d.std(ddof=1) / len(d) ** .5:+.4f}, {d.mean() + q * d.std(ddof=1) / len(d) ** .5:+.4f}] {int((d > 0).sum())}/{len(d)}")
