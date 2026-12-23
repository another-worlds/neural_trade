"""Stage 1 of ind_skip_s2 (CPU): what the logistic start of the direction skip can earn, by its features, on the 14 seen Binance folds.
Same rule as the network's own fit: standardised on the training block, mean BCE + 1e-4 |w|^2, Newton, moves beyond 5 bps.
python stage1.py -> out/stage1.json"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from scipy.stats import t as student

from features import indicators, trailing

HERE = Path(__file__).resolve().parent
CSV = "D:/Разобрать/nt/nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv"
F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
H, DB, L2 = (10, 15, 20), 5e-4, 1e-4


def newton(X, y, l2):
    n, f = X.shape
    A, pen, th = np.hstack([X, np.ones((n, 1))]), np.full(f + 1, 2.0 * l2), np.zeros(f + 1)
    pen[-1] = 0.0
    th[-1] = np.log(y.mean() / (1 - y.mean()))
    for _ in range(12):
        p = 1.0 / (1.0 + np.exp(-(A @ th)))
        step = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / n + np.diag(pen + 1e-12), A.T @ (p - y) / n + pen * th)
        th -= step
        if np.abs(step).max() < 1e-9:
            break
    return th


def auc(y, s):
    r, n1 = rankdata(s), int(y.sum())
    return float((r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(y) - n1)))


def fold(a):
    tag, f, b = a
    df = pd.read_csv(CSV, usecols=["open", "high", "low", "close", "volume"], skiprows=range(1, b["train"][0] - 200 + 1), nrows=b["oos"][0] + b["oos"][1] - b["train"][0] + 400)
    o, h, lo, c, v = (df[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume"))
    at = lambda k: np.arange(b[k][0], b[k][0] + b[k][1]) - (b["train"][0] - 200)  # noqa: E731
    I, T0, T1 = indicators(o, h, lo, c, v), trailing(c), trailing(c, True)
    sets = {"trailing 8 (today)": T0, "trailing 8, scale-free": T1, "indicators 19": I, "indicators 19 + trailing 8": np.column_stack([I, T0]), "indicators 19 + scale-free 8": np.column_stack([I, T1])}
    tr, oo = at("train"), at("oos")
    y = {k: np.column_stack([c[i + q] / c[i] - 1 for q in H]) for k, i in (("tr", tr), ("oo", oo))}
    out = {}
    for name, X in sets.items():
        m, s = X[tr].mean(0), np.maximum(X[tr].std(0), 1e-3)
        A, B = (X[tr] - m) / s, (X[oo] - m) / s
        r = []
        for j in range(3):
            ok, oq = np.abs(y["tr"][:, j]) > DB, np.abs(y["oo"][:, j]) > DB
            w = newton(A[ok], (y["tr"][ok, j] > 0).astype(float), L2)
            r.append(auc(y["oo"][oq, j] > 0, (B @ w[:-1])[oq]))
        out[name] = r
    return tag, f, out


if __name__ == "__main__":
    J = [(t, f, b) for t in "AB" for f, b in F[t].items()]
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 5) as ex:
        R = {f"{t}{f}": r for t, f, r in ex.map(fold, J)}
    old = {f"{t}{f}": v["res"]["dir"] for t in "AB" for f, v in json.load(open(HERE.parent / f"seriesnet_s1/out/{t.lower()}1.json", encoding="utf-8")).items()}
    for k in R:
        R[k]["default network"] = old[k]["net"]
        R[k]["seriesnet logit"] = old[k]["logit"]
    json.dump(R, open(HERE / "out/stage1.json", "w"), indent=1)
    D = {n: np.array([np.mean(R[k][n]) for k in R]) for n in R["A-10"]}
    q = student.ppf(.975, len(R) - 1)
    for n, v in D.items():
        a, b = v - D["trailing 8 (today)"], v - D["default network"]
        ci = lambda d: f"{d.mean():+.4f} [{d.mean() - q * d.std(ddof=1) / len(d) ** .5:+.4f}, {d.mean() + q * d.std(ddof=1) / len(d) ** .5:+.4f}] {int((d > 0).sum())}/{len(d)}"  # noqa: E731
        print(f"{n:30s} AUC {v.mean():.4f} (A {v[:9].mean():.4f}, B {v[9:].mean():.4f})  - today's skip {ci(a)}  - default network {ci(b)}")
