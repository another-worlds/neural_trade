"""auc_fair_s1, after the rules: how large is the flattery on blocks of other lengths? Markets without a signal as in run.py; the usual AUC of the price change of the last b minutes read against its direction,
and of the project's own logistic on eight price changes, trained just before the block (training minutes -> scored minutes as in the layouts of the project). python short.py -> out/short.json, out/short.txt (about a minute)"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
LENGTHS, BACK, H, MOVE, MARKETS, SPAN = (360, 450, 720, 1440, 1800, 2880, 7200, 14851, 43200), (5, 15, 30, 60, 240, 1440), (10, 15, 20), 5e-4, 48, 297000
LAYOUTS, LAGS = ((360, 450), (1440, 1800), (10080, 12600)), (1, 5, 10, 15, 20, 30, 59)    # the screen of six hours, the one-day and the seven-day block of the tactical session (its journal: H7, H8, H21)


FAR = np.abs(np.subtract.outer(np.arange(10), np.arange(10))) >= 3


def auc(y, z):
    """[as used so far, over far pairs]: run.py, both()."""
    m = np.abs(y) > MOVE
    up = y[m] > 0
    n = int(up.sum())
    if not n or n == len(up):
        return np.nan, np.nan
    o = np.argsort(z[m], kind="stable")
    up, part, falls, won = up[o], (np.arange(len(y)) * 10 // len(y))[m][o], np.zeros((len(o), 10)), np.zeros((10, 10))
    falls[np.arange(len(o)), part] = ~up
    np.add.at(won, part[up], np.cumsum(falls, 0)[up])
    pairs = np.outer(np.bincount(part[up], minlength=10), np.bincount(part[~up], minlength=10))
    return won.sum() / pairs.sum(), won[FAR].sum() / pairs[FAR].sum() if pairs[FAR].any() else np.nan


def fit(A, u, l2=1e-4):
    """The ridge logistic of the project's start (memory_s1, newton)."""
    th, pen = np.r_[np.zeros(A.shape[1] - 1), np.log(u.mean() / (1 - u.mean()))], np.r_[np.full(A.shape[1] - 1, 2 * l2), 1e-12]
    for _ in range(25):
        p = 1 / (1 + np.exp(-np.clip(A @ th, -30, 30)))
        s = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / len(u) + np.diag(pen), A.T @ (p - u) / len(u) + pen * th)
        th = th - s
        if np.abs(s).max() < 1e-6:
            break
    return th


def one(seed):
    with np.load("D:/Разобрать/nt/nt_hyp_data/luck/prices.npz") as z:
        size = np.diff(np.log(z["bin_close"].astype(float)))[-SPAN - 1500:]
    p = np.exp(np.r_[0.0, np.cumsum(size * np.random.default_rng(1000 + seed).choice([-1, 1], len(size)))])
    t = np.arange(1450, 1450 + SPAN)
    y, z = [p[t + h] / p[t] - 1 for h in H], [np.log(p[t - b] / p[t]) for b in BACK]
    a = [[np.nanmean([[auc(v[s: s + n], x[s: s + n]) for v in y] for s in range(0, SPAN - n + 1, n)], (0, 1)) for x in z] for n in LENGTHS]
    d = np.diff(p, prepend=p[0])
    c1, c2, i = np.cumsum(d), np.cumsum(d * d), t - 58
    var = (c2[t] - c2[i - 1]) / 59 - ((c1[t] - c1[i - 1]) / 59) ** 2
    X, b = np.column_stack([p[t] - p[t - k] for k in LAGS] + [np.log(np.sqrt(np.maximum(var, 0)) + 1e-6)]), []
    for n, m in LAYOUTS:
        got = []
        for s in range(0, SPAN - n - 80 - m + 1, n + 80 + m):
            x, q = X[s: s + n], np.arange(s + n + 80, s + n + 80 + m)
            mu, sd, th = x.mean(0), np.maximum(x.std(0), 1e-3), None
            A, B = np.column_stack([(x - mu) / sd, np.ones(n)]), (X[q] - mu) / sd
            for v in y:
                g = np.abs(v[s: s + n]) > MOVE
                u = (v[s: s + n][g] > 0).astype(float)
                if 5 < u.sum() < len(u) - 5:
                    th = fit(A[g], u)
                    got.append(auc(v[q], B @ th[:-1]))
        b.append(np.nanmean(got, 0))
    return a, b


if __name__ == "__main__":
    k = __import__("ctypes").windll.kernel32
    k.SetPriorityClass(__import__("ctypes").c_void_p(-1), 0x4000)
    k.SetProcessAffinityMask(__import__("ctypes").c_void_p(-1), __import__("ctypes").c_void_p(0xFFFF0000))
    with ProcessPoolExecutor(8) as ex:
        R = list(ex.map(one, range(MARKETS)))
    a, b = np.array([r[0] for r in R]) - .5, np.array([r[1] for r in R]) - .5        # markets x lengths x look-backs x measure; markets x layouts x measure
    (m, e), (mb, eb) = [(x.mean(0), x.std(0, ddof=1) / MARKETS ** .5) for x in (a, b)]
    json.dump(dict(lengths=LENGTHS, back=BACK, markets=MARKETS, mean=m.tolist(), se=e.tolist(), layouts=LAYOUTS, logistic=mb.tolist(), logistic_se=eb.tolist()), open(HERE / "out/short.json", "w", encoding="utf-8", newline="\n"), indent=0)
    T = [f"{MARKETS} markets without a signal of {SPAN} minutes, mean over the blocks: AUC - 0.5 of the last b minutes read against their direction, as used so far | over far pairs (standard errors {min(e.min(), eb.min()):.4f} to {max(e.max(), eb.max()):.4f})", "block, minutes: " + ", ".join(f"b = {b}" for b in BACK)]
    T += [f"{n:6}: " + ",  ".join(f"{x[0]:+.4f} | {x[1]:+.4f}" for x in m[i]) for i, n in enumerate(LENGTHS)]
    T += ["", "the logistic on eight price changes, trained on the minutes before (80 minutes between), AUC - 0.5: " + "; ".join(f"{n} -> {q} minutes {x[0]:+.4f} | {x[1]:+.4f}" for (n, q), x in zip(LAYOUTS, mb))]
    (HERE / "out/short.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    print("\n".join(T))
    sys.exit(0)
