"""delay_s1, after the results: is the loss of skill on old Bitstamp minutes made by the 5 bps filter, which picks other minutes for every start? python same_minutes.py -> out/same_minutes.json
own: every start keeps its own moves beyond 5 bps (the study); none: all minutes with any move; both: the minutes whose move is beyond 5 bps from today's start and from the later one."""
import ctypes
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import run as R  # noqa: E402


def quiet():
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_void_p(0x00FF0000))
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000)


def auc(y, z):
    r = pd.Series(z).rank().to_numpy()
    up = y > 0
    n, m = up.sum(), (~up).sum()
    return (r[up].sum() - n * (n + 1) / 2) / (n * m)


def month(m):
    M, p = R.load("bitstamp"), pd.Period(m, "M")
    a, b = (int(x.value // 60_000_000_000) - int(M["minute"][0]) for x in (p.start_time, (p + 1).start_time))
    te, tr = R.rows(M, a, min(b, len(M["ok"])), 5), R.rows(M, a - 91 * R.DAY, a - R.DAY)
    if len(tr) < .6 * 90 * R.DAY:
        return m, None
    z, y, out = R.predict(R.fit(M, tr, "price", "close"), M, te), {s: R.moves(M, te, s) for s in ("close", "open", "+1")}, {}
    for s in ("open", "+1"):
        far = {k: np.abs(v) > R.FR.DB for k, v in y.items()}
        for name, qa, qb in (("own", far["close"], far[s]), ("none", y["close"] != 0, y[s] != 0), ("both", far["close"] & far[s], far["close"] & far[s])):
            out[f"{name} {s}"] = [float(np.mean([auc(y["close"][qa[:, j], j], z[qa[:, j], j]) for j in range(3)])), float(np.mean([auc(y[s][qb[:, j], j], z[qb[:, j], j]) for j in range(3)])), float(qb.mean())]
    return m, out


if __name__ == "__main__":
    months = [str(p) for p in pd.period_range("2018-01", "2025-07", freq="M")]
    with ProcessPoolExecutor(6, initializer=quiet) as ex:
        A = {m: r for m, r in ex.map(month, months) if r}
    res = {}
    for era, lo, hi in (("2018 to 2020", "2018", "2021"), ("2021 to 2025", "2021", "2026")):
        K = [m for m in A if lo <= m < hi]
        for q in A[K[0]]:
            v = np.array([A[m][q] for m in K])
            res[f"{era}, {q}"] = dict(n=len(K), today=float(v[:, 0].mean()), later=float(v[:, 1].mean()), kept=float((v[:, 1].mean() - .5) / (v[:, 0].mean() - .5)), minutes=float(v[:, 2].mean()))
            print(f"{era}, filter {q:9s}: {len(K)} months, today {v[:, 0].mean():.4f}, later {v[:, 1].mean():.4f}, kept {res[f'{era}, {q}']['kept']:.0%}, minutes used {v[:, 2].mean():.0%}")
    json.dump(res, open(HERE / "out/same_minutes.json", "w"), indent=1)
