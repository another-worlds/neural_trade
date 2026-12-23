"""edge_size_s1: see SPEC.md. python run.py check (alignment and causality, prints no score); python run.py -> D:/.../nt_hyp_data/edge/{bitstamp,binance}.npz, out/model.json"""
import ctypes
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "6")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
DATA = Path("D:/Разобрать/nt/nt_hyp_data")
OUT = DATA / "edge"
H, STEP, DAY, COST = (15, 60, 240), 5, 1440, 20.0
RV, SIGNED = (15, 60, 240, 1440), list(range(17))
FIRST, TEST, LAST = "2017-04", "2019-01", "2025-07"


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def quiet():
    """Eight efficiency cores of this machine, below normal priority."""
    k = ctypes.windll.kernel32
    k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(0x00FF0000))


def load(name, end=None):
    """Prices, sums and indicators; with ``end`` every price from that minute on is missing."""
    d, h = DATA / "deep" / name, DATA / "harplus" / name
    M = dict(minute=np.load(d / "minute.npy"), ok=np.load(d / "ok.npy") > 0, ind=np.load(d / "ind.npy", mmap_mode="r"), c=np.load(d / "close.npy").astype(float), r2=np.load(h / "r2.npy").astype(float))
    if end is not None:
        M["c"][end:], M["r2"][end + 1:] = np.nan, np.nan
    return M


def move(M, i, h):
    """The later move and its realised variance for the minutes ``i``; NaN where the future is missing."""
    n = len(M["c"])
    good, r, v = i + 1 + h < n, np.full(len(i), np.nan), np.full(len(i), np.nan)
    j = i[good]
    r[good] = M["c"][j + 1 + h] / M["c"][j + 1] - 1.0
    v[good] = M["r2"][j + 2 + h] - M["r2"][j + 2]
    return r, v


def har_x(M, i, floor):
    m = [np.log((M["r2"][i + 1] - M["r2"][i + 1 - w]) / w + floor) for w in RV]
    hour = (M["minute"][i] // 60) % 24
    return np.column_stack([np.ones(len(i)), *m, *[(hour == k).astype(float) for k in range(1, 24)]])


def fit_size(M, i):
    """HAR per horizon on the minutes ``i``; returns a function rows -> sizes [rows, 3]."""
    floor = .01 * float(np.mean((M["r2"][i + 1] - M["r2"][i + 1 - 1440]) / 1440))
    X, B, K = har_x(M, i, floor), [], []
    G = X.T @ X + 1e-8 * np.eye(X.shape[1])
    for h in H:
        r, v = move(M, i, h)
        q = np.isfinite(r) & np.isfinite(v)
        y = np.log(v[q] + .01 * v[q].mean())
        b = np.linalg.solve(G, X.T @ y) if q.all() else np.linalg.lstsq(X[q], y, rcond=None)[0]
        B.append(b)
        K.append(float(np.sqrt(np.mean((r[q] / np.exp(X[q] @ b / 2)) ** 2))))
    B, K = np.array(B).T, np.array(K)
    return lambda M, i: np.exp(har_x(M, i, floor) @ B / 2) * K


def months():
    return [str(p) for p in pd.period_range(FIRST, LAST, freq="M")]


def span(M, m):
    p = pd.Period(m, "M")
    a, b = (int(x.value // 60_000_000_000) - int(M["minute"][0]) for x in (p.start_time, (p + 1).start_time))
    return a, min(b, len(M["c"]))


def solve(G, q):
    return np.linalg.solve(G + 1e-6 * np.trace(G) / len(G) * np.eye(len(G)), q)


def slope(G, q, part):
    """The slope of the result on the forecast of each part by a model fitted on the other parts, cut to 0..1."""
    Gt, qt, a, b = G.sum(0), q.sum(0), 0.0, 0.0
    for p in np.unique(part):
        w = part == p
        Gp, qp = G[w].sum(0), q[w].sum(0)
        beta = solve(Gt - Gp, qt - qp)
        a, b = a + float(beta @ qp), b + float(beta @ Gp @ beta)
    return float(np.clip(a / b, 0.0, 1.0)), a / b


def walk(M, last=LAST):
    """Month by month: size, direction and slope from earlier days only -> rows of the tested months and the model that follows the last month."""
    names = [m for m in months() if m <= last]
    a0, b0 = span(M, FIRST)[0], span(M, "2018-03")[1]
    sd = np.asarray(M["ind"][a0:b0:STEP], float)[:, SIGNED].std(0)
    x = lambda i: np.clip(np.asarray(M["ind"][i], float)[:, SIGNED] / sd, -4, 4)  # noqa: E731
    G, q, part, rows, info = np.zeros((len(names), 3, 17, 17)), np.zeros((len(names), 3, 17)), np.array([pd.Period(m, "M").year * 4 + pd.Period(m, "M").quarter for m in names]), [], []
    for k, m in enumerate(names):
        a, b = span(M, m)
        tr = np.arange(max(a - 365 * DAY, 1500), a - max(H) - 2, STEP)
        size = fit_size(M, tr[M["ok"][tr]])
        if m >= TEST:
            i = np.arange(a, b)
            i = i[M["ok"][i]]
            S, X, f, s = size(M, i), x(i), np.zeros((len(i), 3)), []
            for j in range(3):
                f[:, j] = X @ solve(G[:k, j].sum(0), q[:k, j].sum(0))
                s.append(slope(G[:k, j], q[:k, j], part[:k]))
            rows.append(dict(i=i, month=np.full(len(i), k), size=S, conf=f, exp=1e4 * f * S * np.array([z[0] for z in s])))
            info.append(dict(month=m, slope=[z[0] for z in s], raw=[z[1] for z in s]))
        i = np.arange(a, b, STEP)
        i = i[M["ok"][i]]
        S, X = size(M, i), x(i)
        for j, h in enumerate(H):
            r, _ = move(M, i, h)
            w = (i + 1 + h < b) & np.isfinite(r)                                            # the label ends inside the month
            u = np.clip(r[w] / S[w, j], -5, 5)
            G[k, j], q[k, j] = X[w].T @ X[w], X[w].T @ u
    z = [slope(G[:, j], q[:, j], part) for j in range(3)]
    final = dict(sd=sd, beta=np.array([solve(G[:, j].sum(0), q[:, j].sum(0)) for j in range(3)]).T, slope=np.array([v[0] for v in z]))
    return {k: np.concatenate([r[k] for r in rows]) for k in rows[0]}, info, final, names


def trades(i, e, limit, h, stop=None):
    """The positions (into ``i``) of the trades: |expected move| above the limit, one trade at a time, closed h + 1 minutes after its signal."""
    c, out, free = np.flatnonzero(np.abs(e) > limit), [], -1
    if stop is not None:
        c = c[i[c] + 1 + h <= stop]
    for p in c:
        if i[p] >= free:
            out.append(p)
            free = i[p] + 1 + h
    return np.array(out, int)


def check():
    M = load("bitstamp")
    late = np.load(DATA / "deep/bitstamp_later/fut.npy", mmap_mode="r")
    i = np.arange(2000, len(M["c"]) - 300, 997)
    for h, col in ((15, 1), (60, 3), (240, 4)):
        r, v = move(M, i, h)
        assert np.allclose(r, np.asarray(late[i, col]), atol=1e-6), h
        j = i[:50]
        direct = np.array([np.sum(np.diff(np.log(M["c"][t + 1:t + 2 + h])) ** 2) for t in j])
        assert np.allclose(v[:50], direct, rtol=1e-6, atol=1e-12), h
    print("moves and their variances are the stored later moves")
    A = walk(M, "2020-06")[0]
    end = span(M, "2020-06")[1]
    Z = load("bitstamp", end)
    B = walk(Z, "2020-06")[0]
    w = A["month"] == A["month"].max()
    assert np.array_equal(A["exp"][w], B["exp"][w]) and np.isfinite(B["exp"][w]).all() and w.sum() > 40000
    print("the forecasts of 2020-06 do not change when every later price is missing;", int(w.sum()), "minutes")
    i, e = np.array([0, 1, 5, 17, 18, 40]), np.array([30.0, 50.0, -40.0, 10.0, -25.0, 21.0])
    assert trades(i, e, 20, 15).tolist() == [0, 4, 5] and trades(i, e, 20, 15, stop=40).tolist() == [0, 4] and trades(i, e, 45, 15).tolist() == [1]
    print("one trade at a time: as by hand")


def binance(final):
    HP = module(EXP / "har_plus_s1/run.py", "har_plus_run")
    M, B = load("binance"), load("bitstamp")
    n = len(B["c"])
    tr = np.arange(n - 365 * DAY, n - max(H) - 2, STEP)
    size, x, out = fit_size(B, tr[B["ok"][tr]]), lambda i: np.clip(np.asarray(M["ind"][i], float)[:, SIGNED] / final["sd"], -4, 4), []
    t = lambda q: int(np.datetime64(q, "m").astype(np.int64)) - int(M["minute"][0])  # noqa: E731
    shut = [(t(a), t(b)) for a, b in HP.CLOSED]
    for k, (key, s) in enumerate(HP.blocks()[0]):
        e = s + 14851
        assert all(e <= a or s >= b for a, b in shut), key
        i, ca = np.arange(s, e), np.arange(s - 30079, s - 79 - max(H), STEP)
        i, ca = i[M["ok"][i]], ca[M["ok"][ca] & np.array([all(c + 1 + max(H) < a or c >= b for a, b in shut) for c in ca])]
        S = size(M, i)
        Q = size(M, ca)
        for j, h in enumerate(H):
            S[:, j] *= np.sqrt(np.mean((move(M, ca, h)[0] / Q[:, j]) ** 2))
        f = x(i) @ final["beta"]
        out.append(dict(i=i, month=np.full(len(i), k), stop=np.full(len(i), e - 1), size=S, conf=f, exp=1e4 * f * S * final["slope"]))
    return {k: np.concatenate([r[k] for r in out]) for k in out[0]}


if __name__ == "__main__":
    quiet()
    if sys.argv[1:] == ["check"]:
        sys.exit(check())
    t0 = time.time()
    OUT.mkdir(exist_ok=True)
    R, info, final, names = walk(load("bitstamp"))
    np.savez(OUT / "bitstamp.npz", **{k: v.astype(np.float32) if v.dtype == float else v for k, v in R.items()}, names=np.array(names))
    print(f"bitstamp: {len(R['i'])} tested minutes, {time.time() - t0:.0f} s", flush=True)
    V = binance(final)
    np.savez(OUT / "binance.npz", **{k: v.astype(np.float32) if v.dtype == float else v for k, v in V.items()})
    json.dump(dict(slopes=info, final=dict(slope=final["slope"].tolist(), beta=final["beta"].tolist(), sd=final["sd"].tolist())), open(HERE / "out/model.json", "w"), indent=1)
    print(f"binance: {len(V['i'])} tested minutes, {time.time() - t0:.0f} s", flush=True)
