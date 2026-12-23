"""har_plus_s1: see SPEC.md. python run.py prep [market] (once: the running sums, in nt_hyp_data/harplus); python run.py check (the served formula against the stored scores; prints no other score);
python run.py <processes> -> out/bitstamp.json, out/binance.json"""
import ctypes
import functools
import importlib.util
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
from scipy.optimize import minimize_scalar  # noqa: E402
from scipy.special import ndtr  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
CACHE, DEEP = (Path(f"D:/Разобрать/nt/nt_hyp_data/{k}") for k in ("harplus", "deep"))
H, OOS, WEEK, YEAR = (10, 15, 20), 14851, 10080, 365 * 1440
RV, PK, VOL, SIGN = (15, 60, 240, 1440), (5, 15, 60, 240), (5, 15, 60, 240, 1440), (15, 60, 240)
COLS = {"har": (), "short": ("short",), "range": ("short", "range"), "volume": ("short", "volume"), "sign": ("short", "sign"), "all": ("short", "range", "volume", "sign")}
COLS.update(har_year=(), all_year=COLS["all"] + ("week",), trees_year=COLS["all"] + ("week",))
CLOSED = [("2025-12-17T21:41", "2025-12-28T05:12"), ("2026-06-21T12:59", "2026-07-01T20:30"), ("2026-07-22T11:32", "2026-08-01T19:03"), ("2026-08-22T10:05", "2026-09-01T17:36"),
          ("2026-09-22T08:38", "2026-10-13T00:00")]


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def prep(names):
    """Running sums over the minutes of each market: S[i] is the sum over the minutes before i."""
    P = module(EXP / "deep_history_s1/prep.py", "deep_prep")
    for name in names:
        df, _ = P.load(name)
        h, lo, c, v = (df[k].to_numpy(float) for k in ("high", "low", "close", "volume"))
        lc, d = np.log(c), CACHE / name
        d.mkdir(parents=True, exist_ok=True)
        r = np.diff(lc, prepend=lc[0])
        for k, x in (("r2", r * r), ("pk", np.log(h / lo) ** 2 / (4 * math.log(2.0))), ("vol", v)):
            np.save(d / f"{k}.npy", np.concatenate([[0.0], np.cumsum(x)]))
        np.save(d / "lc.npy", lc)
        assert np.array_equal(df["m"].to_numpy(), np.load(DEEP / name / "minute.npy", mmap_mode="r"))
        print(name, len(c), "minutes")


@functools.lru_cache(None)
def load(name):
    M = {k: np.load(CACHE / name / f"{k}.npy", mmap_mode="r") for k in ("r2", "pk", "vol", "lc")}
    M.update({k: np.load(DEEP / name / f"{k}.npy", mmap_mode="r") for k in ("minute", "ok", "close")})
    return M


def rows(M, a, b, k=1):
    i = np.arange(max(a, WEEK + 1), b, k)
    return i[M["ok"][i] > 0]


def raw(M, i):
    """Every column before its floor and its log at the minutes ``i``. Only bars up to and including i are read."""
    mean = lambda S, w: np.asarray(M[S][i + 1] - M[S][i + 1 - w]) / w  # noqa: E731
    R = {f"rv{w}": mean("r2", w) for w in (5, *RV, WEEK)}
    R.update({f"pk{w}": mean("pk", w) for w in PK})
    week = np.maximum(mean("vol", WEEK), 1e-9)
    R.update({f"vol{w}": mean("vol", w) / week for w in VOL})
    for w in SIGN:
        R[f"z{w}"] = np.clip(np.asarray(M["lc"][i] - M["lc"][i - w]) / np.sqrt(w * R[f"rv{w}"] + 1e-12), -5.0, 5.0)
    m = np.asarray(M["minute"][i])
    R["hour"], R["weekend"] = (m // 60) % 24, ((m // 1440 + 3) % 7 >= 5).astype(float)      # 1970-01-01 was a Thursday
    return R


def floors(R):
    return {k: .01 * float(v.mean()) for k, v in R.items() if k[:2] in ("rv", "pk", "vo")}


def design(arm, R, fl):
    lg = lambda k: np.log(R[k] + (1e-12 if arm == "served" else fl[k]))  # noqa: E731
    parts = COLS.get(arm, ())
    X = [lg(f"rv{w}") for w in RV]
    if "short" in parts:
        X += [lg("rv5"), R["weekend"]]
    if "week" in parts:
        X += [lg(f"rv{WEEK}")]
    if "range" in parts:
        X += [lg(f"pk{w}") for w in PK]
    if "volume" in parts:
        X += [lg(f"vol{w}") for w in VOL]
    if "sign" in parts:
        X += [f(R[f"z{w}"]) for w in SIGN for f in (np.asarray, np.abs)]
    if arm.startswith("trees"):
        return np.column_stack([*X, R["hour"]])
    return np.column_stack([np.ones(len(R["hour"])), *X, *[(R["hour"] == k).astype(float) for k in range(1, 24)]])


def fit(arm, M, i, R):
    """The arm fitted on the minutes ``i`` -> a function of raw columns that gives sigma of the return per horizon, before the scale."""
    t = np.column_stack([np.asarray(M["r2"][i + h + 1] - M["r2"][i + 1]) for h in H])
    fl, Y = floors(R), np.log(t + (1e-12 if arm == "served" else .01 * t.mean(0)))
    X = design(arm, R, fl)
    if arm.startswith("trees"):
        from sklearn.ensemble import HistGradientBoostingRegressor
        g = HistGradientBoostingRegressor(max_iter=200, learning_rate=.05, max_leaf_nodes=31, min_samples_leaf=500, l2_regularization=1.0, early_stopping=False, random_state=0).fit(X, Y[:, 1])
        return lambda Q: np.repeat(np.exp(g.predict(design(arm, Q, fl)) / 2)[:, None], 3, 1)               # 15 minutes only
    B = np.linalg.lstsq(X, Y, rcond=None)[0]
    return lambda Q: np.exp(design(arm, Q, fl) @ B / 2)


def crps(y, s):
    s = np.maximum(s, 1e-12)
    z = y / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def fit_k(y, s0):
    return math.exp(minimize_scalar(lambda lk: float(np.mean(crps(y, math.exp(lk) * s0))), bounds=(-4, 4), method="bounded", options={"xatol": 1e-5}).x)


def moves(M, i):
    c = np.asarray(M["close"][i], float)
    return np.column_stack([np.asarray(M["close"][i + h], float) / c - 1.0 for h in H])


def score(sc, so, yc, y, last, c0):
    """CRPSS per horizon with one scale from the calibration minutes, and how often the central 99% holds at 15 minutes."""
    out = []
    for j in range(3):
        k = fit_k(yc[:, j], sc[:, j])
        out.append(1.0 - float(np.mean(crps(y[:, j] * last, k * so[:, j] * last))) / c0[j])
        if j == 1:
            held = float(np.mean(np.abs(y[:, 1]) <= 2.5758293 * k * so[:, 1]))
    return dict(crpss=out, held99=held)


def bitstamp(s):
    M = load("bitstamp")
    te, ca, yr = rows(M, s, s + OOS), rows(M, s - 30079, s - 79), rows(M, s - 79 - YEAR, s - 79, 5)
    if len(te) < .8 * OOS or len(ca) < .8 * 30000:
        return None
    Rt, Rc, Ry, y, yc = raw(M, te), raw(M, ca), raw(M, yr), moves(M, te), moves(M, ca)
    c0, out = [float(np.mean(crps(y[:, j], np.full(len(y), yc[:, j].std())))) for j in range(3)], {}
    for a in ("served", *COLS):
        f = fit(a, M, yr, Ry) if a.endswith("_year") else fit(a, M, ca, Rc)
        out[a] = score(f(Rc), f(Rt), yc, y, np.ones(len(y)), c0)
    return dict(day=str(pd.Timestamp(int(M["minute"][s]) * 60, unit="s").date()), n=len(te), arms=out)


@functools.lru_cache(None)
def last_year():
    """The arms of a year, fitted on Bitstamp's last 365 days."""
    M = load("bitstamp")
    n = len(M["lc"]) - 260
    i = rows(M, n - YEAR, n, 5)
    R = raw(M, i)
    return {a: fit(a, M, i, R) for a in COLS if a.endswith("_year")}


def binance(a, only=None):
    key, s = a
    M = load("binance")
    m0, close = int(M["minute"][0]), np.asarray(M["close"], float)
    day = lambda q: int(np.datetime64(q, "m").astype(np.int64)) - m0  # noqa: E731
    assert all(s + OOS <= day(p) or s >= day(q) for p, q in CLOSED), f"{key} touches a closed block"
    te, ca, tr = rows(M, s, s + OOS), rows(M, s - 30079, s - 79), np.arange(s - 103437, s - 103437 + 43200)
    if key[0] == "E":
        tr = tr[tr >= 0]
    Rt, Rc, y, yc, last, c0 = raw(M, te), raw(M, ca), moves(M, te), moves(M, ca), close[te], []
    for j, h in enumerate(H):
        d = close[tr + h] - close[tr]
        c0.append(float(np.mean(crps(y[:, j] * last - d.mean(), np.full(len(te), d.std())))))
    out = {}
    for q in only or ("served", *COLS):
        f = last_year()[q] if q.endswith("_year") else fit(q, M, ca, Rc)
        out[q] = score(f(Rc), f(Rt), yc, y, last, c0)
    return key, dict(start=s, n=len(te), arms=out)


def blocks():
    """The 23 Binance blocks that may be scored, with the stored HAR score at 15 minutes."""
    F, B, J, old = json.load(open(EXP / "seriesnet_s1/folds.json", encoding="utf-8")), json.load(open(EXP / "unseen_days_s2/out/report.json", encoding="utf-8"))["blocks"], [], {}
    for t in "AB":
        done = json.load(open(EXP / f"seriesnet_s1/out/{t.lower()}1.json", encoding="utf-8"))
        for f, b in F[t].items():
            J.append((t + f, b["oos"][0]))
            old[t + f] = done[f]["res"]["var"]["har_cal"][1]
    P, V = module(EXP / "unseen_days_s2/plan.py", "unseen_plan").BLOCKS, json.load(open(EXP / "unseen_days_s2/out/har.json", encoding="utf-8"))["blocks"]
    J += [(k, s) for k, s in P.items() if k[0] == "G"]
    old.update({k: V[k] for k, _ in J if k[0] == "G"})
    assert len(J) == 23 and set(k for k, _ in J if k[0] == "G") <= set(B)
    return J, old


def quiet():
    """Eight efficiency cores of this machine, below normal priority."""
    k = ctypes.windll.kernel32
    k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_size_t(0x00FF0000))


if __name__ == "__main__":
    sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
    quiet()
    if sys.argv[1] == "prep":
        sys.exit(prep(sys.argv[2:] or ("bitstamp", "binance")))
    J, old = blocks()
    if sys.argv[1] == "check":
        d = {k: binance((k, s), ("served",))[1]["arms"]["served"]["crpss"][1] - old[k] for k, s in J}
        print(f"the served formula against the stored HAR scores of {len(d)} blocks: largest difference {max(abs(v) for v in d.values()):.1e}")
        assert max(abs(v) for v in d.values()) < 1e-6
        sys.exit()
    t0 = time.time()
    m = np.load(DEEP / "bitstamp/minute.npy", mmap_mode="r")
    m0, end = int(m[0]), int(m[-1])
    s0 = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - m0
    with ProcessPoolExecutor(int(sys.argv[1]), initializer=quiet) as ex:
        json.dump(dict(ex.map(binance, J)), open(HERE / "out/binance.json", "w"))
        print(len(J), f"Binance blocks, {time.time() - t0:.0f} s", flush=True)
        R = [r for r in ex.map(bitstamp, range(s0, end - m0 - 260 - OOS, OOS), chunksize=2) if r]
        json.dump(R, open(HERE / "out/bitstamp.json", "w"))
        print(len(R), f"Bitstamp blocks, {time.time() - t0:.0f} s", flush=True)
