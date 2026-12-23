"""bounce_audit_s1: see SPEC.md. python run.py fresh|periods|deep <processes> -> out/<part>.json; prints how far today's scores are from the stored ones, no other score."""
import ctypes
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, DEEP = HERE.parent, Path("D:/Разобрать/nt/nt_hyp_data/deep")
sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
GAPS = ["layout", "refit", "fresh", "gap_10", "gap_21", "gap_90", "gap_180", "gap_365"]
SETS = ["textbook", "search", "search_train", "multi", "polish", "multi_train", "long"]


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def quiet():
    ctypes.windll.kernel32.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_void_p(0xFFFF0000))
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x00004000)


def later(name):
    return np.load(DEEP / f"bitstamp_later/{name}.npy", mmap_mode="r")


def fresh(a):
    """One block of freshness_s1: every arm's AUC (mean of the horizons) in the three pairs."""
    FR = module(EXP / "freshness_s1/run.py", "freshness_run")
    key, s = a
    M, F2, O2 = FR.load("bitstamp"), later("fut"), later("ok")
    rows = lambda a, b, k=1: (lambda i: i[M["ok"][i] > 0])(np.arange(max(a, 0), b, k))  # noqa: E731
    te = rows(s, s + FR.OOS)
    X, on = np.asarray(M["ind"][te], float), O2[te] > 0
    Y = dict(t=np.asarray(M["fut"][te], float)[:, :3], l=np.asarray(F2[te], float)[:, :3])
    out = {}
    for arm in GAPS:
        a, b, k = FR.ARMS[arm]
        i = rows(s - a, s - b, k)
        if s - a < 1500 or len(i) < 0.8 * (a - b) / k:
            continue
        R = {}
        for w in "tl":
            q = i if w == "t" else i[O2[i] > 0]
            A, f = np.asarray(M["ind"][q], float), np.asarray((M["fut"] if w == "t" else F2)[q], float)[:, :3]
            mu, sd = A.mean(0), A.std(0) + 1e-9
            A, T, z = np.clip((A - mu) / sd, -4, 4), np.clip((X - mu) / sd, -4, 4), []
            for j in range(3):
                m = np.abs(f[:, j]) > FR.DB
                z.append(T @ FR.logit(A[m], (f[m, j] > 0).astype(float))[:-1])
            R[w] = z
        sc = lambda w, y, g: [FR.auc(Y[y][g, j], R[w][j][g]) for j in range(3)]  # noqa: E731,B023
        out[arm] = dict(tt=sc("t", "t", slice(None)), tl=sc("t", "l", on), ll=sc("l", "l", on))
    return key, out


def periods(q):
    """One quarter of learned_fair_s1: the final model of every stored set."""
    from bank import CHANNELS, grid
    from run_s1 import auc
    from seriesnet import DIR_CH, Rows, dir_targets
    LP = module(EXP / "learned_periods_s1/run.py", "lp_run")
    H, STEP, D = 3, 5, 1440
    minute = np.load(LP.DEEP / "minute.npy", mmap_mode="r")[::STEP]
    ok = {"t": np.load(LP.DEEP / "ok.npy", mmap_mode="r")[::STEP] > 0, "l": later("ok")[::STEP] > 0}
    p = pd.Period(q, "Q")
    a, b = (int(x.value // 60_000_000_000) for x in (p.start_time, (p + 1).start_time))
    span = dict(te=(a, b), va=(a - 31 * D, a - D), tr=(a - 397 * D, a - 32 * D))
    bank = {c: np.load(LP.BANK / f"{c}.npy", mmap_mode="r") for c in CHANNELS}
    fut = {"t": np.load(LP.DEEP / "fut.npy", mmap_mode="r"), "l": later("fut")}
    old = json.load(open(EXP / f"learned_fair_s1/out/{q}.json"))["sets"]
    first = json.load(open(EXP / f"learned_periods_s1/out/{q}.json"))["dir"]["sets"]
    P = {**{k: old[k]["periods"] for k in SETS}, "learned": first["learned"]["periods"]}
    want = {**{k: old[k]["auc"] for k in SETS}, "learned": first["learned"]["score"]}
    out = {k: {} for k in P}
    for w in "tl":                                                                         # the move the final model is trained on
        at = {k: np.flatnonzero(ok["t"] & (ok["l"] if w == "l" else True) & (minute >= s) & (minute < e)) for k, (s, e) in span.items()}
        R = {k: Rows(bank, i, grid(), DIR_CH) for k, i in at.items()}
        Y = {m: np.asarray(fut[m][at["te"] * STEP][:, :H], np.float64) for m in "tl"}
        on = ok["l"][at["te"]]
        T = {k: dir_targets(np.asarray(fut[w][i * STEP][:, :H], np.float64)) for k, i in at.items()}
        for k, s in P.items():
            z = LP.Fixed("dir", s, R, T).z(R["te"])
            if w == "t":
                out[k]["tt"] = [auc(Y["t"][:, j], z[:, j]) for j in range(H)]
            out[k][w + "l"] = [auc(Y["l"][on, j], z[on, j]) for j in range(H)]
    return q, dict(sets=out, off=max(abs(x - y) for k in P for x, y in zip(out[k]["tt"], want[k])))


def deep(y):
    """The months of one walk-forward year: AUC (mean of 10, 15, 20 minutes) of the stored forecasts on both moves."""
    SR = module(EXP / "deep_history_s1/stop_report.py", "stop_report")
    T, F2, O2, rows = SR.Truth("bitstamp"), later("fut"), later("ok"), []
    for arm, (d, k) in {**SR.ARMS, "sym old s2": ("walk", "dir_sym_s2")}.items():
        f = SR.RUNS / d / f"{y}_{k}__{y}.npz"
        if not f.exists():
            continue
        with np.load(f) as q:
            mi, z = q["minute"], q["z"]
        i = mi - T.minute[0]
        Y, on, month = dict(tt=np.asarray(T.fut[i]), tl=np.asarray(F2[i])), O2[i] > 0, pd.to_datetime(mi * 60, unit="s").strftime("%Y-%m").to_numpy()
        for g in np.unique(month):
            w = month == g
            sc = {n: float(np.mean([SR.auc(v[w & m, j] > 0, z[w & m, j]) for j in range(3) for m in [(np.abs(v[:, j]) > SR.DB) & (on | (n == "tt"))]])) for n, v in Y.items()}  # noqa: B023
            rows.append(dict(arm=arm, month=g, **sc))
    return rows


if __name__ == "__main__":
    t0, part = time.time(), sys.argv[1]
    with ProcessPoolExecutor(int(sys.argv[2]), initializer=quiet) as ex:
        if part == "fresh":
            old = json.load(open(EXP / "freshness_s1/out/blocks.json", encoding="utf-8"))
            m0 = int(np.load(DEEP / "bitstamp/minute.npy", mmap_mode="r")[0])
            R = dict(ex.map(fresh, [(k, v["minute"] - m0) for k, v in sorted(old.items())], chunksize=2))
            off = max(abs(x - y) for k, r in R.items() for arm, v in r.items() for x, y in zip(v["tt"], old[k][arm]["ind"]))
        elif part == "periods":
            Q = [str(q) for q in pd.period_range("2019Q1", "2025Q2", freq="Q")]
            R = dict(ex.map(periods, Q))
            off = max(r.pop("off") for r in R.values())
        else:
            R = [r for x in ex.map(deep, range(2020, 2026)) for r in x]
            want = json.load(open(EXP / "deep_history_s1/out/stop.json"))["level"]
            df = pd.DataFrame(R).pivot(index="month", columns="arm", values="tt")
            off = max(abs(float(df[a].mean()) - want[a]["all"]) for a in df if a in want)
    json.dump(R, open(HERE / f"out/{part}.json", "w"))
    print(f"{part}: {len(R)} parts, {time.time() - t0:.0f} s, today's scores differ from the stored ones by at most {off:.1e}", flush=True)
