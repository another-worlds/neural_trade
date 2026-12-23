"""stored_audit_s1: see SPEC.md. python run.py -> out/scores.json; prints how far today's scores are from the stored ones, no other score."""
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

HERE = Path(__file__).resolve().parent
FILE, RUNS = Path("D:/Разобрать/nt/neural_trade/Bitcoin_BTCUSDT.csv"), Path("D:/Разобрать/nt/neural_trade/runs")
CAP = Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1")
LP, SEEDS = RUNS / "scenarios/loss_prune_v1", RUNS / "scenarios/acc_recheck_seeds"
RERUN = RUNS / "loss_prune_v1_ece0_f39_rerun/scenarios/loss_prune_v1"
LAGS, W, DB, H = (1, 5, 10, 15, 20, 30, 59), 60, 5e-4, (10, 15, 20)
FIRST, LAST = 3_098_000, 3_769_000                                                          # the rows that are read: 2022-11-22 to 2024-03-02, nothing of the protected months


def cells(fold):
    """name -> directory of the fold's stored forecasts; the first three are the network's three trainings."""
    if fold < -90:
        want = dict(control=(CAP, "control", 0), seed1=(SEEDS, "control", 1), seed2=(SEEDS, "control", 2), gru_small=(CAP, "gru_small", 0), linear_indicators=(CAP, "linear_indicators", 0))
    else:
        want = dict(control=(LP, "control", 0), ece0=(RERUN if fold == -39 else LP, "ece0", 0), ece0_vol0=(LP, "ece0_vol0", 0))
    out = {}
    for name, (root, arm, seed) in want.items():
        d = [p for p in sorted(root.glob(f"*-{arm}__f{fold}__s{seed}*")) if (p / "result.json").exists() and json.load(open(p / "result.json", encoding="utf-8"))["status"] == "done"]
        assert len(d) == 1, (fold, name, [p.name for p in d])
        out[name] = d[0]
    return out


def auc(ret, s):
    m = np.abs(ret) > DB
    r, up = rankdata(s[m]), ret[m] > 0
    n1, n0 = up.sum(), (~up).sum()
    return float((r[up].sum() - n1 * (n1 + 1) / 2) / (n1 * n0))


def three(ret, S):
    return [auc(ret[:, j], S[j]) for j in range(3)]


def features(i, logc):
    X = logc[i[:, None] - np.arange(W - 1, -1, -1)]
    return np.stack([X[:, -1] - X[:, -1 - k] for k in LAGS] + [np.std(np.diff(X, axis=1), axis=1)], 1)


def fold_scores(fold, stamp, close, FUT):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    D, out, Z, off = cells(fold), {}, [], dict(anchor=0.0, network=0.0, calibrated=0.0, baseline=0.0)
    for name, d in D.items():
        res = json.load(open(d / "result.json", encoding="utf-8"))["scores"]
        with np.load(d / "predictions_oos.npz", allow_pickle=True) as z:
            ts, i, lc = z["extra__anchor_timestamp"].astype("datetime64[m]").astype(np.int64), z["extra__anchor_bar"] - FIRST, z["last_close"]
            y = z["y"] / lc[:, None]
            P, C = ([z[f"{k}__h{j}"].astype(float) for j in range(3)] for k in ("direction_prob", "direction_prob_calibrated"))
        assert (stamp[i] == ts).all() and (np.diff(ts) == 1).all()
        off["anchor"] = max(off["anchor"], float(np.abs(close[i] - lc).max()), float(np.abs(FUT["t"][i] - y).max() * 1e4))
        Y = dict(t=y, l=FUT["l"][i])
        out[name] = {k: three(Y[k], P) for k in "tl"}
        c = three(y, C)                                                                     # the stored score reads the calibrated P(up), which can tie at its ends
        off["network"] = max(off["network"], *(abs(c[j] - res[f"h{j}/direction/auc"]) for j in range(3)))
        off["calibrated"] = max(off["calibrated"], *(abs(c[j] - out[name]["t"][j]) for j in range(3)))
        Z.append([np.log(p) - np.log1p(-p) for p in (np.clip(q, 1e-12, 1 - 1e-12) for q in P)])
    zs = [np.mean([z[j] for z in Z[:3]], 0) for j in range(3)]
    out["ensemble"] = {k: three(Y[k], zs) for k in "tl"}
    tr = json.load(open(D["control"] / "meta.json", encoding="utf-8"))["blocks"]["train"]
    a, b = (int(np.searchsorted(stamp, np.datetime64(tr[k], "m").astype(np.int64))) for k in ("first_timestamp", "last_timestamp"))
    q = np.arange(a, b + 1)
    assert len(q) == tr["n"], (fold, len(q), tr["n"])
    logc = np.log(close)
    sc = StandardScaler().fit(features(q, logc))
    A, T = sc.transform(features(q, logc)), sc.transform(features(i, logc))
    fit = {}
    for w in "tl":
        f, fit[w] = FUT[w][q], []
        for j in range(3):
            m = np.abs(f[:, j]) > DB
            fit[w].append(LogisticRegression(C=1.0, max_iter=1000).fit(A[m], (f[m, j] > 0).astype(float)).decision_function(T))
    out["logreg_lags"] = dict(t=three(Y["t"], fit["t"]), l=three(Y["l"], fit["t"]), ll=three(Y["l"], fit["l"]))
    off["baseline"] = max(abs(out["logreg_lags"]["t"][j] - res[f"baseline/logreg_lags/h{j}/direction/auc"]) for j in range(3))
    n = {k: [int((np.abs(Y[k][:, j]) > DB).sum()) for j in range(3)] for k in "tl"}
    return dict(days=[str(np.datetime64(int(t), "m"))[:10] for t in (ts[0], ts[-1])], rows=len(ts), train_n=tr["n"], moves=n, cells={k: d.name for k, d in D.items()}, auc=out), off


if __name__ == "__main__":
    t0 = time.time()
    d = pd.read_csv(FILE, skiprows=FIRST + 1, nrows=LAST - FIRST, header=None, names=list(pd.read_csv(FILE, nrows=1).columns))
    stamp, close = pd.to_datetime(d["timestamp"]).to_numpy().astype("datetime64[m]").astype(np.int64), d["close"].to_numpy(float)
    assert (np.diff(stamp) == 1).all()
    FUT = {k: np.full((len(close), 3), np.nan) for k in "tl"}
    for j, h in enumerate(H):
        FUT["t"][:-h, j] = close[h:] / close[:-h] - 1                                       # close[t] to close[t+h]
        FUT["l"][:-h - 1, j] = close[h + 1:] / close[1:-h] - 1                              # close[t+1] to close[t+1+h]
    R, off = {}, []
    for fold in (*range(-96, -91), *range(-39, -34)):
        R[fold], o = fold_scores(fold, stamp, close, FUT)
        off.append(o)
    json.dump(R, open(HERE / "out/scores.json", "w"), indent=0)
    w = {k: max(o[k] for o in off) for k in off[0]}
    print(f"{len(R)} folds, {time.time() - t0:.0f} s, file read to {np.datetime64(int(stamp[-1]), 'm')}; largest differences from the stored files: close (dollars) or move (bps) {w['anchor']:.1e}, "
          f"network AUC {w['network']:.1e} (raw against calibrated P(up) {w['calibrated']:.1e}), baseline AUC {w['baseline']:.1e}")
    sys.exit(0 if w["network"] < 1e-9 and w["baseline"] < 1e-6 and w["anchor"] < 1e-2 else 1)
