"""stored_audit_s1: see SPEC.md. python run.py -> out/scores.json; prints how far today's scores are from the stored ones, no other score."""
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "4")
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

HERE = Path(__file__).resolve().parent
RUNS, DEEP = Path("D:/Разобрать/nt/neural_trade/runs"), Path("D:/Разобрать/nt/nt_hyp_data/deep")
CAP = Path("D:/Разобрать/nt/nt_wt_104ab/runs/scenarios/capacity_v1")
LP, SEEDS = RUNS / "scenarios/loss_prune_v1", RUNS / "scenarios/acc_recheck_seeds"
RERUN = RUNS / "loss_prune_v1_ece0_f39_rerun/scenarios/loss_prune_v1"
LAGS, W, DB = (1, 5, 10, 15, 20, 30, 59), 60, 5e-4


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


def lags(i, logc):
    X = logc[i[:, None] - np.arange(W - 1, -1, -1)]
    return np.stack([X[:, -1] - X[:, -1 - k] for k in LAGS] + [np.std(np.diff(X, axis=1), axis=1)], 1)


def fold_scores(fold, logc, close, minute, FUT):
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    D, out, off = cells(fold), {}, dict(anchor=0.0, network=0.0, baseline=0.0)
    for name, d in D.items():
        res = json.load(open(d / "result.json", encoding="utf-8"))["scores"]
        with np.load(d / "predictions_oos.npz", allow_pickle=True) as z:
            ts = z["extra__anchor_timestamp"].astype("datetime64[m]").astype(np.int64)
            y, lc, P = z["y"] / z["last_close"][:, None], z["last_close"], [z[f"direction_prob__h{j}"] for j in range(3)]
        i = ts - int(minute[0])
        Y = dict(t=np.asarray(FUT["t"][i], float)[:, :3], l=np.asarray(FUT["l"][i], float)[:, :3])
        off["anchor"] = max(off["anchor"], float(np.abs(close[i] - lc).max()), float(np.abs(Y["t"] - y).max() * 1e4))
        Y["t"] = y                                                                           # the stored move itself, so that today's score is the stored one
        S = [np.log(p) - np.log1p(-p) for p in (np.clip(q.astype(float), 1e-12, 1 - 1e-12) for q in P)]
        out[name] = {k: [auc(Y[k][:, j], P[j]) for j in range(3)] for k in "tl"}
        off["network"] = max(off["network"], max(abs(out[name]["t"][j] - res[f"h{j}"]["direction"]["auc"]) for j in range(3)))
        out[name]["_z"], out[name]["_y"] = S, Y
    three = list(D)[:3]
    zs = [np.mean([out[n]["_z"][j] for n in three], 0) for j in range(3)]
    out["ensemble"] = {k: [auc(Y[k][:, j], zs[j]) for j in range(3)] for k in "tl"}
    tr = json.load(open(D["control"] / "meta.json", encoding="utf-8"))["blocks"]["train"]
    a, b = (int(np.datetime64(tr[k], "m").astype(np.int64)) - int(minute[0]) for k in ("first_timestamp", "last_timestamp"))
    assert b - a + 1 == tr["n"], (fold, a, b, tr["n"])
    q = np.arange(a, b + 1)
    sc = StandardScaler().fit(lags(q, logc))
    A, T = sc.transform(lags(q, logc)), sc.transform(lags(i, logc))
    out["logreg_lags"] = {}
    for w in "tl":
        f, z = np.asarray(FUT[w][q], float), []
        for j in range(3):
            m = np.abs(f[:, j]) > DB
            z.append(LogisticRegression(C=1.0, max_iter=1000).fit(A[m], (f[m, j] > 0).astype(float)).decision_function(T))
        if w == "t":
            out["logreg_lags"]["t"] = [auc(Y["t"][:, j], z[j]) for j in range(3)]
        out["logreg_lags"]["l" if w == "t" else "ll"] = [auc(Y["l"][:, j], z[j]) for j in range(3)]
    off["baseline"] = max(abs(out["logreg_lags"]["t"][j] - res["baseline"]["logreg_lags"][f"h{j}"]["direction"]["auc"]) for j in range(3))
    n = {k: [int((np.abs(Y[k][:, j]) > DB).sum()) for j in range(3)] for k in "tl"}
    for v in out.values():
        v.pop("_z", None), v.pop("_y", None)
    return dict(days=[str(np.datetime64(int(t), "m"))[:10] for t in (ts[0], ts[-1])], rows=len(ts), moves=n, cells={k: d.name for k, d in D.items()}, auc=out), off


if __name__ == "__main__":
    t0 = time.time()
    B = DEEP / "bitstamp"
    minute, close = np.load(B / "minute.npy", mmap_mode="r"), np.load(B / "close.npy", mmap_mode="r")
    FUT = dict(t=np.load(B / "fut.npy", mmap_mode="r"), l=np.load(DEEP / "bitstamp_later/fut.npy", mmap_mode="r"))
    logc = np.log(np.asarray(close))
    R, off = {}, []
    for fold in (*range(-96, -91), *range(-39, -34)):
        R[fold], o = fold_scores(fold, logc, close, minute, FUT)
        off.append(o)
    json.dump(R, open(HERE / "out/scores.json", "w"), indent=0)
    worst = {k: max(o[k] for o in off) for k in off[0]}
    print(f"{len(R)} folds, {time.time() - t0:.0f} s; largest differences from the stored files: close or move {worst['anchor']:.1e} (dollars, bps), network AUC {worst['network']:.1e}, baseline AUC {worst['baseline']:.1e}")
    sys.exit(0 if worst["network"] < 1e-9 and worst["baseline"] < 1e-6 and worst["anchor"] < 1e-2 else 1)
