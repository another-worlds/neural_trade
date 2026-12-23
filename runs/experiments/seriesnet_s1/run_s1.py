"""seriesnet_s1: train SeriesNet on the folds of the stored default-network cells and score it on the same OOS bars.

Protocol of every fold: weights from the training block, the epoch from the validation block, one scale per horizon for
sigma (by CRPS) from the calibration block, scores on the OOS block. References on the same bars and blocks:
  har_cal     the project's HAR (OLS on log future realised variance, hour dummies), fitted on cal, as in har_anchor_s1
  har_train   the same fitted on train, its scale on cal: SeriesNet's own data budget
  logit       a logistic on trailing returns (1, 5, 10, 15, 20, 30, 59 bars) and log volatility, fitted on train
  net         the default network's stored cells (folds.json)
One process per fold (numpy, about 0.3 GB each), at most P at once.
Run: python run_s1.py <csv> <out json> <set A|B> <dir arms> <var arms> [seeds] [P] [folds]
Arms: see DIR_ARMS / VAR_ARMS; "-" for none. The bank is cached as .npy next to the data (memory-mapped).
"""
import json
import math
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from bank import CHANNELS, build, grid  # noqa: E402

HERE = Path(__file__).resolve().parent
CACHE = Path("D:/Разобрать/nt/nt_hyp_data/bank")
H = (10, 15, 20)
DB = 5e-4
DIR_ARMS = {"lin_frozen": dict(products=0, learn_periods=False), "lin": dict(products=0, learn_periods=True),
            "prod_frozen": dict(products=6, learn_periods=False), "prod": dict(products=6, learn_periods=True)}
VAR_ARMS = {"rv": dict(loss="rv"), "y": dict(loss="y"), "rv_frozen": dict(loss="rv", learn_periods=False),
            "rv_close": dict(loss="rv", use=("rv",)), "rv_h16": dict(loss="rv", hidden=16)}


def ladder(p_max, k, p_min=4.0):
    return np.exp(np.linspace(math.log(p_min), math.log(max(p_max, p_min * 1.01)), k)).round(2).tolist()


def dir_arm(name):
    """``L<p>`` / ``Lp<p>``: the linear (or products) network with every period FROZEN on a log ladder from 4 to p bars, the
    same 19 indicators at every p, so only the memory differs. ``T<p>``: the same ladder, periods learnable."""
    m = re.fullmatch(r"(Lp|L|T)(\d+)", name)
    if not m:
        return DIR_ARMS[name]
    p = float(m.group(2))
    init = dict(rsi=ladder(p, 4), dist=ladder(p, 4), boll=ladder(p, 3, 8.0), flow=ladder(p, 3, 8.0), stoch=ladder(p, 3, 8.0),
                va=[p / 16 if p >= 64 else 4.0, p / 4 if p >= 32 else 6.0], vb=[p / 2, p])
    return dict(products=6 if m.group(1) == "Lp" else 0, learn_periods=m.group(1) == "T", init=init)


def var_arm(name):
    """``V<p>``: the variance network with five volatility memories on a log ladder from 4 to p bars, frozen."""
    m = re.fullmatch(r"V(\d+)", name)
    if not m:
        return VAR_ARMS[name]
    p = float(m.group(1))
    return dict(loss="rv", learn_periods=False, init=dict(rv=ladder(p, 5), pk=ladder(p, 4), vol=[min(15.0, p), p]))


def crps(y, s):
    from scipy.special import ndtr
    s = np.maximum(s, 1e-12)
    z = y / s
    return s * (z * (2 * ndtr(z) - 1) + 2 * np.exp(-0.5 * z * z) / math.sqrt(2 * math.pi) - 1 / math.sqrt(math.pi))


def fit_k(y, s0):
    from scipy.optimize import minimize_scalar
    f = lambda lk: float(np.mean(crps(y, math.exp(lk) * s0)))  # noqa: E731
    return math.exp(minimize_scalar(f, bounds=(-4, 4), method="bounded", options={"xatol": 1e-5}).x)


def auc(y, s):
    m = np.abs(y) > DB
    u, r = y[m] > 0, pd.Series(s[m]).rank().to_numpy()
    n1 = int(u.sum())
    return float((r[u].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(u) - n1)))


def cached_bank(csv):
    """Build the bank once per file; return {channel: path}."""
    st = Path(csv).stat()
    d = CACHE / f"{Path(csv).stem}_{st.st_size}"
    if not (d / "done").exists():
        d.mkdir(parents=True, exist_ok=True)
        df = pd.read_csv(csv)
        for ch in CHANNELS:
            np.save(d / f"{ch}.npy", build(df, grid(), (ch,))[ch])
        (d / "done").write_text("ok")
    return {ch: str(d / f"{ch}.npy") for ch in CHANNELS}


class Market:
    def __init__(self, csv):
        df = pd.read_csv(csv, usecols=["timestamp", "close"])
        self.close = df["close"].to_numpy(float)
        self.lc = np.log(self.close)
        r = np.diff(self.lc, prepend=self.lc[0])
        self.S = np.concatenate([[0.0], np.cumsum(r * r)])
        ts = pd.to_datetime(df["timestamp"])
        self.hour = ts.dt.hour.to_numpy()
        ang = 2 * np.pi * (self.hour + ts.dt.minute.to_numpy() / 60.0) / 24.0
        self.extra = np.column_stack([np.sin(ang), np.cos(ang), np.sin(2 * ang), np.cos(2 * ang), np.sin(3 * ang),
                                      np.cos(3 * ang), (ts.dt.dayofweek.to_numpy() >= 5)]).astype(np.float32)
        self.P = grid()
        self.bank = {k: np.load(p, mmap_mode="r") for k, p in cached_bank(csv).items()}

    def y(self, a):
        return np.column_stack([self.close[a + h] / self.close[a] - 1.0 for h in H])

    def rv(self, a):
        return np.column_stack([self.S[a + h + 1] - self.S[a + 1] for h in H])

    def har_x(self, a):
        X = [np.ones(len(a))] + [np.log((self.S[a + 1] - self.S[a + 1 - w]) / w + 1e-12) for w in (15, 60, 240, 1440)]
        return np.column_stack(X + [(self.hour[a] == k).astype(float) for k in range(1, 24)])

    def trail(self, a):
        c = self.lc
        F = [c[a] - c[a - k] for k in (1, 5, 10, 15, 20, 30, 59)]
        return np.column_stack(F + [0.5 * np.log((self.S[a + 1] - self.S[a + 1 - 59]) / 59 + 1e-12)])


def rng(b):
    return np.arange(b[0], b[0] + b[1])


def run_fold(args):
    csv, tag, fold, f, dir_arms, var_arms, seeds = args
    from seriesnet import DIR_CH, DirNet, Rows, VarNet, dir_targets, fit
    t0 = time.time()
    mk = Market(csv)
    tr, va, ca, oo = (rng(f[k]) for k in ("train", "val", "cal", "oos"))
    Y = {k: mk.y(a) for k, a in (("tr", tr), ("va", va), ("ca", ca), ("oo", oo))}
    last = mk.close[oo]
    yo = Y["oo"] * last[:, None]                               # dollars, as in the project's reports
    c0 = []
    for i, h in enumerate(H):
        d = mk.close[tr + h] - mk.close[tr]
        c0.append(float(np.mean(crps(yo[:, i] - d.mean(), np.full(len(oo), d.std())))))

    def crpss(s_ca, s_oo):
        return [1.0 - float(np.mean(crps(yo[:, i], fit_k(Y["ca"][:, i], s_ca[:, i]) * s_oo[:, i] * last))) / c0[i]
                for i in range(3)]

    res, info = {"dir": {}, "var": {}}, {}
    for name, a in (("har_cal", ca), ("har_train", tr)):
        B = np.linalg.lstsq(mk.har_x(a), np.log(mk.rv(a) + 1e-12), rcond=None)[0]
        res["var"][name] = crpss(np.exp(mk.har_x(ca) @ B / 2), np.exp(mk.har_x(oo) @ B / 2))
    if dir_arms:
        from sklearn.linear_model import LogisticRegression
        X, Xo = mk.trail(tr), mk.trail(oo)
        m, s = X.mean(0), X.std(0) + 1e-12
        res["dir"]["logit"] = []
        for i in range(3):
            ok = np.abs(Y["tr"][:, i]) > DB
            lr = LogisticRegression(C=1.0, max_iter=300).fit(((X - m) / s)[ok], Y["tr"][ok, i] > 0)
            res["dir"]["logit"].append(auc(Y["oo"][:, i], lr.decision_function((Xo - m) / s)))
        R = {k: Rows(mk.bank, a, mk.P, DIR_CH) for k, a in (("tr", tr), ("va", va), ("oo", oo))}
        T = {k: dir_targets(Y[k]) for k in ("tr", "va")}
        for arm in dir_arms:
            zs, recs = [], []
            for sd in seeds:
                net = DirNet(3, seed=sd, **dir_arm(arm))
                rec = fit(net, R["tr"], T["tr"], R["va"], T["va"], seed=sd)
                zs.append(net.out(R["oo"]))
                rec.update(names=net.names(), w=net.p["w"].round(4).tolist(),
                           auc=[auc(Y["oo"][:, i], zs[-1][:, i]) for i in range(3)])
                recs.append(rec)
            res["dir"][arm] = np.mean([r["auc"] for r in recs], axis=0).tolist()
            if len(seeds) > 1:
                z = np.mean(zs, axis=0)
                res["dir"][arm + "_ens"] = [auc(Y["oo"][:, i], z[:, i]) for i in range(3)]
            info[arm] = recs
        del R
    if var_arms:
        R = {k: Rows(mk.bank, a, mk.P, VarNet.channels) for k, a in (("tr", tr), ("va", va), ("ca", ca), ("oo", oo))}
        rv = {"tr": mk.rv(tr), "va": mk.rv(va)}
        for arm in var_arms:
            kw = dict(var_arm(arm))
            kind, lo, lc_, recs = kw.pop("loss"), [], [], []
            # variances in units of 1e-6 (sigma in 1e-3), far from the limits of single precision
            T = {k: ((rv[k] if kind == "rv" else Y[k] ** 2).astype(np.float32) * 1e6, mk.extra[a]) for k, a in (("tr", tr), ("va", va))}
            for sd in seeds:
                net = VarNet(3, seed=sd, n_extra=mk.extra.shape[1], **kw)
                net.p["b"][:] = np.log(T["tr"][0].mean(0))
                rec = fit(net, R["tr"], T["tr"], R["va"], T["va"], lr=0.02, lr_theta=0.02, l2=1e-5, seed=sd)
                lo.append(net.out(R["oo"], mk.extra[oo]))
                lc_.append(net.out(R["ca"], mk.extra[ca]))
                rec.update(periods={k[3:]: np.exp(v).round(1).tolist() for k, v in net.p.items() if k.startswith("th_")},
                           w=net.p["w"].round(4).tolist(), crpss=crpss(np.exp(lc_[-1] / 2) * 1e-3, np.exp(lo[-1] / 2) * 1e-3))
                recs.append(rec)
            res["var"][arm] = np.mean([r["crpss"] for r in recs], axis=0).tolist()
            if len(seeds) > 1:
                res["var"][arm + "_ens"] = crpss(np.exp(np.mean(lc_, 0) / 2) * 1e-3, np.exp(np.mean(lo, 0) / 2) * 1e-3)
            info[arm] = recs
    cells = f["cells"].values()
    if cells:
        res["dir"]["net"] = [float(np.mean([c[f"auc_h{i}"] for c in cells])) for i in range(3)]
        res["var"]["net"] = [float(np.mean([c[f"crpss_h{i}"] for c in cells])) for i in range(3)]
    return fold, dict(res=res, info=info, seconds=round(time.time() - t0, 1))


def report(allr, names):
    from scipy.stats import t as student
    for part, what in (("dir", "AUC h0..h2"), ("var", "h1 CRPSS")):
        keys = list(allr[names[0]]["res"][part])
        T = {k: np.array([np.mean(allr[f]["res"][part][k]) if part == "dir" else allr[f]["res"][part][k][1] for f in names]) for k in keys}
        if not T:
            continue
        print(f"\n{part}: mean over {len(names)} folds ({what}): " + "  ".join(f"{k} {v.mean():.4f}" for k, v in T.items()))
        for ref in ("net", "har_cal", "logit"):
            for k in keys if ref in T and len(names) > 2 else []:
                if k != ref:
                    d = T[k] - T[ref]
                    hw = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / math.sqrt(len(d))
                    print(f"    {k:15s} - {ref:8s} {d.mean():+.4f} [{d.mean() - hw:+.4f}, {d.mean() + hw:+.4f}]  > 0 on {(d > 0).sum()}/{len(d)}")


def main(csv, out, tag, dir_arms, var_arms, seeds="0", procs="6", folds="all"):
    t0 = time.time()
    F = json.load(open(HERE / "folds.json", encoding="utf-8"))[tag]
    names = list(F) if folds == "all" else folds.split(",")
    cached_bank(csv)
    split = lambda s: [a for a in s.split(",") if a and a != "-"]  # noqa: E731
    jobs = [(csv, tag, f, F[f], split(dir_arms), split(var_arms), [int(s) for s in seeds.split(",")]) for f in names]
    allr = {}
    with ProcessPoolExecutor(int(procs)) as ex:
        for f, r in ex.map(run_fold, jobs):
            allr[f] = r
            print(f"{tag}{f} ({r['seconds']:.0f} s): AUC " + " ".join(f"{k} {np.mean(v):.4f}" for k, v in r["res"]["dir"].items())
                  + " | CRPSS h1 " + " ".join(f"{k} {v[1]:.4f}" for k, v in r["res"]["var"].items()), flush=True)
    json.dump(allr, open(out, "w", encoding="utf-8"), indent=1)
    report(allr, names)
    print(f"total {time.time() - t0:.0f} s")


if __name__ == "__main__":
    main(*sys.argv[1:])
