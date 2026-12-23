"""learned_periods_s1: see SPEC.md. python run.py <processes> [quarters, e.g. 2019Q1,2019Q2] -> out/<quarter>.json
The filter bank (seriesnet_s1/bank.py) is computed once on the whole history and stored at every 5th minute."""
import ctypes
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "2")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "deep_history_s1"), str(HERE.parent / "seriesnet_s1")]
from bank import CHANNELS, build, grid  # noqa: E402
from seriesnet import CLIP, DIR_CH, DIR_INIT, VAR_INIT, DirNet, Rows, VarNet, dir_targets, fit  # noqa: E402

DEEP, BANK = Path("D:/Разобрать/nt/nt_hyp_data/deep/bitstamp"), Path("D:/Разобрать/nt/nt_hyp_data/bank/bitstamp_5min")
H, STEP, DRAWS, L2 = 3, 5, 200, 1e-3                       # the first three horizons of fut / futrv: 10, 15, 20 minutes
QUARTERS = [str(q) for q in pd.period_range("2019Q1", "2025Q2", freq="Q")]


def make_bank():
    if (BANK / "done").exists():
        return
    import prep
    BANK.mkdir(parents=True, exist_ok=True)
    df, _ = prep.load("bitstamp")
    assert np.array_equal(df["m"].to_numpy(), np.load(DEEP / "minute.npy"))
    for ch in CHANNELS:
        np.save(BANK / f"{ch}.npy", build(df, grid(), (ch,))[ch][::STEP])
    (BANK / "done").write_text("ok")


def newton_logit(X, y, m, l2=L2):
    """[D + 1, H] weights of the logistic regressions of ``y`` on the rows with ``m``: the network's own loss, solved to the optimum."""
    out = np.zeros((X.shape[1] + 1, y.shape[1]))
    for j in range(y.shape[1]):
        k = m[:, j] > 0
        A, t = np.column_stack([X[k], np.ones(k.sum())]).astype(np.float64), y[k, j].astype(np.float64)
        pen, w = np.full(A.shape[1], 2 * l2), np.zeros(A.shape[1])
        pen[-1] = 0.0
        w[-1] = math.log(t.mean() / (1 - t.mean()))
        for _ in range(12):
            p = 1 / (1 + np.exp(-(A @ w)))
            d = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / len(t) + np.diag(pen + 1e-12), A.T @ (p - t) / len(t) + pen * w)
            w -= d
            if np.abs(d).max() < 1e-7:
                break
        out[:, j] = w
    return out


def newton_qlike(X, t, l2=1e-5):
    """[D + 1, H] weights of ln variance by QLIKE, mean of z + t exp(-z): convex in the weights; steps are halved until the loss falls."""
    A = np.column_stack([X, np.ones(len(X))]).astype(np.float64)
    n, k = A.shape
    pen, out = np.full(k, 2 * l2), np.zeros((k, t.shape[1]))
    pen[-1] = 0.0
    G = A.T @ A / n + 1e-9 * np.eye(k)
    for j in range(t.shape[1]):
        y = t[:, j].astype(np.float64)

        def at(w, z):
            e = y * np.exp(-np.clip(z, -30, 30))  # noqa: B023
            return e, float(np.mean(z + e)) + 0.5 * float(np.sum(pen * w * w))

        w = np.linalg.solve(G, A.T @ np.log(y + 1e-2 * y.mean()) / n)
        z = A @ w
        e, cur = at(w, z)
        for _ in range(30):
            d = np.linalg.solve((A * e[:, None]).T @ A / n + np.diag(pen + 1e-9), A.T @ (1 - e) / n + pen * w)
            dz, s = A @ d, 1.0
            while True:
                w1, z1 = w - s * d, z - s * dz
                e1, new = at(w1, z1)
                if new <= cur or s < 1e-4:
                    break
                s *= 0.5
            if cur - new < 1e-10:
                break
            w, z, e, cur = w1, z1, e1, new
        out[:, j] = w
    return out


def draw(r, init):
    return {k: np.sort(np.exp(r.uniform(math.log(4), math.log(1440), len(v)))).tolist() for k, v in init.items()}


class Fixed:
    """The final model of a period set: the network's own indicators at these periods, and a regression solved to the optimum."""

    def __init__(self, kind, init, R, T, extra=None):
        self.kind = kind
        self.net = (DirNet if kind == "dir" else VarNet)(H, learn_periods=False, init=init, **(dict(products=0) if kind == "dir" else {}))
        x = self.net.raw(R["tr"]).astype(np.float64)
        self.mu, self.sd = x.mean(0), x.std(0) + 1e-6
        X = self.x(x, None if extra is None else extra["tr"])
        self.w = newton_logit(X, *T["tr"]) if kind == "dir" else newton_qlike(X, T["tr"])
        self.train = self.loss(X, T["tr"])

    def x(self, raw, extra):
        x = (raw - self.mu) / self.sd
        return np.clip(x, -CLIP, CLIP) if self.kind == "dir" else np.column_stack([x, extra])

    def loss(self, X, T):
        z = X @ self.w[:-1] + self.w[-1]
        if self.kind == "dir":
            return float(np.mean([np.sum((np.logaddexp(0, z[:, j]) - T[0][:, j] * z[:, j]) * T[1][:, j]) / T[1][:, j].sum() for j in range(H)]))
        return float(np.mean(z + T * np.exp(-np.clip(z, -30, 30))))

    def z(self, R, extra=None):
        return self.x(self.net.raw(R).astype(np.float64), extra) @ self.w[:-1] + self.w[-1]

    def val(self, R, T, extra=None):
        return self.loss(self.x(self.net.raw(R["va"]).astype(np.float64), None if extra is None else extra["va"]), T["va"])


def quarter(q):
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    from run_s1 import auc, crps, fit_k
    t0 = time.time()
    minute, ok = np.load(DEEP / "minute.npy", mmap_mode="r")[::STEP], np.load(DEEP / "ok.npy", mmap_mode="r")[::STEP] > 0
    p = pd.Period(q, "Q")
    a, b = (int(x.value // 60_000_000_000) for x in (p.start_time, (p + 1).start_time))
    D = 1440
    span = dict(te=(a, b), va=(a - 31 * D, a - D), tr=(a - 397 * D, a - 32 * D))
    at = {k: np.flatnonzero(ok & (minute >= s) & (minute < e)) for k, (s, e) in span.items()}
    if len(at["tr"]) < 0.8 * 365 * D / STEP:
        return q, None
    get = lambda f, c=slice(0, H): {k: np.asarray(np.load(DEEP / f"{f}.npy", mmap_mode="r")[i * STEP][:, c], np.float64) for k, i in at.items()}  # noqa: E731
    fut, frv, clock = get("fut"), get("futrv"), get("clock", slice(None))
    bank = {c: np.load(BANK / f"{c}.npy", mmap_mode="r") for c in CHANNELS}
    r, out = np.random.default_rng(int(q[:4]) * 10 + int(q[-1])), dict(rows={k: len(v) for k, v in at.items()})
    for kind, init, ch in (("dir", DIR_INIT, DIR_CH), ("var", VAR_INIT, VarNet.channels)):
        R = {k: Rows(bank, i, grid(), ch) for k, i in at.items()}
        ex = None if kind == "dir" else clock
        T = {k: dir_targets(fut[k]) if kind == "dir" else np.maximum(frv[k], 1e-12) * 1e6 for k in at}

        def learn(start):
            t = time.time()
            net = DirNet(H, products=0, init=start) if kind == "dir" else VarNet(H, init=start, n_extra=clock["tr"].shape[1])  # noqa: B023
            Tn = T if kind == "dir" else {k: (T[k].astype(np.float32), clock[k].astype(np.float32)) for k in at}  # noqa: B023
            if kind == "var":  # noqa: B023
                net.p["b"][:] = np.log(T["tr"].mean(0))  # noqa: B023
            rec = fit(net, R["tr"], Tn["tr"], R["va"], Tn["va"], **({} if kind == "dir" else dict(lr=0.02, lr_theta=0.02, l2=1e-5)))  # noqa: B023
            z = net.out(R["te"]) if kind == "dir" else net.out(R["te"], Tn["te"][1])  # noqa: B023
            return {k: np.exp(net.p["th_" + k]).astype(float).tolist() for k in start}, dict(epoch=rec["best_epoch"], epochs=rec["epochs"], sec=time.time() - t), z

        def score(z, zv):
            if kind == "dir":  # noqa: B023
                return [auc(fut["te"][:, j], z[:, j]) for j in range(H)]
            res = []
            for j in range(H):
                y, s, sv = fut["te"][:, j], np.exp(z[:, j] / 2) * 1e-3, np.exp(zv[:, j] / 2) * 1e-3
                tr = fut["tr"][:, j]
                res.append(1 - float(np.mean(crps(y, fit_k(fut["va"][:, j], sv) * s))) / float(np.mean(crps(y - tr.mean(), np.full(len(y), tr.std())))))
            return res

        sets, info = dict(textbook=init), {}
        t1 = time.time()
        cand = []
        for i in range(DRAWS + 1):
            s = init if i == 0 else draw(r, init)
            m = Fixed(kind, s, R, T, ex)
            cand.append((s, m.train, m.val(R, T, ex)))
        info["search_sec"] = time.time() - t1
        sets["search"] = min(cand, key=lambda c: c[2])[0]
        sets["search_train"] = min(cand, key=lambda c: c[1])[0]
        sets["start"] = cand[1][0]
        for name, start in (("learned", init), ("learned_start", cand[1][0])):
            sets[name], info[name], z = learn(start)
            if kind == "dir":
                info[name]["as_network"] = score(z, None)
        res = {}
        for name, s in sets.items():
            m = Fixed(kind, s, R, T, ex)
            e = (lambda k: None) if ex is None else (lambda k: ex[k])  # noqa: B023
            res[name] = dict(score=score(m.z(R["te"], e("te")), m.z(R["va"], e("va"))), train=m.train, val=m.val(R, T, ex), periods=s)
        out[kind] = dict(sets=res, info=info, draws=[(round(c[1], 7), round(c[2], 7)) for c in cand])
        R = None
    out["sec"] = time.time() - t0
    json.dump(out, open(HERE / f"out/{q}.json", "w"))
    return q, out


if __name__ == "__main__":
    make_bank()
    Q = sys.argv[2].split(",") if len(sys.argv) > 2 else [q for q in QUARTERS if not (HERE / f"out/{q}.json").exists()]
    t0 = time.time()
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for q, o in ex.map(quarter, Q):
            if o is None:
                print(q, "too little data", flush=True)
                continue
            f = lambda kind, n, j: np.mean(o[kind]["sets"][n]["score"][j])  # noqa: E731,B023
            print(f"{q} {time.time() - t0:5.0f} s  AUC " + " ".join(f"{n} {f('dir', n, slice(None)):.4f}" for n in o["dir"]["sets"]) + "  CRPSS " + " ".join(f"{n} {f('var', n, 1):.4f}" for n in o["var"]["sets"]), flush=True)
