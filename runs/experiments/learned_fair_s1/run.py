"""learned_fair_s1: see SPEC.md. python run.py <processes> [quarters] -> out/<quarter>.json"""
import ctypes
import json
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
OLD = HERE.parent / "learned_periods_s1"
sys.path[:0] = [str(HERE.parent / "deep_history_s1"), str(HERE.parent / "seriesnet_s1"), str(OLD)]
from bank import CHANNELS, grid  # noqa: E402
from seriesnet import DIR_CH, DIR_INIT, Adam, DirNet, Rows, dir_targets  # noqa: E402

DEEP, BANK = Path("D:/Разобрать/nt/nt_hyp_data/deep/bitstamp"), Path("D:/Разобрать/nt/nt_hyp_data/bank/bitstamp_5min")
H, STEP, STARTS, EPOCHS = 3, 5, 9, 40


def load_old():
    """learned_periods_s1/run.py under another name (both files are called run.py)."""
    import importlib.util
    s = importlib.util.spec_from_file_location("lp_run", OLD / "run.py")
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def descend(net, Rtr, Ttr, Rva, Tva, lr=0.01, lr_theta=0.03, batch=2048, l2=1e-3, seed=0):
    """seriesnet.fit without its early stop: the periods at the best validation epoch and at the last, and both loss curves."""
    opt, r = Adam(net.p, {k: (lr_theta if k.startswith("th_") else lr) for k in net.p}), np.random.default_rng(seed + 7)
    net.restandardise(Rtr)
    periods = lambda: {k[3:]: np.exp(x).astype(float).tolist() for k, x in net.p.items() if k.startswith("th_")}  # noqa: E731
    va, tr, best = [net.val_loss(Rva, Tva)], [net.val_loss(Rtr, Ttr)], periods()
    for _ in range(EPOCHS):
        perm = r.permutation(Rtr.n)
        for i in range(0, Rtr.n - batch + 1, batch):
            _, g = net.loss_grad(Rtr, perm[i:i + batch], Ttr, l2)
            opt.step(g)
            for k in net.p:
                if k.startswith("th_"):
                    np.clip(net.p[k], net.lo, net.hi, out=net.p[k])
        net.restandardise(Rtr)
        v = net.val_loss(Rva, Tva)
        if v < min(va) - 1e-7:
            best = periods()
        va.append(v)
        tr.append(net.val_loss(Rtr, Ttr))
    return best, periods(), [round(float(x), 7) for x in va], [round(float(x), 7) for x in tr]


def quarter(q):
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    from run_s1 import auc
    LP = load_old()
    t0, D = time.time(), 1440
    minute, ok = np.load(DEEP / "minute.npy", mmap_mode="r")[::STEP], np.load(DEEP / "ok.npy", mmap_mode="r")[::STEP] > 0
    p = pd.Period(q, "Q")
    a, b = (int(x.value // 60_000_000_000) for x in (p.start_time, (p + 1).start_time))
    span = dict(te=(a, b), va=(a - 31 * D, a - D), tr=(a - 397 * D, a - 32 * D))
    at = {k: np.flatnonzero(ok & (minute >= s) & (minute < e)) for k, (s, e) in span.items()}
    fut = {k: np.asarray(np.load(DEEP / "fut.npy", mmap_mode="r")[i * STEP][:, :H], np.float64) for k, i in at.items()}
    bank = {c: np.load(BANK / f"{c}.npy", mmap_mode="r") for c in CHANNELS}
    R = {k: Rows(bank, i, grid(), DIR_CH) for k, i in at.items()}
    T = {k: dir_targets(fut[k]) for k in at}
    old = json.load(open(OLD / f"out/{q}.json"))["dir"]["sets"]
    r = np.random.default_rng(int(q[:4]) * 10 + int(q[-1]))
    draws = [LP.draw(r, DIR_INIT) for _ in range(STARTS)]                                   # the same first random sets as in the first study
    assert np.allclose(draws[0]["rsi"], old["start"]["periods"]["rsi"]), "other draws than in the first study"

    def final(s):
        m = LP.Fixed("dir", s, R, T)
        z = m.z(R["te"])
        return dict(auc=[auc(fut["te"][:, j], z[:, j]) for j in range(H)], train=m.train, val=m.val(R, T), periods=s)

    runs = []
    for name, s in [("textbook", DIR_INIT)] + [(f"random {i}", d) for i, d in enumerate(draws)] + [("search", old["search"]["periods"])]:
        t = time.time()
        best, last, va, tr = descend(DirNet(H, products=0, init=s), R["tr"], T["tr"], R["va"], T["va"])
        runs.append(dict(start=name, best=final(best), last=final(last), val_curve=va, train_curve=tr, sec=round(time.time() - t, 1)))
    ten, S = runs[:-1], {k: final(old[k]["periods"]) for k in ("textbook", "search", "search_train")}
    off = max(abs(x - y) for k, v in S.items() for x, y in zip(v["auc"], old[k]["score"]))
    S.update(multi=min((x["best"] for x in ten), key=lambda v: v["val"]), polish=runs[-1]["best"], multi_train=min((x["last"] for x in ten), key=lambda v: v["train"]), long=runs[0]["last"])
    json.dump(dict(sets=S, runs=runs, off=off, sec=round(time.time() - t0, 1)), open(HERE / f"out/{q}.json", "w"))
    return q, S, off, time.time() - t0


if __name__ == "__main__":
    LP0 = load_old()
    Q = sys.argv[2].split(",") if len(sys.argv) > 2 else [q for q in LP0.QUARTERS if not (HERE / f"out/{q}.json").exists()]
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        for q, _, off, sec in ex.map(quarter, Q):
            print(f"{q} {sec:5.0f} s  stored scores reproduced to {off:.1e}", flush=True)
