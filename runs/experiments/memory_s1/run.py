"""memory_s1: the direction from inputs that look back 60 minutes or longer. python run.py -> out/blocks.json; python run.py report -> out/report.{json,txt}. Rules: SPEC.md."""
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
EXP, OOS, LAY, TRAIN, H, WARM = HERE.parent, 14851, 103437, 43200, (10, 15, 20), 8000
PRICES, LONG, KEEP = "D:/Разобрать/nt/nt_hyp_data/luck/prices.npz", (120, 240, 480, 1440), {}
ARMS = ("R8", "R12", "W", "M", "D", "T", "L240", "L1440", "W4")
RULES = (("H1", "M", "W"), ("H2", "L240", "M"), ("H3", "R12", "R8"))


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def periods(F, top):
    a, b = F.ladder(top, 4), F.ladder(top, 3, 8.0)
    r = {60: ([4.0, 15.0], [30.0, 60.0]), 240: ([15.0, 60.0], [60.0, 240.0]), 1440: ([60.0, 240.0], [240.0, 1440.0])}[top]
    return dict(rsi=a, dist=a, boll=b, flow=b, stoch=b, va=r[0], vb=r[1])


TEXT = dict(rsi=[7, 14, 28, 55], dist=[7, 14, 28, 55], boll=[10, 20, 40], flow=[14, 28, 60], stoch=[14, 28, 60])


def past(o, h, lo, c, v, P):
    """The same 19 formulas as ind_skip_s2/features.py, with averages over the whole past."""
    d = np.diff(c, prepend=c[0])
    f = lambda x, p: pd.Series(x).ewm(span=p, adjust=True).mean().to_numpy()  # noqa: E731
    col, e = [], 1e-12
    for p in P["rsi"]:
        u, n = f(np.maximum(d, 0), p), f(np.maximum(-d, 0), p)
        col.append((u - n) / (u + n + e))
    for p in P["dist"]:
        col.append((c - f(c, p)) / np.sqrt(f(d * d, p) * p + e))
    for p in P["boll"]:
        ref = c.mean()
        m = f(c - ref, p)
        col.append((c - ref - m) / (np.sqrt(np.maximum(f((c - ref) ** 2, p) - m * m, 0.0)) + 1e-7))
    for p in P["flow"]:
        col.append(f(np.sign(d) * v, p) / (f(v, p) + 1e-6))
    for p in P["stoch"]:
        k = max(int(round(p)), 2)
        hh, ll = pd.Series(h).rolling(k, min_periods=1).max().to_numpy(), pd.Series(lo).rolling(k, min_periods=1).min().to_numpy()
        col.append((c - ll) / np.where(hh > ll, hh - ll, 1.0) - 0.5)
    for a, b in zip(P["va"], P["vb"]):
        col.append(np.log(f(d * d, a) + e) - np.log(f(d * d, b) + e))
    return np.column_stack(col)


def setup():
    if not KEEP:
        k = ctypes.windll.kernel32
        k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
        k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_void_p(0xFFFF0000))
        KEEP["F"], KEEP["r"] = module(EXP / "ind_skip_s2/features.py", "features"), module(EXP / "other_years_s3/report.py", "other_years_report")
        with np.load(PRICES) as z:
            KEEP["p"] = {q: z[q] for q in z.files}
    return KEEP["F"], KEEP["r"], KEEP["p"]


def inputs(F, o, h, lo, c, v):
    back = np.column_stack([c - np.concatenate([np.full(k, c[0]), c[:-k]]) for k in LONG])
    R, W = F.trailing(c), F.indicators(o, h, lo, c, v)
    keep = dict(F.P)
    F.P.update(TEXT)
    T = F.indicators(o, h, lo, c, v)
    F.P.clear()
    F.P.update(keep)
    return dict(R8=R, R12=np.hstack([R, back]), W=W, M=past(o, h, lo, c, v, periods(F, 60)), D=past(o, h, lo, c, v, dict(TEXT, va=[15, 60], vb=[240, 1440])), T=T,
                L240=past(o, h, lo, c, v, periods(F, 240)), L1440=past(o, h, lo, c, v, periods(F, 1440)), W4=np.hstack([W, back]))


def newton(A, y, l2, th):
    n = len(y)
    pen = np.full(A.shape[1], 2.0 * l2)
    pen[-1] = 0.0
    for _ in range(25):
        p = 1.0 / (1.0 + np.exp(-(A @ th)))
        s = np.linalg.solve((A * (p * (1 - p))[:, None]).T @ A / n + np.diag(pen + 1e-12), A.T @ (p - y) / n + pen * th)
        th = th - s
        if np.abs(s).max() < 1e-8:
            return th
    raise RuntimeError("no convergence")


def one(a):
    F, r, p = setup()
    m, key, s = a
    w = min(WARM, s - LAY)
    q = [p[f"{m}_{k}"][s - LAY - w: s + OOS + 60] for k in ("open", "high", "low", "close", "volume")]
    c, tr, te = q[3], np.arange(max(w, 60), w + TRAIN), np.arange(w + LAY, w + LAY + OOS)
    out = dict(market=m, block=key, warm=w)
    for arm, x in inputs(F, *q).items():
        mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
        A, B, th = np.column_stack([(x[tr] - mu) / sd, np.ones(len(tr))]), (x[te] - mu) / sd, None
        got = [[], []]
        for h in H:
            v = c[tr + h] / c[tr] - 1
            g = np.abs(v) > 5e-4
            y = (v[g] > 0).astype(float)
            th = newton(A[g], y, 1e-4, np.r_[np.zeros(A.shape[1] - 1), np.log(y.mean() / (1 - y.mean()))] if th is None else th)
            z = B @ th[:-1]
            for t in (0, 1):
                got[t].append(r.auc(c[te + t + h] / c[te + t] - 1, z))
        out[arm] = got
    return out


def main():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    J = [("bin", k, s) for k, s in r.C.blocks()[0]] + [("bit", k, s0 + k * OOS) for k in range(261)]
    t = time.time()
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(one, J, chunksize=2))
    json.dump(R, open(HERE / "out/blocks.json", "w", encoding="utf-8"), indent=0)
    print(f"{len(R)} blocks, {time.time() - t:.0f} s")


def boot(q, level, run=12, n=20000):
    g = np.random.default_rng(0)
    m = len(q)
    s = g.integers(0, m - run + 1, (n, -(-m // run)))
    d = q[(s[:, :, None] + np.arange(run)).reshape(n, -1)[:, :m]].mean(1)
    lo, hi = np.percentile(d, [50 - 50 * level, 50 + 50 * level])
    return dict(mean=float(q.mean()), lo=float(lo), hi=float(hi), up=int((q > 0).sum()), n=m)


def report():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    R = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))
    bit, bi = [q for q in R if q["market"] == "bit"], [q for q in R if q["market"] == "bin"]
    old = {q["block"]: q for q in json.load(open(EXP / "ind_skip_s2/out/later.json", encoding="utf-8")) if q["market"] == "bit"}
    S = {"since 2021": bit[101:], "all 261": bit, "since 2023-06": bit[187:], "23 Binance": bi, "nine Binance": [q for q in bi if q["block"][0] == "G"]}
    val = lambda Q, k, t: np.array([np.mean(q[k][t]) for q in Q])  # noqa: E731
    gap = [max(abs(np.mean(q[a][t]) - old[q["block"]][f"{b}, learned on today, scored on {n}"]) for q in bit) for a, b in (("R8", "start"), ("W", "indicators")) for t, n in ((0, "today"), (1, "later"))]
    L, J = [f"R8 and W against ind_skip_s2/out/later.json on 261 blocks, largest difference {max(gap):.1e}", ""], dict(rules={}, table={}, levels={})
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    for name, a, b in RULES:
        d = [boot(val(S["since 2021"], a, t) - val(S["since 2021"], b, t), 1 - .05 / 3) for t in (0, 1)]
        ok = all(q["lo"] > 0 for q in d)
        J["rules"][name] = dict(a=a, b=b, today=d[0], later=d[1], holds=ok, matters=d[0]["mean"] >= .005)
        L.append(f"{name} {a} - {b}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if ok else 'does not hold'}, {'matters' if d[0]['mean'] >= .005 else 'below +0.005'}")
    L.append("")
    for k in ARMS:
        J["levels"][k] = {w: [float(val(Q, k, t).mean()) for t in (0, 1)] for w, Q in S.items()}
        L.append(f"AUC {k:6}" + "".join(f"  {w}: {x[0]:.4f} / {x[1]:.4f}" for w, x in J["levels"][k].items()))
    L.append("\n95% intervals; first today's move, then the later one")
    for a, b in (("M", "W"), ("T", "W"), ("D", "T"), ("D", "M"), ("D", "W"), ("L240", "M"), ("L1440", "M"), ("L240", "W"), ("R12", "R8"), ("W4", "W"), ("W", "R8"), ("M", "R8"), ("D", "R8"), ("L240", "R8"), ("L1440", "R8"), ("W4", "R8")):
        for w, Q in S.items():
            d = [(r.ci(x) if "Binance" in w else boot(x, .95)) for x in (val(Q, a, t) - val(Q, b, t) for t in (0, 1))]
            J["table"][f"{a} - {b}, {w}"] = d
            L.append(f"{a:>6} - {b:4} {w:14} {f(d[0])};  later {f(d[1])}")
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    report() if "report" in sys.argv else main()
