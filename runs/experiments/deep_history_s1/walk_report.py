"""deep_history_s1: the walk-forward tests of SPEC.md. python walk_report.py -> out/walk.json (years without their jobs are skipped)"""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

from score import H, Truth, auc, crps

HERE = Path(__file__).resolve().parent
RUN = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs/walk")
YEARS, DB = range(2020, 2026), 5e-4
DIR = {"lin": ["lin"], "wide": ["wide"], "sym": ["sym_s0", "sym_s1", "sym_s2"], "sym365": ["sym365_s0"], "sym90": ["sym90_s0"], "mix": ["mix_s0"]}
VAR = {"lin": ["lin"], "wide": ["wide"], "mix": ["mix_s0", "mix_s1", "mix_s2"], "mix365": ["mix365_s0"], "mix90": ["mix90_s0"]}


def read(y, tower, a, test):
    f = RUN / f"{y}_{tower}_{a}__{test}.npz"
    if not f.exists():
        return None
    with np.load(f) as q:
        return q["minute"], q["z"]


def tails(z, y, thr, h, step=5):
    """Gross bps of the trades with |z| over ``thr``, one at a time (a new one starts after the last has ended)."""
    out, last = [], -10**9
    for i in np.flatnonzero(np.abs(z) > thr):
        if i * step >= last + h:
            out.append(np.sign(z[i]) * y[i] * 1e4)
            last = i * step
    return out


def one(y):
    T = Truth("bitstamp")
    rows, tail = [], []
    truth = lambda mi: np.asarray(T.fut[mi - T.minute[0]])  # noqa: E731
    for tower, arms in (("dir", DIR), ("var", VAR)):
        for arm, keys in arms.items():
            P = [(read(y, tower, k, str(y)), read(y, tower, k, f"val{y}")) for k in keys]
            P = [p for p in P if p[0] is not None and p[1] is not None]
            if not P:
                continue
            mi, vi = P[0][0][0], P[0][1][0]
            Y, V = truth(mi), truth(vi)
            month = pd.to_datetime(mi * 60, unit="s").strftime("%Y-%m").to_numpy()
            Z = [p[0][1] for p in P] + ([np.mean([p[0][1] for p in P], axis=0)] if len(P) > 1 else [])
            ZV = [p[1][1] for p in P] + ([np.mean([p[1][1] for p in P], axis=0)] if len(P) > 1 else [])
            for s, (z, zv) in enumerate(zip(Z, ZV)):
                seed = "ens" if len(P) > 1 and s == len(P) else s
                if tower == "var":
                    sd, sv = np.sqrt(np.exp(z) * 1e-6 * H), np.sqrt(np.exp(zv) * 1e-6 * H)
                    k = [np.exp(minimize_scalar(lambda u, i=i: float(np.mean(crps(V[:, i], np.exp(u) * sv[:, i]))), bounds=(-2, 2), method="bounded").x) for i in range(len(H))]
                    c = np.column_stack([crps(Y[:, i], k[i] * sd[:, i]) for i in range(len(H))])
                    for g in np.unique(month):
                        w = month == g
                        c0 = [crps(Y[w, i], np.full(w.sum(), Y[w, i].std())).mean() for i in range(len(H))]
                        rows.append(dict(tower=tower, arm=arm, seed=seed, month=g, m15=1 - c[w, 1].mean() / c0[1], m60=1 - c[w, 3].mean() / c0[3], m240=1 - c[w, 4].mean() / c0[4]))
                    continue
                for g in np.unique(month):
                    w = month == g
                    a = [auc(Y[w & m, i] > 0, z[w & m, i]) for i in range(len(H)) for m in [np.abs(Y[:, i]) > DB]]
                    rows.append(dict(tower=tower, arm=arm, seed=seed, month=g, m15=float(np.mean(a[:3])), m60=a[3], m240=a[4]))
                if seed in ("ens", 0) and (seed == "ens" or len(P) == 1):
                    for i, h in enumerate(H):
                        for q in (0.99, 0.95):
                            thr = np.quantile(np.abs(zv[:, i]), q)
                            t = tails(z[:, i], Y[:, i], thr, h)
                            tail.append(dict(arm=arm, year=y, h=int(h), q=q, n=len(t), sum=float(np.sum(t)), sq=float(np.sum(np.square(t)))))
    return rows, tail


def boot(d, block=3, reps=10000):
    """Mean of the monthly differences and its 95% interval over blocks of ``block`` months (circular)."""
    d = np.asarray(d, float)
    n = len(d)
    r = np.random.default_rng(0)
    i = (r.integers(0, n, (reps, int(np.ceil(n / block))))[:, :, None] + np.arange(block)).reshape(reps, -1)[:, :n] % n
    b = d[i].mean(1)
    return float(d.mean()), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)), float((d > 0).mean()), n


if __name__ == "__main__":
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as ex:
        R = list(ex.map(one, YEARS))
    df, tl = pd.DataFrame([x for r in R for x in r[0]]), pd.DataFrame([x for r in R for x in r[1]])
    per = df[df.seed != "ens"].groupby(["tower", "arm", "month"])[["m15", "m60", "m240"]].mean().reset_index()
    ens = df[df.seed == "ens"].groupby(["tower", "arm", "month"])[["m15", "m60", "m240"]].mean().reset_index()
    out = dict(level={}, tests={}, side={}, by_year={}, tails=[])
    for tower in ("dir", "var"):
        p = per[per.tower == tower].pivot(index="month", columns="arm", values="m15")
        out["level"][tower] = {a: dict(all=float(p[a].mean()), since2023=float(p[a][p.index >= "2023"].mean()), months=int(p[a].notna().sum())) for a in p}
        g = p.groupby(p.index.str[:4]).mean()
        out["by_year"][tower] = {a: {k: float(v) for k, v in g[a].items() if v == v} for a in g}
        print(f"\n{tower}: " + "  ".join(f"{a} {v['all']:.4f} (since 2023 {v['since2023']:.4f})" for a, v in out["level"][tower].items()))
        print(g.round(4).to_string())

    def test(name, tower, a, b, col="m15", since="2020", effect=0.005, store="tests", src=per):
        q = src[(src.tower == tower) & (src.arm == a)].set_index("month")[col] - per[(per.tower == tower) & (per.arm == b)].set_index("month")[col]
        q = q[q.index >= since].dropna()
        if len(q) < 6:
            return
        m, lo, hi, up, n = boot(q)
        yr = q.groupby(q.index.str[:4]).mean()
        r = dict(what=f"{a} - {b}, {col}, since {since}", diff=m, lo=lo, hi=hi, months_up=up, n=n, years_up=f"{int((yr > 0).sum())}/{len(yr)}", effect=effect, passes=bool(m >= effect and lo > 0))
        out[store][name] = r
        print(f"  {name:12s} {r['what']:36s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  months up {up:.0%} of {n}, years up {r['years_up']}  {'PASS' if r['passes'] else ''}")

    print("\ntests of the SPEC")
    test("W1", "dir", "sym", "lin")
    test("W2", "dir", "sym", "lin", since="2023")
    test("W3", "var", "mix", "lin")
    test("W4", "var", "mix", "lin", since="2023")
    print("beside them")
    for t, a in (("dir", "sym"), ("var", "mix")):
        for c in ("m60", "m240"):
            test(f"{t} {c}", t, a, "lin", c, store="side")
            test(f"{t} {c} 23+", t, a, "lin", c, since="2023", store="side")
        test(f"{t} depth", t, a, "wide", store="side")
        test(f"{t} depth 23+", t, a, "wide", since="2023", store="side")
        test(f"{t} wide", t, "wide", "lin", store="side")
        test(f"{t} ens", t, a, "lin", store="side", src=ens)
        for d in (365, 90):
            test(f"{t} {d}d", t, a, f"{a}{d}", store="side")
            test(f"{t} {d}d 23+", t, a, f"{a}{d}", since="2023", store="side")
    test("dir mix", "dir", "mix", "lin", store="side")
    print("\nthe most confident bars, one trade at a time, gross bps per trade (threshold from the validation block)")
    for (a, h, q), g in tl.groupby(["arm", "h", "q"]):
        for lab, w in (("2020-22", g.year < 2023), ("2023-25", g.year >= 2023)):
            k = g[w]
            n = int(k.n.sum())
            if n > 1:
                m = k["sum"].sum() / n
                out["tails"].append(dict(arm=a, h=int(h), q=float(q), when=lab, n=n, gross=float(m), se=float(np.sqrt(max(k["sq"].sum() / n - m * m, 0) / n))))
    T = pd.DataFrame(out["tails"])
    if len(T):
        T["cell"] = T.apply(lambda r: f"{r.gross:+.1f}±{r.se:.1f} ({r.n})", axis=1)
        print(T[T.arm.isin(["lin", "sym", "mix"])].pivot_table(index=["arm", "h", "q"], columns="when", values="cell", aggfunc="first").to_string())
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(out, open(HERE / "out/walk.json", "w"), indent=1)
