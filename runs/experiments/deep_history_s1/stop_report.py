"""deep_history_s1: tests S1-S3 of the follow-up (SPEC.md): the direction networks again, stopped by the loss with one free scale per horizon.
python stop_report.py [processes] -> prints, out/stop.json. Written 2026-12-23 04:59, before the follow-up's first job."""
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from score import H, Truth, auc
from walk_report import DB, YEARS, boot

HERE = Path(__file__).resolve().parent
RUNS = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs")
ARMS = {"lin old": ("walk", "dir_lin"), "lin new": ("stop", "dirS_lin")}
ARMS.update({f"sym {w} s{s}": (d, f"{t}_sym_s{s}") for w, d, t in (("old", "walk", "dir"), ("new", "stop", "dirS")) for s in (0, 1)})


def one(y):
    """Monthly AUC (mean of 10, 15, 20 minutes; 1 hour; 4 hours) of every arm that has finished this year."""
    T, rows = Truth("bitstamp"), []
    for arm, (d, k) in ARMS.items():
        f = RUNS / d / f"{y}_{k}__{y}.npz"
        if not f.exists():
            continue
        with np.load(f) as q:
            mi, z = q["minute"], q["z"]
        Y = np.asarray(T.fut[mi - T.minute[0]])
        month = pd.to_datetime(mi * 60, unit="s").strftime("%Y-%m").to_numpy()
        for g in np.unique(month):
            w = month == g
            a = [auc(Y[w & m, i] > 0, z[w & m, i]) for i in range(len(H)) for m in [np.abs(Y[:, i]) > DB]]
            rows.append(dict(arm=arm, month=g, m15=float(np.mean(a[:3])), m60=a[3], m240=a[4]))
    return rows


def main():
    with ProcessPoolExecutor(int(sys.argv[1]) if len(sys.argv) > 1 else 3) as ex:
        df = pd.DataFrame([r for R in ex.map(one, YEARS) for r in R])
    out = dict(steps={}, level={}, by_year={}, tests={}, side={})
    for d in ("walk", "stop"):
        for ln in open(RUNS / d / "done.jsonl", encoding="utf-8"):
            r = json.loads(ln)
            if r["tower"] == "dir" and r["arm"] in ("lin", "sym") and not any(q in r["key"] for q in ("sym365", "sym90", "_s2")):
                out["steps"][r["key"]] = [r["best_step"], r["steps"], r["first_val"], r["best_val"]]
    for k, v in out["steps"].items():
        print(f"  {k:22s} best step {v[0]:4d} of {v[1]:4d}   validation loss {v[2]:.5f} -> {v[3]:.5f}")
    P = {}
    for col in ("m15", "m60", "m240"):
        p = df.pivot(index="month", columns="arm", values=col)
        for w in ("old", "new"):
            s = [c for c in (f"sym {w} s0", f"sym {w} s1") if c in p]
            if s:
                p[f"sym {w}"] = p[s].mean(axis=1, skipna=False) if len(s) > 1 else p[s[0]]
        P[col] = p
    p = P["m15"]
    out["level"] = {a: dict(all=float(p[a].mean()), since2023=float(p[a][p.index >= "2023"].mean()), months=int(p[a].notna().sum())) for a in p}
    yr = p.groupby(p.index.str[:4]).mean()
    out["by_year"] = {a: {k: float(v) for k, v in yr[a].items() if v == v} for a in yr}
    print("\nAUC, mean of 10, 15, 20 minutes\n" + yr.round(4).to_string())
    print("  all months: " + "  ".join(f"{a} {v['all']:.4f}" for a, v in out["level"].items()))

    def test(name, a, b, col="m15", since="2020", until="2026", effect=0.0, store="tests"):
        q = (P[col][a] - P[col][b])[lambda s: (s.index >= since) & (s.index < until)].dropna()
        if len(q) < 6:
            return
        m, lo, hi, up, n = boot(q)
        g = q.groupby(q.index.str[:4]).mean()
        r = out[store][name] = dict(what=f"{a} - {b}, {col}, {since} to {q.index[-1]}", diff=m, lo=lo, hi=hi, months_up=up, n=n, years_up=f"{int((g > 0).sum())}/{len(g)}", effect=effect, passes=bool(m >= effect and lo > 0))
        print(f"  {name:22s} {r['what']:44s} {m:+.4f} [{lo:+.4f}, {hi:+.4f}]  months up {up:.0%} of {n}, years up {r['years_up']}  {'PASS' if r['passes'] else ''}")

    print("\ntests of the follow-up")
    test("S1", "sym new", "lin new", effect=0.005)
    test("S2", "sym new", "lin new", since="2023", effect=0.005)
    test("S3", "sym new", "sym old")
    print("beside them")
    test("S3 since 2023", "sym new", "sym old", since="2023", store="side")
    test("lin new - old", "lin new", "lin old", store="side")
    test("S1 without 2025", "sym new", "lin new", until="2025", effect=0.005, store="side")
    test("walk W1, two seeds", "sym old", "lin old", effect=0.005, store="side")
    test("W1 without 2025", "sym old", "lin old", until="2025", effect=0.005, store="side")
    test("1 hour", "sym new", "lin new", "m60", store="side")
    test("4 hours", "sym new", "lin new", "m240", store="side")
    test("4 hours since 2023", "sym new", "lin new", "m240", since="2023", store="side")

    if any(k.startswith("pre_dirS") for k in out["steps"]):
        import transfer_report as TR
        TR.RUN = RUNS / "stop"
        TR.done = {json.loads(ln)["key"] for ln in open(TR.RUN / "done.jsonl", encoding="utf-8")}
        ind = json.load(open(HERE.parent / "ind_skip_s2/out/stage1.json", encoding="utf-8"))    # the 19 indicators, a logistic on the block's own 30 days
        B = {}
        for t in "AB":
            for f in TR.F[t]:
                tag, old = f"{t}{f}", TR.OLD[t][f]["res"]["dir"]
                B[tag] = dict(net=float(np.mean(old["net"])), logit=float(np.mean(old["logit"])), ind19=float(np.mean(ind[tag]["indicators 19"])))
                for a, keys in (("pre lin", ["pre_dirS_lin"]), ("pre sym", ["pre_dirS_net_s0", "pre_dirS_net_s1"])):
                    r = TR.direction(keys, tag)
                    if r:
                        B[tag][a] = float(np.mean(r["auc"]))
        b = pd.DataFrame(B).T
        out["binance"] = dict(blocks=B, level={k: float(v) for k, v in b.mean().items()}, tests={})
        print("\nBinance, 14 blocks, no tuning: " + "  ".join(f"{k} {v:.4f}" for k, v in b.mean().items()))
        for a, c, e in (("pre sym", "net", 0.010), ("pre sym", "pre lin", 0.005), ("pre sym", "logit", 0.0), ("pre sym", "ind19", 0.0), ("pre lin", "net", 0.0), ("pre lin", "ind19", 0.0)):
            if a in b and c in b:
                r = out["binance"]["tests"][f"{a} - {c}"] = TR.paired((b[a] - b[c]).to_numpy(), e)
                print(f"  {a} - {c}: {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}], up in {r['up']} of {r['n']}")
    json.dump(out, open(HERE / "out/stop.json", "w"), indent=1)


if __name__ == "__main__":
    main()
