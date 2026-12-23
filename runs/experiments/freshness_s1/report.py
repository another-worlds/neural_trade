"""freshness_s1: the tests of SPEC.md. python report.py -> out/report.json. Written before run.py's first score of a scored block."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
R = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))
N = json.load(open(HERE / "out/binance.json", encoding="utf-8"))
K = sorted(R)
val = lambda S, arm, m: np.array([(np.mean(S[k][arm][m]) if m != "size" else S[k][arm][m][1]) if arm in S[k] else np.nan for k in S])  # noqa: E731
ARMS = ["layout", "refit", "fresh", "gap_10", "gap_21", "gap_90", "gap_180", "gap_365", "long_90", "long_365"]
S = {k: R[k] for k in K}
year = np.array([k[:4] for k in K])


def boot(d, run=6, reps=10000):
    """Mean and its 95% interval over circular runs of ``run`` neighbouring blocks."""
    n, r = len(d), np.random.default_rng(0)
    i = ((r.integers(0, n, (reps, -(-n // run)))[:, :, None] + np.arange(run)).reshape(reps, -1)[:, :n]) % n
    m = d[i].mean(1)
    return float(d.mean()), float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


out = dict(blocks=len(K), first=K[0], last=K[-1], levels={}, tests={}, binance={})
for m in ("ind", "ret", "size"):
    out["levels"][m] = {a: dict(all=float(np.nanmean(val(S, a, m))), **{y: float(np.nanmean(val(S, a, m)[year == y])) for y in np.unique(year)}) for a in ARMS}
    print(f"\n{m}: " + "  ".join(f"{a} {v['all']:.4f}" for a, v in out["levels"][m].items()))
for m, eff in (("ind", .003), ("size", .003), ("ret", None)):
    for a, b in (("refit", "layout"), ("fresh", "layout"), ("refit", "fresh"), ("gap_10", "layout"), ("gap_21", "layout"), ("layout", "gap_90"), ("layout", "gap_365"), ("long_90", "layout"), ("long_365", "layout"), ("long_90", "refit"), ("long_365", "refit")):
        d = val(S, a, m) - val(S, b, m)
        w = ~np.isnan(d)
        q, lo, hi = boot(d[w])
        t = dict(diff=q, lo=lo, hi=hi, up=float((d[w] > 0).mean()), n=int(w.sum()), by_year={y: float(np.nanmean(d[year == y])) for y in np.unique(year) if w[year == y].any()})
        name = {("ind", "refit", "layout"): "F1", ("size", "refit", "layout"): "F2"}.get((m, a, b))
        if name:
            t.update(test=name, effect=eff, passes=bool(q >= eff and lo > 0))
        out["tests"][f"{m}: {a} - {b}"] = t
        print(f"{name or '':3s}{m:5s}{a:>9s} - {b:8s} {q:+.4f} [{lo:+.4f}, {hi:+.4f}]  blocks up {t['up']:.0%} of {t['n']}  by year " + " ".join(f"{v:+.4f}" for v in t["by_year"].values()) + (f"  {'PASSES' if t['passes'] else 'fails'}" if name else ""))
print("\nBinance, the 14 seen blocks")
for m in ("ind", "ret", "size"):
    v = {a: val(N, a, m) for a in ARMS}
    out["binance"][m] = {a: float(np.nanmean(x)) for a, x in v.items() if not np.isnan(x).all()}
    d = v["refit"] - v["layout"]
    se = d.std(ddof=1) / len(d) ** .5
    out["binance"][m + ": refit - layout"] = [float(d.mean()), float(d.mean() - 2.16 * se), float(d.mean() + 2.16 * se), int((d > 0).sum()), len(d)]
    print(m, {a: round(x, 4) for a, x in out["binance"][m].items()}, "refit - layout", np.round(out["binance"][m + ": refit - layout"], 4))
json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
