"""seriesnet_s1: every table of REPORT.md, from out/*.json. python report.py -> out/report.json"""
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
rd = lambda n: json.load(open(HERE / f"out/{n}.json"))  # noqa: E731
A, L, B = rd("a1"), rd("a_ladder"), rd("b1")
out = {}


def val(cell, part, arm):
    x = cell["res"][part][arm]
    return float(np.mean(x)) if part == "dir" else float(x[1])


def paired(d, effect=0.010):
    d = np.asarray(d, float)
    n, m = len(d), float(d.mean())
    hw = float(student.ppf(.975, n - 1) * d.std(ddof=1) / math.sqrt(n))
    q = (m - 0.0) / hw                                                      # break-even correlation for "above zero" (D-090)
    return dict(diff=m, lo=m - hw, hi=m + hw, up=int((d > 0).sum()), n=n, break_even_zero=float((q * q - 1) / (q * q + n - 1)) if q > 1 else None,
                verdict="beats" if m - hw >= effect else "lead" if m - hw > 0 else "undecided")


print("Set A, 9 folds, one seed of the default network (design folds)")
arms = [("dir", a) for a in ("net", "logit", "lin_frozen", "lin", "prod_frozen", "prod")] + [("var", a) for a in ("net", "har_cal", "rv", "y")]
out["A"] = {f"{p}:{a}": float(np.mean([val(A[f], p, a) for f in A])) for p, a in arms}
print("  ", {k: round(v, 4) for k, v in out["A"].items()})
out["ladder"] = {f"{p}:{a}": float(np.mean([val(L[f], p, a) for f in L])) for p in ("dir", "var") for a in L["-10"]["res"][p]}
print("   memory ladder", {k: round(v, 4) for k, v in out["ladder"].items()})
out["A_tests"] = {f"{a}-{b}": paired([val(A[f], p, a) - val(A[f], p, b) for f in A]) for p, a, b in
                  (("dir", "lin_frozen", "net"), ("dir", "lin_frozen", "logit"), ("dir", "lin", "lin_frozen"), ("dir", "prod", "lin"), ("var", "rv", "net"), ("var", "rv", "har_cal"))}
print("Set B, 5 folds, 3 seeds of the default network (the SPEC's tests)")
out["B"] = {f"{p}:{a}": float(np.mean([val(B[f], p, a) for f in B])) for p in ("dir", "var") for a in B[list(B)[0]]["res"][p]}
print("  ", {k: round(v, 4) for k, v in out["B"].items()})
H = dict(H1=("var", "V120", "net"), H2=("dir", "L60", "net"), H3=("dir", "L60", "logit"))
out["tests"] = {h: dict(what=f"{a} - {b}", **paired([val(B[f], p, a) - val(B[f], p, b) for f in B])) for h, (p, a, b) in H.items()}
# the pooled 14 folds hold the design folds of set A
out["pooled"] = {h: dict(what=f"{a} - {b}", **paired([val(L[f], p, a) - val(A[f], p, b) for f in A] + [val(B[f], p, a) - val(B[f], p, b) for f in B])) for h, (p, a, b) in H.items()}
for k in ("A_tests", "tests", "pooled"):
    print(k)
    for h, r in out[k].items():
        be = "" if r["break_even_zero"] is None else f", above zero up to a common correlation of {r['break_even_zero']:.2f}"
        print(f"   {h:22s} {r.get('what', ''):12s} {r['diff']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  {r['up']}/{r['n']}  {r['verdict']}{be}")
print("Planted markets, 3 seeds: AUC on the bars of the references")
ref = json.load(open(HERE.parent / "planted_indicator_v1/references.json"))
out["planted"] = {}
for mk in ("X20", "X35", "R10", "N0"):
    P = rd(f"planted_{mk}")
    r = {}
    for a in ("lin_frozen", "prod"):
        r[a] = float(np.mean([val(P[f], "dir", a) for f in P]))
    for k in ("oracle", "linear", "products", "boosting"):
        r[k] = float(np.mean([np.mean(ref[mk][f][k]) for f in P]))
    r["retention"] = {a: (r[a] - .5) / (r["oracle"] - .5) if mk != "N0" else None for a in ("lin_frozen", "prod", "linear", "products", "boosting")}
    r["folds"] = {f: dict(prod=val(P[f], "dir", "prod"), lin_frozen=val(P[f], "dir", "lin_frozen"), oracle=float(np.mean(ref[mk][f]["oracle"])), linear=float(np.mean(ref[mk][f]["linear"]))) for f in P}
    out["planted"][mk] = r
    print(f"   {mk}: " + "  ".join(f"{k} {v:.4f}" for k, v in r.items() if isinstance(v, float)) + "  retention " + str({k: v and round(v, 2) for k, v in r["retention"].items()}))
json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
