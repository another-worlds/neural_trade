"""learned_fair_s1: the tests of SPEC.md. python report.py -> prints, out/report.json"""
import glob
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
F = [f for f in sorted(glob.glob(str(HERE / "out/20*.json")))]
R = {Path(f).stem: json.load(open(f)) for f in F}
late, year = np.array([q >= "2022" for q in R]), np.array([q[:4] for q in R])
A = {n: np.array([np.mean(r["sets"][n]["auc"]) for r in R.values()]) for n in next(iter(R.values()))["sets"]}


def ci(d, e=0.0):
    h = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    r = dict(n=len(d), mean=float(d.mean()), lo=float(d.mean() - h), hi=float(d.mean() + h), up=int((d > 0).sum()))
    k = (r["mean"] - e) / h
    r["break_even"] = round((k * k - 1) / (k * k + len(d) - 1), 3) if k > 1 else None
    return r


out = dict(quarters=len(R), level={}, tests={}, side={})
print(f"{len(R)} quarters; stored scores reproduced to {max(r['off'] for r in R.values()):.1e}; seconds a quarter {np.mean([r['sec'] for r in R.values()]):.0f}, one run {np.mean([x['sec'] for r in R.values() for x in r['runs']]):.0f}")
for n, v in A.items():
    out["level"][n] = dict(all=float(v.mean()), late=float(v[late].mean()), **{k: float(np.mean([r["sets"][n][k] - r["sets"]["textbook"][k] for r in R.values()])) for k in ("train", "val")})
    print(f"  {n:13s} AUC {v.mean():.4f}, since 2022 {v[late].mean():.4f};  loss of the final model minus the textbook's, x 1e5: training {1e5 * out['level'][n]['train']:+.1f}, validation {1e5 * out['level'][n]['val']:+.1f}")
f = lambda r: f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] up in {r['up']} of {r['n']}"  # noqa: E731
for lab, a, b, e in (("P1", "multi", "search", 0.), ("P2", "multi", "textbook", .002), ("P3", "polish", "search", 0.), ("", "multi_train", "search_train", 0.), ("", "multi_train", "textbook", 0.), ("", "long", "textbook", 0.), ("", "multi_train", "multi", 0.),
                     ("", "search", "textbook", 0.), ("", "search_train", "textbook", 0.), ("", "polish", "textbook", 0.)):
    d = A[a] - A[b]
    r = dict(all=ci(d, e), late=ci(d[late], e), years=ci(np.array([d[year == y].mean() for y in np.unique(year)]), e))
    r["verdict"] = {"P1": "the gradient is better" if r["all"]["lo"] > 0 else "the gradient is worse" if r["all"]["hi"] < 0 else "no difference shown", "": ""}.get(lab, "PASSES" if r["all"]["mean"] >= e and r["all"]["lo"] > 0 else "fails")
    out["tests" if lab else "side"][f"{a} - {b}"] = dict(r, test=lab)
    print(f"  {lab:2s} {a} - {b:13s} {f(r['all'])}   since 2022 {f(r['late'])}   {r['verdict']}\n       break-even correlation {r['all']['break_even']}; years as the unit {f(r['years'])}")
n_low = [sum(x["best"]["train"] < r["sets"]["search_train"]["train"] or x["last"]["train"] < r["sets"]["search_train"]["train"] for x in r["runs"][:-1]) for r in R.values()]
print(f"quarters where at least one of the ten runs ends with a lower training loss than the best of 200 random sets: {sum(k > 0 for k in n_low)} of {len(R)}")
print("kept epoch, by start:", {s: float(np.median([int(np.argmin(x["val_curve"])) for r in R.values() for x in r["runs"] if x["start"].startswith(s)])) for s in ("textbook", "random", "search")})
json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
