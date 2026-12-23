"""bounce_audit_s1: the rules of SPEC.md. python report.py -> prints, out/report.json. Written before the first score of the study was read."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import EXP, module  # noqa: E402

sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]
from scipy.stats import t as student  # noqa: E402

boot3 = module(EXP / "deep_history_s1/walk_report.py", "walk_report").boot


def runs6(d, run=6, reps=10000):
    """freshness_s1's interval: circular runs of six neighbouring blocks."""
    n, r = len(d), np.random.default_rng(0)
    i = ((r.integers(0, n, (reps, -(-n // run)))[:, :, None] + np.arange(run)).reshape(reps, -1)[:, :n]) % n
    m = d[i].mean(1)
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def months3(d):
    return boot3(d)[1:3]


def quarters(d):
    h = student.ppf(.975, len(d) - 1) * d.std(ddof=1) / len(d) ** .5
    return float(d.mean() - h), float(d.mean() + h)


OUT = dict(tests={}, beside={}, level={})


def show(name, d, year, interval, effect=None, first=None, store="beside"):
    """The mean difference with its interval, apart for the years to 2020 and since 2021, and by the rule when there is one."""
    r = dict(n=len(d), mean=float(d.mean()), up=int((d > 0).sum()))
    r["lo"], r["hi"] = interval(d)
    for lab, w in (("to 2020", year <= 2020), ("since 2021", year >= 2021)):
        if w.sum() > 3:
            lo, hi = interval(d[w])
            r[lab] = dict(mean=float(d[w].mean()), lo=lo, hi=hi, n=int(w.sum()))
    if first is not None:
        r["share of the first effect"] = r["mean"] / first
    if effect is not None:
        r.update(effect=effect, verdict="stands" if r["mean"] >= effect and r["lo"] > 0 else "shrinks" if r["lo"] > 0 else "falls")
    OUT[store][name] = r
    f = lambda q: f"{q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"  # noqa: E731
    print(f"  {name:44s} {f(r)} up in {r['up']} of {r['n']}" + "".join(f" | {k} {f(r[k])}" for k in ("to 2020", "since 2021") if k in r) + (f" | {r['share of the first effect']:.0%} of today's" if first is not None else "")
          + (f"  -> {r['verdict'].upper()}" if effect is not None else ""))
    return r["mean"]


if __name__ == "__main__":
    B = json.load(open(HERE / "out/fresh.json"))
    K = sorted(B)
    yr, v = np.array([int(k[:4]) for k in K]), lambda arm, p: np.array([np.mean(B[k][arm][p]) if arm in B[k] else np.nan for k in K])
    arms = ["layout", "refit", "fresh", "gap_10", "gap_21", "gap_90", "gap_180", "gap_365"]
    OUT["level"]["fresh"] = {a: {p: float(np.nanmean(v(a, p))) for p in ("tt", "tl", "ll")} for a in arms}
    print(f"freshness_s1, {len(K)} blocks; AUC trained and scored on: today and today, today and later, later and later")
    for a, q in OUT["level"]["fresh"].items():
        print(f"  {a:9s}" + " ".join(f"{q[p]:.4f}" for p in q))
    d = {p: v("refit", p) - v("layout", p) for p in ("tt", "tl", "ll")}
    one = show("F1 refit - layout, today (the study)", d["tt"], yr, runs6)
    show("A1 refit - layout, later and later", d["ll"], yr, runs6, .003, one, "tests")
    show("refit - layout, today's model, later score", d["tl"], yr, runs6, None, one)
    OUT["beside"]["F1 by year"] = {p: {int(y): float(x[yr == y].mean()) for y in np.unique(yr)} for p, x in d.items()}
    print("   by year:", {p: {y: round(x, 4) for y, x in q.items()} for p, q in OUT["beside"]["F1 by year"].items()})
    show("fresh - layout, today", v("fresh", "tt") - v("layout", "tt"), yr, runs6)
    show("fresh - layout, later and later", v("fresh", "ll") - v("layout", "ll"), yr, runs6)
    for g in ("gap_180",):
        w = ~np.isnan(v(g, "tt"))
        for p in ("tt", "ll"):
            show(f"fresh - {g}, {p}", (v("fresh", p) - v(g, p))[w], yr[w], runs6)

    P = json.load(open(HERE / "out/periods.json"))
    Q = sorted(P)
    yq, u = np.array([int(q[:4]) for q in Q]), lambda s, p: np.array([np.mean(P[q]["sets"][s][p]) for q in Q])
    OUT["level"]["periods"] = {s: {p: float(u(s, p).mean()) for p in ("tt", "tl", "ll")} for s in P[Q[0]]["sets"]}
    print(f"\nlearned_fair_s1, {len(Q)} quarters; AUC in the three pairs")
    for s, q in OUT["level"]["periods"].items():
        print(f"  {s:13s}" + " ".join(f"{q[p]:.4f}" for p in q))
    one = show("P2 multi - textbook, today (the study)", u("multi", "tt") - u("textbook", "tt"), yq, quarters)
    d = u("multi", "ll") - u("textbook", "ll")
    show("A2 multi - textbook, later and later", d, yq, quarters, .002, one, "tests")
    show("the same with whole years as the unit", np.array([d[yq == y].mean() for y in np.unique(yq)]), np.unique(yq), quarters)
    show("multi - textbook, today's model, later score", u("multi", "tl") - u("textbook", "tl"), yq, quarters, None, one)
    for lab, a, b in (("P1", "multi", "search"), ("P3", "polish", "search"), ("", "search", "textbook"), ("", "search_train", "textbook"), ("", "multi_train", "textbook"), ("L1", "learned", "textbook"), ("L2", "learned", "search")):
        for p in ("tt", "ll"):
            show(f"{lab} {a} - {b}, {p}".strip(), u(a, p) - u(b, p), yq, quarters)

    df = pd.DataFrame(json.load(open(HERE / "out/deep.json")))
    M = {p: df.pivot(index="month", columns="arm", values=p) for p in ("tt", "tl")}
    for m in M.values():
        for w in ("old", "new"):
            m[f"sym {w}"] = m[[f"sym {w} s0", f"sym {w} s1"]].mean(axis=1)
        m["sym old, three seeds"] = m[["sym old s0", "sym old s1", "sym old s2"]].mean(axis=1)
    OUT["level"]["deep"] = {a: {p: float(M[p][a].mean()) for p in M} for a in M["tt"]}
    ym = M["tt"].index.str[:4].astype(int).to_numpy()
    print(f"\ndeep_history_s1, {len(ym)} months; AUC of the stored forecasts on today's and on the later move")
    for a in ("lin old", "lin new", "sym old", "sym new"):
        print(f"  {a:9s}" + " ".join(f"{OUT['level']['deep'][a][p]:.4f}" for p in M))
    x = lambda a, b, p: (M[p][a] - M[p][b]).to_numpy()  # noqa: E731
    one = show("S3 new - old stop rule, today (the study)", x("sym new", "sym old", "tt"), ym, months3)
    show("A3 new - old stop rule, later score", x("sym new", "sym old", "tl"), ym, months3, 0.0, one, "tests")
    for lab, a, b in (("S1", "sym new", "lin new"), ("W1", "sym old, three seeds", "lin old"), ("linear", "lin new", "lin old")):
        for p in ("tt", "tl"):
            show(f"{lab} {a} - {b}, {p}", x(a, b, p), ym, months3)
            if lab != "linear":
                show(f"{'S2' if lab == 'S1' else 'W2'} the same since 2023, {p}", x(a, b, p)[ym >= 2023], ym[ym >= 2023], months3)
    json.dump(OUT, open(HERE / "out/report.json", "w"), indent=1)
