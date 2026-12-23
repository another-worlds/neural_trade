"""bounce_audit_s1, after the seventh independent check (13:08): is what a finding lost without the jump itself shown, and when was it lost?
python losses.py -> prints, out/losses.json. Loss = the gain on today's move minus the gain on the later one, in the same unit of time and with the interval of the study it comes from."""
import json

import numpy as np
import pandas as pd
import report as R

if __name__ == "__main__":
    B = json.load(open(R.HERE / "out/fresh.json"))
    K = sorted(B)
    v = lambda a, p: np.array([np.mean(B[k][a][p]) for k in K])  # noqa: E731
    P = json.load(open(R.HERE / "out/periods.json"))
    Q = sorted(P)
    u = lambda s, p: np.array([np.mean(P[q]["sets"][s][p]) for q in Q])  # noqa: E731
    df = pd.DataFrame(json.load(open(R.HERE / "out/deep.json")))
    M = {p: df.pivot(index="month", columns="arm", values=p) for p in ("tt", "tl")}
    deep = lambda w, p: (M[p][[f"sym {w} s0", f"sym {w} s1"]].mean(axis=1) - M[p][f"lin {w}"]).to_numpy()  # noqa: E731
    ym = M["tt"].index.str[:4].astype(int).to_numpy()
    gains = {
        "A1 fresh days": (v("refit", "tt") - v("layout", "tt"), v("refit", "ll") - v("layout", "ll"), np.array([int(k[:4]) for k in K]), R.runs6),
        "A2 learned periods over the textbook": (u("multi", "tt") - u("textbook", "tt"), u("multi", "ll") - u("textbook", "ll"), np.array([int(q[:4]) for q in Q]), R.quarters),
        "S1 depth over linear, new stop rule": (deep("new", "tt"), deep("new", "tl"), ym, R.months3),
        "W1 depth over linear, old stop rule, two seeds": (deep("old", "tt"), deep("old", "tl"), ym, R.months3),
    }
    out = {}
    for name, (today, later, year, interval) in gains.items():
        out[name] = {}
        for lab, w in (("all", year > 0), ("to 2020", year <= 2020), ("since 2021", year >= 2021)):
            d = (today - later)[w]
            lo, hi = interval(d)
            out[name][lab] = dict(n=int(w.sum()), today=float(today[w].mean()), later=float(later[w].mean()), loss=float(d.mean()), lo=lo, hi=hi)
            print(f"  {name:48s} {lab:10s} {out[name][lab]['n']:4d}: {today[w].mean():+.4f} -> {later[w].mean():+.4f}, lost {d.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]")
    y, g = gains["A1 fresh days"][2], gains["A1 fresh days"][1]
    out["A1 by year, later move"] = {int(k): float(g[y == k].mean()) for k in np.unique(y)}
    print("  A1 by year on the later move:", {k: round(x, 4) for k, x in out["A1 by year, later move"].items()})
    json.dump(out, open(R.HERE / "out/losses.json", "w"), indent=1)
