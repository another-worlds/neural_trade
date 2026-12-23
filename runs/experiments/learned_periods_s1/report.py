"""learned_periods_s1: the tests of SPEC.md from out/<quarter>.json. python report.py -> prints, out/report.json
Written 2026-12-23 04:58, before the first quarter was finished."""
import json
from pathlib import Path

import numpy as np
from scipy import stats

HERE = Path(__file__).resolve().parent
SETS = ("textbook", "learned", "search", "search_train", "start", "learned_start")


def paired(d, bar):
    """Mean and t interval of the quarters' differences, the quarters above zero, and the common correlation that would undo the verdict."""
    d = np.asarray(d, float)
    n, m = len(d), float(d.mean())
    h = float(stats.t.ppf(0.975, n - 1) * d.std(ddof=1) / np.sqrt(n))
    be = lambda b: (lambda q: round((q * q - 1) / (q * q + n - 1), 3) if q > 1 else None)((m - b) / h)  # noqa: E731
    return dict(mean=m, lo=m - h, hi=m + h, n=n, up=int((d > 0).sum()), break_even_0=be(0.0), break_even_bar=be(bar))


def main():
    Q = {p.stem: json.load(open(p, encoding="utf-8")) for p in sorted((HERE / "out").glob("20*Q*.json"))}
    names = list(Q)
    late = np.array([q >= "2022" for q in names])
    rep = dict(quarters=names, n_late=int(late.sum()), kinds={})
    print(f"{len(names)} quarters, {names[0]} to {names[-1]}")
    for kind, what in (("dir", "AUC, mean of 10, 15, 20 minutes"), ("var", "CRPSS at 15 minutes")):
        sc = {s: np.array([np.mean(Q[q][kind]["sets"][s]["score"]) if kind == "dir" else Q[q][kind]["sets"][s]["score"][1] for q in names]) for s in SETS}
        val = {s: np.array([Q[q][kind]["sets"][s]["val"] for q in names]) for s in SETS}
        k = dict(what=what, level={s: dict(all=float(v.mean()), late=float(v[late].mean())) for s, v in sc.items()}, by_quarter={s: v.round(5).tolist() for s, v in sc.items()}, diff={})
        print(f"\n{what}\n  level        " + "  ".join(f"{s} {v.mean():.4f}" for s, v in sc.items()))
        print("  since 2022   " + "  ".join(f"{s} {v[late].mean():.4f}" for s, v in sc.items()))
        for a, b, bar in (("learned", "textbook", 0.002), ("learned", "search", 0.0), ("search", "textbook", 0.0), ("search_train", "textbook", 0.0), ("start", "textbook", 0.0), ("learned_start", "start", 0.0),
                          ("learned_start", "textbook", 0.0)):
            d = sc[a] - sc[b]
            r = k["diff"][f"{a} - {b}"] = dict(all=paired(d, bar), late=paired(d[late], bar), val_better=int((val[a] < val[b]).sum()))
            print(f"  {a + ' - ' + b:26s}" + "   ".join(f"{t} {x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}] up {x['up']}/{x['n']}" for t, x in (("all", r["all"]), ("2022+", r["late"])))
                  + f"   lower validation loss in {r['val_better']}")
        base = {g: np.log2(np.array(Q[names[0]][kind]["sets"]["textbook"]["periods"][g], float)) for g in Q[names[0]][kind]["sets"]["textbook"]["periods"]}
        k["periods"] = {}
        for s in ("learned", "search", "learned_start"):
            P = {g: np.array([np.log2(np.array(Q[q][kind]["sets"][s]["periods"][g], float)) for q in names]) for g in base}    # [quarters, periods]
            move = np.concatenate([np.abs(P[g] - base[g]).ravel() for g in base])
            step = np.concatenate([np.abs(np.diff(P[g], axis=0)).ravel() for g in base])
            k["periods"][s] = dict(move_octaves=[float(np.median(move)), float(np.quantile(move, 0.9))], quarter_to_quarter_octaves=float(np.median(step)),
                                   median={g: np.round(2 ** np.median(P[g], 0), 1).tolist() for g in base}, spread_octaves={g: np.round(P[g].std(0), 2).tolist() for g in base})
            print(f"  {s}: moved {np.median(move):.2f} octaves from the textbook (90% under {np.quantile(move, 0.9):.2f}); {np.median(step):.2f} from one quarter to the next; medians "
                  + ", ".join(f"{g} {k['periods'][s]['median'][g]}" for g in base))
        # how much the periods matter at all: the spread of the 200 random sets, in validation loss, against the textbook set
        dr = np.array([[v for _, v in Q[q][kind]["draws"]] for q in names])
        k["draws"] = dict(textbook_rank=float(np.mean((dr[:, 1:] < dr[:, :1]).mean(1))), spread=float(np.mean(dr[:, 1:].std(1))),
                          best_gain=float(np.mean(dr[:, 0] - dr.min(1))), learned_gain=float(np.mean(dr[:, 0] - val["learned"])))
        k["seconds"] = dict(search=float(np.median([Q[q][kind]["info"]["search_sec"] for q in names])), learned=float(np.median([Q[q][kind]["info"]["learned"]["sec"] for q in names])))
        k["kept_start"] = {s: int(sum(Q[q][kind]["info"][s]["epoch"] == 0 for q in names)) for s in ("learned", "learned_start")}
        print(f"  random sets with a lower validation loss than the textbook: {k['draws']['textbook_rank']:.0%}; validation gain over it: search {k['draws']['best_gain']:.6f}, learned {k['draws']['learned_gain']:.6f}")
        print(f"  seconds a quarter: search {k['seconds']['search']:.0f}, learned {k['seconds']['learned']:.0f}; the learned set kept its start in {k['kept_start']['learned']} quarters, from a random start in {k['kept_start']['learned_start']}")
        rep["kinds"][kind] = k
    D, V = rep["kinds"]["dir"]["diff"], rep["kinds"]["var"]["diff"]
    ok = lambda r, bar: bool(r["mean"] >= bar and r["lo"] > 0)  # noqa: E731
    rep["tests"] = dict(L1=ok(D["learned - textbook"]["all"], 0.002), L2=ok(D["learned - search"]["all"], 0.0), L3=ok(V["learned - textbook"]["all"], 0.002), L4=ok(V["learned - search"]["all"], 0.0))
    print("\ntests:", ", ".join(f"{k} {'PASS' if v else 'fail'}" for k, v in rep["tests"].items()))
    json.dump(rep, open(HERE / "out/report.json", "w", encoding="utf-8"), indent=1)


if __name__ == "__main__":
    main()
