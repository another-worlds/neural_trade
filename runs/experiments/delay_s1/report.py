"""delay_s1: the statements of SPEC.md. python report.py -> prints, out/report.json. Written before any score of the study."""
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
STARTS, DRAWS = ("close", "open", "+1", "+2", "+5"), 10000
PARTS = {"to the next open": (0, 1), "first minute": (1, 2), "minutes 2 to 5": (2, 6), "6 to 15": (6, 16), "16 to 30": (16, 31)}


def draws(n, run, seed=0):
    """Rows of block numbers: runs of ``run`` neighbours drawn with replacement."""
    i = np.random.default_rng(seed).integers(0, n - run + 1, (DRAWS, -(-n // run)))
    return (i[..., None] + np.arange(run)).reshape(DRAWS, -1)[:, :n]


def interval(top, bottom, run):
    """A mean, or a ratio of means, with its 95% interval."""
    i, one = draws(len(top), run), np.ones(len(top)) if bottom is None else bottom
    v = top[i].mean(1) / one[i].mean(1)
    return dict(value=float(top.mean() / one.mean()), lo=float(np.quantile(v, .025)), hi=float(np.quantile(v, .975)), n=len(top))


def skill(R, arm):
    return {s: np.array([np.mean(r["arms"][arm]["auc"][s]) - .5 for r in R]) for s in STARTS}


def text(q, pct=True):
    return f"{q['value']:.0%} [{q['lo']:.0%}, {q['hi']:.0%}]" if pct else f"{q['value']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}]"


def group(R, arms, run):
    out = {}
    for a in arms:
        S = skill(R, a)
        out[a] = dict(auc={s: float(.5 + v.mean()) for s, v in S.items()}, kept={s: interval(S[s], S["close"], run) for s in STARTS[1:]},
                      jump=interval(S["close"] - 2 * S["+1"] + S["+2"], S["close"], run),
                      path={w: {k: float(np.mean([np.sum(r["arms"][a]["path"][w][x:y]) for r in R])) for k, (x, y) in PARTS.items()} for w in ("all", "top")})
        g = out[a]
        print(f"  {a:14s} AUC " + "  ".join(f"{s} {v:.4f}" for s, v in g["auc"].items()) + " | kept: " + "  ".join(f"{s} {text(q)}" for s, q in g["kept"].items()))
        print(f"  {'':14s} the first minute against the second, share of the skill: {text(g['jump'])} | bps of the confident 5%: " + ", ".join(f"{k} {v:+.2f}" for k, v in g["path"]["top"].items())
              + " | of all: " + ", ".join(f"{v:+.2f}" for v in g["path"]["all"].values()))
    m = [r["market"] for r in R]
    cov = float(np.mean([x["cov"] for x in m]))
    out["market"] = dict(corr=float(np.mean([x["corr"] for x in m])), spread_bps=float(2e4 * np.sqrt(max(-cov, 0.0))), quiet=float(np.mean([x["quiet"] for x in m])))
    print("  market: lag-1 correlation of minutes {corr:+.3f}, implied spread {spread_bps:.1f} bps, minutes without a trade {quiet:.0%}".format(**out["market"]))
    return out


if __name__ == "__main__":
    B, N = (json.load(open(HERE / f"out/{k}.json")) for k in ("bitstamp", "binance"))
    out, X = dict(tests={}, binance={}, bitstamp={}, years={}), list(N.values())
    arms = list(X[0]["arms"])
    print(f"Binance, {len(X)} blocks")
    out["binance"] = group(X, arms, 1)
    for lab, a, b in (("2018 to 2020", 2018, 2020), ("2021 to 2025", 2021, 2025)):
        R = [r for m, r in sorted(B.items()) if a <= int(m[:4]) <= b]
        print(f"Bitstamp, {lab}: {len(R)} months")
        out["bitstamp"][lab] = group(R, ("price", "price, later", "ret"), 3)
    for y in range(2018, 2026):
        R = [r for m, r in sorted(B.items()) if int(m[:4]) == y]
        S, m = skill(R, "price"), [r["market"] for r in R]
        out["years"][y] = dict(auc={s: float(.5 + v.mean()) for s, v in S.items()}, ret=float(.5 + skill(R, "ret")["close"].mean()), corr=float(np.mean([x["corr"] for x in m])),
                               spread_bps=float(2e4 * np.sqrt(max(-np.mean([x["cov"] for x in m]), 0.0))), quiet=float(np.mean([x["quiet"] for x in m])),
                               top={k: float(np.mean([np.sum(r["arms"]["price"]["path"]["top"][x:z]) for r in R])) for k, (x, z) in PARTS.items()})
        q = out["years"][y]
        print(f"  {y}: AUC " + " ".join(f"{s} {v:.4f}" for s, v in q["auc"].items()) + f" | lag-1 {q['corr']:+.3f}, spread {q['spread_bps']:.1f} bps, quiet {q['quiet']:.0%} | confident 5%: " + ", ".join(f"{v:+.2f}" for v in q["top"].values()))
    T = out["tests"]
    for t, s in (("K1", "open"), ("K2", "+1")):
        q = out["binance"]["network"]["kept"][s]
        T[t] = dict(q, holds=bool(q["value"] >= .8 and q["lo"] >= .5))
        print(f"{t} the network keeps {text(q)} from {s}: {'HOLDS' if T[t]['holds'] else 'fails'}")
    q = out["bitstamp"]["2018 to 2020"]["price"]["jump"]
    T["K3"] = dict(q, holds=bool(q["value"] >= .1 and q["lo"] > 0))
    print(f"K3 the first minute costs more than the second by {text(q)} of the skill: {'HOLDS' if T['K3']['holds'] else 'fails'}")
    D = {s: skill(X, "years, +1")[s] - skill(X, "years, close")[s] for s in STARTS}
    q = interval(D["close"], None, 1)
    T["K4"] = dict(q, up=int((D["close"] > 0).sum()), holds=bool(q["value"] >= .002 and q["lo"] > 0), other_starts={s: float(v.mean()) for s, v in D.items()})
    print(f"K4 trained on the later move, on Binance: {text(q, False)}, up in {T['K4']['up']} of {q['n']}: {'HOLDS' if T['K4']['holds'] else 'fails'}; scored from the other starts:", {s: round(v, 4) for s, v in T["K4"]["other_starts"].items()})
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
