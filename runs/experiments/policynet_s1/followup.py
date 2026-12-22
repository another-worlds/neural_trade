"""policynet_s1, the follow-up of README.md (rules F1 to F4, new seeds, a wider penalty grid, two control arms). Written before its fits
were finished. python followup.py -> out/followup.json"""
import importlib.util
import json
from pathlib import Path

import numpy as np

import data
import policy
from engine import pnl, stats

_spec = importlib.util.spec_from_file_location("policy_report", Path(__file__).with_name("report.py"))
_rep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_rep)
B, H, W, YEARS, band, daily, diff, sh = (getattr(_rep, k) for k in ("B", "H", "W", "YEARS", "band", "daily", "diff", "sh"))
ARMS = ("learned", "frozen", "prod", "prodf", "tanh")
NAMES = [f"{g} {p / 24:.3g}d" for g in ("trend", "rsi", "place", "ret") for p in policy.INIT[g]] + [f"vol {a / 24:.3g}d/{b / 24:.3g}d" for a, b in zip(policy.INIT["va"], policy.INIT["vb"])] + ["vol level"]


def ensemble(arm, l2=None):
    fits = json.load(open(data.HERE / f"out/fits_{arm}_f.json"))
    P = np.load(data.CACHE / f"pos_{arm}_f.npz")
    p, used = np.zeros(len(H["r"])), {}
    for y in YEARS:
        sc = {}
        for f in fits:
            if f["year"] == y:
                sc.setdefault(f["l2"], []).append(f["oob_sharpe"])
        best = l2 if l2 is not None else max(sc, key=lambda k: np.mean(sc[k]))
        n = next(f["start"] for f in fits if f["year"] == y)
        q = np.mean([P[f"{arm}|{y}|{best}|{s}"] for s in range(8, 16)], axis=0)
        p[n:n + len(q)] = q
        used[y] = (best, round(float(np.mean(sc[best])), 2))
    return p, used, fits


if __name__ == "__main__":
    out, bars = dict(used={}, rows={}, tests={}, penalties={}), {}
    z = np.load(data.HERE.parent / "slow_money_s1/out_rules_pos.npz")
    for k in ("buy and hold", "manual search, best 5"):
        bars[k] = z[k].astype(float)
    F = {}
    for a in ARMS:
        p, out["used"][a], F[a] = ensemble(a)
        bars[a] = data.to_bars(H, B, band(p))
    for k, p in bars.items():
        out["rows"][k] = {f"cost {c}": stats(pnl(p, B["r"], c * 1e-4)[W], p[W]) for c in (0, 5, 10, 20)}
        s = out["rows"][k]["cost 10"]
        print(f"{k:24s} " + "  ".join(f"{q} {v:+.2f}" for q, v in s.items() if q != "total") + "  | Sharpe at 0, 5, 20 bps: " + ", ".join(f"{out['rows'][k][f'cost {c}']['sharpe']:.2f}" for c in (0, 5, 20)))
    X = {c: {k: daily(pnl(p, B["r"], c * 1e-4)) for k, p in bars.items()} for c in (0, 10)}
    for t, a, b, c, eff in (("F1", "prod", "learned", 10, 0.0), ("F2", "prod", "learned", 0, 0.0), ("F3", "prodf", "frozen", 10, 0.0), ("F4", "prod", "manual search, best 5", 10, 0.2),
                            ("prod - tanh", "prod", "tanh", 10, None), ("tanh - learned", "tanh", "learned", 10, None), ("prodf - frozen before costs", "prodf", "frozen", 0, None),
                            ("prod - prodf", "prod", "prodf", 10, None), ("learned - frozen", "learned", "frozen", 10, None), ("prod - buy and hold", "prod", "buy and hold", 10, None),
                            ("prodf - manual", "prodf", "manual search, best 5", 10, None)):
        d = diff(X[c][a], X[c][b])
        d.update(a=a, b=b, cost=c, effect=eff, holds=None if eff is None else bool(d["lo"] > 0 and d["diff"] >= eff))
        out["tests"][t] = d
        print(f"{t:28s} {a} - {b} at {c} bps: {d['diff']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]" + ("" if eff is None else f" -> {'HOLDS' if d['holds'] else 'does not hold'}"))
    for l2 in (0.05, 0.2, 0.8):
        out["penalties"][l2] = {a: round(float(sh(daily(pnl(data.to_bars(H, B, band(ensemble(a, l2)[0])), B["r"])))), 2) for a in ARMS}
        print("penalty", l2, out["penalties"][l2])
    # which pairs the products combine: the symmetric matrix of the last year's networks, in units of the standardised indicators
    out["pairs"] = {}
    for a in ("prod", "prodf"):
        Q = []
        for f in F[a]:
            if f["year"] == 2025 and f["l2"] == out["used"][a][2025][0]:
                A, Bm, c = (np.array(f["weights"][k]) for k in ("A", "B", "c"))
                q = (A * c) @ Bm.T
                Q.append((q + q.T) / 2)
        Q = np.array(Q)
        m, agree = Q.mean(0), np.maximum((Q > 0).mean(0), (Q < 0).mean(0))
        ij = sorted(((abs(m[i, j]) * (1 if i == j else 2), i, j) for i in range(len(m)) for j in range(i, len(m))), reverse=True)[:8]
        out["pairs"][a] = [dict(a=NAMES[i], b=NAMES[j], weight=round(float(m[i, j]) * (1 if i == j else 2), 3), networks_that_agree=round(float(agree[i, j]), 2)) for _, i, j in ij]
        print(a, "pairs in 2025:", out["pairs"][a])
    print("penalty and its unseen-block Sharpe:", out["used"])
    json.dump(out, open(data.HERE / "out/followup.json", "w"), indent=1)
