"""timing_s1: see SPEC.md. python run.py -> prints, out/report.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent / "slow_money_s1"), str(HERE.parent / "deep_history_s1")]
from engine import account, bars, stats  # noqa: E402
from rules import all_rules  # noqa: E402

RUN, DATA = Path("D:/Разобрать/nt/nt_hyp_data/deep/runs/stop"), Path("D:/Разобрать/nt/nt_hyp_data/deep/bitstamp")
YEARS, HOR, WAIT = range(2020, 2026), {"10-20 min": (0, 1, 2), "1 h": (3,), "4 h": (4,)}, (30, 60, 240, 720)
ARMS = {"sym": ("sym_s0", "sym_s1"), "lin": ("lin",)}


def forecasts(arm):
    """Anchor minutes (every 5th) and the mean logits by horizon, 2020 to 2025-07."""
    M, Z = [], []
    for y in YEARS:
        q = [np.load(RUN / f"{y}_dirS_{k}__{y}.npz") for k in ARMS[arm]]
        M.append(q[0]["minute"])
        Z.append(np.mean([x["z"] for x in q], 0))
    m, z = np.concatenate(M), np.concatenate(Z).astype(float)
    full = np.arange(m[0], m[-1] + 1, 5)
    out = np.full((len(full), z.shape[1]), np.nan)
    out[(m - m[0]) // 5] = z
    return full, out


def boot(x, w, month, draws=10000):
    """Weighted mean of x and its 95% interval over resampled months."""
    k, i = np.unique(month, return_inverse=True)
    s, n = np.bincount(i, x * w), np.bincount(i, w)
    r = np.random.default_rng(0).integers(0, len(k), (draws, len(k)))
    b = s[r].sum(1) / n[r].sum(1)
    return dict(mean=float(s.sum() / n.sum()), lo=float(np.percentile(b, 2.5)), hi=float(np.percentile(b, 97.5)), months_up=float(np.mean(s / np.maximum(n, 1e-12) > 0)), months=len(k), n=int((w > 0).sum()))


if __name__ == "__main__":
    B = bars("bitstamp")
    mi = np.load(DATA / "minute.npy", mmap_mode="r")
    m0 = int(mi[0])
    import prep
    d, _ = prep.load("bitstamp")
    o = d["open"].to_numpy(float)
    assert int(d["m"].iloc[0]) == m0 and len(o) == len(mi), "the minute grids differ"
    F = {a: forecasts(a) for a in ARMS}
    A = F["sym"][0]
    # the bars whose trade (at the open after their close) and whole longest wait lie inside the forecasts
    last = (B["b"] + 1) * 15                                                              # the minute after the bar's close: the trade without timing
    use = np.flatnonzero((last - 5 >= A[0]) & (last + max(WAIT) + 5 <= A[-1]))
    t0 = last[use]
    a0 = (t0 - 5 - A[0]) // 5                                                              # the anchor whose forecast is known at the trade
    p0 = o[t0 - m0]
    month, year = B["t"][use].to_period("M").astype(str).to_numpy(), B["year"][use]
    early, late = year <= 2022, year >= 2023

    def timed(arm, hor, K):
        """(saving of a purchase, of a sale in bps, waits in minutes) for a trade decided at every bar."""
        z = F[arm][1][:, HOR[hor]].mean(1)
        S, Wt = [], []
        for side in (1, -1):
            fine = ~(z * side < 0)                                                         # a missing forecast does not hold a trade back
            nxt = np.minimum.accumulate(np.where(fine, np.arange(len(z)), len(z) + 10**6)[::-1])[::-1]
            k = np.minimum(nxt[a0] - a0, K // 5)
            when = np.where(k == 0, t0, A[0] + 5 * (a0 + k) + 1)
            S.append(side * (p0 - o[when - m0]) / p0 * 1e4)
            Wt.append(when - t0)
        return np.array(S), np.array(Wt)

    out = dict(variants={}, tests={}, years={}, account={})
    ones = np.ones(len(use))
    T = {(a, h, K): timed(a, h, K) for a in ARMS for h in HOR for K in WAIT}
    print("saving of uninformed trades, bps (purchase and sale at every 15-minute bar)")
    for k, (S, Wt) in T.items():
        s = S.mean(0)
        r = out["variants"]["|".join(map(str, k))] = dict(early=boot(s[early], ones[early], month[early]), late=boot(s[late], ones[late], month[late]), wait=float(Wt.mean()), waits=float((Wt > 0).mean()))
        print(f"  {k[0]} {k[1]:9s} up to {k[2]:3d} min: 2020-22 {r['early']['mean']:+.2f} [{r['early']['lo']:+.2f}, {r['early']['hi']:+.2f}]   2023-25 {r['late']['mean']:+.2f} [{r['late']['lo']:+.2f}, {r['late']['hi']:+.2f}]   waits {r['waits']:.0%}, {r['wait']:.0f} min on average")
    best = max((k for k in T if k[0] == "sym"), key=lambda k: out["variants"]["|".join(map(str, k))]["early"]["mean"])
    out["chosen"] = list(best)
    print("chosen on 2020 to 2022:", best)
    R = all_rules(B)
    P = np.array([R[k] for k in R], float)
    dP = np.diff(P, axis=1, prepend=0.0)[:, use]
    up, dn = np.maximum(dP, 0).sum(0), np.maximum(-dP, 0).sum(0)                          # traded size at every bar, purchases and sales of all rules
    for a in ARMS:
        S, Wt = T[(a, *best[1:])]
        x, w = np.concatenate([S[0], S[1]]), np.concatenate([up, dn])
        mm, yy = np.concatenate([month, month]), np.concatenate([year, year])
        for lab, f, g in (("late", late, np.concatenate([late, late])), ("early", early, np.concatenate([early, early]))):
            out["tests"][f"{a} uninformed {lab}"] = boot(S.mean(0)[f], ones[f], month[f])
            out["tests"][f"{a} rules {lab}"] = boot(x[g], w[g], mm[g])
        out["years"][a] = {int(y): [float(S.mean(0)[year == y].mean()), float((x * w)[yy == y].sum() / w[yy == y].sum())] for y in YEARS}
    show = lambda r: f"{r['mean']:+.2f} [{r['lo']:+.2f}, {r['hi']:+.2f}] bps, up in {r['months_up']:.0%} of {r['months']} months"  # noqa: E731
    U, V = out["tests"]["sym uninformed late"], out["tests"]["sym rules late"]
    out["M1"], out["M2"] = bool(U["mean"] >= 0.5 and U["lo"] > 0), bool(V["mean"] >= 1.0 and V["lo"] > 0)
    print("M1 uninformed, 2023 on:", show(U), "PASSES" if out["M1"] else "fails")
    print("M2 188 rules, 2023 on: ", show(V), "PASSES" if out["M2"] else "fails")
    for k, r in out["tests"].items():
        print(f"   {k:24s} {show(r)}")
    print("by year [uninformed, rules]:", {a: {y: [round(v, 2) for v in q] for y, q in out["years"][a].items()} for a in ARMS})
    # rules whose next trade comes while the last one still waits
    nz = dP != 0
    near = sum(int((np.diff(np.flatnonzero(r)) * 15 < best[2]).sum()) for r in nz)
    out["overlap"] = near / max(int(nz.sum()), 1)
    # the best five rules as an account
    z5 = np.load(HERE.parent / "slow_money_s1/out_rules_pos.npz")
    for core in ("manual search, best 5", "manual search, best 1", "manual search, best 20"):
        c = z5[core].astype(float)
        base = account(c, B["open"])
        d5 = np.diff(c, prepend=0.0)[use]
        for a in ARMS:
            S = T[(a, *best[1:])][0]
            x = base.copy()
            x[use] += np.where(d5 > 0, S[0], S[1]) * np.abs(d5) * 1e-4
            for lab, w in (("2020 on", B["year"] >= 2020), ("2023 on", B["year"] >= 2023)):
                q, q0 = stats(x[w]), stats(base[w])
                out["account"][f"{core}|{a}|{lab}"] = dict(timed=q, base=q0, traded=float(np.abs(np.diff(c, prepend=0.0))[w].sum()))
                print(f"   {core}, {a}, {lab}: a year {q0['cagr']:+.1%} -> {q['cagr']:+.1%}, Sharpe {q0['sharpe']:.3f} -> {q['sharpe']:.3f}, drawdown {q0['max_dd']:.0%} -> {q['max_dd']:.0%}")
    print(f"trades that come while the last one of the same rule still waits: {out['overlap']:.1%}")
    json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
