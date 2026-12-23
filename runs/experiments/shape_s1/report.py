"""shape_s1: the tests of SPEC.md. python report.py -> prints, out/report.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "deep_history_s1"))
ARMS, EFFECT, RUN = ("gauss", "t", "emp"), .002, 6


def runs(d, rng, draws=10000):
    """95% interval of a mean over neighbouring blocks: runs of RUN blocks resampled."""
    n = len(d)
    i = (rng.integers(0, n - RUN + 1, (draws, -(-n // RUN)))[..., None] + np.arange(RUN)).reshape(draws, -1)[:, :n]
    m = d[i].mean(1)
    return dict(mean=float(d.mean()), lo=float(np.quantile(m, .025)), hi=float(np.quantile(m, .975)), up=int((d > 0).sum()), n=n)


if __name__ == "__main__":
    from transfer_report import paired
    B, N = (json.load(open(HERE / f"out/{k}.json")) for k in ("bitstamp", "binance"))
    rng, out = np.random.default_rng(0), {}
    V = {a: np.array([[h[a] for h in r["h"]] for r in B]) for a in ARMS}                          # [blocks, horizons]
    year = np.array([int(r["day"][:4]) for r in B])
    print(f"{len(B)} Bitstamp blocks, {B[0]['day']} to {B[-1]['day']}; CRPSS at 10, 15, 20 minutes")
    for a in ARMS:
        print(f"  {a:6s}", "  ".join(f"{x:.4f}" for x in V[a].mean(0)))
    f = lambda r: f"{r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}]  up in {r['up']} of {r['n']}"  # noqa: E731
    tests = {}
    for a in ("emp", "t"):
        for j, h in enumerate((10, 15, 20)):
            r = tests[f"{a} - gauss, {h} min"] = runs(V[a][:, j] - V["gauss"][:, j], rng)
            r["passed"] = bool(r["mean"] >= EFFECT and r["lo"] > 0)
            print(f"  {a:4s} - gauss, {h} min: {f(r)}" + (f"   {'S1' if a == 'emp' else 'S2'} {'passes' if r['passed'] else 'fails'}" if h == 15 else ""))
    tests["emp - t, 15 min"] = runs(V["emp"][:, 1] - V["t"][:, 1], rng)
    print("  emp - t, 15 min:", f(tests["emp - t, 15 min"]))
    years = {a: {int(y): float((V[a] - V["gauss"])[year == y, 1].mean()) for y in np.unique(year)} for a in ("emp", "t")}
    for a, q in years.items():
        print(f"  {a:4s} by year, 15 min:", "  ".join(f"{y} {v:+.4f}" for y, v in q.items()))

    def beside(S, name):
        """How often the central 50, 90 and 99% intervals hold at 15 minutes (mean and the mean absolute miss of a block), log score, degrees of freedom."""
        c = {a: np.array([s[1]["cover"][a] for s in S]) for a in ARMS}
        r = {a: dict(cover=x.mean(0).round(4).tolist(), miss=np.abs(x - np.array([.5, .9, .99])).mean(0).round(4).tolist()) for a, x in c.items()}
        r["nll t - gauss"], r["t df"] = float(np.mean([s[1]["nll t - gauss"] for s in S])), float(np.median([s[1]["t df"] for s in S]))
        print(f"  {name}: median df {r['t df']:.1f}, log score of t against a Gaussian {r['nll t - gauss']:+.4f} a minute;",
              "; ".join(f"{a} holds {' '.join(f'{100 * v:.1f}' for v in r[a]['cover'])}%, misses by {' '.join(f'{100 * v:.1f}' for v in r[a]['miss'])}" for a in ARMS))
        return r

    out["beside"] = {"bitstamp": beside([r["h"] for r in B], "Bitstamp")}
    best = max(("emp", "t"), key=lambda a: tests[f"{a} - gauss, 15 min"]["mean"])
    K = list(N)
    out["binance"] = {}
    for src in ("net", "har"):
        L = {a: np.array([np.mean([[h[a] for h in s] for s in N[k][src]], 0) for k in K]) for a in ARMS}
        print(f"Binance, {len(K)} blocks, sigma of {src}: CRPSS at 15 min", "  ".join(f"{a} {L[a][:, 1].mean():.4f}" for a in ARMS))
        q = out["binance"][src] = dict(level={a: L[a].mean(0).round(5).tolist() for a in ARMS}, by_block={k: {a: round(float(L[a][i, 1]), 5) for a in ARMS} for i, k in enumerate(K)})
        for a in ("emp", "t"):
            for lab, w in (("23 blocks", np.ones(len(K), bool)), ("14 seen", np.array([k[0] != "G" for k in K])), ("9 of unseen_days_s2", np.array([k[0] == "G" for k in K]))):
                r = q[f"{a} - gauss, {lab}"] = paired((L[a] - L["gauss"])[w, 1], EFFECT)
                r["horizons"] = (L[a] - L["gauss"])[w].mean(0).round(5).tolist()
                mark = f"   S3 {'passes' if r['passed'] else 'fails'}" if src == "net" and a == best and lab == "23 blocks" else ""
                print(f"  {a:4s} - gauss, {lab:20s} {r['mean']:+.4f} [{r['lo']:+.4f}, {r['hi']:+.4f}] up in {r['up']} of {r['n']}, break-even correlation {r['break_even_zero']} / {r['break_even_effect']}{mark}")
        out["beside"][f"binance {src}"] = beside([s for k in K for s in N[k][src]], f"Binance, {src}")
    json.dump(dict(out, arm_for_S3=best, bitstamp=dict(level={a: V[a].mean(0).round(5).tolist() for a in ARMS}, tests=tests, years=years)), open(HERE / "out/report.json", "w"), indent=1)
