"""fold_corr_s1: see SPEC.md. python run.py -> out/report.{json,txt}; reads stored scores only."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import t as student

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
F = json.load(open(EXP / "freshness_s1/out/blocks.json"))
H = json.load(open(EXP / "har_plus_s1/out/bitstamp.json"))
assert list(F) == [r["day"] for r in H] and len(F) == 261
f = lambda w, m: np.array([b[w][m][1] for b in F.values()], float)  # noqa: E731
h = lambda a: np.array([(lambda v: v[1] if len(v) == 3 else v[0])(r["arms"][a]["crpss"]) for r in H], float)  # noqa: E731
PAIRS = {
    "direction: indicators - returns, 30 days": f("layout", "ind") - f("layout", "ret"), "direction: indicators - returns, fresh 30 days": f("fresh", "ind") - f("fresh", "ret"),
    "direction: indicators - returns, 90 days": f("long_90", "ind") - f("long_90", "ret"), "direction: indicators - returns, 365 days": f("long_365", "ind") - f("long_365", "ret"),
    "direction: refit - layout": f("refit", "ind") - f("layout", "ind"), "direction: 365 days - layout": f("long_365", "ind") - f("layout", "ind"), "direction: the skill itself, layout": f("layout", "ind") - .5,
    "size: all - har, 20.8 days": h("all") - h("har"), "size: all - har, 365 days": h("all_year") - h("har_year"), "size: trees - har, 365 days": h("trees_year") - h("har_year"), "size: har, 365 - 20.8 days": h("har_year") - h("har"),
    "size: refit - layout": f("refit", "size") - f("layout", "size")}
LAGS = range(1, 37)
Z = {k: (v - v.mean()) / v.std() for k, v in PAIRS.items()}
rng = np.random.default_rng(0)


def boot(q, run=12, n=10000):
    """Mean of a series and its 95% interval from runs of neighbouring values."""
    m = len(q)
    s = rng.integers(0, m - run + 1, (n, -(-m // run)))
    d = q[(s[:, :, None] + np.arange(run)).reshape(n, -1)[:, :m]].mean(1)
    return dict(mean=float(q.mean()), lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))


prod = lambda k, L: Z[k][:-L] * Z[k][L:]  # noqa: E731
far = lambda k: np.mean([prod(k, L)[:261 - 8] for L in range(3, 9)], 0)  # noqa: E731
curve = {k: {L: float(prod(k, L).mean()) for L in LAGS} for k in PAIRS}
half = ["direction: indicators - returns, 30 days", "direction: indicators - returns, fresh 30 days", "direction: refit - layout", "direction: the skill itself, layout"]
long_, short = ["direction: indicators - returns, 365 days", "size: all - har, 365 days"], ["direction: indicators - returns, 30 days", "size: all - har, 20.8 days"]
R1 = boot(np.mean([far(a) - far(b) for a, b in zip(long_, short)], 0))
R2 = boot(np.mean([prod(k, 1) for k in half], 0))


def coverage(v, n, spread=False):
    """Shares of groups of n blocks whose 95% t interval contains the mean of all blocks and the mean of the year around the group."""
    N, g = len(v), len(v) // n
    out = []
    for i in range(g):
        idx = np.arange(i, i + n * g, g) if spread else np.arange(i * n, i * n + n)
        x = v[idx]
        w = student.ppf(.975, n - 1) * x.std(ddof=1) / n ** .5
        a = min(max(i * n + n // 2 - 18, 0), N - 36)
        out.append((abs(x.mean() - v.mean()) <= w, None if spread else abs(x.mean() - v[a:a + 36].mean()) <= w))
    return np.array(out, object)


cov = {n: {k: dict(all=float(np.mean([bool(r[0]) for r in coverage(v, n)])), year=float(np.mean([bool(r[1]) for r in coverage(v, n)])), spread=float(np.mean([bool(r[0]) for r in coverage(v, n, True)]))) for k, v in PAIRS.items()} for n in (5, 9, 14)}
five = np.mean([coverage(v, 5)[:, 0].astype(float) for v in PAIRS.values()], 0)
R3 = boot(five, run=3)
rules = dict(R1=R1["hi"] < .30, R2=R2["hi"] < .33, R3=R3["mean"] >= .90)
beside = {f"distance 1, {k}": boot(prod(k, 1)) for k in PAIRS} | {f"distances 3 to 8, {k}": boot(far(k)) for k in PAIRS} | {f"distances 3 to 8, {a} minus {b}": boot(far(a) - far(b)) for a, b in zip(long_, short)}
out = dict(rules=rules, R1=R1, R2=R2, R3=R3, curve=curve, coverage=cov, mean_coverage={n: {w: float(np.mean([c[w] for c in cov[n].values()])) for w in ("all", "year", "spread")} for n in cov}, beside=beside,
           sd={k: float(v.std(ddof=1)) for k, v in PAIRS.items()}, mean={k: float(v.mean()) for k, v in PAIRS.items()})
json.dump(out, open(HERE / "out/report.json", "w"), indent=1)
s = lambda c: f"{c['mean']:+.3f} [{c['lo']:+.3f}, {c['hi']:+.3f}]"  # noqa: E731
L = [f"R1 {'holds' if rules['R1'] else 'fails'}: 365-day minus short windows, distances 3 to 8: {s(R1)}", f"R2 {'holds' if rules['R2'] else 'fails'}: distance 1, 66 % common: {s(R2)}", f"R3 {'holds' if rules['R3'] else 'fails'}: coverage of five neighbours: {s(R3)}", ""]
L += [f"{'correlation at distance':50}" + "".join(f"{q:>7}" for q in (1, 2, 3, 4, 5, 6, 8, 12, 18, 24, 36))] + [f"{k:50}" + "".join(f"{curve[k][q]:+7.2f}" for q in (1, 2, 3, 4, 5, 6, 8, 12, 18, 24, 36)) for k in PAIRS] + [""]
L += [f"{k:100} {s(v)}" for k, v in beside.items()] + [""]
L += [f"coverage of the 95 % t interval, n = {n}: the mean of all blocks {c['all']:.3f}, of the year around {c['year']:.3f}; spread folds, the mean of all {c['spread']:.3f}" for n, c in out["mean_coverage"].items()]
L += [f"  n = 5, {k:50} all {c['all']:.2f}, year {c['year']:.2f}, spread {c['spread']:.2f}" for k, c in cov[5].items()]
(HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
