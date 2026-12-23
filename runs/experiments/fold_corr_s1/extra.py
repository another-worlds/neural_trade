"""fold_corr_s1, after the verdicts, descriptive: which part of R2 and R3 is one pair, how far apart folds must lie, does a win repeat, and the night's own intervals with longer runs.
python extra.py -> out/extra.{json,txt}"""
import json

import numpy as np
from run import HERE, PAIRS, Z, boot
from scipy.stats import t as student

SKILL = "direction: the skill itself, layout"
DIFF = [k for k in PAIRS if k != SKILL]
prod = lambda k, L: Z[k][:-L] * Z[k][L:]  # noqa: E731


def groups(n, step, size=261):
    """Groups of n blocks, step apart; every start that fits."""
    return [np.arange(i, i + n * step, step) for i in range(size - (n - 1) * step)]


def holds(v, idx, truth):
    x = v[idx]
    return abs(x.mean() - truth) <= student.ppf(.975, len(x) - 1) * x.std(ddof=1) / len(x) ** .5


def same_rho(cov, n):
    """The common correlation at which the t interval over n folds covers ``cov`` (D-090's formula)."""
    q = student.ppf(.975, n - 1)
    f = lambda r: 2 * student.cdf(q * ((1 - r) / (1 + (n - 1) * r)) ** .5, n - 1) - 1  # noqa: E731
    grid = np.linspace(0, .95, 951)
    return float(grid[np.argmin([abs(f(r) - cov) for r in grid])])


out = {}
out["distance 1, the ten or eleven differences between two models"] = boot(np.mean([prod(k, 1) for k in DIFF], 0))
out["distance 1, 30-day windows without the skill itself"] = boot(np.mean([prod(k, 1) for k in ("direction: indicators - returns, 30 days", "direction: indicators - returns, fresh 30 days", "direction: refit - layout")], 0))
out["distances 3 to 8, all differences"] = boot(np.mean([np.mean([prod(k, L)[:253] for L in range(3, 9)], 0) for k in DIFF], 0))
space = {}
for n in (5, 9, 14):
    for step in (1, 2, 3, 6, 12, 18, 24, 36, 52):
        if (n - 1) * step < 235:
            c = [float(np.mean([holds(PAIRS[k], g, PAIRS[k].mean()) for g in groups(n, step)])) for k in DIFF]
            space[f"{n} folds, {step} apart"] = dict(coverage=float(np.mean(c)), worst=min(c), same_as_correlation=same_rho(float(np.mean(c)), n), groups=len(groups(n, step)))
out["coverage by distance, without the skill itself"] = space
win = {}
for name, step in (("neighbours", 1), ("a year apart", 36)):
    hit = {k: [] for k in DIFF}
    for k in DIFF:
        v = PAIRS[k] * np.sign(PAIRS[k].mean())
        for g in groups(5, step):
            x = v[g]
            w = student.ppf(.975, 4) * x.std(ddof=1) / 5 ** .5
            rest = np.setdiff1d(np.arange(261), np.arange(g[0] - 3, g[-1] + 4) if step == 1 else g)
            if abs(x.mean()) > w:
                hit[k].append(np.sign(x.mean()) == np.sign(v[rest].mean()))
    win[name] = dict(clear=int(sum(len(h) for h in hit.values())), of=len(groups(5, step)) * len(DIFF), right=float(np.mean([np.mean(h) for h in hit.values() if h])), by_pair={k: (len(h), float(np.mean(h)) if h else None) for k, h in hit.items()})
out["a clear result over five folds has the sign of all the other blocks"] = win
own = {}
for k in DIFF:
    own[k] = {f"runs of {r}": boot(PAIRS[k], run=r) for r in (6, 12, 36)}
out["the night's intervals with longer runs of neighbours"] = own
# asked for by the lead's recomputation (13:43): R1 speaks for distances 3 to 8 only. What do the windows do at distance 1, where every pair shares training minutes?
LONG, SHORT = ["direction: indicators - returns, 365 days", "size: all - har, 365 days"], ["direction: indicators - returns, 30 days", "size: all - har, 20.8 days"]
far = lambda k: np.mean([prod(k, L)[:253] for L in range(3, 9)], 0)  # noqa: E731
out["distance 1, 365-day (97 % common) minus short windows (50 to 66 %)"] = boot(np.mean([prod(a, 1) - prod(b, 1) for a, b in zip(LONG, SHORT)], 0))
out["365-day windows, distance 1 minus distances 3 to 8"] = boot(np.mean([prod(a, 1)[:253] - far(a) for a in LONG], 0))
out["short windows, distance 1 minus distances 3 to 8"] = boot(np.mean([prod(b, 1)[:253] - far(b) for b in SHORT], 0))
# windows of at most 30 days: three blocks apart they share no training minute at all
FREE = ["direction: indicators - returns, 30 days", "direction: indicators - returns, fresh 30 days", "direction: refit - layout", "size: all - har, 20.8 days", "size: refit - layout"]
out["windows without a common minute, distances 3 to 8"] = boot(np.mean([far(k) for k in FREE], 0))
out["coverage, windows of at most 30 days"] = free = {f"{n} folds, {step} apart": float(np.mean([np.mean([holds(PAIRS[k], g, PAIRS[k].mean()) for g in groups(n, step)]) for k in FREE])) for n in (5, 9, 14) for step in (1, 3, 12)}
win["neighbours"]["pooled"] = float(sum(c * r for c, r in win["neighbours"]["by_pair"].values() if c) / win["neighbours"]["clear"])
win["a year apart"]["pooled"] = float(sum(c * r for c, r in win["a year apart"]["by_pair"].values() if c) / win["a year apart"]["clear"])
json.dump(out, open(HERE / "out/extra.json", "w"), indent=1)
s = lambda c, d=3: f"{c['mean']:+.{d}f} [{c['lo']:+.{d}f}, {c['hi']:+.{d}f}]"  # noqa: E731
L = [f"{k:70} {s(v)}" for k, v in out.items() if "mean" in v] + [""]
L += [f"{k:24} coverage {v['coverage']:.3f}, worst pair {v['worst']:.2f}, as if the folds correlated {v['same_as_correlation']:.2f} ({v['groups']} groups)" for k, v in space.items()] + [""]
L += ["coverage, windows of at most 30 days: " + "; ".join(f"{k} {v:.3f}" for k, v in free.items())]
L += [f"{k}: {v['clear']} clear results of {v['of']} groups; {100 * v['right']:.0f} % (mean over the pairs; {100 * v['pooled']:.0f} % of all clear results) have the sign of the other blocks; " + ", ".join(f"{q.split(': ')[0][0]}:{q.split(': ')[1]} {b[0]}/{'-' if b[1] is None else format(b[1], '.2f')}" for q, b in v["by_pair"].items()) for k, v in win.items()] + [""]
L += [f"{k:50} " + "; ".join(f"{r} {s(c, 4)}" for r, c in v.items()) for k, v in own.items()]
(HERE / "out/extra.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
print("\n".join(L))
