"""The lead's own recomputation of fold_corr_s1 from its two input files (no import of its scripts)."""
import json, sys
import numpy as np
from scipy import stats

E = sys.argv[1]
fr = json.load(open(E + "/freshness_s1/out/blocks.json", encoding="utf-8"))
hp = {r["day"]: r for r in json.load(open(E + "/har_plus_s1/out/bitstamp.json", encoding="utf-8"))}
days = sorted(fr)
assert days == sorted(hp) and len(days) == 261


def d(win, model):          # h1 value of a direction or size score
    return np.array([fr[k][win][model][1] for k in days], float)


def s(arm):
    out = []
    for k in days:
        v = hp[k]["arms"][arm]["crpss"]
        out.append(v[1] if len(v) == 3 else v[0])
    return np.array(out, float)


pairs = {
    "dir ind-ret 30d": d("layout", "ind") - d("layout", "ret"),
    "dir ind-ret fresh": d("fresh", "ind") - d("fresh", "ret"),
    "dir ind-ret 90d": d("long_90", "ind") - d("long_90", "ret"),
    "dir ind-ret 365d": d("long_365", "ind") - d("long_365", "ret"),
    "dir refit-layout": d("refit", "ind") - d("layout", "ind"),
    "dir 365d-layout": d("long_365", "ind") - d("layout", "ind"),
    "size all-har 20.8d": s("all") - s("har"),
    "size all-har 365d": s("all_year") - s("har_year"),
    "size trees-har 365d": s("trees_year") - s("har_year"),
    "size har 365-20.8d": s("har_year") - s("har"),
    "size refit-layout": d("refit", "size") - d("layout", "size"),
}
skill = d("layout", "ind") - 0.5


def rho(v, L):              # moment estimate around the overall mean, mean of the available products
    c = v - v.mean()
    return float(np.mean(c[:-L] * c[L:]) / np.mean(c * c))


print("lag  mean of 11 pairs   min    max   | the skill itself")
for L in (1, 2, 3, 4, 6, 8, 12, 18, 24, 36):
    r = [rho(v, L) for v in pairs.values()]
    print(f"{L:3d}  {np.mean(r):+.3f}            {min(r):+.2f}  {max(r):+.2f}  | {rho(skill, L):+.2f}")

# moving-block bootstrap of the lag-L product means (runs of 12), written here from scratch
rng = np.random.default_rng(20261223)


def mbb(q, run=12, n=10000):
    m = len(q)
    k = int(np.ceil(m / run))
    st = rng.integers(0, m - run + 1, size=(n, k))
    idx = (st[..., None] + np.arange(run)).reshape(n, k * run)[:, :m]
    b = q[idx].mean(axis=1)
    return q.mean(), *np.percentile(b, [2.5, 97.5])


z = lambda v: (v - v.mean()) / v.std()
prod = lambda v, L: z(v)[:-L] * z(v)[L:]
far = lambda v: np.mean([prod(v, L)[:261 - 8] for L in range(3, 9)], axis=0)
nb = np.mean([prod(v, 1) for v in pairs.values()], axis=0)
print("neighbours, 11 pairs: %+.3f [%+.3f, %+.3f]" % mbb(nb))
print("distances 3-8, 11 pairs: %+.3f [%+.3f, %+.3f]" % mbb(np.mean([far(v) for v in pairs.values()], axis=0)))
r1 = 0.5 * (far(pairs["dir ind-ret 365d"]) - far(pairs["dir ind-ret 30d"]) + far(pairs["size all-har 365d"]) - far(pairs["size all-har 20.8d"]))
print("R1 (365 d minus short, distances 3-8): %+.3f [%+.3f, %+.3f]" % mbb(r1))
r2 = np.mean([prod(v, 1) for v in (pairs["dir ind-ret 30d"], pairs["dir ind-ret fresh"], pairs["dir refit-layout"], skill)], axis=0)
print("R2 (neighbours, 66%% common, 4 pairs): %+.3f [%+.3f, %+.3f]" % mbb(r2))
r2b = np.mean([prod(v, 1) for v in (pairs["dir ind-ret 30d"], pairs["dir ind-ret fresh"], pairs["dir refit-layout"])], axis=0)
print("   without the skill itself: %+.3f [%+.3f, %+.3f]" % mbb(r2b))


def cover(v, n, gap):       # all overlapping groups of n blocks, `gap` places apart; share of 95% t intervals that hold the mean of all blocks
    span = (n - 1) * gap
    g = np.array([v[i:i + span + 1:gap] for i in range(len(v) - span)])
    hw = stats.t.ppf(.975, n - 1) * g.std(axis=1, ddof=1) / np.sqrt(n)
    ok = np.abs(g.mean(axis=1) - v.mean()) <= hw
    clear = np.abs(g.mean(axis=1)) > hw
    # the sign: against the mean of the blocks outside the group
    tot = v.sum()
    rest = (tot - g.sum(axis=1)) / (len(v) - n)
    same = np.sign(g.mean(axis=1)) == np.sign(rest)
    return ok.mean(), (same & clear).sum(), clear.sum()


def rho_eq(cov, n):         # the common correlation that gives a t interval this coverage
    q = stats.t.ppf(.975, n - 1)
    r = stats.t.ppf(.5 + cov / 2, n - 1)
    f = (q / r) ** 2        # = (1+(n-1)rho)/(1-rho)
    return (f - 1) / (f + n - 1)


print("\ncoverage of the mean of all years, 11 pairs (the common correlation with the same coverage)")
for gap in (1, 3, 6, 12, 36):
    row = []
    for n in (5, 9, 14):
        if (n - 1) * gap >= 261 - 20:
            row.append("   -   "); continue
        c = [cover(v, n, gap) for v in pairs.values()]
        m = np.mean([x[0] for x in c])
        row.append(f"{100 * m:4.1f}% ({rho_eq(m, n):.2f}); sign {100 * sum(x[1] for x in c) / max(1, sum(x[2] for x in c)):.0f}% of {sum(x[2] for x in c)}")
    print(f"  {gap:2d} places apart:", " | ".join(row))
sep = [np.mean([abs(v[i * 5:i * 5 + 5].mean() - v.mean()) <= stats.t.ppf(.975, 4) * v[i * 5:i * 5 + 5].std(ddof=1) / 5 ** .5 for i in range(52)]) for v in list(pairs.values()) + [skill]]
print(f"52 separate groups of five neighbours: 12 series {100 * np.mean(sep):.1f}%, 11 pairs {100 * np.mean(sep[:-1]):.1f}%")

# a check of the machinery: independent draws must give 95%
fake = rng.standard_normal((400, 261))
print(f"independent draws, 5 neighbours: {100 * np.mean([cover(v, 5, 1)[0] for v in fake]):.1f}% (nominal 95)")
