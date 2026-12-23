"""luck_line_s1: the rules L1 to L6 of SPEC.md from the stored parts. python report.py -> out/report.{json,txt}. No market is simulated here."""
import json
from pathlib import Path

import numpy as np
from scipy.stats import f as fisher, t as student

HERE, DATA = Path(__file__).resolve().parent, Path("D:/Разобрать/nt/nt_hyp_data/luck")
RULES = ("ta_ma_cross", "ta_rsi", "ta_bollinger")
FIRST = [("hygiene", 0), ("again", 0), ("ratio_floor", 0), ("window_sigma", 0), ("lr2p5e4", 0), ("lr5e4", 0), ("ws_lr2p5e4", 0), ("ws_lr5e4", 0)]
OTHER = [("old", 0), ("skipfix", 0), ("noLET", 0), ("noTIN", 0), ("noVC", 0), ("compact", 0)]
SHARED, YEAR, PLAN, K = (-2, -4, -6, -8, -10), 525_600.0, 2 * 7236, 17
g, L, J = np.random.default_rng(0), [], {}
get = lambda name: json.load(open(HERE / f"out/{name}.json", encoding="utf-8"))  # noqa: E731


def say(*x):
    L.append(" ".join(str(q) for q in x))


def share(hit):
    """A share and its 95% interval (Wilson)."""
    p, n, z = float(np.mean(hit)), len(hit), 1.959964
    m, w = (p + z * z / 2 / n) / (1 + z * z / n), z * (p * (1 - p) / n + z * z / 4 / n / n) ** .5 / (1 + z * z / n)
    return p, m - w, m + w


def runs(q, run, n=20000):
    """Mean of a series with the 95% interval from runs of neighbouring values."""
    m = len(q)
    s = g.integers(0, m - run + 1, (n, -(-m // run)))
    d = q[(s[:, :, None] + np.arange(run)).reshape(n, -1)[:, :m]].mean(1)
    return float(q.mean()), *(float(v) for v in np.percentile(d, [2.5, 97.5]))


def tci(q):
    w = student.ppf(.975, len(q) - 1) * q.std(ddof=1) / len(q) ** .5
    return float(q.mean()), float(q.mean() - w), float(q.mean() + w)


N, NETS, REAL, own = get("null"), get("nets"), get("real"), np.load(DATA / "nets.npz")["own"].astype(float)
at = {(r["set"], r["net"], r["fold"], r["seed"]): i for i, r in enumerate(NETS)}


def cells(rows, fold, kind="A"):
    """The stored cells of these networks on one block. They must score the same minutes: two of the networks that SPEC.md names (``noprobe``, two seeds) lie on other blocks and are left out of every comparison between networks."""
    q = [at[kind, n, fold, s] for n, s in rows]
    assert len({(NETS[i]["first"], NETS[i]["last"]) for i in q}) == 1, (kind, fold, "the networks score different minutes")
    return q


say(f"markets without memory: {len(N)}; stored cells of networks: {len(NETS)}; sweeps on real days: {len(REAL['sweeps'])}\n")

# L1: how often the check calls the best of 17 blind trials better than luck
J["L1"] = {r: share([m[r]["p"] <= .05 for m in N]) for r in RULES}
ok = {r: v[0] <= .06 for r, v in J["L1"].items()}
for r, v in J["L1"].items():
    say(f"L1 {r:13} called better than luck in {100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}] of the sweeps; at the 1% level {100 * np.mean([m[r]['p'] <= .01 for m in N]):.1f}%")
v = share([m["all"]["p"] <= .05 for m in N])
say(f"   the three rules together ({N[0]['all']['n']} trials): {100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}]\nL1 {'HOLDS' if all(ok.values()) else 'FAILS'}")
J["L1 holds"] = all(ok.values())
if (HERE / "out/null_random.json").exists():                                # after the results: the same check on settings that learn nothing from one another
    Q = get("null_random")
    J["L1 random settings"] = {r: share([m[r]["p"] <= .05 for m in Q]) for r in RULES}
    J["best of random settings"] = {r: dict(mean=float(np.mean([m[r]["best"] for m in Q])), line=float(np.quantile([m[r]["best"] for m in Q], .95)), check_mean=float(np.mean([m[r]["luck_mean"] for m in Q])),
                                            check_line=float(np.median([m[r]["line"] for m in Q]))) for r in RULES}
    for r, v in J["L1 random settings"].items():
        w = J["best of random settings"][r]
        say(f"   settings drawn at random, {r:13} {100 * v[0]:.1f}% [{100 * v[1]:.1f}, {100 * v[2]:.1f}] of {len(Q)}; the best is {w['mean']:.1f} on average and passes {w['line']:.1f} once in twenty, the check says {w['check_mean']:.1f} and {w['check_line']:.1f}")
if (DATA / "single.npy").exists():                                     # after the results: one blind trial. Its profit is zero on average; is its Sharpe ratio?
    J["single"], Q = {}, np.load(DATA / "single.npy").astype(float)
    for k, r in enumerate(RULES):
        S1, P1, V1, n1 = Q[:, k].T
        S1, P1, V1 = S1[n1 >= 1], P1[n1 >= 1], V1[n1 >= 1]
        z, lim = P1 / V1.mean() ** .5, 1.645 * (YEAR / PLAN) ** .5
        J["single"][r] = dict(n=len(S1), sharpe=float(S1.mean()), se=float(S1.std() / len(S1) ** .5), profit=float(z.mean()), profit_se=float(z.std() / len(z) ** .5), above=float(np.mean(S1 > lim)), below=float(np.mean(S1 < -lim)),
                              likeness=float(np.corrcoef(P1, V1)[0, 1]))
        q = J["single"][r]
        say(f"   one blind trial, {r:13} ({q['n']} markets): Sharpe ratio {q['sharpe']:+.2f} (s.e. {q['se']:.2f}), profit {q['profit']:+.3f} of its spread (s.e. {q['profit_se']:.3f}); profit and the size of the bets correlate {q['likeness']:+.2f}; "
            f"above the upper 5% line in {100 * q['above']:.1f}%, below the lower one in {100 * q['below']:.1f}%")
say("")

# the arms of the rules: what the best of the project's own 17 trials reaches without any skill
arm = {}
for r in (*RULES, "all"):
    b = np.array([m[r]["best"] for m in N])
    arm[r] = dict(mean=float(b.mean()), se=float(b.std(ddof=1) / len(b) ** .5), line=float(np.quantile(b, .95)), check_line=float(np.median([m[r]["line"] for m in N])), check_mean=float(np.mean([m[r]["luck_mean"] for m in N])),
                  trials=float(np.mean([m[r]["n"] for m in N])), one=float(np.std([m[r]["one"] for m in N])) if r != "all" else None, alike=float(np.mean([m[r]["alike"] for m in N])) if r != "all" else None)


# the network arm: how alike the profits of two settings are on a market without memory, and what the best of 17 such trials reaches
def like(rows, folds, kind="A"):
    """[folds, n, n] likeness of the rows' profits: sum(x y) / sqrt(sum(x^2) sum(y^2)) of the returns per minute; no number where a network made no trade in the block."""
    out = []
    for f in folds:
        X = own[cells(rows, f, kind)]
        d = np.sqrt((X * X).sum(1))
        d[d == 0] = np.nan
        out.append(X @ X.T / np.outer(d, d))
    return np.array(out)


off = lambda M: np.nanmean(M[..., ~np.eye(M.shape[-1], dtype=bool)], -1)  # noqa: E731
Z = g.standard_normal((200_000, K))
E17, SD = float(Z.max(1).mean()), (YEAR / PLAN) ** .5
best17 = np.sort(Z.max(1))
arms = {}
for name, rows in (("first reading, eight networks", FIRST), ("second reading, all fourteen", FIRST + OTHER)):
    M = like(rows, SHARED)
    n = len(rows)
    pair = np.nanmean(M, 0)                                                 # over the blocks in which both traded
    rho = float(off(pair))
    say(f"{name}: blocks without a trade {', '.join(f'{r[0]} {f}' for i, r in enumerate(rows) for f, q in zip(SHARED, M) if np.isnan(q[i, i])) or 'none'}")
    B = []
    for _ in range(4000):                                                   # draw the networks and the blocks again; a pair of a network with itself is left out
        i, f = g.integers(0, n, n), g.integers(0, len(SHARED), len(SHARED))
        a = i[:, None] != i[None]
        B.append(np.nanmean(M[f][:, i][:, :, i][:, a]))
    lo, hi = np.percentile(B, [2.5, 97.5])
    G = g.standard_normal(200_000)
    S = SD * (rho ** .5 * G + (1 - rho) ** .5 * Z.max(1))
    # the real networks as they are, against as many equally alike ones: is one number for the likeness enough?
    np.fill_diagonal(pair, 1.0)
    ev, vec = np.linalg.eigh(pair)
    C = vec * np.sqrt(np.maximum(ev, 0))
    q = g.standard_normal((100_000, n))
    arms[name] = dict(rho=rho, lo=float(lo), hi=float(hi), mean=float(S.mean()), line=float(np.quantile(S, .95)), mean_lo=SD * (1 - hi) ** .5 * E17, mean_hi=SD * (1 - lo) ** .5 * E17,
                      draws=[SD * (1 - b) ** .5 * E17 for b in B], check=(float(SD * (q @ C.T).max(1).mean()), float(SD * (1 - rho) ** .5 * q.max(1).mean())))
net = arms["first reading, eight networks"]
J["arms"] = dict(rules=arm, nets={k: {a: b for a, b in v.items() if a != "draws"} for k, v in arms.items()}, one_trial_sd=SD, best_of_17=E17)
say(f"a single trial without skill, two blocks of 7,236 minutes: Sharpe ratio 0 with a spread of {SD:.1f}; measured on the rules {', '.join(format(arm[r]['one'], '.1f') for r in RULES)}")
for r, a in arm.items():
    say(f"best of {a['trials']:.0f} {'(three rules)' if r == 'all' else r:13}: on average {a['mean']:.1f} (s.e. {a['se']:.2f}), one sweep in twenty passes {a['line']:.1f}; the check says {a['check_mean']:.1f} and {a['check_line']:.1f}"
        + (f"; two trials are {a['alike']:.2f} alike" if r != "all" else ""))
for k, a in arms.items():
    say(f"best of 17 networks, {k}: likeness {a['rho']:.2f} [{a['lo']:.2f}, {a['hi']:.2f}]; on average {a['mean']:.1f} [{a['mean_lo']:.1f}, {a['mean_hi']:.1f}], one in twenty passes {a['line']:.1f}; one number for the likeness against the real matrix {a['check'][1]:.2f} and {a['check'][0]:.2f}")
lines = {**{r: arm[r]["line"] for r in RULES}, "network": net["line"]}
J["L2"] = dict(lines=lines, holds=min(lines.values()) > 6.2)
say(f"L2 {'HOLDS' if J['L2']['holds'] else 'FAILS'}: the lowest 5% line of an arm is {min(lines.values()):.1f}, the board's highest Sharpe ratio is 6.2")
# how many development days would show a real Sharpe ratio S of one of the 17 settings: S must reach the line (half of the cases) or pass it by 0.84 spreads (four fifths); every spread is 1 / sqrt(years)
J["years to see"] = {k: {S: [(v / SD / S) ** 2, ((v / SD + .8416) / S) ** 2] for S in (1, 2, 3, 5)} for k, v in lines.items()}
for k, v in J["years to see"].items():
    say(f"   {k}: the line is {lines[k] / SD:.2f} spreads of one trial; development days needed to pass it: " + "; ".join(f"Sharpe {S}: {q[0]:.2f} years in half of the cases, {q[1]:.2f} in four fifths" for S, q in v.items()))
say("")

J["L3"] = {}
for k, a in arms.items():
    for r in RULES:
        b = np.array([m[r]["best"] for m in N])
        d = np.array([b[g.integers(0, len(b), len(b))].mean() - x for x in a["draws"]])
        J["L3"][f"{r}, {k}"] = dict(diff=arm[r]["mean"] - a["mean"], lo=float(np.percentile(d, 2.5)), hi=float(np.percentile(d, 97.5)))
hit = [q for k, q in J["L3"].items() if "first" in k and abs(q["diff"]) > 1 and q["lo"] * q["hi"] > 0]
for k, q in J["L3"].items():
    say(f"L3 {k}: the rule's best is luckier by {q['diff']:+.1f} [{q['lo']:+.1f}, {q['hi']:+.1f}]")
J["L3 holds"] = bool(hit)
say(f"L3 {'HOLDS' if hit else 'FAILS'}\n")

# L4: the top five trained again from three seeds, on the same days
five, nine = [f for f in range(-10, -5)], list(range(-10, -1))
same = {"hygiene, five blocks, three seeds": off(like([("hygiene", s) for s in (0, 1, 2)], five, "B")), "the network before D-073, five blocks, three seeds": off(like([("old", s) for s in (0, 1, 2)], five, "B")),
        "today's network without the probe, nine blocks, two seeds": off(like([("noprobe", 0), ("noprobe", 1)], nine))}
rs = float(np.mean(np.r_[same["hygiene, five blocks, three seeds"], same["today's network without the probe, nine blocks, two seeds"]]))


def rerun(rho, rs, n=200_000):
    """Settings alike by rho, seeds of one setting by rs (at least rho): the first winner's luck, and what the best of the top five has after three seeds (new ones; or the first run and two new ones)."""
    rs = max(rs, rho)
    G, S, E = g.standard_normal((n, 1)), g.standard_normal((n, K)), g.standard_normal((n, K, 4))
    x = rho ** .5 * G[..., None] + (rs - rho) ** .5 * S[..., None] + (1 - rs) ** .5 * E
    top = np.argsort(-x[..., 0], 1)[:, :5]
    y = np.take_along_axis(x, top[..., None], 1)
    a, new, own3 = x[..., 0].max(1), y[..., 1:].mean(-1).max(1), y[..., :3].mean(-1).max(1)
    return SD * a.mean(), SD * new.mean(), SD * own3.mean(), SD * float(np.quantile(own3, .95))


J["L4"] = {}
for k, v in same.items():
    say(f"L4 likeness of one setting trained again: {v.mean():.2f} (blocks from {v.min():.2f} to {v.max():.2f}), {k}")
for k, a in arms.items():
    q = rerun(a["rho"], rs)
    J["L4"][k] = dict(rho=a["rho"], seeds=rs, first=q[0], new=q[1], with_first=q[2], kept=q[1] / q[0], kept_with_first=q[2] / q[0], line_after=q[3])
    say(f"   {k}: the winner's luck {q[0]:.1f}; as the engine trains again (the search's run is one of the three seeds) {q[2]:.1f} ({100 * q[2] / q[0]:.0f}%), one sweep in twenty still passes {q[3]:.1f}; with three new seeds {q[1]:.1f} ({100 * q[1] / q[0]:.0f}%)")
low = float(min(v.mean() for k, v in same.items() if "before" not in k))
q = rerun(net["rho"], low)
J["L4 lowest"] = q[2] / q[0]
one = J["L4"]["first reading, eight networks"]
J["L4 holds"] = dict(engine=one["kept_with_first"] >= .5, new_seeds=one["kept"] >= .5)
say(f"   with the lower of the two likenesses of seeds ({low:.2f}): {100 * q[2] / q[0]:.0f}% as the engine does it\nL4 {'HOLDS' if one['kept_with_first'] >= .5 else 'FAILS'} as the engine trains again, {'HOLDS' if one['kept'] >= .5 else 'FAILS'} with three new seeds\n")

if (HERE / "out/cross.json").exists():                                      # after the results: the order of the arms when nobody can do anything, and what kind of trader the network is
    J["cross"] = Q = get("cross")
    say("nobody can do anything (17 random settings per rule, profits as alike as on the real blocks): the rule's best beats the network's winner after its re-run in " + ", ".join(f"{100 * v:.0f}% ({r})" for r, v in Q["rules_win"].items())
        + f"; by block {', '.join(format(100 * v, '.0f') for v in Q['by_block'])}%")
    say("   likeness of the profits of random settings and of today's network: " + ", ".join(f"{r} {v:+.2f}" for r, v in Q["likeness"].items()))
    for name, v in Q["textbook"].items():
        say(f"   {name:26} and today's network: " + "; ".join(f"{k} {np.mean(x):+.2f} (blocks from {min(x):+.2f} to {max(x):+.2f})" for k, x in v.items()))
    say("")

# L5: ten real days choose, the other blocks judge
J["L5"], held = {}, []
for m, name in (("bin", "Binance"), ("bit", "Bitstamp since 2021")):
    T = {(q["block"], q["rule"]): np.array(q["sharpe"]) for q in REAL["typical"] if q["market"] == m}
    n = 1 + max(i for i, _ in T)
    D, W, A = np.zeros((3, n, n)), [], []
    for q in REAL["sweeps"]:
        if q["market"] != m:
            continue
        i, r = q["block"], RULES.index(q["rule"])
        D[r, i] = np.array(q["there"]) - np.array([T[j, q["rule"]].mean() for j in range(n)])
        o = [j for j in range(n) if j != i]
        W.append((r, i, float(np.mean(np.array(q["there"])[o])), q["best"], q["p"]))
    keep = ~np.eye(n, dtype=bool)
    by = np.array([[D[r, i][keep[i]].mean() for i in range(n)] for r in range(3)])
    f = (lambda x: tci(x)) if m == "bin" else (lambda x: runs(x, 6))
    c = f(by.mean(0))
    two = []                                                                # both the sweeps' blocks and the judging blocks drawn again, in runs of six
    s = 6 if m == "bit" else 1
    P = D.mean(0)
    for _ in range(4000):
        i, j = ((g.integers(0, n - s + 1, -(-n // s))[:, None] + np.arange(s)).ravel()[:n] for _ in range(2))
        k = i[:, None] != j[None]
        two.append(P[np.ix_(i, j)][k].mean())
    J["L5"][name] = dict(blocks=n, mean=c[0], lo=c[1], hi=c[2], both=[float(v) for v in np.percentile(two, [2.5, 97.5])], rules={r: f(by[k]) for k, r in enumerate(RULES)}, best=float(np.mean([w[3] for w in W])),
                         winner_there=float(np.mean([w[2] for w in W])), better_than_luck=float(np.mean([w[4] <= .05 for w in W])), above_62=float(np.mean([w[3] > 6.2 for w in W])),
                         typical={r: float(np.mean([T[j, r].mean() for j in range(n)])) for r in RULES})
    q = J["L5"][name]
    held.append(c[1] <= 0 <= c[2])
    say(f"L5 {name}, {n} sweeps per rule: the winner had {q['best']:.1f} on its ten days and {q['winner_there']:+.2f} on the other blocks; against the average setting {c[0]:+.2f} [{c[1]:+.2f}, {c[2]:+.2f}] "
        f"(judging blocks drawn too: [{q['both'][0]:+.2f}, {q['both'][1]:+.2f}])")
    say("   " + "; ".join(f"{r} {v[0]:+.2f} [{v[1]:+.2f}, {v[2]:+.2f}], average setting {q['typical'][r]:+.2f}" for r, v in q["rules"].items()))
    say(f"   {100 * q['above_62']:.0f}% of the sweeps show a winner above 6.2; the check calls {100 * q['better_than_luck']:.0f}% of them better than luck")
J["L5 holds"] = all(held)
say(f"L5 {'HOLDS' if all(held) else 'FAILS'}\n")

# L6: which measure tells networks apart
SET = [("old", 0), ("skipfix", 0), ("hygiene", 0), ("noLET", 0), ("noTIN", 0), ("noVC", 0), ("compact", 0)]
J["L6"] = {}
for name, rows in (("seven networks", SET), ("without the two from before D-073", SET[2:])):
    for key, what in (("sharpe", "Sharpe ratio at cost 0"), ("sharpe10", "Sharpe ratio after 10 bps per side"), ("auc", "direction AUC"), ("crpss", "CRPS skill")):
        X = np.array([[NETS[i][key] for i in cells(rows, f)] for f in nine]).T
        a, b = X.shape
        e = X - X.mean(1, keepdims=True) - X.mean(0, keepdims=True) + X.mean()
        between, rest = b * X.mean(1).var(ddof=1), (e ** 2).sum() / ((a - 1) * (b - 1))
        F, d = between / rest, (a - 1, (a - 1) * (b - 1))
        lo, hi = F / fisher.ppf(.975, *d), F / fisher.ppf(.025, *d)
        s2 = max(0.0, (between - rest) / b)
        J["L6"][f"{what}, {name}"] = dict(F=float(F), lo=float(lo), hi=float(hi), p=float(fisher.sf(F, *d)), blocks=float(4 * rest / s2) if s2 > 0 else None, ranks=bool(lo > 1), spread=float(s2 ** .5), noise=float(rest ** .5))
        q = J["L6"][f"{what}, {name}"]
        say(f"L6 {what:34} {name:34} F {F:6.2f} [{lo:.2f}, {hi:.2f}] {'ranks' if lo > 1 else 'does not rank'}; spread of the networks {q['spread']:.4f}, noise of one block {q['noise']:.4f}, blocks for four fifths {'none' if q['blocks'] is None else format(q['blocks'], '.0f')}")
say("")

# other designs: 5 to 23 blocks of 14,851 minutes, 17 to 100 settings of a rule, and the formula
if (DATA / "designs.npy").exists():
    D = np.load(DATA / "designs.npy").astype(float)                                            # [markets, blocks, 3 x 100 settings]
    J["designs"] = []
    for n in (5, 9, 14, 23):
        m = D[:, :n].mean(1)
        sd1 = (YEAR / (n * 14851)) ** .5
        for r, name in enumerate(RULES):
            x = m[:, 100 * r:100 * r + 100]
            rho = float(np.nanmean(np.corrcoef(x.T)[~np.eye(100, dtype=bool)]))
            for k in (17, 50, 100):
                b = x[:, :k].max(1)
                e = np.sort(g.standard_normal((50_000, k)).max(1)).mean()
                J["designs"].append(dict(blocks=n, rule=name, trials=k, mean=float(b.mean()), line=float(np.quantile(b, .95)), rho=rho, formula=float(sd1 * (1 - rho) ** .5 * e)))
    for n in (5, 9, 14, 23):
        for k in (17, 50, 100):
            q = [d for d in J["designs"] if d["blocks"] == n and d["trials"] == k]
            say(f"designs {n:2} blocks, {k:3} random settings: average best {', '.join(format(d['mean'], '.1f') for d in q)}; one in twenty passes {', '.join(format(d['line'], '.1f') for d in q)}; formula for the average {', '.join(format(d['formula'], '.1f') for d in q)}")
    say(f"   likeness of two random settings: {', '.join(format(d['rho'], '.2f') for d in J['designs'] if d['blocks'] == 23 and d['trials'] == 17)}")
if (HERE / "out/boards.json").exists():
    J["boards"] = {k: {a: b for a, b in v.items() if a != "table"} for k, v in get("boards").items()}
    for k, v in J["boards"].items():
        say(f"the board of set {k}: {v['rows']} rows on {v['blocks']} blocks; the best, {v['best']}, has {v['sharpe']:.1f}; luck alone gives {v['luck_mean']:.1f} on average and passes {v['line']:.1f} once in twenty; p = {v['p']:.3f}")
(HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1, default=lambda q: q.item())
print("\n".join(L))
