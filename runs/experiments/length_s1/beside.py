"""length_s1, beside the rules (written after report.txt had been read; decides nothing). python beside.py -> prints, out/beside.{json,txt}
1. A second reading: the formula with fading weights (half-life 365 days, penalty 1) solved from its rows in one go, without running sums; its AUC against out/blocks.json.
2. What its calls earn in 15 minutes, beside RSI 30 and the start of the network.
3. The curve against today's network and the night's deep networks on the 23 Binance blocks, by set, by year; how many new blocks a confirmation needs."""
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
s = importlib.util.spec_from_file_location("length", HERE / "run.py")
m = importlib.util.module_from_spec(s)
s.loader.exec_module(m)
np, R, EXP, DAY, OOS = m.np, m.R, m.EXP, m.DAY, m.OOS
from scipy.stats import rankdata, t as student  # noqa: E402

L, J = [], {}


def say(x):
    L.append(x)
    print(x, flush=True)


def ci(x, level=.95):
    n, w = len(x), student.ppf((1 + level) / 2, len(x) - 1) * x.std(ddof=1) / len(x) ** .5
    q = x.mean() / w
    return f"{x.mean():+.4f} [{x.mean() - w:+.4f}, {x.mean() + w:+.4f}] up {(x > 0).sum()} of {n}" + (f", above zero up to a common correlation of {(q * q - 1) / (q * q + n - 1):.2f}" if q > 1 else "")


def auc(y, z):
    k = np.abs(y) > 5e-4
    r, up = rankdata(z[k]), y[k] > 0
    return (r[up].sum() - up.sum() * (up.sum() + 1) / 2) / (up.sum() * (~up).sum())


def main():
    t0 = time.time()
    D = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))
    C, Q = {c: i for i, c in enumerate(D["columns"])}, D["blocks"]
    _, r, p = R.ME.setup()
    M = {k: R.market(p, k, m.FIRST[k]) for k in ("bit", "bin")}
    b = M["bit"]
    i0 = np.arange(m.WARM, 365 * DAY, 10)
    sd, mu, ss = b["A"][i0].std(0) + 1e-9, b["B"][i0].mean(0), b["B"][i0].std(0) + 1e-9
    col = lambda X, i: (lambda A, B: np.hstack([A] + [A * B[:, k:k + 1] for k in range(14)]))(np.clip(X["A"][i] / sd, -5, 5).astype(float), np.clip((X["B"][i] - mu) / ss, -3, 3))  # noqa: E731
    ends = [M[q["market"]]["minute"][q["start"]] - DAY - 20 for q in Q]
    rows = []
    for k in ("bit", "bin"):
        c = M[k]["c"]
        i = np.arange(m.WARM, len(c) - 20, 10)
        y = c[i + 16] / c[i + 1] - 1
        g = np.abs(y) > 5e-4
        rows += [(k, a, u, w) for a, u, w in zip(i[g], np.sign(y[g]), M[k]["minute"][i[g]])]
    when = np.array([q[3] for q in rows])
    y = np.array([q[2] for q in rows])
    n = [sum(q[0] == "bit" for q in rows)]
    at = np.array([q[1] for q in rows])
    joined = np.searchsorted(ends, when, side="right")                                                    # the block at which a row entered the sum
    gap = []
    for j in (120, 200, 230, 240, 252):
        q = Q[j]
        k = when < ends[j]
        w = .5 ** ((ends[j] - np.array(ends)[np.minimum(joined[k], j)]) / DAY / 365)
        idx = np.flatnonzero(k)
        XX, Xy = np.zeros((435, 435)), np.zeros(435)
        for part in np.array_split(np.arange(len(idx)), len(idx) // 15000 + 1):
            for name, on in (("bit", idx[part] < n[0]), ("bin", idx[part] >= n[0])):
                if on.any():
                    X = col(M[name], at[idx[part][on]])
                    XX += (X * w[part][on, None]).T @ X
                    Xy += (X * w[part][on, None]).T @ y[idx[part][on]]
        v = np.linalg.lstsq(XX / w.sum() + np.eye(435), Xy / w.sum(), rcond=None)[0]
        X, te = M[q["market"]], np.arange(q["start"], q["start"] + OOS)
        z, c = col(X, te) @ v, M[q["market"]]["c"]
        own = [np.mean([auc(c[te + a + h] / c[te + a] - 1, z) for h in m.H]) for a in (0, 1)]
        gap.append(max(abs(o - q["auc"][a][C["state | half-life 365 | 1.0"]]) for a, o in enumerate(own)))
        say(f"second reading, {q['market']} {q['block']}: own AUC {own[0]:.6f} / {own[1]:.6f}, difference to run.py {gap[-1]:.1e} ({time.time() - t0:.0f} s)")
    # the calls of the formula, block by block, with a decaying sum of its own
    X = m.Columns(b)
    S, hi, last, E = None, 0, None, []
    for q, end in zip(Q, ends):
        new = int(np.searchsorted(when, end))
        XX, Xy = np.zeros((435, 435)), np.zeros(435)
        for part in np.array_split(np.arange(hi, new), (new - hi) // 20000 + 1):
            for name, on in (("bit", part < n[0]), ("bin", part >= n[0])):
                if on.any():
                    Z = X(M[name], at[part[on]])
                    XX, Xy = XX + Z.T @ Z, Xy + Z.T @ y[part[on]]
        f = 0.0 if last is None else .5 ** ((end - last) / DAY / 365)
        S = [XX, Xy, float(new - hi)] if S is None else [f * S[0] + XX, f * S[1] + Xy, f * S[2] + new - hi]
        hi, last = new, end
        if q["market"] == "bit" and q["block"] < 101:
            continue
        v = np.linalg.solve(S[0] / S[2] + np.eye(435), S[1] / S[2])
        N, te = M[q["market"]], np.arange(q["start"], q["start"] + OOS)
        z = X(N, te) @ v
        E.append(dict(market=q["market"], block=q["block"], formula=R.earns(N, te, z), rsi=R.earns(N, te, N["rsi"][te])))
    say(f"own running sum done, {time.time() - t0:.0f} s")
    for w, k in (("since 2021", "bit"), ("23 Binance", "bin")):
        e = [q for q in E if q["market"] == k]
        for a in ("formula", "rsi"):
            x = [(R.ME.boot if k == "bit" else R.student)(np.array([q[a][j] for q in e]), .95) for j in (0, 1)]
            J[f"earns, {a}, {w}"] = x
            say(f"  {w}: {a:8} earns in 15 minutes from one minute later, outer 5% of the calls {x[0]['mean']:+.2f} bps [{x[0]['lo']:+.2f}, {x[0]['hi']:+.2f}], outer 1% {x[1]['mean']:+.2f} [{x[1]['lo']:+.2f}, {x[1]['hi']:+.2f}]")
    J["blocks"] = E
    # against the network
    bi = [q for q in Q if q["market"] == "bin"]
    one = {q["block"]: q for q in json.load(open(EXP / "one_indicator_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bin"}
    deep = json.load(open(EXP / "prior_s1/out/beside.json", encoding="utf-8"))["blocks"]
    get = lambda S, a, t: np.array([q["auc"][t][C[a]] for q in S])  # noqa: E731
    base = {"today's network": [np.array([np.mean(one[q["block"]]["network"][t]) for q in bi]) for t in (0, 1)],
            "one deep network, eight years": [np.array([deep[q["block"]]["later"][k] for q in bi]) for k in ("close", "+1")],
            "five deep and a linear one": [np.array([deep[q["block"]]["later + linear, later"][k] for q in bi]) for k in ("close", "+1")]}
    best = json.load(open(HERE / "out/report.json", encoding="utf-8"))["chosen"]
    J["against the network"] = {}
    for a in ("state | last 30", "state | last 90", "state | last 180", "state | last 365", "state | all", "state | half-life 90", "state | half-life 365", "state | half-life 1095", "plain | last 30", "plain | half-life 90"):
        for name, x in base.items():
            if name == "today's network" or a == "state | half-life 365":
                d = [get(bi, f"{a} | {best[a]}", t) - x[t] for t in (0, 1)]
                J["against the network"][f"{a} - {name}"] = [R.student(q, .95) for q in d]
                say(f"  23 Binance: {a:22} - {name}: today {ci(d[0])}; later {ci(d[1])}")
    a = f"state | half-life 365 | {best['state | half-life 365']}"
    d = get(bi, a, 0) - base["today's network"][0]
    J["levels"] = {w: {k: [float(get(S, c, t).mean()) for t in (0, 1)] for k, c in (("half-life 365", a), ("rsi", "rsi"))} for w, S in (("since 2021", [q for q in Q if q["market"] == "bit" and q["block"] > 100]), ("23 Binance", bi))}
    say(f"  levels: {J['levels']}")
    for g in "ABG":
        i = [j for j, q in enumerate(bi) if q["block"][0] == g]
        J[f"set {g}"] = R.student(d[i], .95)
        say(f"  set {g}: half-life 365 - network {ci(d[i])}")
    for w, S in (("since 2021", [q for q in Q if q["market"] == "bit" and q["block"] > 100]), ):
        year = np.array([int(str(np.datetime64(m.FIRST["bit"]) + np.timedelta64(int(q["start"]), "m"))[:4]) for q in S])
        x = get(S, a, 0) - get(S, "rsi", 0)
        x2 = get(S, a, 0) - get(S, f"state | all | {best['state | all']}", 0)
        J["by year"] = {int(y): [float(x[year == y].mean()), int((x[year == y] > 0).sum()), int((year == y).sum())] for y in np.unique(year)}
        say("  by year, half-life 365 - RSI 30: " + "; ".join(f"{y}: {v[0]:+.4f}, up {v[1]} of {v[2]}" for y, v in J["by year"].items()))
        for name, z in (("half-life 365 - all days alike", x2), ("half-life 365 - last 30 days", get(S, a, 0) - get(S, f"state | last 30 | {best['state | last 30']}", 0))):
            q = J[name] = R.ME.boot(z, .95)
            say(f"  {w}: {name}: {q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] up {q['up']} of {q['n']}")
    sd1 = d.std(ddof=1)
    for goal in (0.0, .005):
        k = next(n for n in range(3, 400) if d.mean() - student.ppf(.975, n - 1) * sd1 / n ** .5 > goal)
        J[f"new blocks for more than {goal}"] = k
        say(f"  new blocks of ten days for a 95% interval above {goal:+.3f} over the network, when the mean and the spread between blocks ({sd1:.4f}) stay: {k}")
    (HERE / "out/beside.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/beside.json", "w", encoding="utf-8", newline="\n"), indent=0)


if __name__ == "__main__":
    main()
