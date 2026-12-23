"""even_s1, the second look: see SPEC_second.md. python second.py -> out/second_scores.json; python second.py report -> out/second.{json,txt}"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run as V
import numpy as np

HERE = Path(__file__).resolve().parent
L, R, DAY, OOS, WARM, STEP, HALF = V.L, V.R, V.DAY, V.OOS, V.WARM, V.STEP, V.HALF
RSIS = [R.ODD.index(f"rsi{n}") for n in R.RSI]
PENS = dict(all=(1.0, 3.0, 10.0, 30.0, 100.0), rsis=(.01, .1, 1.0, 10.0))
RULE = tuple(R.ODD.index(k) for k in ("rsi14", "rsi60"))         # the made-up rule: a product of two RSIs, as in X20
WORTH, DRAWS = (.002, .005), 2                                    # what the made-up rule would add to the formula if it were known exactly
SIDES = ["real"] + [f"made up {w:g}, draw {d}" for w in WORTH for d in range(DRAWS)]


def group(name):
    """Columns of Even: all 554, or the 28 products of the seven RSIs with each other; the last one is the constant."""
    if name == "all":
        return np.arange(555)
    return np.r_[[14 + k for k, (i, j) in enumerate(zip(V.A1, V.A2)) if i in RSIS and j in RSIS], 554]


def auc(up, z):
    r = up[np.argsort(z)]
    n1 = float(r.sum())
    return float(((r * np.arange(1.0, len(r) + 1)).sum() - n1 * (n1 + 1) / 2) / (n1 * (len(r) - n1)))


def pairs(zo, ze, up):
    """Sums for a least-squares fit of the answer on [odd part, even part, 1], for every even part and every side."""
    A, b = np.zeros((ze.shape[1], up.shape[1], 3, 3)), np.zeros((ze.shape[1], up.shape[1], 3))
    for i in range(ze.shape[1]):
        for side in range(up.shape[1]):
            x = np.column_stack([zo[:, side], ze[:, i, side], np.ones(len(up))])
            A[i, side], b[i, side] = x.T @ x, x.T @ up[:, side]
    return A, b


def main():
    t0 = time.time()
    _, r, p = R.ME.setup()
    pool = ThreadPoolExecutor(6)
    s0 = [q for q in json.load(open(V.EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {m: R.market(p, m, L.FIRST[m]) for m in ("bit", "bin")}
    i = np.arange(WARM, 365 * DAY, STEP)
    first, even = L.Columns(M["bit"]), V.Even(M["bit"]["A"][i], M["bit"]["B"][i])
    rows = []
    for m in ("bit", "bin"):
        c = M[m]["c"]
        i = np.arange(WARM, len(c) - 20, STEP)
        y = c[i + 16] / c[i + 1] - 1
        k = np.abs(y) > 5e-4
        rows.append((np.full(k.sum(), m == "bin"), i[k], np.where(y[k] > 0, 1.0, -1.0), M[m]["minute"][i[k]]))
    of, at, y, when = (np.concatenate(q) for q in zip(*rows))
    # the made-up answers: the formula fitted once on everything is the true odd part, the product of RSI 14 and RSI 60 the true even part
    XX, Xy = np.zeros((435, 435)), np.zeros(435)
    cut = [j[of[j] == m] for j in np.array_split(np.arange(len(y)), len(y) // 20000 + 1) for m in (False, True)]
    for j in cut:
        if len(j):
            Z = first(M["bin" if of[j[0]] else "bit"], at[j])
            XX, Xy = XX + Z.T @ Z, Xy + Z.T @ y[j]
    v = np.linalg.solve(XX / len(y) + np.eye(435), Xy / len(y))
    a = np.clip(M["bit"]["A"][np.arange(WARM, 365 * DAY, STEP)] / first.sd, -5, 5)
    q = a[:, RULE[0]] * a[:, RULE[1]]
    mid, wide = float(q.mean()), float(q.std())

    def truth(m, k):
        """The odd part and the made-up even rule at the given minutes."""
        a = np.clip(M[m]["A"][k] / first.sd, -5, 5)
        return first(M[m], k) @ v, np.clip((a[:, RULE[0]] * a[:, RULE[1]] - mid) / wide, -4, 4)
    f, g = np.zeros(len(y)), np.zeros(len(y))
    for j in cut:
        if len(j):
            f[j], g[j] = truth("bin" if of[j[0]] else "bit", at[j])
    rng = np.random.default_rng(7)
    base = rng.random(len(y)) < .5 + f / 2                         # strength: the rule's weight that makes it worth what WORTH says
    size = {}
    for w in WORTH:
        lo, hi = 0.0, .3
        for _ in range(18):
            k = (lo + hi) / 2
            t = rng.integers(0, len(y), 400000)
            up = rng.random(400000) < np.clip(.5 + (f + k * g)[t] / 2, 0, 1)
            lo, hi = (k, hi) if auc(up, (f + k * g)[t]) - auc(up, f[t]) < w else (lo, k)
        size[w] = (lo + hi) / 2
    print(f"the formula's own AUC on made-up answers {auc(base, f):.4f}; weights of the made-up rule {size}; {time.time() - t0:.0f} s", flush=True)

    def answers(f, g, w, d, stream):
        """Outcomes +-1 from the probabilities; neighbours are correlated by a third, as answers of 15 minutes taken every ten minutes are."""
        from scipy.special import ndtr
        e = np.random.default_rng([d, int(1e4 * w), stream]).standard_normal(len(f) + 1)
        e = (e[1:] + .382 * e[:-1]) / (1 + .382 ** 2) ** .5
        return np.where(ndtr(e) < np.clip(.5 + (f + size[w] * g) / 2, 1e-6, 1 - 1e-6), 1.0, -1.0)
    Y = np.column_stack([y] + [answers(f, g, w, d, 0) for w in WORTH for d in range(DRAWS)])
    jobs = [("bit", k, s0 + k * OOS) for k in range(30, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2])
    G, ns = {n: group(n) for n in PENS}, Y.shape[1]
    S = dict(odd=[np.zeros((435, 435)), np.zeros((435, ns))], even=[np.zeros((555, 555)), np.zeros((555, ns))])
    names = [f"{n} | {e:g}" for n in PENS for e in PENS[n]]
    W, hi, last, out, past = 0.0, 0, None, [], []

    def sums(m, j):
        o, x = first(M[m], at[j]), even(M[m]["A"][at[j]], M[m]["B"][at[j]])
        return o.T @ o, o.T @ Y[j], x.T @ x, x.T @ Y[j]
    for m, k, s in jobs:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        w = 0.0 if last is None else .5 ** ((end - last) / DAY / HALF)
        W = w * W + new - hi
        S = {n: [w * q for q in x] for n, x in S.items()}
        for j in np.array_split(np.arange(hi, new), (new - hi) // 20000 + 1) if new > hi else []:
            for b in (False, True):
                t = j[of[j] == b]
                if len(t):
                    q = sums("bin" if b else "bit", t)
                    S = dict(odd=[S["odd"][0] + q[0], S["odd"][1] + q[1]], even=[S["even"][0] + q[2], S["even"][1] + q[3]])
        hi, last = new, end
        te = np.arange(s, s + OOS)
        X, E = first(M[m], te), even(M[m]["A"][te], M[m]["B"][te])
        zo = X @ np.linalg.solve(S["odd"][0] / W + np.eye(435), S["odd"][1] / W)                             # minutes x sides
        ze = []
        for n in PENS:
            for e in PENS[n]:
                d = np.full(len(G[n]), e)
                d[-1] = 1e-9
                ze.append(E[:, G[n]] @ np.linalg.solve(S["even"][0][np.ix_(G[n], G[n])] / W + np.diag(d), S["even"][1][G[n]] / W))
        ze = np.stack(ze, 1)                                                                                 # minutes x parts x sides
        c = M[m]["c"]
        y16 = c[te + 16] / c[te + 1] - 1
        far = np.abs(y16) > 5e-4
        fo, ge = truth(m, te)
        up = np.column_stack([np.sign(y16)] + [answers(fo, ge, q, d, 1 + len(out)) for q in WORTH for d in range(DRAWS)])
        # the weights of the two parts: least squares on all earlier blocks' own scores, up to one day before this block
        row = dict(market=m, block=k, start=int(s), real={}, made={})
        Q = [zo[:, 0]]
        for i, n in enumerate(names):
            for side in range(ns):
                if len(past) > 12:
                    A2 = sum(q["A"][i, side] for q in past[:-1]) + past[-1]["cut"][0][i, side]
                    b2 = sum(q["b"][i, side] for q in past[:-1]) + past[-1]["cut"][1][i, side]
                    a2 = np.linalg.solve(A2 + 1e-9 * np.eye(3), b2)
                else:
                    a2 = np.array([1.0, 0.0, 0.0])
                z = a2[0] * zo[:, side] + a2[1] * ze[:, i, side]
                if side == 0:
                    Q += [z, ze[:, i, 0]]
                    row["real"][n] = [float(a2[0]), float(a2[1])]
                else:
                    t = up[far, side] > 0
                    row["made"][f"{n} | {SIDES[side]}"] = [auc(t, z[far]) - auc(t, zo[far, side]), auc(t, (fo + size[WORTH[(side - 1) // DRAWS]] * ge)[far]) - auc(t, fo[far])]
        row["auc"] = np.round(L.aucs(pool, c, te, np.column_stack(Q)), 6).tolist()
        out.append(row)

        sel = np.flatnonzero(far)[::5]
        A2, b2 = pairs(zo[sel], ze[sel], up[sel])
        sel = sel[sel < OOS - DAY - 20]
        past.append(dict(A=A2, b=b2, cut=pairs(zo[sel], ze[sel], up[sel])))
        if len(out) % 40 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(names=names, sides=SIDES, size={str(k): x for k, x in size.items()}, blocks=out), open(HERE / "out/second_scores.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def report():
    D = json.load(open(HERE / "out/second_scores.json", encoding="utf-8"))
    B, names = D["blocks"], D["names"]
    s0 = next(q["start"] - q["block"] * OOS for q in B if q["market"] == "bit")
    zero = int(np.datetime64(L.FIRST["bit"], "m").astype(np.int64))
    day = lambda y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - zero  # noqa: E731
    W = {"2019-20": [q for q in B if q["market"] == "bit" and day(2019) <= s0 + q["block"] * OOS < day(2021)], "since 2021": [q for q in B if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in B if q["market"] == "bin"]}
    assert [len(q) for q in W.values()] == [71, 160, 23]
    col = lambda n, kind: 0 if n is None else 1 + 2 * names.index(n) + (kind == "alone")  # noqa: E731
    v = lambda w, n, kind, t: np.array([q["auc"][t][col(n, kind)] for q in W[w]])  # noqa: E731
    old = {(q["market"], q["block"]): q["auc"][0][0] for q in json.load(open(HERE / "out/blocks.json", encoding="utf-8"))["blocks"]}
    assert max(abs(q["auc"][0][0] - old[q["market"], q["block"]]) for q in B) < 2e-6
    best = {g: max([n for n in names if n.startswith(g)], key=lambda n: (v("2019-20", n, "sum", 1) - v("2019-20", None, "", 1)).mean()) for g in PENS}
    alone = max([n for n in names if n.startswith("all")], key=lambda n: v("2019-20", n, "alone", 1).mean())
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    test = lambda w, d, lv: (R.ME.boot if w == "since 2021" else R.student)(d, lv)  # noqa: E731
    G, T = dict(chosen=dict(best, alone=alone), rules={}, beside={}, seen={}), [f"chosen on 2019 and 2020 (later move): {best}, alone {alone}", ""]
    for n, what, w, lv in (("W1", "all", "since 2021", 1 - .05 / 3), ("W2", "rsis", "since 2021", 1 - .05 / 3), ("W1b", "all", "23 Binance", .95), ("W2b", "rsis", "23 Binance", .95)):
        d = [test(w, v(w, best[what], "sum", t) - v(w, None, "", t), lv) for t in (0, 1)]
        q = dict(today=d[0], later=d[1], holds=all(x["lo"] > 0 for x in d))
        G["rules" if n in ("W1", "W2") else "beside"][n] = q
        T.append(f"{n} odd part and {what}, weights fitted on earlier blocks - odd part, {w}: today {f(d[0])}; later {f(d[1])}" + (f" -> {'HOLDS' if q['holds'] else 'does not hold'}" if len(n) == 2 else ""))
    for n, w, lv in (("W3", "since 2021", 1 - .05 / 3), ("W3b", "23 Binance", .95)):
        d = [test(w, v(w, alone, "alone", t) - .5, lv) for t in (0, 1)]
        q = dict(today=d[0], later=d[1], holds=all(x["lo"] > 0 for x in d))
        G["rules" if n == "W3" else "beside"][n] = q
        T.append(f"{n} the even part alone - a coin, {w}: today {f(d[0])}; later {f(d[1])}" + (f" -> {'HOLDS' if q['holds'] else 'does not hold'}" if n == "W3" else ""))
    for g in PENS:
        q = np.array([x["real"][best[g]] for x in W["since 2021"]])
        G["beside"][f"weights, {g}"] = q.mean(0).tolist()
        T.append(f"weights of the odd and the even part ({g}), mean since 2021: {q[:, 0].mean():.2f} and {q[:, 1].mean():.2f}")
    T += ["", "what the design sees of a made-up product of RSI 14 and RSI 60 (answers drawn from the formula and the rule), since 2021:"]
    for w in WORTH:
        for g in PENS:
            z = [np.array([q["made"][f"{best[g]} | made up {w:g}, draw {d}"] for q in W["since 2021"]]) for d in range(DRAWS)]
            t = [test("since 2021", x[:, 0], 1 - .05 / 3) for x in z]
            G["seen"][f"{g}, {w:g}"] = dict(known=float(np.mean([x[:, 1].mean() for x in z])), found=[x["mean"] for x in t], lo=[x["lo"] for x in t])
            T.append(f"  worth {np.mean([x[:, 1].mean() for x in z]):+.4f} if known; with {g:4} columns the design finds " + " and ".join(f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]" for x in t))
    T += ["", "every setting, sum - odd part, later move: 2019-20 / since 2021 / Binance; alone since 2021"]
    for n in names:
        T.append(f"  {n:10} " + " / ".join(f"{(v(w, n, 'sum', 1) - v(w, None, '', 1)).mean():+.4f}" for w in W) + f"; {v('since 2021', n, 'alone', 1).mean():.4f}")
    (HERE / "out/second.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    json.dump(G, open(HERE / "out/second.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    report() if sys.argv[1:] == ["report"] else main()
