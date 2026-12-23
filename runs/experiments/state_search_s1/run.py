"""state_search_s1: see SPEC.md. python run.py -> out/blocks.json; python run.py coin [blocks] -> the training answers drawn by a coin, printed only; python run.py report -> out/report.{json,txt}"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "8"
import numpy as np  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


N, N2 = (module(EXP / "mirror_net_s1/run.py", n) for n in ("mirror_a", "mirror_b"))     # the formula's columns, the history and the made-up answers of mirror_net_s1
R, L, DAY, OOS, HALF, columns, auc = N.R, N.L, N.DAY, N.OOS, N.HALF, N.columns, N.auc
PAIRS = np.array(list(combinations(range(14), 2)))
RULES = np.array([(p, c, i) for p in range(len(PAIRS)) for c in range(4) for i in range(29)])   # signed input i counts only in corner c of the pair p of states
TOP, KEEP, PEN, AGAIN = 200, (3, 10, 30), (.1, .3, 1.0), 182
SETTINGS = [(k, g) for k in KEEP for g in PEN]


def neighbour(a, b):
    """The second made-up rule: the Bollinger position counts only after a one-sided hour in the daytime of Europe, with other cuts than the search uses."""
    return a[:, R.ODD.index("boll")] * (b[:, R.STATE.index("straight60")] > .5) * (b[:, R.STATE.index("hour_cos")] < -.5)


N2.gate = neighbour
SIDES = ["real"] + [f"{kind}, {w:g}, draw {d}" for kind in ("member", "neighbour") for w in N.WORTH for d in range(N.DRAWS)]


def rule_columns(a, high, ids):
    p, c, i = RULES[ids].T
    j, k = PAIRS[p].T
    return a[:, i] * ((high[:, j] == (c >= 2)) & (high[:, k] == (c % 2 == 1)))


class Sums:
    """Everything a fit needs, faded by age: the formula's columns, all 10,556 rules against them and against the answers."""

    def __init__(self, sides):
        self.W, self.XX, self.XY = 0.0, np.zeros((435, 435)), np.zeros((435, sides))
        self.C, self.CY, self.CX = np.zeros((91, 4, 29)), np.zeros((91, 4, 29, sides)), np.zeros((91, 4, 29, 435))
        self.ids, self.ZZ = None, None

    def fade(self, w):
        for q in (self.XX, self.XY, self.C, self.CY, self.CX, *([] if self.ZZ is None else [self.ZZ])):
            q *= w
        self.W *= w

    def add(self, a, b, Y):
        X, high, y = columns(a, b), b > 0, Y.astype("float32")
        self.W += len(a)
        self.XX += X.T @ X
        self.XY += X.T @ y

        def one(p):
            q = 2 * high[:, PAIRS[p, 0]] + high[:, PAIRS[p, 1]]
            for c in range(4):
                i = np.flatnonzero(q == c)
                z = a[i]
                self.C[p, c] += (z * z).sum(0)
                self.CY[p, c] += z.T @ y[i]
                self.CX[p, c] += z.T @ X[i]
        with threadpool_limits(1):
            list(N.CREW.map(one, range(len(PAIRS))))
        if self.ids is not None:
            for t, ids in enumerate(self.ids):
                Z = rule_columns(a, high, ids)
                self.ZZ[t] += Z.T @ Z

    def search(self, a, b, w):
        """For each side of answers the thirty rules that say most beyond the formula: ranked by the partial correlation, then taken one by one, each given those before it."""
        W, cx = self.W, self.CX.reshape(-1, 435)
        P = np.linalg.solve(self.XX / W + 1e-3 * np.eye(435), cx.T / W)                      # 435 x rules
        var = self.C.ravel() / W
        left, num = var - np.einsum("ij,ji->i", cx, P) / W, (self.CY.reshape(len(cx), -1) - P.T @ self.XY) / W
        fair = left > np.maximum(.02 * var, 1e-3)
        z = np.where(fair[:, None], num / np.sqrt(np.maximum(left, 1e-9))[:, None], 0.0)
        self.ids, self.ZZ, high, strength = [], [], b > 0, []
        for t in range(z.shape[1]):
            first = np.argsort(-np.abs(z[:, t]))[:TOP]
            G = np.zeros((TOP, TOP))
            for i in range(0, len(a), 20000):
                Z = rule_columns(a[i:i + 20000], high[i:i + 20000], first) * np.sqrt(w[i:i + 20000]).astype("float32")[:, None]
                G += Z.T @ Z
            Q, v, own, take = G / W - cx[first] @ P[:, first] / W, num[first, t].copy(), left[first], []
            for _ in range(max(KEEP)):
                d = np.diag(Q).copy()
                score = np.where(d > .2 * own, v * v / np.maximum(d, 1e-9), -1.0)
                score[take] = -1
                m = int(np.argmax(score))
                take.append(m)
                v, Q = v - Q[:, m] * v[m] / d[m], Q - np.outer(Q[:, m], Q[m]) / d[m]
            self.ids.append(first[take])
            self.ZZ.append(G[np.ix_(take, take)])
            strength.append(z[first[take], t])
        self.ZZ = np.array(self.ZZ)
        return strength

    def fits(self):
        """The formula's weights for every side, and for every side and setting the weights of its rules, with what the formula's columns take over from them."""
        W, A = self.W, self.XX / self.W + np.eye(435)
        v, out = np.linalg.solve(A, self.XY / W), []
        for t, ids in enumerate(self.ids):
            zx, zy, var = self.CX.reshape(-1, 435)[ids] / W, self.CY.reshape(len(RULES), -1)[ids, t] / W, self.C.ravel()[ids] / W
            H = np.linalg.solve(A, zx.T)                                                       # 435 x rules
            S, e = self.ZZ[t] / W - zx @ H, zy - H.T @ (self.XY[:, t] / W)
            out.append((H, [np.linalg.solve(S[:k, :k] + np.diag(g * var[:k]), e[:k]) for k, g in SETTINGS]))
        return v, out


def main(coin=False, only=None):
    t0, pool = time.time(), ThreadPoolExecutor(6)
    M, scale, a, b, y, when, jobs, _ = N.history(coin)
    made = [q.Made(a, b, y) for q in (N, N2)]
    Y = np.column_stack([y] + [q.train[:, 1:] for q in made])
    assert Y.shape[1] == len(SIDES)
    S, hi, last, searched, out, found, weight = Sums(len(SIDES)), 0, None, None, [], [], np.zeros(len(y))
    print(f"inputs {time.time() - t0:.0f} s, {len(y)} rows, weights of the made-up rules {[q.size for q in made]}", flush=True)
    for m, k, s in jobs[:only]:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        assert when[new - 1] + 16 < M[m]["minute"][s] - DAY
        if last is not None:
            S.fade(.5 ** ((end - last) / DAY / HALF))
            weight *= .5 ** ((end - last) / DAY / HALF)
        for j in np.array_split(np.arange(hi, new), (new - hi) // 20000 + 1) if new > hi else []:
            S.add(a[j], b[j], Y[j])                                                            # as in length_s1, the minutes that a block brings count as new, and so do the first two years
            weight[j] = 1
        hi, last = new, end
        if searched is None or end - searched >= AGAIN * DAY:
            assert abs(weight.sum() / S.W - 1) < 1e-9
            z = S.search(a[:hi], b[:hi], weight[:hi])
            found.append(dict(day=str(np.datetime64(int(end), "m"))[:10], rules=S.ids[0].tolist(), strength=np.round(z[0], 4).tolist(), made=[q[:3].tolist() for q in S.ids[1:]]))
            searched = end
        te = np.arange(s, s + OOS)
        ta, tb = scale(M[m]["A"][te], M[m]["B"][te])
        X, high, (v, F) = columns(ta, tb).astype(float), tb > 0, S.fits()
        base = X @ v
        y16 = M[m]["c"][te + 16] / M[m]["c"][te + 1] - 1
        far, seen = np.abs(y16) > 5e-4, {}
        for t, (H, U) in enumerate(F):
            Z = rule_columns(ta, high, S.ids[t]).astype(float) - X @ H
            q = [base[:, t] + Z[:, :len(u)] @ u for u in U]
            if t == 0:
                real = np.column_stack([base[:, 0], M[m]["rsi"][te], *q])
                continue
            n, w, d = (t - 1) // (len(SIDES) // 2), N.WORTH[(t - 1) // N.DRAWS % len(N.WORTH)], (t - 1) % N.DRAWS
            fo, ge = made[n].parts(ta, tb)
            up = made[n].draw(fo, ge, w, d, 1 + len(out))[far] > 0
            seen[SIDES[t]] = [auc(up, (fo + made[n].size[w] * ge)[far]) - auc(up, fo[far])] + [auc(up, x[far]) - auc(up, base[far, t]) for x in q]
        out.append(dict(market=m, block=k, start=int(s), seen=seen, auc=np.round(L.aucs(pool, M[m]["c"], te, real), 6).tolist()))
        if len(out) % 20 == 0 or only:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    d = dict(columns=["formula", "rsi"] + [f"{k} rules | {g:g}" for k, g in SETTINGS], blocks=out, found=found, size=[{str(k): x for k, x in q.size.items()} for q in made])
    if coin:
        z = np.array([q["auc"][1] for q in out])
        print("answers drawn by a coin: later move, AUC of the formula and what the rules add:", z[:, 0].mean().round(4), (z[:, 2:] - z[:, :1]).mean(0).round(4), flush=True)
        return
    (HERE / "out").mkdir(exist_ok=True)
    json.dump(d, open(HERE / "out/blocks.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def name(i):
    p, c, k = RULES[i]
    s = [f"{R.STATE[q]} {'high' if h else 'low'}" for q, h in zip(PAIRS[p], (c >= 2, c % 2 == 1))]
    return f"{R.ODD[k]} while {s[0]} and {s[1]}"


def report():
    d = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))
    B, C = d["blocks"], d["columns"]
    where = {"2019-20": [q for q in B if q["market"] == "bit" and q["block"] <= 100], "since 2021": [q for q in B if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in B if q["market"] == "bin"]}
    assert [len(q) for q in where.values()] == [71, 160, 23]
    old = json.load(open(EXP / "length_s1/out/blocks.json", encoding="utf-8"))
    j, was = old["columns"].index("state | half-life 365 | 1.0"), {(o["market"], o["block"]): o["auc"] for o in old["blocks"]}
    gap = max(abs(q["auc"][t][0] - was[q["market"], q["block"]][t][j]) for q in B for t in (0, 1))
    assert gap < 1e-4, gap
    T, G = [f"the formula against length_s1: largest difference of a block's AUC {gap:.1e}"], dict(gap=gap, rules={}, seen={}, path={})
    gain = lambda w, i, t: np.array([q["auc"][t][2 + i] - q["auc"][t][0] for q in where[w]])  # noqa: E731
    boot = lambda x, w, lv: (R.ME.boot if w == "since 2021" else R.student)(x, lv)  # noqa: E731
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    best = max(range(len(SETTINGS)), key=lambda i: gain("2019-20", i, 1).mean())
    G["chosen"] = C[2 + best]
    T += [f"chosen on 71 blocks of 2019 and 2020 (later move): {C[2 + best]}", ""]
    for n, w in (("S1", "since 2021"), ("S2", "23 Binance")):
        q = [boot(gain(w, best, t), w, .975) for t in (0, 1)]
        G["rules"][n] = dict(today=q[0], later=q[1], holds=all(x["lo"] > 0 for x in q))
        T.append(f"{n} formula and found rules - formula, {w}: today {f(q[0])}; later {f(q[1])} -> {'HOLDS' if G['rules'][n]['holds'] else 'does not hold'}")
    T += ["", "what the same search finds of a made-up rule, since 2021 (each draw with its own setting, chosen on its 2019 and 2020):"]
    for kind in ("member", "neighbour"):
        for w in N.WORTH:
            z, known, pick = [], [], []
            for i in range(N.DRAWS):
                x = {p: np.array([q["seen"][f"{kind}, {w:g}, draw {i}"] for q in v]) for p, v in where.items()}
                p = 1 + int(np.argmax(x["2019-20"][:, 1:].mean(0)))
                pick.append(C[1 + p])
                known.append(float(x["since 2021"][:, 0].mean()))
                z.append(boot(x["since 2021"][:, p], "since 2021", .975))
            share = float(np.mean([q["mean"] for q in z]) / np.mean(known))
            G["seen"][f"{kind}, {w:g}"] = dict(known=float(np.mean(known)), found=z, share=share, chosen=pick, seen=bool(min(q["lo"] for q in z) > 0 and share >= 1 / 3))
            T.append(f"  {kind:9} worth {np.mean(known):+.4f} if known: found " + " and ".join(f(q) for q in z) + f", {100 * share:.0f}% ({', '.join(pick)}) -> {'seen' if G['seen'][f'{kind}, {w:g}']['seen'] else 'not seen'}")
    T += ["", "every setting, gain on the later move: 2019-20 (choice) / since 2021 / Binance"]
    for i, c in enumerate(C[2:]):
        G["path"][c] = [float(gain(w, i, 1).mean()) for w in where]
        T.append(f"  {c:16} " + " / ".join(f"{x:+.4f}" for x in G["path"][c]))
    ids = [i for q in d["found"] for i in q["rules"][:3]]
    G["found"] = [dict(day=q["day"], rules=[name(i) for i in q["rules"][:3]], strength=q["strength"][:3]) for q in d["found"]]
    T += ["", f"the first three rules at each of the {len(d['found'])} searches on real prices ({len(set(ids))} different ones of {len(ids)}):"] + [f"  {q['day']}: " + "; ".join(f"{r} ({z:+.3f})" for r, z in zip(q["rules"], q["strength"])) for q in G["found"]]
    (HERE / "out/report.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    json.dump(G, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    x = sys.argv[1:]
    if x == ["report"]:
        report()
    else:
        main("coin" in x, int(x[-1]) if x and x[-1].isdigit() else None)
