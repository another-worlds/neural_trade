"""beyond_rsi_s1, what does it depend on? Written after the rules had been read; exploratory, decides nothing. python which.py -> prints, out/which.{json,txt}
1. The model "linear, it depends" (435 columns, penalty 1) with parts of it left out: which state inputs carry the gain over RSI 30.
2. The same model trained on the last 90, 365 or 1095 days only: how much history it needs.
3. A short formula, grown column by column from RSI 30: at every step the column (RSI 30 times one state input, or one more signed input) that helps most on the blocks of 2019 and 2020, models trained before each year, later move.
   The choice never sees a block since 2021 or a Binance block; those are only read off along the path."""
import importlib.util
import json
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R = module(HERE / "run.py", "beyond_run")
import numpy as np  # noqa: E402
from scipy.stats import rankdata  # noqa: E402

ODD, STATE, H, OOS, DAY = R.ODD, R.STATE, R.H, R.OOS, R.DAY
GROUPS = {"size": range(0, 5), "volume": range(5, 8), "straight": range(8, 11), "clock": range(11, 14)}
col = lambda i, j=None: i if j is None else 29 * (j + 1) + i  # noqa: E731    column of signed input i, or of its product with state input j
RSI30, PEN = ODD.index("rsi30"), 1.0


class Fit:
    """The normal equations of all 435 columns; any part of them is solved in no time."""

    def __init__(self, A, B, y):
        self.L = R.Linear(A, B, y, True)

    def weights(self, columns):
        w = np.zeros(len(self.L.Xy))
        c = np.array(sorted(columns))
        w[c] = np.linalg.solve(self.L.XX[np.ix_(c, c)] + PEN * np.eye(len(c)), self.L.Xy[c])
        return w


def aucs(c, te, Z, moves=(0, 1)):
    """[moves, columns of Z]: mean AUC of the three horizons on moves beyond 5 bps."""
    out = []
    for t in moves:
        s = 0
        for h in H:
            y = c[te + t + h] / c[te + t] - 1
            m = np.abs(y) > 5e-4
            up = y[m] > 0
            r = rankdata(Z[m], axis=0)
            n1, n0 = up.sum(), (~up).sum()
            s = s + (r[up].sum(0) - n1 * (n1 + 1) / 2) / (n1 * n0) / 3
        out.append(s)
    return np.array(out)


def main():
    t0 = time.time()
    _, r, p = R.ME.setup()
    s0 = [q for q in json.load(open(R.EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {"bit": R.market(p, "bit", "2016-12-31T19:00"), "bin": R.market(p, "bin", "2025-10-01T00:00")}
    b = M["bit"]
    year = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in range(2019, 2026)}
    of = lambda s: max([y for y in year if year[y] <= s], default=None)  # noqa: E731
    J = [("bit", k, s0 + k * OOS, of(s0 + k * OOS)) for k in range(261)] + [("bin", k, s, "bin") for k, s in r.C.blocks()[0]]
    end = dict(year, bin=len(b["c"]) - 20)
    F = {}
    for y, e in end.items():
        A, B, a, i = R.training(b, e)
        F[y, "all"] = Fit(A, B, a)
        if y == "bin" or y >= 2021:
            for d in (90, 365, 1095):
                w = i >= e - d * DAY
                F[y, d] = Fit(A[w], B[w], a[w])
    print(f"fits {time.time() - t0:.0f} s", flush=True)
    every, plain = list(range(435)), list(range(29))
    product = lambda js, on=range(29): [col(i, j) for j in js for i in on]  # noqa: E731
    parts = {"RSI 30": [RSI30], "29 signed inputs, no state": plain, "all, 435 columns": every, "RSI 30 with all states, 15 columns": [RSI30] + product(range(14), [RSI30])}
    parts.update({f"signed and {g}": plain + product(q) for g, q in GROUPS.items()})
    parts.update({f"all without {g}": [k for k in every if k not in set(product(q))] for g, q in GROUPS.items()})
    # the short formula: grown on 2019 and 2020 only
    X, old = {}, [q for q in J if q[3] in (2019, 2020)]
    cand = [col(RSI30, j) for j in range(14)] + [i for i in plain if i != RSI30]
    for _, k, s, y in old:
        te = np.arange(s, s + OOS)
        X[k] = F[y, "all"].L.columns(b["A"][te], b["B"][te])[:, [RSI30] + cand].astype(np.float32)
    chosen, path = [RSI30], []
    name = lambda c: ODD[c] if c < 29 else f"{ODD[c % 29]} x {STATE[c // 29 - 1]}"  # noqa: E731
    for step in range(7):
        T = [chosen] if step == 0 else [chosen + [c] for c in cand if c not in chosen]
        W = {y: np.array([F[y, "all"].weights(c) for c in T]).T[[RSI30] + cand] for y in (2019, 2020)}
        v = np.mean([aucs(b["c"], np.arange(s, s + OOS), X[k] @ W[y].astype(np.float32), (1,))[0] for _, k, s, y in old], 0)
        chosen = T[int(np.argmax(v))]
        path.append(dict(added=name(chosen[-1]), auc=float(v.max()), next=[[name(T[q][-1]), float(v[q])] for q in np.argsort(-v)[1:4]] if step else []))
        parts[f"short formula, {len(chosen)} columns"] = list(chosen)
        print(f"step {step}: + {name(chosen[-1])}, 2019 and 2020 {v.max():.4f}, {time.time() - t0:.0f} s", flush=True)
    del X
    arms, out = list(parts) + [f"all, {d} days of training" for d in (90, 365, 1095)], []
    for m, k, s, y in [q for q in J if q[3] == "bin" or (q[3] or 0) >= 2021]:
        te, Q = np.arange(s, s + OOS), M[m]
        G, Z = F[y, "all"], []
        Z.append(G.L.columns(Q["A"][te], Q["B"][te]) @ np.array([G.weights(c) for c in parts.values()]).T)
        for d in (90, 365, 1095):
            Z.append(F[y, d].L.columns(Q["A"][te], Q["B"][te]) @ F[y, d].weights(every)[:, None])
        out.append(dict(market=m, block=k, auc=aucs(Q["c"], te, np.concatenate(Z, 1)).tolist()))
    print(f"blocks {time.time() - t0:.0f} s", flush=True)
    L, D = [], dict(path=path, arms={}, weights={})
    for n, c in parts.items():
        if "short" in n or n.startswith("RSI 30"):
            w = F["bin", "all"].weights(c)
            D["weights"][n] = {name(i): float(w[i] / -w[RSI30]) for i in c}
    V = {w: np.array([q["auc"] for q in out if q["market"] == k]) for w, k in (("since 2021", "bit"), ("23 Binance", "bin"))}                              # [blocks, move, arm]
    f = lambda q: f"{q['mean']:+.4f} [{q['lo']:+.4f}, {q['hi']:+.4f}] up {q['up']}"  # noqa: E731
    L.append(f"{'AUC today / later, and the difference to RSI 30 (95%, later move)':68} 160 Bitstamp blocks since 2021                              23 Binance blocks")
    old30 = {(q["market"], q["block"]): q["auc"] for q in json.load(open(HERE / "out/blocks.json", encoding="utf-8"))["blocks"]}
    gap = [max(abs(q["auc"][t][arms.index(a)] - old30[q["market"], q["block"]][o][t]) for q in out for t in (0, 1)) for a, o in (("RSI 30", "rsi"), ("all, 435 columns", "depends"))]
    for j, a in enumerate(arms):
        D["arms"][a] = {}
        for w, x in V.items():
            d = [(R.student if "Binance" in w else R.ME.boot)(x[:, t, j] - x[:, t, 0], .95) for t in (0, 1)] if j else None
            D["arms"][a][w] = dict(level=[float(x[:, t, j].mean()) for t in (0, 1)], minus_rsi30=d)
        g = D["arms"][a]
        L.append(f"{a:68}" + "".join(f" {g[w]['level'][0]:.4f} / {g[w]['level'][1]:.4f}  {f(g[w]['minus_rsi30'][1]) if j else '':42}" for w in V))
    L += ["", f"against run.py: largest difference RSI 30 {gap[0]:.1e}, all columns {gap[1]:.1e}", "", "the short formula, grown on 2019 and 2020 (later move):"]
    for q in path:
        L.append(f"  + {q['added']:24} {q['auc']:.4f}" + ("   next best: " + ", ".join(f"{n} {v:.4f}" for n, v in q["next"]) if q["next"] else ""))
    L.append("weights of the fit on all Bitstamp years, RSI 30 = -1 (signed inputs over their spread, states in standard deviations):")
    for n, w in D["weights"].items():
        L.append(f"  {n}: " + ", ".join(f"{k} {v:+.2f}" for k, v in w.items()))
    (HERE / "out/which.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(D, open(HERE / "out/which.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L), f"\n{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
