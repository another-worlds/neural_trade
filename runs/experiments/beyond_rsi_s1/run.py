"""beyond_rsi_s1: see SPEC.md. python run.py -> out/blocks.json, out/state.json; python run.py report -> out/report.{json,txt}"""
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "10")
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ONE = module(EXP / "one_indicator_s1/run.py", "one_run")
ME = ONE.ME
H, OOS, STEP, WARM, DAY = (10, 15, 20), 14851, 10, 20000, 1440
RSI, BACK = (7, 14, 30, 60, 120, 240, 720), (1, 2, 5, 10, 15, 30, 60, 120, 240, 480, 1440)
ODD = [f"rsi{n}" for n in RSI] + [f"ret{k}" for k in BACK] + ["stoch", "cci", "boll", "donchian", "ema", "sma_cross", "macd", "dmi", "mfi", "flow", "vwap"]
STATE = ["size10", "size30", "size60", "size240", "size_day", "volume10", "volume60", "volume_day", "straight30", "straight60", "straight240", "hour_sin", "hour_cos", "weekend"]
LEAVES, ROUNDS, PEN, RATE = (4, 16), (75, 150, 300, 600), (1e-3, 1e-2, 1e-1, 1.0, 10.0), .03


def inputs(o, h, lo, c, v, minute):
    """29 signed inputs (they change sign when the prices are mirrored) and 14 of the state; every value uses the past only."""
    S, e = pd.Series, 1e-12
    mean = lambda x, n: S(x).rolling(n, min_periods=1).mean().to_numpy()  # noqa: E731
    d = np.diff(np.log(c), prepend=np.log(c[0]))
    lc, size = np.log(c), {n: np.sqrt(np.maximum(mean(d * d, n), 0) + 1e-14) for n in (10, 30, 60, 240, DAY, 10 * DAY)}
    x = {f"rsi{n}": np.nan_to_num(ONE.RU.rsi(c, n), nan=50.0) / 50 - 1 for n in RSI}
    for k in BACK:
        x[f"ret{k}"] = (lc - np.r_[np.full(k, lc[0]), lc[:-k]]) / (size[DAY] * np.sqrt(k))
    t = ONE.textbook(o, h, lo, c, v)
    x.update(stoch=t["stoch"] - .5, cci=t["cci"] / 100, boll=t["boll"], donchian=t["donchian"] - .5, dmi=t["dmi"], mfi=t["mfi"], flow=t["flow"], **{k: t[k] / size[DAY] for k in ("ema", "sma_cross", "macd", "vwap")})
    vol = {n: mean(v, n) + e for n in (10, 60, DAY, 10 * DAY)}
    s = {f"size{n}": np.log(size[n] / size[DAY]) for n in (10, 30, 60, 240)}
    s["size_day"] = np.log(size[DAY] / size[10 * DAY])
    s.update(volume10=np.log(vol[10] / vol[DAY]), volume60=np.log(vol[60] / vol[DAY]), volume_day=np.log(vol[DAY] / vol[10 * DAY]))
    for k in (30, 60, 240):
        s[f"straight{k}"] = np.abs(lc - np.r_[np.full(k, lc[0]), lc[:-k]]) / (k * mean(np.abs(d), k) + e)
    a = 2 * np.pi * (minute % DAY) / DAY
    s.update(hour_sin=np.sin(a), hour_cos=np.cos(a), weekend=((minute // DAY + 3) % 7 >= 5).astype(float))
    out = np.column_stack([np.clip(x[k], -30, 30).astype(np.float32) for k in ODD]), np.column_stack([np.clip(s[k], -12, 12).astype(np.float32) for k in STATE])
    assert np.isfinite(out[0]).all() and np.isfinite(out[1]).all()
    return out


class Linear:
    """Least squares on the sign of the move without an intercept: signed inputs, and with ``depends`` their products with the state."""

    def __init__(self, A, B, y, depends):
        self.sd, self.mu, self.ss, self.depends = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9, depends
        X = self.columns(A, B)
        self.XX, self.Xy, self.w = X.T @ X / len(y), X.T @ y / len(y), {}
        for g in PEN:
            self.w[g] = np.linalg.solve(self.XX + g * np.eye(len(self.Xy)), self.Xy)

    def columns(self, A, B):
        A = np.clip(A / self.sd, -5, 5).astype(float)
        if not self.depends:
            return A
        B = np.clip((B - self.mu) / self.ss, -3, 3)
        return np.concatenate([A] + [A * B[:, [j]] for j in range(B.shape[1])], 1)

    def score(self, A, B, g):
        return self.columns(A, B) @ self.w[g]


class Trees:
    def __init__(self, A, B, y, leaves, rounds):
        from sklearn.ensemble import HistGradientBoostingClassifier as G
        self.m = G(learning_rate=RATE, max_iter=rounds, max_leaf_nodes=leaves, min_samples_leaf=1000, l2_regularization=1.0, max_bins=255, early_stopping=False, random_state=0)
        self.m.fit(np.concatenate([np.concatenate([A, B], 1), np.concatenate([-A, B], 1)]), np.r_[y > 0, y < 0])

    def score(self, A, B, stages=None):
        X, M = np.concatenate([A, B], 1), np.concatenate([-A, B], 1)
        if stages is None:
            return self.m.decision_function(X) - self.m.decision_function(M)
        return {i + 1: (p[:, 0] - q[:, 0]) if p.ndim > 1 else p - q for i, (p, q) in enumerate(zip(self.m.staged_decision_function(X), self.m.staged_decision_function(M))) if i + 1 in stages}


def market(p, m, first):
    q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
    n = len(q[3])
    minute = int(np.datetime64(first, "m").astype(np.int64)) + np.arange(n)
    A, B = inputs(*q, minute)
    return dict(c=q[3], minute=minute, A=A, B=B, rsi=-A[:, ODD.index("rsi30")].astype(float))


def training(M, end):
    """Every tenth minute whose answer is known one day before minute ``end``."""
    i = np.arange(WARM, end - DAY - 20, STEP)
    y = M["c"][i + 16] / M["c"][i + 1] - 1
    i = i[np.abs(y) > 5e-4]
    return M["A"][i], M["B"][i], np.where(M["c"][i + 16] > M["c"][i + 1], 1.0, -1.0), i


def auc6(r, M, te, z):
    """[today, later] AUC, mean of the three horizons."""
    c = M["c"]
    return [float(np.mean([r.auc(c[te + t + h] / c[te + t] - 1, z) for h in H])) for t in (0, 1)]


def earns(M, te, z):
    """Mean change of the price in the called direction, bps, 15 minutes from one minute later, in the outer 5% and 1% of the calls."""
    y, a = 1e4 * (M["c"][te + 16] / M["c"][te + 1] - 1), np.abs(z - np.median(z))
    s = np.sign(z - np.median(z))
    return [float((s * y)[a >= np.quantile(a, 1 - q)].mean()) for q in (.05, .01)]


def main():
    t0 = time.time()
    _, r, p = ME.setup()
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {"bit": market(p, "bit", "2016-12-31T19:00"), "bin": market(p, "bin", "2025-10-01T00:00")}
    print(f"inputs {time.time() - t0:.0f} s", flush=True)
    b = M["bit"]
    year = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in range(2019, 2026)}
    J = [("bit", k, s0 + k * OOS) for k in range(261)]
    of = lambda s: max([y for y in year if year[y] <= s], default=None)  # noqa: E731
    # the settings: models trained before 2019 and before 2020, scored on the blocks that begin in those years
    pick = {"trees": {}, "depends": {}, "linear": {}}
    for y in (2019, 2020):
        A, B, a, _ = training(b, year[y])
        L, G = {k: Linear(A, B, a, k == "depends") for k in ("depends", "linear")}, {n: Trees(A, B, a, n, max(ROUNDS)) for n in LEAVES}
        for s in [q[2] for q in J if of(q[2]) == y]:
            te = np.arange(s, s + OOS)
            At, Bt = b["A"][te], b["B"][te]
            for n, g in L.items():
                for e in PEN:
                    pick[n].setdefault(e, []).append(auc6(r, b, te, g.score(At, Bt, e))[1])
            for n, g in G.items():
                for e, z in g.score(At, Bt, ROUNDS).items():
                    pick["trees"].setdefault((n, e), []).append(auc6(r, b, te, z)[1])
        print(f"settings {y}: {len(a)} minutes, {time.time() - t0:.0f} s", flush=True)
    mean = {n: {k: float(np.mean(v)) for k, v in q.items()} for n, q in pick.items()}
    best = {n: max(q, key=q.get) for n, q in mean.items()}
    print("chosen", best, flush=True)
    out, state = [], []
    for y in (2021, 2022, 2023, 2024, 2025, "bin"):
        end = len(b["c"]) - 20 if y == "bin" else year[y]
        A, B, a, i = training(b, end)
        F = dict(trees=Trees(A, B, a, *best["trees"]), depends=Linear(A, B, a, True), linear=Linear(A, B, a, False))
        run = lambda A, B: dict(trees=F["trees"].score(A, B), depends=F["depends"].score(A, B, best["depends"]), linear=F["linear"].score(A, B, best["linear"]))  # noqa: E731, B023
        some = np.arange(0, len(i), 7)
        spread = {n: float(z.std()) for n, z in run(A[some], B[some]).items()} | {"rsi": float(b["rsi"][i[some]].std())}
        jobs = [("bin", k, s) for k, s in r.C.blocks()[0]] if y == "bin" else [q for q in J if of(q[2]) == y]
        for m, k, s in jobs:
            Q, te = M[m], np.arange(s, s + OOS)
            z = run(Q["A"][te], Q["B"][te])
            z["rsi"] = Q["rsi"][te]
            z.update({f"rsi + {n}": z["rsi"] / spread["rsi"] + z[n] / spread[n] for n in F})
            out.append(dict(market=m, block=k, minutes=len(a), auc={n: auc6(r, Q, te, v) for n, v in z.items()}, earns={n: earns(Q, te, v) for n, v in z.items()}))
            row, zr, c = dict(market=m, block=k), Q["rsi"][te], Q["c"]
            for j, name in enumerate(STATE[:11]):
                w = Q["B"][te, j]
                lo, hi = np.quantile(w, [1 / 3, 2 / 3])
                row[name] = [float(np.mean([r.auc((c[te + 1 + h] / c[te + 1] - 1)[g], zr[g]) for h in H])) for g in (w <= lo, w >= hi)]
            hour = (Q["minute"][te] % DAY) // 240
            row["hours"] = [float(np.mean([r.auc((c[te + 1 + h] / c[te + 1] - 1)[hour == q], zr[hour == q]) for h in H])) for q in range(6)]
            state.append(row)
        print(f"{y}: trained on {len(a)} minutes, {len(jobs)} blocks, {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(chosen={k: list(v) if isinstance(v, tuple) else v for k, v in best.items()}, settings={n: {str(k): v for k, v in q.items()} for n, q in mean.items()}, blocks=out), open(HERE / "out/blocks.json", "w", encoding="utf-8", newline="\n"), indent=0)
    json.dump(state, open(HERE / "out/state.json", "w", encoding="utf-8", newline="\n"), indent=0)


def report():
    D, S = json.load(open(HERE / "out/blocks.json", encoding="utf-8")), json.load(open(HERE / "out/state.json", encoding="utf-8"))
    P = {("bit", q["block"]): q for q in json.load(open(EXP / "prior_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bit"} | {("bin", q["block"]): q for q in json.load(open(EXP / "prior_s1/out/blocks.json", encoding="utf-8")) if q["market"] == "bin"}
    i30 = module(EXP / "prior_s1/run.py", "prior_run").CAND.index("rsi 30")
    gap = max(abs(q["auc"]["rsi"][t] - P[q["market"], q["block"]]["auc"][t][i30]) for q in D["blocks"] for t in (0, 1))
    W = {"since 2021": [q for q in D["blocks"] if q["market"] == "bit"], "23 Binance": [q for q in D["blocks"] if q["market"] == "bin"]}
    assert len(W["since 2021"]) == 160 and [q["block"] for q in W["since 2021"]] == list(range(101, 261)) and len(W["23 Binance"]) == 23
    v = lambda w, a, t: np.array([q["auc"][a][t] for q in W[w]])  # noqa: E731
    test = lambda w, a, level, base="rsi": [(ME.boot(x, level) if w != "23 Binance" else student(x, level)) for x in (v(w, a, t) - v(w, base, t) for t in (0, 1))]  # noqa: E731
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    L = [f"RSI 30 against prior_s1: largest difference {gap:.1e}", f"chosen on 2019 and 2020: {D['chosen']}", ""]
    J = dict(chosen=D["chosen"], rules={}, beside={}, levels={}, earns={}, state={})
    for name, a, w in (("B1", "trees", "since 2021"), ("B2", "trees", "23 Binance"), ("B3", "depends", "since 2021")):
        d = test(w, a, .983)
        ok, big, low = all(q["lo"] > 0 for q in d), all(q["mean"] >= .005 for q in d), all(q["hi"] < .005 for q in d)
        J["rules"][name] = dict(today=d[0], later=d[1], holds=ok, matters=big, below=low)
        L.append(f"{name} {a} - RSI 30, {w}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if ok else 'does not hold'}, {'matters' if big else 'below +0.005 on average'}{', upper bounds below +0.005' if low else ''}")
    J["nothing left"] = J["rules"]["B1"]["below"] and J["rules"]["B3"]["below"]
    L += [f"nothing worth having is left for these inputs and models (upper bounds of B1 and B3 below +0.005 on both moves): {'yes' if J['nothing left'] else 'may not be said'}", "", "beside the rules, 95% intervals"]
    for w in W:
        for a in ("trees", "depends", "linear", "rsi + trees", "rsi + depends", "rsi + linear"):
            J["beside"][f"{a} - rsi, {w}"] = d = test(w, a, .95)
            L.append(f"  {a:14} - RSI 30, {w}: today {f(d[0])}; later {f(d[1])}")
    L.append("")
    for a in D["blocks"][0]["auc"]:
        J["levels"][a] = {w: [float(v(w, a, t).mean()) for t in (0, 1)] for w in W}
        J["earns"][a] = {w: [(ME.boot(x, .95) if w != "23 Binance" else student(x, .95)) for x in (np.array([q["earns"][a][k] for q in W[w]]) for k in (0, 1))] for w in W}
        g = lambda b: f"{b['mean']:+.2f} [{b['lo']:+.2f}, {b['hi']:+.2f}]"  # noqa: E731
        L.append(f"  AUC {a:14}" + "".join(f" {w}: {x[0]:.4f} / {x[1]:.4f};" for w, x in J["levels"][a].items()) + " bps in 15 minutes, outer 5% and 1%:" + "".join(f" {w}: {g(x[0])}, {g(x[1])};" for w, x in J["earns"][a].items()))
    L += ["", "RSI 30 by the state of the market, later move: AUC in the lowest and the highest third of each block, and the difference"]
    for w, m in (("since 2021", "bit"), ("23 Binance", "bin")):
        Q = [q for q in S if q["market"] == m]
        for n in STATE[:11]:
            x = np.array([q[n] for q in Q])
            d = ME.boot(x[:, 1] - x[:, 0], .95) if m == "bit" else student(x[:, 1] - x[:, 0], .95)
            J["state"][f"{n}, {w}"] = dict(low=float(x[:, 0].mean()), high=float(x[:, 1].mean()), diff=d)
            L.append(f"  {w:11} {n:12} {x[:, 0].mean():.4f} / {x[:, 1].mean():.4f}   {f(d)}")
        J["state"][f"hours, {w}"] = h = np.array([q["hours"] for q in Q]).mean(0).tolist()
        L.append(f"  {w:11} by four hours of the day (UTC 0-4, 4-8, ...): " + " ".join(f"{x:.4f}" for x in h))
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


def student(x, level):
    from scipy.stats import t
    n, s = len(x), x.std(ddof=1) / len(x) ** .5
    k = t.ppf((1 + level) / 2, n - 1) * s
    return dict(mean=float(x.mean()), lo=float(x.mean() - k), hi=float(x.mean() + k), up=int((x > 0).sum()), n=n)


if __name__ == "__main__":
    report() if "report" in sys.argv else main()
