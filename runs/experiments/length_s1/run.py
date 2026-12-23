"""length_s1: see SPEC.md. python run.py -> out/blocks.json; python run.py report -> out/report.{json,txt}; python run.py try -> a run on answers drawn by a coin"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "10")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


R = module(EXP / "beyond_rsi_s1/run.py", "beyond_run")
DAY, OOS, H, WARM, STEP = 1440, 14851, (10, 15, 20), 20000, 10
LENGTH, HALF, PEN = (30, 90, 180, 365, 730, 1095, 99999), (90, 365, 1095), (.1, 1.0, 10.0, 100.0, 1000.0)
ARMS = [f"last {d}" if d < 99999 else "all" for d in LENGTH] + [f"half-life {d}" for d in HALF]
FORMS, FIRST = {"state": 435, "plain": 29}, dict(bit="2016-12-31T19:00", bin="2025-10-01T00:00")
RULES = (("L1", "last 30", "rsi"), ("L2", "all", "last 30"), ("L3", "last 365", "last 30"))


class Columns:
    """The 435 columns of beyond_rsi_s1 with means and spreads of the first year (2017-01 to 2018-02), so that sums over days can be added and taken away."""

    def __init__(self, M):
        i = np.arange(WARM, 365 * DAY, STEP)
        A, B = M["A"][i], M["B"][i]
        self.sd, self.mu, self.ss = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9

    def __call__(self, M, i):
        A, B = np.clip(M["A"][i] / self.sd, -5, 5).astype(float), np.clip((M["B"][i] - self.mu) / self.ss, -3, 3)
        return np.concatenate([A] + [A * B[:, [k]] for k in range(B.shape[1])], 1)


def aucs(pool, c, te, Z):
    """[today, later] x columns of Z: mean AUC of 10, 15 and 20 minutes on moves beyond 5 bps."""
    def one(q):
        t, h = q
        y = c[te + t + h] / c[te + t] - 1
        m = np.abs(y) > 5e-4
        up = (y[m] > 0)[np.argsort(Z[m], 0)]
        n1 = up[:, 0].sum()
        return ((up * np.arange(1, len(up) + 1)[:, None]).sum(0) - n1 * (n1 + 1) / 2) / (n1 * (len(up) - n1))
    a = list(pool.map(one, [(t, h) for t in (0, 1) for h in H]))
    return np.array([np.mean(a[:3], 0), np.mean(a[3:], 0)])


def main(coin=False):
    t0 = time.time()
    _, r, p = R.ME.setup()
    pool = ThreadPoolExecutor(6)
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {m: R.market(p, m, FIRST[m]) for m in ("bit", "bin")}
    X = Columns(M["bit"])
    # the history: every tenth minute with a move beyond 5 bps, in the order of the calendar, Bitstamp first and Binance after it
    rows = []
    for m in ("bit", "bin"):
        c = M[m]["c"]
        i = np.arange(WARM, len(c) - 20, STEP)
        y = c[i + 16] / c[i + 1] - 1
        k = np.abs(y) > 5e-4
        rows.append((np.full(k.sum(), m == "bin"), i[k], np.where(y[k] > 0, 1.0, -1.0), M[m]["minute"][i[k]]))
    of, at, y, when = (np.concatenate(q) for q in zip(*rows))
    if coin:
        y = np.random.default_rng(1).choice((-1.0, 1.0), len(y))
    jobs = [("bit", k, s0 + k * OOS) for k in range(30, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2])
    n = FORMS["state"]
    S = {a: [np.zeros((n, n)), np.zeros(n), 0.0] for a in ARMS}
    lo, hi, last, out = dict.fromkeys(ARMS, 0), 0, None, []

    def part(a, b):
        XX, Xy = np.zeros((n, n)), np.zeros(n)
        for j in np.array_split(np.arange(a, b), (b - a) // 20000 + 1):
            for m in (False, True):
                g = j[of[j] == m]
                if len(g):
                    Q = X(M["bin" if m else "bit"], at[g])
                    XX, Xy = XX + Q.T @ Q, Xy + Q.T @ y[g]
        return XX, Xy, float(b - a)

    for m, k, s in jobs:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        assert when[new - 1] + 16 < M[m]["minute"][s] - DAY
        add = part(hi, new) if new > hi else (0.0, 0.0, 0.0)
        for a in ARMS:
            if a.startswith("half"):
                w = 0.0 if last is None else .5 ** ((end - last) / DAY / float(a.split()[1]))
                S[a] = [w * q + x for q, x in zip(S[a], add)]
                if last is None:
                    S[a] = list(add)
            else:
                S[a] = [q + x for q, x in zip(S[a], add)]
                days = LENGTH[ARMS.index(a)]
                first = int(np.searchsorted(when, end - days * DAY)) if days < 99999 else 0
                if first > lo[a]:
                    S[a] = [q - x for q, x in zip(S[a], part(lo[a], first))]
                    lo[a] = first
        hi, last = new, end
        te = np.arange(s, s + OOS)
        Z = X(M[m], te)
        W, names = [], []
        for f, z in FORMS.items():
            for a in ARMS:
                XX, Xy, w = S[a]
                for g in PEN:
                    v = np.zeros(n)
                    v[:z] = np.linalg.solve(XX[:z, :z] / w + g * np.eye(z), Xy[:z] / w)
                    W.append(v)
                    names.append(f"{f} | {a} | {g}")
        q = aucs(pool, M[m]["c"], te, np.column_stack([Z @ np.array(W).T, M[m]["rsi"][te]]))
        out.append(dict(market=m, block=k, start=int(s), rows={a: round(S[a][2]) for a in ARMS}, auc=np.round(q, 6).tolist()))
        if len(out) % 40 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    d = HERE / "out"
    json.dump(dict(columns=names + ["rsi"], blocks=out), open(d / ("coin.json" if coin else "blocks.json"), "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def report(name="blocks.json"):
    D = json.load(open(HERE / "out" / name, encoding="utf-8"))
    C, Q = {c: i for i, c in enumerate(D["columns"])}, D["blocks"]
    s0 = next(q["start"] - q["block"] * OOS for q in Q if q["market"] == "bit")
    first = int(np.datetime64(FIRST["bit"], "m").astype(np.int64))
    day = lambda y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - first  # noqa: E731
    pick = [q for q in Q if q["market"] == "bit" and day(2019) <= s0 + q["block"] * OOS < day(2021)]
    W = {"since 2021": [q for q in Q if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in Q if q["market"] == "bin"]}
    assert len(W["since 2021"]) == 160 and len(W["23 Binance"]) == 23 and max(q["block"] for q in pick) <= 101
    v = lambda S, c, t: np.array([q["auc"][t][C[c]] for q in S])  # noqa: E731
    best = {f"{f} | {a}": max(PEN, key=lambda g: v(pick, f"{f} | {a} | {g}", 1).mean()) for f in FORMS for a in ARMS}  # noqa: B023
    full = lambda x, f="state": "rsi" if x == "rsi" else f"{f} | {x} | {best[f'{f} | {x}']}"  # noqa: E731
    test = lambda a, b, w, level, t: (R.ME.boot if w == "since 2021" else R.student)(v(W[w], a, t) - v(W[w], b, t), level)  # noqa: E731
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    L, J = [f"penalties chosen on {len(pick)} blocks of 2019 and 2020 (later move): " + ", ".join(f"{k}: {g:g}" for k, g in best.items()), ""], dict(chosen=best, rules={}, curve={}, path={})
    for n, a, b in RULES:
        d = [test(full(a), full(b), "since 2021", 1 - .05 / 3, t) for t in (0, 1)]
        ok = all(q["lo"] > 0 for q in d)
        J["rules"][n] = dict(a=a, b=b, today=d[0], later=d[1], holds=ok)
        L.append(f"{n} {a} - {b}, since 2021: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if ok else 'does not hold'}")
    L += ["", "difference to RSI 30, 95%: today | later"]
    for form in FORMS:
        for w in W:
            for a in ARMS:
                d = [test(full(a, form), "rsi", w, .95, t) for t in (0, 1)]
                rows = [q["rows"][a] for q in W[w]]
                J["curve"][f"{form}, {a}, {w}"] = dict(penalty=best[f"{form} | {a}"], today=d[0], later=d[1], rows=[min(rows), max(rows)], level=[float(v(W[w], full(a, form), t).mean()) for t in (0, 1)])
                L.append(f"  {form} {w:11} {a:14} penalty {best[f'{form} | {a}']:6g} | {f(d[0])} | {f(d[1])} | {min(rows)} to {max(rows)} minutes")
    L += ["", "every penalty, difference to RSI 30, later move: 2019-20 (choice) / since 2021 / Binance"]
    for form in FORMS:
        for a in ARMS:
            g = {e: [float((v(S, f"{form} | {a} | {e}", 1) - v(S, "rsi", 1)).mean()) for S in (pick, W["since 2021"], W["23 Binance"])] for e in PEN}
            J["path"][f"{form}, {a}"] = {str(k): q for k, q in g.items()}
            L.append(f"  {form} {a:14} " + " ; ".join(f"{e:g}: {q[0]:+.4f}/{q[1]:+.4f}/{q[2]:+.4f}" for e, q in g.items()))
    if name == "blocks.json":
        (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
        json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["try"]:
        main(True)
        report("coin.json")
    else:
        report() if a == ["report"] else main()
