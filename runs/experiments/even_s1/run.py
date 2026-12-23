"""even_s1: see SPEC.md. python run.py -> out/blocks.json; python run.py planted -> out/planted.json; python run.py report -> out/report.{json,txt}; python run.py try -> answers drawn by a coin"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


L = module(EXP / "length_s1/run.py", "length_run")
R, DAY, OOS, WARM, STEP = L.R, L.DAY, L.OOS, L.WARM, L.STEP
HALF, ODD_PEN, PEN = 365.0, 1.0, (.1, 1.0, 10.0, 100.0, 1000.0, 10000.0)
PLANTED_ODD = (.1, 1.0, 10.0, 100.0, 1000.0)
A1, A2 = np.triu_indices(29)
B1, B2 = np.triu_indices(14)
GROUP = dict(all=np.arange(555), state=np.r_[np.arange(14), 554], pairs=np.r_[np.arange(14, 449), 554], states=np.r_[np.arange(449, 554), 554])


class Odd:
    """The 435 columns of length_s1, scaled by the given rows."""

    def __init__(self, A, B):
        self.sd, self.mu, self.ss = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9

    def __call__(self, A, B):
        A, B = np.clip(A / self.sd, -5, 5).astype(float), np.clip((B - self.mu) / self.ss, -3, 3)
        return np.concatenate([A] + [A * B[:, [k]] for k in range(B.shape[1])], 1)


class Even:
    """554 columns that stay the same when the market is turned over, and a constant."""

    def __init__(self, A, B):
        self.sd, self.mb, self.sb = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9
        X = self.raw(A, B)
        self.mu, self.ss = X.mean(0), X.std(0) + 1e-9

    def raw(self, A, B):
        A, B = np.clip(A / self.sd, -5, 5).astype(float), np.clip((B - self.mb) / self.sb, -3, 3).astype(float)
        return np.concatenate([B, A[:, A1] * A[:, A2], B[:, B1] * B[:, B2]], 1)

    def __call__(self, A, B):
        X = np.clip((self.raw(A, B) - self.mu) / self.ss, -5, 5)
        return np.concatenate([X, np.ones((len(X), 1))], 1)


def solve(XX, Xy, w, g, free=False):
    """Ridge from sums; with ``free`` the last column, a constant, carries no penalty."""
    d = np.full(len(Xy), g)
    if free:
        d[-1] = 1e-9
    return np.linalg.solve(XX / w + np.diag(d), Xy / w)


def main(coin=False):
    t0 = time.time()
    _, r, p = R.ME.setup()
    pool = ThreadPoolExecutor(6)
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {m: R.market(p, m, L.FIRST[m]) for m in ("bit", "bin")}
    i = np.arange(WARM, 365 * DAY, STEP)
    first, even = L.Columns(M["bit"]), Even(M["bit"]["A"][i], M["bit"]["B"][i])
    X = dict(odd=lambda m, k: first(M[m], k), even=lambda m, k: even(M[m]["A"][k], M[m]["B"][k]))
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
    size = dict(odd=435, even=555)

    def part(name, a, b):
        n = size[name]
        XX, Xy = np.zeros((n, n)), np.zeros(n)
        for j in np.array_split(np.arange(a, b), (b - a) // 20000 + 1):
            for m in (False, True):
                g = j[of[j] == m]
                if len(g):
                    Z = X[name]("bin" if m else "bit", at[g])
                    XX, Xy = XX + Z.T @ Z, Xy + Z.T @ y[g]
        return XX, Xy

    S, W, hi, last, out, names = {n: [0.0, 0.0] for n in size}, 0.0, 0, None, [], None
    for m, k, s in jobs:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        assert when[new - 1] + 16 < M[m]["minute"][s] - DAY
        w = 0.0 if last is None else .5 ** ((end - last) / DAY / HALF)
        W = w * W + new - hi
        for n in size:
            S[n] = [w * q + x for q, x in zip(S[n], part(n, hi, new))] if new > hi else [w * q for q in S[n]]
        hi, last = new, end
        te = np.arange(s, s + OOS)
        zo = X["odd"](m, te) @ solve(*S["odd"], W, ODD_PEN)
        Z, col, names = X["even"](m, te), [zo, M[m]["rsi"][te]], ["odd", "rsi"]
        for a, g in GROUP.items():
            for e in PEN:
                z = Z[:, g] @ solve(S["even"][0][np.ix_(g, g)], S["even"][1][g], W, e, True)
                col += [z, zo + z]
                names += [f"{a} | {e} | alone", f"{a} | {e} | sum"]
        out.append(dict(market=m, block=k, start=int(s), auc=np.round(L.aucs(pool, M[m]["c"], te, np.column_stack(col)), 6).tolist()))
        if len(out) % 40 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    json.dump(dict(columns=names, blocks=out), open(HERE / "out" / ("coin.json" if coin else "blocks.json"), "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def planted():
    """Both parts on the planted markets, trained on the days of the network's cells."""
    import pandas as pd
    A = module(EXP / "planted_indicator_v1/analyse.py", "planted_analyse")
    R.ME.setup()        # low priority, the slow cores
    pool, out, M = ThreadPoolExecutor(6), {}, {}
    for (_, mk, f), d in sorted(A.load().items()):
        if mk not in M:
            t = pd.read_csv(f"D:/Разобрать/nt/nt_hyp_data/planted/{mk}.csv")
            M = {mk: R.market({f"x_{k}": t[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}, "x", t["timestamp"][0])}
        c, a, b = (M[mk][k] for k in "cAB")
        z = json.load(open(d / "meta.json", encoding="utf-8"))["blocks"]
        rows = lambda n: np.arange(z[n]["start"] + 59, z[n]["start"] + 59 + z[n]["n"])  # noqa: E731, B023
        tr, va, te = rows("train"), rows("val"), np.load(EXP / "planted_indicator_v1/ref_scores" / f"{mk}_f{f}.npz")["anchor"].astype(int)
        assert np.array_equal(te, rows("test")) and tr[-1] + 20 < va[0] and va[-1] + 20 < te[0]
        y = c[tr + 16] / c[tr + 1] - 1
        k = np.abs(y) > 5e-4
        fit, y = tr[k], np.where(y[k] > 0, 1.0, -1.0)
        W = {}
        for n, F, pens in (("odd", Odd(a[tr], b[tr]), PLANTED_ODD), ("even", Even(a[tr], b[tr]), PEN)):
            X = F(a[fit], b[fit])
            XX, Xy = X.T @ X, X.T @ y
            V = np.column_stack([solve(XX, Xy, len(y), e, n == "even") for e in pens])
            W[n] = {q: F(a[t], b[t]) @ V for q, t in (("va", va), ("te", te))}
        pick = lambda q: int(np.argmax(L.aucs(pool, c, va, q)[0]))  # noqa: E731, B023
        both = [(i, j) for i in range(len(PLANTED_ODD)) for j in range(len(PEN))]
        i, j = both[pick(np.column_stack([W["odd"]["va"][:, i] + W["even"]["va"][:, j] for i, j in both]))]
        o, e = pick(W["odd"]["va"]), pick(W["even"]["va"])
        q = L.aucs(pool, c, te, np.column_stack([W["odd"]["te"][:, i] + W["even"]["te"][:, j], W["odd"]["te"][:, o], W["even"]["te"][:, e]]))[0]
        s = A.cell_scores(d, mk, f)
        out[f"{mk} {f}"] = dict(both=float(q[0]), odd=float(q[1]), even=float(q[2]), net=A.mean_auc(s, "net"), oracle=A.mean_auc(s, "oracle"), penalties=[PLANTED_ODD[i], PEN[j]], rows=len(y))
        print(mk, f, json.dumps(out[f"{mk} {f}"]), flush=True)
    json.dump(out, open(HERE / "out/planted.json", "w", encoding="utf-8", newline="\n"), indent=0)


def report(name="blocks.json"):
    D = json.load(open(HERE / "out" / name, encoding="utf-8"))
    C, B = {c: i for i, c in enumerate(D["columns"])}, D["blocks"]
    s0 = next(q["start"] - q["block"] * OOS for q in B if q["market"] == "bit")
    zero = int(np.datetime64(L.FIRST["bit"], "m").astype(np.int64))
    day = lambda y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - zero  # noqa: E731
    pick = [q for q in B if q["market"] == "bit" and day(2019) <= s0 + q["block"] * OOS < day(2021)]
    W = {"since 2021": [q for q in B if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in B if q["market"] == "bin"]}
    assert len(W["since 2021"]) == 160 and len(W["23 Binance"]) == 23 and max(q["block"] for q in pick) <= 101
    v = lambda S, c, t: np.array([q["auc"][t][C[c]] for q in S])  # noqa: E731
    best = {a: max(PEN, key=lambda g: v(pick, f"{a} | {g} | sum", 1).mean()) for a in GROUP}  # noqa: B023
    test = lambda a, b, w, level, t: (R.ME.boot if w == "since 2021" else R.student)(v(W[w], a, t) - v(W[w], b, t), level)  # noqa: E731
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    T, G = [f"penalties of the even part chosen on {len(pick)} blocks of 2019 and 2020 (later move): " + ", ".join(f"{k}: {g:g}" for k, g in best.items()), ""], dict(chosen=best, rules={}, beside={}, path={}, levels={})
    if name == "blocks.json":
        old = json.load(open(EXP / "length_s1/out/blocks.json", encoding="utf-8"))
        k = old["columns"].index("state | half-life 365 | 1.0")
        gap = max(abs(q["auc"][t][0] - o["auc"][t][k]) for q, o in zip(B, old["blocks"]) for t in (0, 1))
        assert gap < 2e-6, gap
        T.insert(0, f"the odd part is that of length_s1: largest difference of a block's AUC {gap:.1e}")
    s = f"all | {best['all']} | sum"
    for n, w in (("V1", "since 2021"), ("V2", "23 Binance")):
        d = [test(s, "odd", w, 1 - .05 / 3, t) for t in (0, 1)]
        G["rules"][n] = dict(today=d[0], later=d[1], holds=all(q["lo"] > 0 for q in d))
        T.append(f"{n} both parts - odd part, {w}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if G['rules'][n]['holds'] else 'does not hold'}")
    T += ["", "beside, 95%: today | later"]
    for w in W:
        for a in GROUP:
            for kind, base in (("sum", "odd"), ("alone", None)):
                c = f"{a} | {best[a]} | {kind}"
                if base:
                    d = [test(c, base, w, .95, t) for t in (0, 1)]
                    G["beside"][f"{a}, {w}"] = dict(today=d[0], later=d[1])
                    T.append(f"  {w:11} odd part and {a:7}- odd part | {f(d[0])} | {f(d[1])}")
                else:
                    q = [float(v(W[w], c, t).mean()) for t in (0, 1)]
                    G["levels"][f"{a} alone, {w}"] = q
                    T.append(f"  {w:11} {a} alone: AUC {q[0]:.4f} | {q[1]:.4f}")
        for c in ("odd", "rsi", s):
            G["levels"][f"{c}, {w}"] = [float(v(W[w], c, t).mean()) for t in (0, 1)]
        T.append(f"  {w:11} levels: odd {G['levels'][f'odd, {w}'][0]:.4f}, both {G['levels'][f'{s}, {w}'][0]:.4f}, RSI 30 {G['levels'][f'rsi, {w}'][0]:.4f}")
    T += ["", "every penalty, both parts - odd part, later move: 2019-20 (choice) / since 2021 / Binance"]
    for a in GROUP:
        g = {e: [float((v(S, f"{a} | {e} | sum", 1) - v(S, "odd", 1)).mean()) for S in (pick, W["since 2021"], W["23 Binance"])] for e in PEN}
        G["path"][a] = {str(k): q for k, q in g.items()}
        T.append(f"  {a:7} " + " ; ".join(f"{e:g}: {q[0]:+.4f}/{q[1]:+.4f}/{q[2]:+.4f}" for e, q in g.items()))
    if name == "blocks.json" and (HERE / "out/planted.json").exists():
        Z = json.load(open(HERE / "out/planted.json", encoding="utf-8"))
        G["planted"] = {}
        T += ["", "planted markets, trained on the network's thirty days (AUC; R = share of the edge of the planted score)"]
        for mk in ("X20", "X35", "R10", "N0"):
            q = [x for k, x in Z.items() if k.split()[0] == mk]
            m = {k: float(np.mean([x[k] for x in q])) for k in ("both", "odd", "even", "net", "oracle")}
            G["planted"][mk] = dict(m, folds=len(q), R={k: (m[k] - .5) / (m["oracle"] - .5) for k in ("both", "odd", "even", "net")})
            T.append(f"  {mk:3} {len(q)} folds: planted score {m['oracle']:.4f} | both parts {m['both']:.4f} | odd {m['odd']:.4f} | even {m['even']:.4f} | default network {m['net']:.4f}" + ("" if mk == "N0" else " | R " + ", ".join(f"{k} {x:.2f}" for k, x in G["planted"][mk]["R"].items())))
        ok = all(G["planted"][m]["R"]["both"] >= .7 for m in ("X20", "X35", "R10")) and abs(G["planted"]["N0"]["both"] - .5) <= .02
        G["rules"]["V3"] = dict(holds=ok)
        T.append(f"V3 -> {'HOLDS' if ok else 'does not hold'}")
    if name == "blocks.json":
        (HERE / "out/report.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
        json.dump(G, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["try"]:
        main(True)
        report("coin.json")
    else:
        {"planted": planted, "report": report}.get(a[0] if a else "", main)()
