"""mirror_net_s1: see SPEC.md. python run.py wide odd, python run.py wide free -> out/wide_*.json; python run.py trained -> out/trained.json; python run.py planted -> out/planted.json; python run.py report -> out/report.{json,txt}; a second word "coin" draws the training answers by a coin"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

THREADS = 10
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1" if sys.argv[1:2] == ["trained"] else "8"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


V = module(EXP / "even_s1/run.py", "even_run")
L, R, DAY, OOS, WARM, STEP, HALF = V.L, V.R, V.DAY, V.OOS, V.WARM, V.STEP, V.HALF
WIDE, SMALL, SEEDS = 1024, 64, (0, 1, 2)
PEN, STOPS = (1.0, 10.0, 100.0, 1000.0, 10000.0), (2, 5, 10, 20, 40)
KINDS = ("odd", "free")
WORTH, DRAWS = (.002, .005), 2                                    # what a made-up rule would add to the formula if it were known exactly
SIDES = ["real"] + [f"{w:g}, draw {d}" for w in WORTH for d in range(DRAWS)]
CREW = ThreadPoolExecutor(8)


class Inputs:
    """The 29 signed and 14 state inputs, scaled as in length_s1 by the given rows."""

    def __init__(self, A, B):
        self.sd, self.mu, self.ss = A.std(0) + 1e-9, B.mean(0), B.std(0) + 1e-9

    def __call__(self, A, B):
        return np.clip(A / self.sd, -5, 5).astype("float32"), np.clip((B - self.mu) / self.ss, -3, 3).astype("float32")


def columns(a, b):
    """The 435 columns of the formula."""
    return np.concatenate([a] + [a * b[:, [k]] for k in range(b.shape[1])], 1)


def draw(seed, n):
    """Weights of a hidden layer: each unit reads all inputs, a third of the units softly, a third twice and a third four times as strongly."""
    g = np.random.default_rng(1000 + seed)
    s = np.array([.5, 1.0, 2.0])[np.arange(n) % 3]
    return [(g.standard_normal((29, n)) * s / 29 ** .5).astype("float32"), (g.standard_normal((14, n)) * s / 14 ** .5).astype("float32"), (g.standard_normal(n) * s).astype("float32")]


def units(a, b, w, kind):
    out = np.empty((len(a), w[0].shape[1]), "float32")

    def one(j):
        u, v = a[j] @ w[0], b[j] @ w[1]
        v += w[2]
        p = v + u
        p /= 1 + np.abs(p)
        if kind == "odd":                                          # the unit read as it is, minus the unit read with the signed inputs turned
            v -= u
            v /= 1 + np.abs(v)
            p -= v
            p /= 2
        out[j] = p
    list(CREW.map(one, [slice(i, i + 2000) for i in range(0, len(a), 2000)]))
    return out


class Hidden:
    """A random hidden layer; its units are scaled by the given rows, the free ones also centred, with a constant."""

    def __init__(self, seed, kind, a, b):
        self.w, self.kind = draw(seed, WIDE), kind
        z = units(a, b, self.w, kind)
        self.mu, self.sd = z.mean(0) * np.float32(kind == "free"), z.std(0) + np.float32(1e-9)

    def __call__(self, a, b):
        z = units(a, b, self.w, self.kind)
        z -= self.mu
        z /= self.sd
        return z if self.kind == "odd" else np.concatenate([z, np.ones((len(z), 1), "float32")], 1)


def fit(XX, Xy, w, g, kind, base=435):
    """Ridge: the formula's columns with penalty 1, the units with penalty g, the constant of the free units with (nearly) none."""
    from scipy.linalg import cho_factor, cho_solve
    d = np.r_[np.full(base, 1.0), np.full(len(Xy) - base, g)]
    if kind == "free":
        d[-1] = 1e-3
    A = (XX / w).astype("float32")
    A[np.diag_indices(len(d))] += d.astype("float32")
    return cho_solve(cho_factor(A, lower=True, overwrite_a=True, check_finite=False), (Xy / w).astype("float32"), check_finite=False)


def gate(a, b):
    """The made-up rule: RSI 30 counts only while both the last half hour is livelier and the last hour trades more than usual (an odd rule that needs two states at once)."""
    return a[:, R.ODD.index("rsi30")] * (b[:, R.STATE.index("size30")] > 0) * (b[:, R.STATE.index("volume60")] > 0)


def auc(up, z):
    r = up[np.argsort(z)]
    n1 = float(r.sum())
    return float(((r * np.arange(1.0, len(r) + 1)).sum() - n1 * (n1 + 1) / 2) / (n1 * (len(r) - n1)))


class Made:
    """Answers drawn from the formula and a made-up rule outside its reach, to see what the design can see."""

    def __init__(self, a, b, y):
        n, cut = len(y), np.array_split(np.arange(len(y)), len(y) // 20000 + 1)
        XX, Xy, Xg = np.zeros((435, 435)), np.zeros(435), np.zeros(435)
        for j in cut:
            X = columns(a[j].astype(float), b[j].astype(float))
            XX, Xy, Xg = XX + X.T @ X, Xy + X.T @ y[j], Xg + X.T @ gate(a[j], b[j])
        self.v, self.u = np.linalg.solve(XX / n + np.eye(435), Xy / n), np.linalg.solve(XX / n + 1e-6 * np.eye(435), Xg / n)
        q = [self.parts(a[j], b[j]) for j in cut]
        f, g, rng, self.size = np.concatenate([x[0] for x in q]), np.concatenate([x[1] for x in q]), np.random.default_rng(7), {}
        for w in WORTH:
            lo, hi = 0.0, 1.0
            for _ in range(18):
                k, t = (lo + hi) / 2, rng.integers(0, n, 400000)
                up = rng.random(400000) < np.clip(.5 + (f + k * g)[t] / 2, 0, 1)
                lo, hi = (k, hi) if auc(up, (f + k * g)[t]) - auc(up, f[t]) < w else (lo, k)
            self.size[w] = (lo + hi) / 2
        self.train = np.column_stack([y] + [self.draw(f, g, w, d, 0) for w in WORTH for d in range(DRAWS)])

    def parts(self, a, b):
        """The formula's call and what is left of the made-up rule once the formula's columns are taken out."""
        X = columns(a.astype(float), b.astype(float))
        return X @ self.v, gate(a, b) - X @ self.u

    def draw(self, f, g, w, d, stream):
        """+-1 from the probabilities; neighbours are correlated by a third, as answers of 15 minutes taken every ten minutes are."""
        from scipy.special import ndtr
        e = np.random.default_rng([d, int(1e4 * w), stream]).standard_normal(len(f) + 1)
        e = (e[1:] + .382 * e[:-1]) / (1 + .382 ** 2) ** .5
        return np.where(ndtr(e) < np.clip(.5 + (f + self.size[w] * g) / 2, 1e-6, 1 - 1e-6), 1.0, -1.0)


def history(coin):
    """As in length_s1: every tenth minute with a move beyond 5 bps, Bitstamp first and Binance after it."""
    _, r, p = R.ME.setup()
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {m: R.market(p, m, L.FIRST[m]) for m in ("bit", "bin")}
    i = np.arange(WARM, 365 * DAY, STEP)
    scale, rows = Inputs(M["bit"]["A"][i], M["bit"]["B"][i]), []
    for m in ("bit", "bin"):
        c = M[m]["c"]
        i = np.arange(WARM, len(c) - 20, STEP)
        y = c[i + 16] / c[i + 1] - 1
        k = np.abs(y) > 5e-4
        rows.append((*scale(M[m]["A"][i[k]], M[m]["B"][i[k]]), np.where(y[k] > 0, 1.0, -1.0), M[m]["minute"][i[k]]))
    a, b, y, when = (np.concatenate(q) for q in zip(*rows))
    if coin:
        y = np.random.default_rng(1).choice((-1.0, 1.0), len(y))
    jobs = [("bit", k, s0 + k * OOS) for k in range(30, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2])
    first = np.arange(WARM, 365 * DAY, STEP)
    return M, scale, a, b, y, when, jobs, scale(M["bit"]["A"][first], M["bit"]["B"][first])


def wide(kinds, coin=False, only=None):
    t0, pool = time.time(), ThreadPoolExecutor(6)
    M, scale, a, b, y, when, jobs, first = history(coin)
    nets = {(k, s): Hidden(s, k, *first) for k in kinds for s in SEEDS}
    n = {k: 435 + WIDE + (k == "free") for k in kinds}
    made = Made(a, b, y)
    Y, ns = made.train, made.train.shape[1]
    S = {q: [np.zeros((n[q[0]], n[q[0]])), np.zeros((n[q[0]], ns))] for q in nets}
    F, W, hi, last, out = [np.zeros((435, 435)), np.zeros((435, ns))], 0.0, 0, None, []
    names = ["formula", "rsi"] + [f"{k} | {g:g} | {how} | {s}" for k in kinds for g in PEN for how in ("sum", "alone") for s in (*SEEDS, "mean")]
    print(f"inputs {time.time() - t0:.0f} s, {len(y)} rows, weights of the made-up rule {made.size}", flush=True)
    for m, k, s in jobs[:only]:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        assert when[new - 1] + 16 < M[m]["minute"][s] - DAY
        w = 0.0 if last is None else .5 ** ((end - last) / DAY / HALF)
        W = w * W + new - hi
        F = [w * q for q in F]
        S = {q: [w * x for x in v] for q, v in S.items()}
        for j in np.array_split(np.arange(hi, new), (new - hi) // 20000 + 1) if new > hi else []:
            X = columns(a[j].astype(float), b[j].astype(float))
            F = [F[0] + X.T @ X, F[1] + X.T @ Y[j]]
            for q, net in nets.items():
                Z = np.concatenate([X.astype("float32"), net(a[j], b[j])], 1)
                S[q][0] += Z.T @ Z
                S[q][1] += Z.T @ Y[j]
        hi, last = new, end
        te = np.arange(s, s + OOS)
        ta, tb = scale(M[m]["A"][te], M[m]["B"][te])
        X = columns(ta.astype(float), tb.astype(float))
        zo = X @ np.linalg.solve(F[0] / W + np.eye(435), F[1] / W)                                          # minutes x sides
        col, X, seen = [zo[:, 0], M[m]["rsi"][te]], X.astype("float32"), {}
        y16 = M[m]["c"][te + 16] / M[m]["c"][te + 1] - 1
        far, (fo, ge) = np.abs(y16) > 5e-4, made.parts(ta, tb)
        ups = [made.draw(fo, ge, w, d, 1 + len(out))[far] > 0 for w in WORTH for d in range(DRAWS)]
        for i, up in enumerate(ups):
            w = WORTH[i // DRAWS]
            seen[f"known | {SIDES[1 + i]}"] = auc(up, (fo + made.size[w] * ge)[far]) - auc(up, fo[far])
        for kind in kinds:
            U = {q: net(ta, tb) for q, net in nets.items() if q[0] == kind}
            for g in PEN:
                x, z = [], []
                for q, u in U.items():
                    v = fit(*S[q], W, g, kind)
                    x.append(X @ v[:435] + u @ v[435:])
                    z.append(u @ fit(S[q][0][435:, 435:], S[q][1][435:, :1], W, g, kind, 0)[:, 0])
                for i, up in enumerate(ups):
                    seen[f"{kind} | {g:g} | {SIDES[1 + i]}"] = auc(up, np.mean([q[far, 1 + i] for q in x], 0)) - auc(up, zo[far, 1 + i])
                x = [q[:, 0] for q in x]
                col += [*x, np.mean(x, 0), *z, np.mean(z, 0)]
        out.append(dict(market=m, block=k, start=int(s), seen=seen, auc=np.round(L.aucs(pool, M[m]["c"], te, np.column_stack(col)), 6).tolist()))
        if len(out) % 20 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    if only:
        return names, out
    json.dump(dict(columns=names, blocks=out, size={str(k): x for k, x in made.size.items()}), open(HERE / "out" / f"{'coin_' if coin else ''}wide_{'_'.join(kinds)}.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def learn(a, b, r, w, seed, pool, stops=STOPS):
    """A hidden layer of 64 mirrored units learned with its output layer on what the formula leaves over: all rows at once, L-BFGS; the weights after each of ``stops`` steps."""
    from scipy.optimize import minimize
    p0 = [*draw(seed, SMALL), np.zeros(SMALL, "float32")]
    shape, w = [q.shape for q in p0], (w / w.sum()).astype("float32")
    cut = np.cumsum([0] + [q.size for q in p0])
    part = [slice(i, i + 2500) for i in range(0, len(r), 2500)]
    r = r.astype("float32")
    split = lambda t: [t[i:j].reshape(s).astype("float32") for i, j, s in zip(cut, cut[1:], shape)]  # noqa: E731

    def one(q):
        j, (wa, wb, c, o) = q
        aj, bj = a[j], b[j]
        u, v = aj @ wa, bj @ wb
        v += c
        p, n = v + u, v - u                                        # the unit read as it is, and with the signed inputs turned
        dp, dn = 1 / (1 + np.abs(p)), 1 / (1 + np.abs(n))
        p *= dp
        n *= dn
        z = (p - n) / 2
        e = z @ o - r[j]
        d = 2 * w[j] * e
        dp *= dp
        dn *= dn
        k = d[:, None] * (o / 2)
        x, h = (dp + dn) * k, (dp - dn) * k
        return float((w[j] * e * e).sum()), np.concatenate([(aj.T @ x).ravel(), (bj.T @ h).ravel(), h.sum(0), z.T @ d])

    def loss(t):
        q = split(t)
        g = list(pool.map(one, [(j, q) for j in part]))
        o = t[cut[3]:]
        grad = np.sum([x[1] for x in g], 0).astype(float)
        grad[cut[3]:] += 2e-3 * o
        return sum(x[0] for x in g) + 1e-3 * float(o @ o), grad

    keep, count = {}, [0]

    def step(t):
        count[0] += 1
        if count[0] in stops:
            keep[count[0]] = split(t.copy())
    f = minimize(loss, np.concatenate([q.ravel() for q in p0]).astype(float), jac=True, method="L-BFGS-B", callback=step, options=dict(maxiter=max(stops), maxcor=20, ftol=0, gtol=0))
    for s in stops:
        keep.setdefault(s, split(f.x))
    return keep, count[0]


def answer(a, b, q):
    return units(a, b, q[:3], "odd") @ q[3]


def trained(coin=False):
    """The formula of every ten days (its scores come from the wide run's own code) and a small mirrored network learned every half-year on what it leaves over."""
    t0, pool = time.time(), ThreadPoolExecutor(THREADS)
    M, scale, a, b, y, when, jobs, _ = history(coin)
    clock = lambda s: int(np.datetime64(s + "T00:00", "m").astype(np.int64))  # noqa: E731
    dates = [clock(f"{j}-{h}-01") for j in range(2019, 2027) for h in ("01", "07")]
    nets, steps = {}, []
    for d in dates:
        n = int(np.searchsorted(when, d - DAY - 20))
        w = .5 ** ((d - when[:n]) / DAY / HALF)
        XX, Xy = np.zeros((435, 435)), np.zeros(435)
        cut = np.array_split(np.arange(n), n // 20000 + 1)
        for X, x in pool.map(lambda j: (lambda Z: ((Z * w[j, None]).T @ Z, Z.T @ (w[j] * y[j])))(columns(a[j].astype(float), b[j].astype(float))), cut):  # noqa: B023
            XX, Xy = XX + X, Xy + x
        v = np.linalg.solve(XX / w.sum() + np.eye(435), Xy / w.sum())
        left = y[:n] - np.concatenate(list(pool.map(lambda j: columns(a[j].astype(float), b[j].astype(float)) @ v, cut)))  # noqa: B023
        nets[d] = []
        for s in SEEDS:
            q, k = learn(a[:n], b[:n], left, w, s, pool)
            nets[d].append(q)
            steps.append(k)
        print(f"{np.datetime64(d, 'm')} {n} rows, {time.time() - t0:.0f} s", flush=True)
    F, W, hi, last, out = [np.zeros((435, 435)), np.zeros(435)], 0.0, 0, None, []
    names = ["formula"] + [f"{t} | {how} | {s}" for t in STOPS for how in ("sum", "alone") for s in (*SEEDS, "mean")]
    for m, k, s in jobs:
        end = M[m]["minute"][s] - DAY - 20
        new = int(np.searchsorted(when, end))
        w = 0.0 if last is None else .5 ** ((end - last) / DAY / HALF)
        W, F = w * W + new - hi, [w * q for q in F]
        if new > hi:
            X = columns(a[hi:new].astype(float), b[hi:new].astype(float))
            F = [F[0] + X.T @ X, F[1] + X.T @ y[hi:new]]
        hi, last = new, end
        d = [q for q in dates if q <= M[m]["minute"][s]]
        if not d:
            continue
        te = np.arange(s, s + OOS)
        ta, tb = scale(M[m]["A"][te], M[m]["B"][te])
        zo = columns(ta.astype(float), tb.astype(float)) @ np.linalg.solve(F[0] / W + np.eye(435), F[1] / W)
        col = [zo]
        for t in STOPS:
            z = [answer(ta, tb, q[t]) for q in nets[d[-1]]]
            z.append(np.mean(z, 0))
            col += [zo + q for q in z] + z
        out.append(dict(market=m, block=k, start=int(s), auc=np.round(L.aucs(pool, M[m]["c"], te, np.column_stack(col)), 6).tolist()))
    json.dump(dict(columns=names, blocks=out, steps=steps), open(HERE / "out" / ("coin_trained.json" if coin else "trained.json"), "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def planted():
    """The same networks on markets with a known rule, trained on the thirty days of the default network's cells; settings chosen on its validation block (today's move)."""
    import pandas as pd
    P = module(EXP / "planted_state_s2/run.py", "planted_state")
    R.ME.setup()
    pool, out, M = ThreadPoolExecutor(6), {}, {}
    jobs = [(mk, f) for mk, fs in (("S20", (-9, -7, -5, -3)), ("X20", (-9, -7, -5, -3)), ("R10", None), ("N0", None)) for f in (fs or sorted(int(q.name.split("__f")[1].split("__")[0]) for q in (HERE.parents[2] / "runs/scenarios/planted_indicator_v1").glob(f"*default_{mk}__f*")))]
    for mk, f in jobs:
        if mk not in M:
            t = pd.read_csv(f"D:/Разобрать/nt/nt_hyp_data/planted/{mk}.csv")
            M = {mk: R.market({f"x_{k}": t[k].to_numpy(float) for k in ("open", "high", "low", "close", "volume")}, "x", t["timestamp"][0])}
            truth = np.load(f"D:/Разобрать/nt/nt_hyp_data/planted/{mk}_oracle.npy").astype(float)
        c = M[mk]["c"]
        d = P.old_cell(f) if mk in ("S20", "X20") else next((HERE.parents[2] / "runs/scenarios/planted_indicator_v1").glob(f"*default_{mk}__f{f}__*/meta.json")).parent
        tr, va, te = (P.rows(d, n) for n in ("train", "val", "test"))
        assert tr[-1] + 20 < va[0] and va[-1] + 20 < te[0]
        y = c[tr + 16] / c[tr + 1] - 1
        fitted, y = tr[np.abs(y) > 5e-4], np.sign(y[np.abs(y) > 5e-4])
        scale = Inputs(M[mk]["A"][tr], M[mk]["B"][tr])
        x = {n: scale(M[mk]["A"][t], M[mk]["B"][t]) for n, t in (("all", tr), ("fit", fitted), ("va", va), ("te", te))}
        X, w = {n: columns(*x[n]).astype(float) for n in ("fit", "va", "te")}, float(len(y))
        v = np.linalg.solve(X["fit"].T @ X["fit"] / w + np.eye(435), X["fit"].T @ y / w)
        base = {n: X[n] @ v for n in X}
        S = {"formula": [(base["va"], base["te"])]}
        for kind in KINDS:
            H = [Hidden(s, kind, *x["all"]) for s in SEEDS]
            z = {n: [np.concatenate([X[n], h(*x[n])], 1) for h in H] for n in X}
            S[f"wide {kind}"] = []
            for g in PEN:
                q = [fit(Z.T @ Z, Z.T @ y, w, g, kind) for Z in z["fit"]]
                S[f"wide {kind}"].append(tuple(np.mean([Z @ k for Z, k in zip(z[n], q)], 0) for n in ("va", "te")))
        q = [learn(*x["fit"], y - base["fit"], np.ones(len(y)), s, pool)[0] for s in SEEDS]
        S["trained"] = [tuple(base[n] + np.mean([answer(*x[n], k[t]) for k in q], 0) for n in ("va", "te")) for t in STOPS]
        r = {"oracle": float(L.aucs(pool, c, te, truth[te][:, None])[0][0])}
        for n, s in S.items():
            j = int(np.argmax(L.aucs(pool, c, va, np.column_stack([q[0] for q in s]))[0]))
            r[n] = float(L.aucs(pool, c, te, s[j][1][:, None])[0][0])
            r[f"{n}, setting"] = j
        out[f"{mk} {f}"] = r
        print(mk, f, json.dumps(r), flush=True)
    json.dump(out, open(HERE / "out/planted.json", "w", encoding="utf-8", newline="\n"), indent=0)


def report(coin=False):
    D = {n: json.load(open(HERE / "out" / f"{'coin_' if coin else ''}{n}.json", encoding="utf-8")) for n in ("wide_odd", "wide_free", "trained")}
    o, e = D.pop("wide_odd"), D.pop("wide_free")                                # one table from the two runs; both hold the same formula
    assert o["size"] == e["size"] and all(x["block"] == z["block"] and x["market"] == z["market"] and x["auc"][0][:2] == z["auc"][0][:2] for x, z in zip(o["blocks"], e["blocks"], strict=True))
    D["wide"] = dict(columns=o["columns"] + e["columns"][2:], blocks=[dict(x, auc=[p + q[2:] for p, q in zip(x["auc"], z["auc"])], seen=x["seen"] | z["seen"]) for x, z in zip(o["blocks"], e["blocks"], strict=True)])
    s0 = next(q["start"] - q["block"] * OOS for q in D["wide"]["blocks"] if q["market"] == "bit")
    zero = int(np.datetime64(L.FIRST["bit"], "m").astype(np.int64))
    day = lambda y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - zero  # noqa: E731
    G, T, level = dict(rules={}, beside={}, path={}, levels={}, chosen={}), [], 1 - .05 / 4
    sets = {}
    for n, d in D.items():
        B = d["blocks"]
        pick = [q for q in B if q["market"] == "bit" and day(2019) <= s0 + q["block"] * OOS < day(2021)]
        sets[n] = {"2019-20": pick, "since 2021": [q for q in B if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in B if q["market"] == "bin"]}
        assert [len(v) for v in sets[n].values()] == [71, 160, 23], [len(v) for v in sets[n].values()]
    C = {n: {c: i for i, c in enumerate(d["columns"])} for n, d in D.items()}
    v = lambda n, w, c, t: np.array([q["auc"][t][C[n][c]] for q in sets[n][w]])  # noqa: E731
    for w in ("since 2021", "23 Binance"):                                     # both runs hold the same formula
        assert np.abs(v("wide", w, "formula", 0) - v("trained", w, "formula", 0)).max() < 2e-6
    if not coin:
        old = json.load(open(EXP / "length_s1/out/blocks.json", encoding="utf-8"))
        k = old["columns"].index("state | half-life 365 | 1.0")
        was = {(o["market"], o["block"]): o["auc"] for o in old["blocks"]}
        gap = max(abs(q["auc"][t][C["wide"]["formula"]] - was[q["market"], q["block"]][t][k]) for q in D["wide"]["blocks"] for t in (0, 1))
        T.append(f"the formula is that of length_s1: largest difference of a block's AUC {gap:.1e}")
        assert gap < 1e-4, gap
    for kind in KINDS:
        for how in ("sum", "alone"):
            G["chosen"][f"wide {kind} {how}"] = "{} | {:g} | {} | mean".format(kind, max(PEN, key=lambda g: v("wide", "2019-20", f"{kind} | {g:g} | {how} | mean", 1).mean()), how)  # noqa: B023
    for how in ("sum", "alone"):
        G["chosen"][f"trained {how}"] = "{} | {} | mean".format(max(STOPS, key=lambda g: v("trained", "2019-20", f"{g} | {how} | mean", 1).mean()), how)  # noqa: B023
    T += ["chosen on 71 blocks of 2019 and 2020 (later move): " + "; ".join(f"{k}: {q}" for k, q in G["chosen"].items()), ""]
    A = {k: (k.split()[0], q) for k, q in G["chosen"].items()} | {"formula": ("wide", "formula"), "RSI 30": ("wide", "rsi")}
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731

    def test(x, z, w, lv):
        return [(R.ME.boot if w == "since 2021" else R.student)(v(A[x][0], w, A[x][1], t) - v(A[z][0], w, A[z][1], t), lv) for t in (0, 1)]
    for n, x, z, w in (("M1", "wide odd sum", "formula", "since 2021"), ("M2", "wide odd sum", "formula", "23 Binance"), ("M3", "wide odd sum", "wide free sum", "since 2021"), ("M4", "trained sum", "formula", "since 2021")):
        d = test(x, z, w, level)
        G["rules"][n] = dict(a=x, b=z, where=w, today=d[0], later=d[1], holds=all(q["lo"] > 0 for q in d))
        T.append(f"{n} {x} - {z}, {w}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if G['rules'][n]['holds'] else 'does not hold'}")
    T += ["", "beside, 95%: today | later"]
    for w in ("since 2021", "23 Binance"):
        for x, z in (("wide odd sum", "formula"), ("wide free sum", "formula"), ("wide odd sum", "wide free sum"), ("trained sum", "formula"), ("wide odd alone", "formula"), ("wide free alone", "formula"), ("wide odd alone", "wide free alone"), ("trained alone", "formula")):
            d = test(x, z, w, .95)
            G["beside"][f"{x} - {z}, {w}"] = dict(today=d[0], later=d[1])
            T.append(f"  {w:11} {x:15} - {z:15} {f(d[0])} | {f(d[1])}")
        for x in A:
            G["levels"][f"{x}, {w}"] = [float(v(A[x][0], w, A[x][1], t).mean()) for t in (0, 1)]
        T.append(f"  {w:11} levels (today): " + ", ".join(f"{x} {G['levels'][f'{x}, {w}'][0]:.4f}" for x in A))
    T += ["", "every setting, sum - formula, later move: 2019-20 (choice) / since 2021 / Binance"]
    for n, arms in (("wide", [(f"{k} {g:g}", f"{k} | {g:g} | sum | mean") for k in KINDS for g in PEN]), ("trained", [(f"trained {t} steps", f"{t} | sum | mean") for t in STOPS])):
        for a, c in arms:
            G["path"][a] = [float((v(n, w, c, 1) - v(n, w, "formula", 1)).mean()) for w in ("2019-20", "since 2021", "23 Binance")]
            T.append(f"  {a:20} " + " / ".join(f"{q:+.4f}" for q in G["path"][a]))
    T += ["", "what the design sees of a made-up rule (RSI 30 counts only in lively, busy minutes; outside the formula's reach), since 2021:"]
    G["seen"] = {}
    q = lambda n: np.array([x["seen"][n] for x in sets["wide"]["since 2021"]])  # noqa: E731
    for w in WORTH:
        for kind in KINDS:
            c = " | ".join(G["chosen"][f"wide {kind} sum"].split(" | ")[:2])
            known, found = [q(f"known | {w:g}, draw {d}") for d in range(DRAWS)], [q(f"{c} | {w:g}, draw {d}") for d in range(DRAWS)]
            best = max((float(np.mean([q(f"{kind} | {g:g} | {w:g}, draw {d}").mean() for d in range(DRAWS)])), g) for g in PEN)
            z = [R.ME.boot(x, level) for x in found]
            G["seen"][f"{kind}, {w:g}"] = dict(known=float(np.mean(known)), found=[x["mean"] for x in z], lo=[x["lo"] for x in z], best=best)
            T.append(f"  worth {np.mean(known):+.4f} if known; the {kind} units ({c}) find " + " and ".join(f"{x['mean']:+.4f} [{x['lo']:+.4f}, {x['hi']:+.4f}]" for x in z) + f"; at their best penalty for this rule ({best[1]:g}) {best[0]:+.4f}")
    if (HERE / "out/planted.json").exists() and not coin:
        Z = json.load(open(HERE / "out/planted.json", encoding="utf-8"))
        G["planted"] = {}
        T += ["", "planted markets, thirty days (AUC and R = share of the edge of the planted score)"]
        for mk in ("S20", "X20", "R10", "N0"):
            q = [x for k, x in Z.items() if k.split()[0] == mk]
            m = {k: float(np.mean([x[k] for x in q])) for k in ("oracle", "formula", "wide odd", "wide free", "trained")}
            G["planted"][mk] = dict(m, folds=len(q), R={k: (x - .5) / (m["oracle"] - .5) for k, x in m.items()})
            T.append(f"  {mk:3} {len(q)} folds: " + " | ".join(f"{k} {x:.4f}" + ("" if mk == "N0" else f" (R {G['planted'][mk]['R'][k]:.2f})") for k, x in m.items()))
    if not coin:
        (HERE / "out/report.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
        json.dump(G, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    a = sys.argv[1:]
    c = "coin" in a
    if a[0] == "planted":
        planted()
    elif a[0] == "wide":
        wide([a[1]], c)
    else:
        dict(trained=trained, report=report)[a[0]](c)
