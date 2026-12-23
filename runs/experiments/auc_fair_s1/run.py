"""auc_fair_s1: see SPEC.md. python run.py coin | memory | formula | horizon -> out/<name>.json, independent of each other; python run.py report -> out/report.{json,txt}"""
import importlib.util
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1" if sys.argv[1:2] in (["coin"], ["memory"]) else "4"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, PRICES = HERE.parent, "D:/Разобрать/nt/nt_hyp_data/luck/prices.npz"
OOS, H, MOVE, PARTS, APART = 14851, (10, 15, 20), 5e-4, 10, 3       # a block is cut into ten parts; pairs of minutes count when at least two whole parts lie between them
BACK, SEEDS, KEEP = (5, 15, 30, 60, 240, 1440), 64, {}


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def both(y, z, parts=PARTS, apart=APART):
    """[the AUC as used so far, the AUC over far pairs only] of one score on one block, moves beyond 5 bps. ``y`` and ``z`` in the order of time, without gaps. Equal scores count in that order, not half."""
    m = np.abs(y) > MOVE
    o = np.argsort(z[m], kind="stable")
    up, part = (y[m] > 0)[o], (np.arange(len(y)) * parts // len(y))[m][o]
    falls = np.zeros((len(o), parts))
    falls[np.arange(len(o)), part] = ~up
    below = np.cumsum(falls, 0)                                    # how many falls of each part have a lower score
    far = (np.abs(np.subtract.outer(np.arange(parts), np.arange(parts))) >= apart).astype(float)
    won = np.zeros((parts, parts))
    np.add.at(won, part[up], below[up])                            # part of the rise x part of the fall
    pairs = np.outer(np.bincount(part[up], minlength=parts), np.bincount(part[~up], minlength=parts)).astype(float)
    return [float(won.sum() / pairs.sum()), float((won * far).sum() / (pairs * far).sum())]


def three(c, te, z, wait):
    """Mean of 10, 15 and 20 minutes; ``z`` is one score or one for each horizon."""
    return np.mean([both(c[te + wait + h] / c[te + wait] - 1, z if z.ndim == 1 else z[:, j]) for j, h in enumerate(H)], 0).tolist()


def coin_one(seed):
    with np.load(PRICES) as z:
        size = np.diff(np.log(z["bin_close"].astype(float)))[-20 * OOS - 1500:]
    p = np.exp(np.r_[0.0, np.cumsum(size * np.random.default_rng(seed).choice([-1, 1], len(size)))])
    return [[three(p, np.arange(1450 + g * OOS, 1450 + (g + 1) * OOS), np.log(p[np.arange(1450 + g * OOS, 1450 + (g + 1) * OOS) - b] / p[1450 + g * OOS: 1450 + (g + 1) * OOS]), 0) for b in BACK] for g in range(20)]


def coin():
    """Markets without a signal: the real sizes of 206 days, a coin for every direction; the score is the price change of the last b minutes read against its direction."""
    with ProcessPoolExecutor(6) as ex:
        a = np.array([q for r in ex.map(coin_one, range(SEEDS)) for q in r])                               # blocks x look-back x measure
    json.dump(dict(back=BACK, blocks=len(a), mean=(a.mean(0) - .5).tolist(), se=(a.std(0, ddof=1) / len(a) ** .5).tolist()), open(HERE / "out/coin.json", "w", encoding="utf-8", newline="\n"), indent=0)


def memory_one(a):
    if not KEEP:
        KEEP["m"] = module(EXP / "memory_s1/run.py", "memory_run")
    m = KEEP["m"]
    F, r, p = m.setup()
    mk, key, s = a
    w = min(m.WARM, s - m.LAY)
    q = [p[f"{mk}_{k}"][s - m.LAY - w: s + OOS + 60] for k in ("open", "high", "low", "close", "volume")]
    c, tr, te, out = q[3], np.arange(max(w, 60), w + m.TRAIN), np.arange(w + m.LAY, w + m.LAY + OOS), dict(market=mk, block=str(key), arms={})
    for arm, x in m.inputs(F, *q).items():
        mu, sd = x[tr].mean(0), np.maximum(x[tr].std(0), 1e-3)
        A, B, th, z = np.column_stack([(x[tr] - mu) / sd, np.ones(len(tr))]), (x[te] - mu) / sd, None, []
        for h in H:
            v = c[tr + h] / c[tr] - 1
            g = np.abs(v) > MOVE
            y = (v[g] > 0).astype(float)
            th = m.newton(A[g], y, 1e-4, np.r_[np.zeros(A.shape[1] - 1), np.log(y.mean() / (1 - y.mean()))] if th is None else th)
            z.append(B @ th[:-1])
        z = np.column_stack(z)
        out["arms"][arm] = [three(c, te, z, t) for t in (0, 1)]
    return out


def memory():
    """The nine sets of inputs of memory_s1, fitted as there."""
    t0, r = time.time(), module(EXP / "other_years_s3/report.py", "other_years_report")
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    J = [("bin", k, s) for k, s in r.C.blocks()[0]] + [("bit", k, s0 + k * OOS) for k in range(101, 261)]
    with ProcessPoolExecutor(6) as ex:
        R = list(ex.map(memory_one, J, chunksize=2))
    json.dump(R, open(HERE / "out/memory.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"{len(R)} blocks, {time.time() - t0:.0f} s")


def formula():
    """The formula as in formula_net_s1, seven RSIs that nobody trained, the network's start; the network on the 38 blocks that have cells."""
    t0 = time.time()
    W = module(EXP / "forward_v1/forward.py", "forward")
    N = module(EXP / "formula_net_s1/run.py", "formula_net")
    ONE = module(EXP / "one_indicator_s1/run.py", "one_run")
    F, r = W.F, ONE.ME.setup()[1]
    M, _ = W.history()
    C, missing = N.cells()
    assert not missing
    first = {str(f["block"]): f["first"] for f in N.FOLDS}
    rows, f, used, out = {}, F.Formula(json.load(open(EXP / "direction_formula_s1/scale.json", encoding="utf-8"))), dict(bit=0, bin=0), []
    for m, q in M.items():
        i = np.arange(W.WARM, len(q["close"]) - 20, W.STEP)
        y = F.answer(q["close"], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), q["minute"][i[k]]
    names = [n for n in F.SIGNED if n.startswith("rsi")]
    for m, k, s in [("bit", k, N.S0 + k * OOS) for k in range(101, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2]):
        q, te = M[m], np.arange(s, s + OOS)
        now = int(q["minute"][s]) - F.DAY
        for n in ("bit", "bin"):
            i, y, when = rows[n]
            e = int(np.searchsorted(when, now - F.WAIT - F.REACH, "right"))
            if e > used[n]:
                j = slice(used[n], e)
                f.learn(M[n]["A"][i[j]], M[n]["B"][i[j]], y[j], when[j], now)
                used[n] = e
        Z = {"formula": f.score(q["A"][te], q["B"][te]), "start": np.column_stack(W.start_scores(q["close"], s)), **{n: -q["A"][te, F.SIGNED.index(n)].astype(float) for n in names}}
        got = {n: [three(q["close"], te, z, t) for t in (0, 1)] for n, z in Z.items()}
        d = C.get((m, str(k))) or ([Path(p) for p in sorted(N.glob.glob(ONE.CELLS[str(k)[0]].format(str(k)[1:])))] if m == "bin" else [])
        if d:
            net = [N.served(x, s, q["close"][te], first.get(str(k), 0) if m == "bit" else 0)[1] for x in d]
            got["network"] = np.mean([[three(q["close"], te, z, t) for t in (0, 1)] for z in net], 0).tolist()
        out.append(dict(market=m, block=str(k), auc=got))
        if len(out) % 40 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    json.dump(out, open(HERE / "out/formula.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s")


def horizon():
    """The levels of horizon_s1 since 2021: the formula that learns the sign, and RSI 30, at 15 minutes to a day; months of thirty days, far pairs lie three days apart or more."""
    t0 = time.time()
    B = module(EXP / "horizon_s1/beside.py", "horizon_beside")
    m = B.m
    _, r, p = m.R.ME.setup()
    b = m.market(p, "bit")
    n, root, k = len(b["lc"]), np.sqrt(m.HS), m.PEN.index(1.0)
    start = {y: int(np.datetime64(f"{y}-01-01T00:00", "m").astype(np.int64)) - int(b["minute"][0]) for y in m.YEARS} | {2026: n - max(m.HS) - 1}
    T, S = [], []
    for y in [y for y in m.YEARS if y >= 2021]:
        G = B.Sign(b, np.arange(m.WARM, start[y] - m.DAY - max(m.HS) - 1, m.STEP))
        t = np.arange(start[y], start[y + 1], m.GRID)
        T.append(t)
        S.append(G.bps(b, t)[:, :, k].astype(np.float32))
        print(y, f"{time.time() - t0:.0f} s", flush=True)
    t, S = np.concatenate(T), np.concatenate(S)
    move, _ = m.moves(b, t)
    unit, day, rsi = 1e4 * b["u"][t][:, None] * root, b["minute"][t] // m.DAY, -b["A"][t, m.R.ODD.index("rsi30")].astype(float)
    d, out = (day - day.min()) // 30, {}
    for j, h in enumerate(m.HS):
        out[str(h)] = {name: [both(1e-4 * move[d == q, j], z[d == q], apart=2) for q in range(d.max())] for name, z in (("sign", S[:, j] / unit[:, j]), ("rsi", rsi))}
    json.dump(out, open(HERE / "out/horizon.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))
    print(f"done, {time.time() - t0:.0f} s")


def report():
    G, L = {}, []
    q = json.load(open(HERE / "out/coin.json", encoding="utf-8"))
    L.append(f"markets without a signal, {q['blocks']} blocks: AUC - 0.5 of the last move read against its direction, by the minutes looked back: as used so far | far pairs (standard errors in brackets)")
    for b, x, e in zip(q["back"], q["mean"], q["se"]):
        L.append(f"  {b:5} min  {x[0]:+.4f} ({e[0]:.4f}) | {x[1]:+.4f} ({e[1]:.4f})")
    G["coin"] = dict(q, fair=bool(all(abs(x[1]) < 3 * e[1] for x, e in zip(q["mean"], q["se"]))))
    L.append(f"  the far pairs give 0.5 within three standard errors at every look-back: {'yes' if G['coin']['fair'] else 'NO'}")
    boot, student = module(EXP / "memory_s1/run.py", "memory_run").boot, module(EXP / "beyond_rsi_s1/run.py", "beyond_run").student
    A = {k: {(x["market"], x["block"]): x[n] for x in json.load(open(HERE / f"out/{k}.json", encoding="utf-8"))} for k, n in (("memory", "arms"), ("formula", "auc"))}
    old = {(x["market"], str(x["block"])): x for x in json.load(open(EXP / "memory_s1/out/blocks.json", encoding="utf-8"))}
    gap = max(abs(np.mean(old[k][a][t]) - v[a][t][0]) for k, v in A["memory"].items() for a in v for t in (0, 1))
    seen = {(x["market"], str(x["block"])): x["auc"] for x in json.load(open(EXP / "direction_formula_s1/out/blocks.json", encoding="utf-8"))}
    first = json.load(open(EXP / "length_s1/out/blocks.json", encoding="utf-8"))
    j, early = [first["columns"].index(n) for n in ("state | half-life 365 | 1.0", "rsi")], {(x["market"], str(x["block"])): x["auc"] for x in first["blocks"]}
    gap2 = max(abs(seen[k][t] - v["formula"][t][0]) for k, v in A["formula"].items() for t in (0, 1))
    gap3 = [max(abs(early[k][t][i] - v[n][t][0]) for k, v in A["formula"].items() for t in (0, 1)) for i, n in zip(j, ("formula", "rsi30"))]
    assert gap < 1e-6 and gap2 < 1e-6 and gap3[1] < 1e-5 and gap3[0] < .003, (gap, gap2, gap3)      # length_s1 lets old minutes fade in steps of ten days: direction_formula_s1, "The control F0 failed"
    L += ["", f"the old AUCs are those of memory_s1 (largest difference {gap:.0e}), of direction_formula_s1 ({gap2:.0e}) and, for RSI 30, of length_s1 ({gap3[1]:.0e}); the formula of length_s1 lies up to {gap3[0]:.4f} away, as known", "", "the night's claims, by their old rules: as used so far | far pairs"]
    where = {"since 2021": lambda k: k[0] == "bit", "23 Binance": lambda k: k[0] == "bin", "15 of 2021-25": lambda k: k[0] == "bit"}
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731

    def gain(src, a, b, w, t, i):
        return np.array([v[a][t][i] - v[b][t][i] for k, v in A[src].items() if where[w](k) and a in v and b in v])

    G["claims"] = {}
    for name, src, a, b, w, level in (
            ("C1", "memory", "M", "W", "since 2021", 1 - .05 / 3), ("C1 on Binance", "memory", "M", "W", "23 Binance", .95),
            ("C2", "memory", "L1440", "R8", "since 2021", .95), ("C2 on Binance", "memory", "L1440", "R8", "23 Binance", .95),
            ("C3", "formula", "formula", "rsi30", "since 2021", .95), ("C3 on Binance", "formula", "formula", "rsi30", "23 Binance", .95),
            ("C4", "formula", "formula", "network", "23 Binance", .95), ("C4 in 2021-25", "formula", "formula", "network", "15 of 2021-25", .975),
            ("C5", "formula", "rsi30", "network", "23 Binance", .95), ("C5 in 2021-25", "formula", "rsi30", "network", "15 of 2021-25", .975),
            ("beside: formula - the network's start", "formula", "formula", "start", "since 2021", .95), ("beside: formula - the network's start, Binance", "formula", "formula", "start", "23 Binance", .95),
            ("beside: M - R8", "memory", "M", "R8", "since 2021", .95), ("beside: L1440 - M", "memory", "L1440", "M", "since 2021", .95), ("beside: W - R8", "memory", "W", "R8", "since 2021", .95)):
        z = {i: [(boot if w == "since 2021" else student)(gain(src, a, b, w, t, i), level) for t in (0, 1)] for i in (0, 1)}
        lost = gain(src, a, b, w, 0, 0) - gain(src, a, b, w, 0, 1)
        G["claims"][name] = dict(a=a, b=b, where=w, level=level, old=z[0], fair=z[1], stood=all(x["lo"] > 0 for x in z[0]), stands=all(x["lo"] > 0 for x in z[1]), lost=student(lost, .95))
        L.append(f"{name}: {a} - {b}, {w} ({100 * level:.1f}%)\n    today {f(z[0][0])} | {f(z[1][0])}\n    later {f(z[0][1])} | {f(z[1][1])}\n    the measure gave {f(G['claims'][name]['lost'])} of it; {'STANDS' if G['claims'][name]['stands'] else 'FALLS' if G['claims'][name]['stood'] else 'did not hold before, does not now'}")
    L += ["", "levels, today's move: as used so far | far pairs"]
    G["levels"] = {}
    for src in ("formula", "memory"):
        for w in ("since 2021", "23 Binance"):
            keys = sorted({n for k, v in A[src].items() if where[w](k) for n in v}, key=lambda n: (not n.startswith(("formula", "network", "start")), n))
            G["levels"][f"{src}, {w}"] = {n: np.mean([v[n][0] for k, v in A[src].items() if where[w](k) and n in v], 0).tolist() for n in keys}
            L.append(f"  {w}: " + "; ".join(f"{n} {x[0]:.4f} | {x[1]:.4f}" for n, x in G["levels"][f"{src}, {w}"].items()))
    q = json.load(open(HERE / "out/horizon.json", encoding="utf-8"))
    L += ["", "C6, horizon_s1 since 2021, mean of the months: the formula that learns the sign, as used so far | far pairs [95%, t over the months]; RSI 30"]
    G["horizon"] = {}
    for h, v in q.items():
        G["horizon"][h] = {n: dict(old=float(np.mean([x[0] for x in z])), fair=student(np.array([x[1] for x in z]) - .5, .95)) for n, z in v.items()}
        s, r = G["horizon"][h]["sign"], G["horizon"][h]["rsi"]
        L.append(f"  {h:>5} min  {s['old']:.4f} | {.5 + s['fair']['mean']:.4f} [{.5 + s['fair']['lo']:.4f}, {.5 + s['fair']['hi']:.4f}];  RSI 30 {r['old']:.4f} | {.5 + r['fair']['mean']:.4f} [{.5 + r['fair']['lo']:.4f}, {.5 + r['fair']['hi']:.4f}]")
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(G, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    if sys.argv[1] != "report" and sys.argv[1] != "memory":
        k = importlib.import_module("ctypes").windll.kernel32
        k.SetPriorityClass(importlib.import_module("ctypes").c_void_p(-1), 0x4000)
        k.SetProcessAffinityMask(importlib.import_module("ctypes").c_void_p(-1), importlib.import_module("ctypes").c_void_p(0xFFFF0000))
    dict(coin=coin, memory=memory, formula=formula, horizon=horizon, report=report)[sys.argv[1]]()
