"""direction_formula_s1: see SPEC.md. python run.py -> scale.json, out/blocks.json; python run.py report -> out/report.{json,txt}; python run.py check -> the control F0 alone"""
import glob
import importlib.util
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "8")
import numpy as np  # noqa: E402

import direction_formula as F  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
DAY, OOS, WARM, STEP, YEAR = F.DAY, 14851, 20000, 10, 36
FIRST = dict(bit="2016-12-31T19:00", bin="2025-10-01T00:00")


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def auc(move, z):
    """Chance that the higher score belongs to the rise, moves beyond 5 bps, ties counted half."""
    m = np.abs(move) > F.MOVE
    z, up = z[m], move[m] > 0
    o = np.argsort(z, kind="stable")
    s = z[o]
    first = np.r_[0, np.flatnonzero(np.diff(s)) + 1]
    rank = np.repeat((first + np.r_[first[1:], len(s)] + 1) / 2, np.diff(np.r_[first, len(s)]))
    n1 = up.sum()
    return float((rank[up[o]].sum() - n1 * (n1 + 1) / 2) / (n1 * (len(s) - n1)))


def entropy(move, p):
    """Cross-entropy on moves beyond 5 bps, thousandths of a nat below a coin's."""
    m = np.abs(move) > F.MOVE
    p, up = np.clip(p[m], 1e-7, 1 - 1e-7), move[m] > 0
    return float(1000 * (np.log(2) + np.where(up, np.log(p), np.log1p(-p)).mean()))


def main():
    t0 = time.time()
    ONE = module(EXP / "one_indicator_s1/run.py", "one_run")
    _, r, p = ONE.ME.setup()                               # low priority, the slow cores, the prices
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    M = {}
    for m, first in FIRST.items():
        q = [p[f"{m}_{k}"].astype(float) for k in ("open", "high", "low", "close", "volume")]
        minute = int(np.datetime64(first, "m").astype(np.int64)) + np.arange(len(q[3]))
        A, B = F.inputs(*q, minute)
        M[m] = dict(c=q[3], minute=minute, A=A, B=B)
    i = np.arange(WARM, 365 * DAY, STEP)
    scale = F.scale_of(M["bit"]["A"][i], M["bit"]["B"][i])
    json.dump(scale, open(HERE / "scale.json", "w", encoding="utf-8", newline="\n"), indent=0)
    rows = {}
    for m, q in M.items():
        i = np.arange(WARM, len(q["c"]) - 20, STEP)
        y = F.answer(q["c"], i)
        k = np.abs(y) > F.MOVE
        rows[m] = i[k], np.sign(y[k]), q["minute"][i[k]]
    print(f"inputs, {time.time() - t0:.0f} s", flush=True)
    jobs = [("bit", k, s0 + k * OOS) for k in range(30, 261)] + sorted([("bin", k, s) for k, s in r.C.blocks()[0]], key=lambda q: q[2])
    f, used, past, out = F.Formula(scale), dict(bit=0, bin=0), [], []
    for m, k, s in jobs:
        q, te = M[m], np.arange(s, s + OOS)
        now = int(q["minute"][s]) - DAY
        for n in ("bit", "bin"):
            i, y, when = rows[n]
            e = int(np.searchsorted(when, now - F.WAIT - F.REACH, "right"))
            j = slice(used[n], e)
            if e > used[n] or n == "bit":
                f.learn(M[n]["A"][i[j]], M[n]["B"][i[j]], y[j], when[j], now)
            used[n] = max(e, used[n])
        z = f.score(q["A"][te], q["B"][te])
        rsi = -q["A"][te, F.SIGNED.index("rsi30")].astype(float)
        move = np.column_stack([F.answer(q["c"], te, h, 0) for h in F.HORIZONS])
        later = np.column_stack([F.answer(q["c"], te, h, 1) for h in F.HORIZONS])
        o = dict(market=m, block=k, start=int(s), auc=[float(np.mean([auc(v[:, j], z) for j in range(3)])) for v in (move, later)], rows=dict(used))
        if len(past) >= YEAR:
            zs, rs, ms = (np.concatenate([x[j] for x in past[-YEAR:]]) for j in range(3))
            f.calibrate(zs, ms)
            P, a = f.up(q["A"][te], q["B"][te]), [F.slope(rs[g], ms[g, j] > 0) for j in range(3) for g in [np.abs(ms[:, j]) > F.MOVE]]
            o["slope"], o["formula"], o["rsi"] = f.slope.tolist(), [entropy(move[:, j], P[:, j]) for j in range(3)], [entropy(move[:, j], 1 / (1 + np.exp(-a[j] * rsi))) for j in range(3)]
            o["honest"] = [F.slope(f.slope[j] * z[g], move[g, j] > 0) for j in range(3) for g in [np.abs(move[:, j]) > F.MOVE]]
            o["mean"] = [[float(P[g, j].mean()), float((move[g, j] > 0).mean())] for j in range(3) for g in [np.abs(move[:, j]) > F.MOVE]]
        if m == "bit":
            past.append((z, rsi, move))
        else:
            N = []
            for d in sorted(glob.glob(ONE.CELLS[k[0]].format(k[1:]))):
                with np.load(Path(d) / "predictions_oos.npz") as c:
                    assert int(c["extra__anchor_bar"][0]) == s and len(c["y"]) == OOS and np.abs(c["last_close"] / q["c"][te] - 1).max() < 1e-6, (k, d)
                    N.append([[entropy(move[:, j], c[f"direction_prob{w}__h{j}"].astype(float)) for j in range(3)] for w in ("_calibrated", "")])
            o["network"], o["network, not calibrated"], o["seeds"] = np.mean([x[0] for x in N], 0).tolist(), np.mean([x[1] for x in N], 0).tolist(), len(N)
        out.append(o)
        if len(out) % 40 == 0:
            print(f"{len(out)} blocks, {time.time() - t0:.0f} s", flush=True)
    json.dump(out, open(HERE / "out/blocks.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print(f"done, {time.time() - t0:.0f} s", flush=True)


def control(B):
    old = json.load(open(EXP / "length_s1/out/blocks.json", encoding="utf-8"))
    k = old["columns"].index("state | half-life 365 | 1.0")
    assert [(q["market"], q["block"]) for q in B] == [(q["market"], q["block"]) for q in old["blocks"]]
    d = np.array([[q["auc"][t] - o["auc"][t][k] for t in (0, 1)] for q, o in zip(B, old["blocks"])])
    ok = bool(np.abs(d).max() <= .003 and np.abs(d.mean(0)).max() <= .0005)
    return dict(holds=ok, largest=float(np.abs(d).max()), mean=d.mean(0).tolist(), typical=float(np.abs(d).mean()), n=len(d)), f"F0 AUC of the new build - length_s1 on {len(d)} blocks: largest {np.abs(d).max():.4f}, on average {d[:, 0].mean():+.5f} today and {d[:, 1].mean():+.5f} later, typical {np.abs(d).mean():.5f} -> {'HOLDS' if ok else 'FAILS'}"


def report():
    ME = module(EXP / "memory_s1/run.py", "memory_run")
    student = module(EXP / "beyond_rsi_s1/run.py", "beyond_run").student
    B = json.load(open(HERE / "out/blocks.json", encoding="utf-8"))
    J, line = control(B)
    T, G = [line, ""], dict(rules=dict(F0=J), beside={})
    W = {"since 2021": [q for q in B if q["market"] == "bit" and q["block"] > 100], "23 Binance": [q for q in B if q["market"] == "bin"]}
    assert len(W["since 2021"]) == 160 and len(W["23 Binance"]) == 23
    test = lambda x, w: (ME.boot if w == "since 2021" else student)(np.asarray(x, float), .95)  # noqa: E731
    f = lambda b, d=2: f"{b['mean']:+.{d}f} [{b['lo']:+.{d}f}, {b['hi']:+.{d}f}] up {b['up']} of {b['n']}"  # noqa: E731
    mean = lambda q, k: float(np.mean(q[k]))  # noqa: E731
    h = [test([q["honest"][j] for q in W["since 2021"]], "since 2021") for j in range(3)]
    G["rules"]["F1"] = dict(horizons=h, holds=all(q["lo"] >= .8 and q["hi"] <= 1.25 for q in h))
    T.append("F1 slope of the outcome on the promise, since 2021: " + "; ".join(f"{x} min {f(q)}" for x, q in zip(F.HORIZONS, h)) + f" -> {'HOLDS' if G['rules']['F1']['holds'] else 'does not hold'}")
    d = test([mean(q, "formula") - mean(q, "network") for q in W["23 Binance"]], "23 Binance")
    G["rules"]["F2"] = dict(d, holds=d["lo"] > 0)
    T += [f"F2 cross-entropy, network - formula, 23 Binance blocks, thousandths of a nat: {f(d)} -> {'HOLDS' if d['lo'] > 0 else 'does not hold'}", "", "beside: thousandths of a nat below a coin, mean of three horizons"]
    for w, names in (("since 2021", ("formula", "rsi")), ("23 Binance", ("formula", "rsi", "network", "network, not calibrated"))):
        for n in names:
            G["beside"][f"{n}, {w}"] = b = test([mean(q, n) for q in W[w]], w)
            T.append(f"  {w:11} {n:24} {f(b)}")
        G["beside"][f"formula - rsi, {w}"] = b = test([mean(q, "formula") - mean(q, "rsi") for q in W[w]], w)
        T.append(f"  {w:11} {'formula - RSI 30':24} {f(b)}")
    for g in "ABG":
        x = [mean(q, "formula") - mean(q, "network") for q in W["23 Binance"] if q["block"][0] == g]
        G["beside"][f"set {g}"] = b = student(np.array(x), .95)
        T.append(f"  set {g}: network - formula {f(b)}")
    hb = [test([q["honest"][j] for q in W["23 Binance"]], "23 Binance") for j in range(3)]
    G["beside"]["honest, 23 Binance"] = hb
    T.append("  slope of the outcome on the promise, 23 Binance: " + "; ".join(f"{x} min {f(q)}" for x, q in zip(F.HORIZONS, hb)))
    zero = int(np.datetime64(FIRST["bit"], "m").astype(np.int64))
    for y in range(2021, 2026):
        q = [q for q in W["since 2021"] if np.datetime64(q["start"] + zero, "m").astype("datetime64[Y]").astype(int) + 1970 == y]
        G["beside"][f"year {y}"] = dict(blocks=len(q), formula=float(np.mean([mean(x, "formula") for x in q])), rsi=float(np.mean([mean(x, "rsi") for x in q])), honest=np.mean([x["honest"] for x in q], 0).tolist(), slope=np.mean([x["slope"] for x in q], 0).tolist())
        T.append(f"  {y}: {len(q)} blocks, formula {G['beside'][f'year {y}']['formula']:+.2f}, RSI 30 {G['beside'][f'year {y}']['rsi']:+.2f}, honest " + " ".join(f"{v:.2f}" for v in G["beside"][f"year {y}"]["honest"]))
    (HERE / "out/report.txt").write_text("\n".join(T) + "\n", encoding="utf-8", newline="\n")
    json.dump(G, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(T))


if __name__ == "__main__":
    a = sys.argv[1:]
    if a == ["check"]:
        print(control(json.load(open(HERE / "out/blocks.json", encoding="utf-8")))[1])
    else:
        report() if a == ["report"] else main()
