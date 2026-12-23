"""one_indicator_s1: see SPEC.md. python run.py -> out/blocks.json; python run.py report -> out/report.{json,txt}"""
import glob
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
NAMES = ("rsi", "stoch", "cci", "boll", "donchian", "ema", "sma_cross", "macd", "roc", "dmi", "mfi", "flow", "vwap")


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


ME = module(EXP / "memory_s1/run.py", "memory_run")                       # its blocks, prices, layout and bootstrap; sets one thread per process
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

RU = module(EXP / "luck_line_s1/rules.py", "luck_rules")                  # the RSI of the project's rule ta_rsi
H, OOS, LAY, TRAIN, WARM = ME.H, ME.OOS, ME.LAY, ME.TRAIN, ME.WARM
MAIN = "D:/Разобрать/nt/neural_trade/runs/scenarios/funnel_night_v1_"
CELLS = {"A": MAIN + "screen/*-hygiene__f{}__s*", "B": MAIN + "confirm/*-hygiene__f{}__s*", "G": "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{}__s*"}


def wilder(x, n):
    return pd.Series(x).ewm(alpha=1 / n, adjust=False).mean().to_numpy()


def textbook(o, h, lo, c, v):
    """13 textbook indicators, one per family that points somewhere; every value uses the past only."""
    S = pd.Series
    ema = lambda x, n: S(x).ewm(span=n, adjust=False).mean().to_numpy()  # noqa: E731
    mean = lambda x, n: S(x).rolling(n, min_periods=1).mean().to_numpy()  # noqa: E731
    top, low = (lambda n: S(h).rolling(n, min_periods=1).max().to_numpy()), (lambda n: S(lo).rolling(n, min_periods=1).min().to_numpy())
    d, tp, e = np.diff(c, prepend=c[0]), (h + lo + c) / 3, 1e-12
    pos = lambda n: (c - low(n)) / np.maximum(top(n) - low(n), 1e-9)  # noqa: E731
    macd = ema(c, 12) - ema(c, 26)
    up, dn = np.maximum(np.diff(h, prepend=h[0]), 0), np.maximum(-np.diff(lo, prepend=lo[0]), 0)
    dp, dm = wilder(np.where(up > dn, up, 0), 14), wilder(np.where(dn > up, dn, 0), 14)
    dt, m20 = np.diff(tp, prepend=tp[0]), mean(tp, 20)
    dev = np.mean([np.abs(S(tp).shift(k).bfill().to_numpy() - m20) for k in range(20)], 0)
    fp, fm = mean(np.where(dt > 0, tp * v, 0), 14), mean(np.where(dt < 0, tp * v, 0), 14)
    x = dict(rsi=np.nan_to_num(RU.rsi(c, 14), nan=50.0), stoch=pos(14), cci=(tp - m20) / (0.015 * dev + 1e-9), boll=(c - mean(c, 20)) / (S(c).rolling(20, min_periods=2).std(ddof=0).fillna(0).to_numpy() + 1e-9), donchian=pos(20),
             ema=c / ema(c, 20) - 1, sma_cross=mean(c, 9) / mean(c, 30) - 1, macd=(macd - ema(macd, 9)) / c, roc=c / np.r_[np.full(10, c[0]), c[:-10]] - 1, dmi=(dp - dm) / (dp + dm + e), mfi=(fp - fm) / (fp + fm + e),
             flow=mean(np.sign(d) * v, 20) / (mean(v, 20) + 1e-9), vwap=c / ((mean(tp * v, 60) + 1e-9 * tp) / (mean(v, 60) + 1e-9)) - 1)
    assert tuple(x) == NAMES
    return x


def one(a):
    _, r, p = ME.setup()
    m, key, s = a
    w = min(WARM, s - LAY)
    q = [p[f"{m}_{k}"][s - LAY - w: s + OOS + 60].astype(float) for k in ("open", "high", "low", "close", "volume")]
    c, tr, te = q[3], np.arange(max(w, 60), w + TRAIN), np.arange(w + LAY, w + LAY + OOS)
    X = textbook(*q)
    auc3 = lambda i, z, t=0: [r.auc(c[i + t + h] / c[i + t] - 1, z) for h in H]  # noqa: E731
    out = dict(market=m, block=key, train={k: float(np.mean(auc3(tr, x[tr]))) for k, x in X.items()}, auc={k: [auc3(te, x[te], t) for t in (0, 1)] for k, x in X.items()})
    if m == "bin":
        Z = []
        for f in sorted(glob.glob(CELLS[key[0]].format(key[1:]))):
            with np.load(Path(f) / "predictions_oos.npz") as z:
                assert int(z["extra__anchor_bar"][0]) == s and len(z["y"]) == OOS and np.abs(z["last_close"] / c[te] - 1).max() < 1e-6, (key, f)
                Z.append(np.column_stack([z[f"direction_prob__h{j}"].astype(float) for j in range(3)]))
        out["network"] = [np.mean([[r.auc(c[te + t + h] / c[te + t] - 1, z[:, j]) for j, h in enumerate(H)] for z in Z], 0).tolist() for t in (0, 1)]
        out["like_rsi"], out["seeds"] = float(np.mean([r.spearmanr(z[:, j], -X["rsi"][te])[0] for z in Z for j in range(3)])), len(Z)
    return out


def main():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    s0 = [q for q in json.load(open(EXP / "other_years_s3/folds.json", encoding="utf-8")) if q["block"] == 108][0]["oos"] - 108 * OOS
    J = [("bin", k, s) for k, s in r.C.blocks()[0]] + [("bit", k, s0 + k * OOS) for k in range(261)]
    assert sum(q[0] == "bin" for q in J) == 23
    t = time.time()
    with ProcessPoolExecutor(4) as ex:
        R = list(ex.map(one, J, chunksize=4))
    json.dump(R, open(HERE / "out/blocks.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print(f"{len(R)} blocks, {time.time() - t:.0f} s")


def report():
    r = module(EXP / "other_years_s3/report.py", "other_years_report")
    R, M = json.load(open(HERE / "out/blocks.json", encoding="utf-8")), {(q["market"], q["block"]): q for q in json.load(open(EXP / "memory_s1/out/blocks.json", encoding="utf-8"))}
    D = json.load(open(EXP / "delay_s1/out/binance.json", encoding="utf-8"))
    for q in R:
        a, k = {n: [float(np.mean(x)) for x in v] for n, v in q["auc"].items()}, max(q["train"], key=lambda n: abs(q["train"][n] - .5))
        sign = {n: 1 if v > .5 else -1 for n, v in q["train"].items()}
        turn = lambda n, z, a=a: [.5 + z * (x - .5) for x in a[n]]  # noqa: E731
        q["V"] = dict(start=[float(np.mean(x)) for x in M[q["market"], q["block"]]["R8"]], RSI=turn("rsi", -1), best=turn(k, sign[k]), **{n: turn(n, sign[n]) for n in NAMES})
        q["picked"], q["against"] = k, {n: sign[n] < 0 for n in NAMES}
        if q["market"] == "bin":
            q["V"]["network"] = [float(np.mean(x)) for x in q["network"]]
    bit, bi = [q for q in R if q["market"] == "bit"], [q for q in R if q["market"] == "bin"]
    S = {"23 Binance": bi, "since 2021": bit[101:], "all 261": bit}
    val = lambda Q, k, t: np.array([q["V"][k][t] for q in Q])  # noqa: E731
    gap = max(abs(np.mean(D[q["block"]]["arms"]["network"]["auc"]["close"]) - q["V"]["network"][0]) for q in bi)
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    pair = lambda a, b, w: [(r.ci(x) if "Binance" in w else ME.boot(x, .95)) for x in (val(S[w], a, t) - val(S[w], b, t) for t in (0, 1))]  # noqa: E731
    L, J = [f"the network against delay_s1 (which leaves out the last ten minutes of a block): largest difference {gap:.4f}", ""], dict(rules={}, table={}, levels={}, picked={}, against={})
    for name, a, w in (("O1", "network", "23 Binance"), ("O2", "start", "since 2021")):
        d = pair(a, "RSI", w)
        ok, same = all(q["lo"] > 0 for q in d), all(q["lo"] > -.005 and q["hi"] < .005 for q in d)
        J["rules"][name] = dict(today=d[0], later=d[1], holds=ok, matters=d[0]["mean"] >= .005, equal=same)
        L.append(f"{name} {a} - RSI, {w}: today {f(d[0])}; later {f(d[1])} -> {'HOLDS' if ok else 'does not hold'}, {'matters' if d[0]['mean'] >= .005 else 'below +0.005'}, {'equal within 0.005' if same else 'not shown equal'}")
    L.append("")
    for k in ("network", "start", "RSI", "best", *NAMES):
        J["levels"][k] = {w: [float(val(Q, k, t).mean()) for t in (0, 1)] for w, Q in S.items() if k != "network" or "Binance" in w}
        L.append(f"AUC {k:9}" + "".join(f"  {w}: {x[0]:.4f} / {x[1]:.4f}" for w, x in J["levels"][k].items()))
    L.append("")
    for a, b in (("network", "start"), ("network", "RSI"), ("network", "best"), ("start", "RSI"), ("start", "best"), ("best", "RSI")):
        for w in S:
            if "network" in (a, b) and "Binance" not in w:
                continue
            J["table"][f"{a} - {b}, {w}"] = d = pair(a, b, w)
            L.append(f"{a:>8} - {b:6} {w:11} today {f(d[0])};  later {f(d[1])}")
    for w, Q in S.items():
        J["picked"][w], J["against"][w] = {n: sum(q["picked"] == n for q in Q) for n in NAMES}, {n: float(np.mean([q["against"][n] for q in Q])) for n in NAMES}
        L.append(f"{w}: the training days pick " + ", ".join(f"{n} {k}" for n, k in sorted(J["picked"][w].items(), key=lambda q: -q[1]) if k) + "; share read against its direction: " + ", ".join(f"{n} {100 * v:.0f}%" for n, v in J["against"][w].items()))
    J["like_rsi"] = [float(x) for x in (np.mean([q["like_rsi"] for q in bi]), min(q["like_rsi"] for q in bi), max(q["like_rsi"] for q in bi))]
    L.append("rank correlation of the network's P(up) with the reversed RSI: {:.2f} (blocks {:.2f} to {:.2f})".format(*J["like_rsi"]))
    (HERE / "out/report.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(J, open(HERE / "out/report.json", "w", encoding="utf-8", newline="\n"), indent=1)
    print("\n".join(L))


if __name__ == "__main__":
    report() if "report" in sys.argv else main()
