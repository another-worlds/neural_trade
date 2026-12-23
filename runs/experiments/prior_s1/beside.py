"""prior_s1, beside the rules: the untrained RSI against the night's trained direction models, on the same minutes. Written after report.py had been read; decides nothing.
python beside.py -> prints, out/beside.json, out/beside.txt. Nothing is trained but the linear model of eight years (delay_s1), which is fitted again."""
import glob
import importlib.util
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path[:0] = [str(EXP / "deep_history_s1"), str(EXP / "seriesnet_s1")]


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


LM = module(EXP / "later_move_s2/report.py", "later_report")              # the stored deep networks, the linear models, the default network
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from walk_report import boot  # noqa: E402

RU, D, RUNS = module(EXP / "luck_line_s1/rules.py", "luck_rules"), LM.D, LM.RUNS
PERIODS, MOVES = (14, 30, 45, 60), ("close", "+1")


def quiet():
    LM.quiet()


def years(start):
    return LM.years(start)


def rsi(M, i):
    """The reversed RSI of each period at the rows i, read from 20,000 minutes before the first of them."""
    a = max(0, int(i[0]) - 20000)
    c = np.asarray(M["close"][a: int(i[-1]) + 1], float)
    return {n: np.repeat(-np.nan_to_num(RU.rsi(c, n), nan=50.0)[i - a][:, None], 3, 1) for n in PERIODS}


def block(a):
    key, s, F, spread = a
    k, r = LM.block((key, s, F, spread, False))
    M = D.load("binance")
    te = D.rows(M, s, s + D.N - 10)
    out = {n: {t: float(np.mean(v["auc"][t])) for t in MOVES} for n, v in r["arms"].items()}
    out.update({f"RSI {n}": {t: float(np.mean(v)) for t, v in D.aucs(M, te, [z], MOVES).items()} for n, z in rsi(M, te).items()})
    return key, out


def year(y):
    """Every month of the walk on Bitstamp: networks and linear layer trained on all earlier years (deep_history_s1, new stop rule)."""
    M, Z = D.load("bitstamp"), {}
    for f in sorted(glob.glob(str(RUNS / f"stop/{y}_dirS_*__{y}.npz"))):
        with np.load(f) as q:
            Z[Path(f).name.split("_dirS_")[1].split("__")[0]] = (q["minute"], q["z"][:, :3].astype(float))
    mi = Z["lin"][0]
    assert all(np.array_equal(mi, v[0]) for v in Z.values())
    i = mi - int(M["minute"][0])
    A = {"linear, all years": [Z["lin"][1]], "deep, all years": [Z["sym_s0"][1], Z["sym_s1"][1]], "deep, mean of two": [Z["sym_s0"][1] + Z["sym_s1"][1]], **{f"RSI {n}": [z] for n, z in rsi(M, i).items()}}
    month = pd.to_datetime(mi * 60, unit="s").strftime("%Y-%m").to_numpy()
    return [dict(month=g, **{k: {t: float(np.mean(v)) for t, v in D.aucs(M, i[month == g], [z[month == g] for z in q], MOVES).items()} for k, q in A.items()}) for g in np.unique(month)]


if __name__ == "__main__":
    t0, L = time.time(), []
    J = module(EXP / "har_plus_s1/run.py", "har_plus_run").blocks()[0]
    ci = module(EXP / "other_years_s3/report.py", "other_years_report").ci
    with ProcessPoolExecutor(4, initializer=quiet) as ex:
        W = [q for part in ex.map(year, range(2021, 2026)) for q in part]
        F = dict(ex.map(years, ("close", "+1")))
        B = D.load("bitstamp")
        with np.load(RUNS / "later/later_s0__val.npz") as q:
            minutes = q["minute"]
        spread = dict(later=np.mean(LM.forecasts("later", "val", minutes, False), 0).std(0), **{"+1": D.predict(F["+1"], B, minutes - int(B["minute"][0])).std(0)})
        R = dict(ex.map(block, [(k, s, F, spread) for k, s in J]))
    old = json.load(open(EXP / "later_move_s2/out/report.json", encoding="utf-8"))["level"]
    K, out = sorted(R, key=lambda k: dict(J)[k]), dict(binance={}, months={}, blocks=R, walk=W)
    gap = max(abs(np.mean([R[k][a][t] for k in K]) - old[a][t]) for a in old for t in MOVES)
    L += [f"the stored models against later_move_s2: largest difference of a level {gap:.1e}", "", "23 Binance blocks: AUC today / later, and the difference to the untrained RSI 30 (chosen on 2018-2020), today's move"]
    f = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up {b['up']} of {b['n']}"  # noqa: E731
    for a in R[K[0]]:
        v = {t: np.array([R[k][a][t] for k in K]) for t in MOVES}
        d = {t: ci(v[t] - np.array([R[k]["RSI 30"][t] for k in K])) if a != "RSI 30" else None for t in MOVES}
        out["binance"][a] = dict(level={t: float(x.mean()) for t, x in v.items()}, minus_rsi30=d)
        L.append(f"  {a:26} {v['close'].mean():.4f} / {v['+1'].mean():.4f}" + (f"   {f(d['close'])}; later {f(d['+1'])}" if d["close"] else ""))
    L += ["", f"{len(W)} months of Bitstamp, 2021-01 to 2025-07 (a model a year, trained on everything before it): AUC today / later, and the difference to RSI 30, blocks of three months"]
    for a in [k for k in W[0] if k != "month"]:
        v = {t: np.array([q[a][t] for q in W]) for t in MOVES}
        d = {t: dict(zip(("mean", "lo", "hi", "share"), boot(v[t] - np.array([q["RSI 30"][t] for q in W])))) if a != "RSI 30" else None for t in MOVES}
        out["months"][a] = dict(level={t: float(x.mean()) for t, x in v.items()}, minus_rsi30=d)
        g = lambda b: f"{b['mean']:+.4f} [{b['lo']:+.4f}, {b['hi']:+.4f}] up in {100 * b['share']:.0f}%"  # noqa: E731
        L.append(f"  {a:26} {v['close'].mean():.4f} / {v['+1'].mean():.4f}" + (f"   {g(d['close'])}; later {g(d['+1'])}" if d["close"] else ""))
    L.append(f"{time.time() - t0:.0f} s")
    (HERE / "out/beside.txt").write_text("\n".join(L) + "\n", encoding="utf-8", newline="\n")
    json.dump(out, open(HERE / "out/beside.json", "w", encoding="utf-8", newline="\n"), indent=0)
    print("\n".join(L))
