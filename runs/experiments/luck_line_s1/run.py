"""luck_line_s1: see SPEC.md. python run.py prep | check | nets | null <markets> | random <markets> | single <markets> | designs <markets> | real | boards | cross   (4 processes on the efficiency cores)
prep: the bars of every block -> nt_hyp_data/luck/bars.npz; check: the fast rules against the project's engine (out/check.json); nets: the stored networks' returns per minute (nt_hyp_data/luck/nets.npz);
null: the planned sweep on markets without memory (out/null.json); random: the same with settings drawn at random (out/null_random.json, added after the results); single: one random setting on more markets (nt_hyp_data/luck/single.npy, added after the results); designs: other numbers of blocks and trials (nt_hyp_data/luck/designs.npy); real: ten real days choose, the other blocks judge (out/real.json);
boards: the check on the rows of yardstick_s1 (out/boards.json); cross: how alike the rules and today's network trade, and who wins when nobody can do anything (out/cross.json, added after the results)."""
import ctypes
import glob
import importlib.util
import json
import os
import sys
import time
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
EXP, SRC, DATA = HERE.parent, HERE.parents[2] / "src", Path("D:/Разобрать/nt/nt_hyp_data/luck")
CK, X333 = "D:/Разобрать/nt/neural_trade/runs/scenarios", "D:/Разобрать/nt/nt_exp_333/runs/scenarios"
sys.path.insert(0, str(HERE))
from luck import best_by_luck, sharpes  # noqa: E402
from rules import SPACE, draw, own_returns, trades  # noqa: E402

PLAN, HALF, TRIALS, PROCS = ((21772, 29008), (29008, 36244)), 7236, 17, 4                    # the two development blocks of the planned sweep, as decision minutes of the reference file
NETS = {"old": "funnel_night_v1_screen/*-control", "skipfix": "funnel_night_v1_screen/*-skipfix", "hygiene": "funnel_night_v1_screen/*-hygiene", "noLET": "funnel_night_v1_attrib/*-hyg_noLET",
        "noTIN": "funnel_night_v1_attrib/*-hyg_noTIN", "noVC": "funnel_night_v1_attrib/*-hyg_noVC", "compact": "nt417_overfit_s2/*-compact", "again": "nt107_nt395_s2/*-control", "ratio_floor": "nt107_nt395_s2/*-ratio_floor",
        "window_sigma": "nt107_nt395_s2/*-window_sigma", "lr2p5e4": "nt408_arm_lr_s2/*-control_lr2p5e4", "lr5e4": "nt408_arm_lr_s2/*-control_lr5e4", "ws_lr2p5e4": "nt408_arm_lr_s2/*-window_sigma_lr2p5e4",
        "ws_lr5e4": "nt408_arm_lr_s2/*-window_sigma_lr5e4"}
HOME = {"nt417": "nt_exp_417", "nt408": "nt_exp_408", "nt107": "nt_exp_s2"}
SHARED, KEEP = ("-2", "-4", "-6", "-8", "-10"), {}


def quiet():
    k = ctypes.windll.kernel32
    k.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)
    k.SetProcessAffinityMask(ctypes.c_void_p(-1), ctypes.c_void_p(0xFFFF0000))


def engine():
    """The project's backtest without TensorFlow, which it does not use."""
    for name in ("tensorflow", "keras", "tensorboard"):
        if name not in sys.modules:
            sys.modules[name] = types.ModuleType(name)
            sys.modules[name].__path__ = []
    if str(SRC) not in sys.path:
        sys.path.insert(0, str(SRC))


def module(path, name):
    s = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(s)
    s.loader.exec_module(m)
    return m


def bars():
    if "bars" not in KEEP:
        with np.load(DATA / "bars.npz") as z:
            KEEP["bars"] = {k: z[k] for k in z.files}
    return KEEP["bars"]


def coin(o, c, seed):
    """The same minutes, the direction of every one drawn at random (null_size_s1's ``flip`` with hour=1, opens and closes only). seed None: the market as it was."""
    before = np.r_[o[0], c[:-1]]
    a, b = np.log(o / before), np.log(c / before)
    s = 1.0 if seed is None else np.random.default_rng([91, *seed]).choice([-1.0, 1.0], len(c))
    c2 = o[0] * np.exp(np.cumsum(s * b))
    return np.r_[o[0], c2[:-1]] * np.exp(s * a), c2


def one_trial(rule, p, Op, C):
    """Returns per minute over the blocks, and the trades of every block."""
    E = [trades(rule, p, c) for c in C]
    return np.concatenate([own_returns(e, o, c) for e, o, c in zip(E, Op, C)]), [len(e) for e in E]


def sweep(rule, Op, C, seed, trials=TRIALS):
    """The project's search: Optuna's TPE, 17 trials, the mean Sharpe ratio of the blocks; a trial without a trade in some block is told as -1e6, as the engine tells it."""
    import optuna
    optuna.logging.set_verbosity(optuna.logging.ERROR)
    cut, rows, ok, par = np.cumsum([0] + [len(c) for c in C]), [], [], []
    blocks = list(zip(cut[:-1], cut[1:]))
    st = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    for _ in range(trials):
        t = st.ask()
        p = {k: t.suggest_int(k, lo, hi) if kind is int else t.suggest_float(k, lo, hi) for k, lo, hi, kind in SPACE[rule]}
        own, n = one_trial(rule, p, Op, C)
        good = min(n) >= 1
        st.tell(t, float(sharpes(own[None], blocks)[0]) if good else -1e6)
        rows.append(own)
        ok.append(good)
        par.append(p)
    return np.array(rows), np.array(ok), par, blocks


def null_one(k):
    quiet()
    b, out = bars(), {}
    OC = [coin(b["ref_o"][i:j], b["ref_c"][i:j], (k, m)) for m, (i, j) in enumerate(PLAN)]
    Op, C, rows = [q[0] for q in OC], [q[1] for q in OC], []
    for rule in SPACE:
        X, ok, _, blocks = sweep(rule, Op, C, k)
        rows.append(X[ok])
        q = best_by_luck(X[ok], blocks, draws=2000, seed=k)
        s = sharpes(X[ok], blocks)
        r = np.corrcoef(X[ok])
        out[rule] = dict(best=q["best"], line=q["line"], p=q["p"], luck_mean=q["luck_mean"], one=float(s[0]), sd=float(s.std()), alike=float((r.sum() - len(r)) / max(1, len(r) * (len(r) - 1))), n=int(ok.sum()))
    q = best_by_luck(np.concatenate(rows), blocks, draws=2000, seed=k)
    out["all"] = dict(best=q["best"], line=q["line"], p=q["p"], luck_mean=q["luck_mean"], n=int(sum(len(r) for r in rows)))
    return out


def random_one(k):
    """After the results (why L1 failed): the same markets and the same check, but the 17 settings are drawn at random and learn nothing from one another."""
    quiet()
    b, g, out = bars(), np.random.default_rng([13, k]), {}
    OC = [coin(b["ref_o"][i:j], b["ref_c"][i:j], (k, m)) for m, (i, j) in enumerate(PLAN)]
    Op, C = [q[0] for q in OC], [q[1] for q in OC]
    blocks = [(0, len(C[0])), (len(C[0]), len(C[0]) + len(C[1]))]
    for rule in SPACE:
        R = [one_trial(rule, draw(rule, g), Op, C) for _ in range(TRIALS)]
        X = np.array([own for own, n in R if min(n) >= 1])
        q = best_by_luck(X, blocks, draws=1000, seed=k)
        out[rule] = dict(best=q["best"], line=q["line"], p=q["p"], luck_mean=q["luck_mean"], n=len(X))
    return out


def single_one(k):
    """After the results (why the RSI rule keeps more luck than the check allows): one random setting per rule on one market without memory; its Sharpe ratio, its profit and the size of its bets."""
    quiet()
    b, g, out = bars(), np.random.default_rng([17, k]), {}
    OC = [coin(b["ref_o"][i:j], b["ref_c"][i:j], (k, 50 + m)) for m, (i, j) in enumerate(PLAN)]
    Op, C = [q[0] for q in OC], [q[1] for q in OC]
    for rule in SPACE:
        own, n = one_trial(rule, draw(rule, g), Op, C)
        out[rule] = [float(sharpes(own[None], [(0, len(C[0])), (len(C[0]), len(own))])[0]), float(own.sum()), float((own ** 2).sum()), int(min(n))]
    return out


def design_one(k):
    """Sharpe ratio of 100 random settings of every rule on every Binance block of one market without memory."""
    quiet()
    b, g, out = bars(), np.random.default_rng([7, k]), []
    P = [(rule, draw(rule, g)) for rule in SPACE for _ in range(100)]
    for i in range(b["bin_o"].shape[0]):
        o, c = coin(b["bin_o"][i], b["bin_c"][i], (k, 100 + i))
        out.append([float(sharpes(own_returns(trades(rule, p, c), o, c)[None], [(0, len(c))])[0]) for rule, p in P])
    return out


def real_one(a):
    """One real sweep on the two halves of a block; its winner on all other blocks of the market."""
    quiet()
    m, i, rule = a
    b = bars()
    Op, C = b[m + "_o"], b[m + "_c"]
    h = [(0, HALF), (HALF, 2 * HALF)]
    X, ok, par, blocks = sweep(rule, [Op[i][x:y] for x, y in h], [C[i][x:y] for x, y in h], 1000 + i)
    s = np.where(ok, sharpes(X, blocks), -np.inf)
    w, q = par[int(s.argmax())], best_by_luck(X[ok], blocks, draws=2000, seed=i)
    there = [float(sharpes(own_returns(trades(rule, w, C[j]), Op[j], C[j])[None], [(0, C.shape[1])])[0]) for j in range(len(Op))]
    return dict(market=m, block=i, rule=rule, winner=w, best=float(s.max()), p=q["p"], line=q["line"], there=there)


def typical_one(a):
    quiet()
    m, i, rule = a
    b, g = bars(), np.random.default_rng([11, list(SPACE).index(rule)])
    o, c = b[m + "_o"][i], b[m + "_c"][i]
    P = [draw(rule, g) for _ in range(200)]
    return [float(sharpes(own_returns(trades(rule, p, c), o, c)[None], [(0, len(c))])[0]) for p in P]


def prep():
    engine()
    from neural_trade.experiments.scorer import load_block
    DATA.mkdir(parents=True, exist_ok=True)
    Z, names = {}, []
    import pandas as pd
    d = pd.read_csv(HERE.parents[2] / "binance_btcusdt_1min_ccxt.csv")
    d.columns = [q.lower() for q in d.columns]
    Z["ref_o"], Z["ref_c"] = d["open"].to_numpy(float), d["close"].to_numpy(float)
    assert len(d) == 43500, len(d)
    Op, C = [], []
    for key, cell in module(EXP / "null_size_s1/run.py", "null_size_run").cells():
        _, q, _ = load_block(Path(cell) / "predictions_oos.npz")
        Op.append(q.open)
        C.append(q.close)
        names.append(key)
    Z["bin_o"], Z["bin_c"], Z["bin_names"] = np.array(Op, float), np.array(C, float), np.array(names)
    sys.path.insert(0, str(EXP / "deep_history_s1"))
    from prep import load
    f, miss = load("bitstamp")
    minute = f["m"].to_numpy()
    s0, at = int(pd.Timestamp("2018-03-01").value // 60_000_000_000) - int(minute[0]), int(pd.Timestamp("2021-01-01").value // 60_000_000_000) - int(minute[0])
    ks = [k for k in range(261) if s0 + k * 14851 >= at and s0 + (k + 1) * 14851 <= len(f)]
    ks = [k for k in ks if miss[s0 + k * 14851: s0 + (k + 1) * 14851].mean() < 0.01]
    o, c = f["open"].to_numpy(float), f["close"].to_numpy(float)
    Z["bit_o"], Z["bit_c"] = (np.array([x[s0 + k * 14851: s0 + (k + 1) * 14851] for k in ks]) for x in (o, c))
    Z["bit_names"] = np.array(ks)
    np.savez(DATA / "bars.npz", **Z)
    print({k: v.shape for k, v in Z.items()}, "Bitstamp blocks", ks[0], "to", ks[-1], "last minute", pd.Timestamp(int(minute[s0 + (ks[-1] + 1) * 14851 - 1]) * 60, unit="s"))


def check():
    """Fast rules against run_backtest: 12 random settings per rule on two real blocks and two markets without memory."""
    engine()
    from neural_trade.strategy import Bars, build_backtest_config, build_strategy, run_backtest
    from neural_trade.experiments.scorer import BlockSignals
    from neural_trade.strategy.ta_rules import price_only_frame
    b, g, R = bars(), np.random.default_rng(5), []
    cfg = build_backtest_config({"bar_minutes": 1.0})
    for m, (i, j) in enumerate(PLAN):
        for seed in (None, (0, m)):
            o, c = coin(b["ref_o"][i:j], b["ref_c"][i:j], seed)
            F = price_only_frame(c)
            S = BlockSignals.build(F, F)
            B = Bars(o, np.maximum(o, c), np.minimum(o, c), c)
            for rule in SPACE:
                for _ in range(12):
                    p = draw(rule, g)
                    u = run_backtest(S.oos, B, build_strategy(rule, p, calibration=S.cal), cfg)
                    E = trades(rule, p, c)
                    mine = [(e, min(x, len(c) - 1), s) for e, x, s in E]
                    theirs = [(q.entry_bar, q.exit_bar, 1 if q.side == "LONG" else -1) for q in u.trades]
                    sh = float(sharpes(own_returns(E, o, c)[None], [(0, len(c))])[0])
                    R.append(dict(rule=rule, params=p, real=seed is None, trades=len(theirs), same=mine == theirs, sharpe=float(u.summary["sharpe_net"]), fast=sh))
    json.dump(R, open(HERE / "out/check.json", "w"), indent=1)
    for rule in SPACE:
        q = [r for r in R if r["rule"] == rule]
        print(rule, f"{sum(r['same'] for r in q)} of {len(q)} settings with the same trades, bar by bar; largest difference of the Sharpe ratio {max(abs(r['sharpe'] - r['fast']) for r in q):.4f}; trades {min(r['trades'] for r in q)} to {max(r['trades'] for r in q)}")


def net_one(a):
    """The default strategy (or another) on one stored cell: the return of every minute at cost 0, and the two Sharpe ratios."""
    quiet()
    engine()
    from neural_trade.experiments.scorer import BlockSignals, load_block
    from neural_trade.strategy import build_backtest_config, build_strategy, run_backtest
    d, names = a
    cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
    oos, q, extra = load_block(Path(d) / "predictions_oos.npz")
    S, when = BlockSignals.build(cal, oos), np.asarray(extra["anchor_timestamp"]).astype(str)
    out = {"when": (when[0], when[-1])}
    for name in names:
        r = [run_backtest(S.oos, q, build_strategy(name, None, calibration=S.cal), build_backtest_config({"bar_minutes": float(extra["bar_minutes"]), "fee_bps": x})) for x in (0.0, 10.0)]
        out[name] = (np.diff(r[0].equity) / r[0].equity[:-1]).astype(np.float32), float(r[0].summary["sharpe_net"]), float(r[1].summary["sharpe_net"]), int(r[0].summary["n_trades"])
    return out


def cell(pattern, fold, seed=0, root=None):
    """The stored cell; the studies of December keep their predictions in the worktree that trained them."""
    root = root or next((f"D:/Разобрать/nt/{w}/runs/scenarios" for k, w in HOME.items() if pattern.startswith(k)), CK)
    q = sorted(glob.glob(f"{root}/{pattern}__f{fold}__s{seed}*"))
    assert len(q) == 1, (pattern, fold, seed, q)
    return q[0]


def nets():
    """Stored networks: 14 on five shared blocks, seven of them on nine, and the settings with several seeds. The two trainings of ``noprobe`` lie on nine other blocks (found at 14:44, after the first report)."""
    J = {("A", n, f, 0): cell(p, f) for n, p in NETS.items() for f in SHARED}
    nine = [str(-k) for k in range(2, 11)]
    J.update({("A", n, f, 0): cell(NETS[n], f) for n in ("old", "skipfix", "hygiene", "noLET", "noTIN", "noVC", "compact") for f in nine})
    J.update({("A", "noprobe", f, s): cell("monitor_v2_noprobe/*-noprobe", f, s, X333) for f in nine for s in (0, 1)})
    J.update({("B", n, f, s): cell(f"funnel_night_v1_confirm/*-{a}", f, s) for n, a in (("old", "control"), ("hygiene", "hygiene")) for f in [str(-k) for k in range(6, 11)] for s in (0, 1, 2)})
    keys = list(J)
    with ProcessPoolExecutor(PROCS) as ex:
        R = list(ex.map(net_one, [(J[k], ("calibrated_quantile",)) for k in keys]))
    own = np.array([r["calibrated_quantile"][0] for r in R])
    T = []
    for k, r in zip(keys, R):
        s = json.load(open(Path(J[k]) / "result.json", encoding="utf-8"))["scores"]
        T.append(dict(set=k[0], net=k[1], fold=int(k[2]), seed=k[3], cell=Path(J[k]).name, sharpe=r["calibrated_quantile"][1], sharpe10=r["calibrated_quantile"][2], n=r["calibrated_quantile"][3], first=r["when"][0], last=r["when"][1],
                      auc=float(np.mean([s[f"h{h}/direction/auc"] for h in range(3)])), crpss=float(np.mean([s[f"h{h}/variance/crpss"] for h in range(3)]))))
    np.savez(DATA / "nets.npz", own=own)
    json.dump(T, open(HERE / "out/nets.json", "w"), indent=0)
    print(len(T), "cells,", own.shape)


def boards():
    """The two boards of yardstick_s1: every row that trades in every block; set B with all three seeds of a network, averaged as the leaderboard does. The price-only rules have no seed."""
    y, J = module(EXP / "yardstick_s1/run.py", "yardstick_run"), []
    for t, f, arm, d, names in y.cells():
        study = y.ARMS[t][arm]
        for s in sorted(glob.glob(f"{y.CK}{study}/*-{arm}__f{f}__s*")) if t == "B" else [d]:
            J.append((t, f, arm, s, names if s == d else tuple(n for n in names if n not in y.PRICE)))
    out = {}
    with ProcessPoolExecutor(PROCS) as ex:
        R = list(ex.map(net_one, [(d, names) for *_, d, names in J]))
    for t in "AB":
        G = {}
        for (s, f, arm, _d, _), r in zip(J, R):
            for name, v in r.items():
                if s == t and name not in ("buy_and_hold", "when"):
                    G.setdefault(("-" if name in y.PRICE else arm) + " " + name, {}).setdefault(f, []).append(v)
        rows = {k: v for k, v in G.items() if all(np.mean([q[3] for q in w]) >= 1 for w in v.values())}
        F = sorted({f for (s, f, *_) in J if s == t}, reverse=True)
        X, row = [], []
        for i, v in enumerate(rows.values()):
            for s in range(len(v[F[0]])):
                X.append(np.concatenate([v[f][s][0] for f in F]))
                row.append(i)
        X = np.array(X)
        n = X.shape[1] // len(F)
        blocks = [(i * n, i * n + n) for i in range(len(F))]
        q = best_by_luck(X, blocks, draws=20000, seed=1, rows=row)
        s = np.bincount(row, sharpes(X, blocks)) / np.bincount(row)
        out[t] = dict(rows=len(rows), trials=len(X), blocks=len(F), best=list(rows)[q["which"]], **{k: q[k] for k in ("luck_mean", "line", "p")}, sharpe=q["best"], table={k: float(v) for k, v in sorted(zip(rows, s), key=lambda z: -z[1])})
        print(t, {k: v for k, v in out[t].items() if k != "table"}, list(out[t]["table"].items())[:5])
    json.dump(out, open(HERE / "out/boards.json", "w"), indent=1)


def short(x):
    """Six digits are enough for a file in git."""
    if isinstance(x, dict):
        return {k: short(v) for k, v in x.items()}
    return [short(v) for v in x] if isinstance(x, (list, tuple)) else float(f"{x:.6g}") if isinstance(x, float) else x


def dump(x, name):
    json.dump(short(x), open(HERE / f"out/{name}.json", "w", encoding="utf-8", newline="\n"), separators=(",", ":"))


FIRST = ("hygiene", "again", "ratio_floor", "window_sigma", "lr2p5e4", "lr5e4", "ws_lr2p5e4", "ws_lr5e4")       # today's setting with another training, input scale or learning rate
TEXTBOOK = {"RSI 14, 30 and 70": ("ta_rsi", dict(period=14, lower=30.0, upper=70.0)), "Bollinger bands 20, 2": ("ta_bollinger", dict(period=20, k=2.0)), "moving averages 9 and 30": ("ta_ma_cross", dict(fast=9, slow=30))}


def stored():
    T, own = json.load(open(HERE / "out/nets.json", encoding="utf-8")), np.load(DATA / "nets.npz")["own"].astype(float)
    return {(r["set"], r["net"], r["fold"], r["seed"]): own[i] for i, r in enumerate(T)}


def cross_one(a):
    """Who wins when nobody can do anything, with the profits of the rules and of today's network as alike as they are on one real block: 17 random settings per rule, 17 trainings of the network, its top five trained again."""
    quiet()
    f, seed = a
    b, g, S = bars(), np.random.default_rng([23, -f, seed]), stored()
    i = list(b["bin_names"]).index(f"A{f}")
    o, c = b["bin_o"][i], b["bin_c"][i]
    unit = lambda x: x / np.sqrt((x * x).sum())  # noqa: E731
    U, rule = [unit(np.mean([unit(S["A", n, f, 0]) for n in FIRST], 0))], [-1]
    for k, r in enumerate(SPACE):
        for _ in range(TRIALS):
            x = own_returns(trades(r, draw(r, g), c), o, c)
            if (x != 0).any():
                U.append(unit(x))
                rule.append(k)
    U, rule, n, rho = np.array(U), np.array(rule), 4000, 0.85                      # 0.85: the likeness of the eight trainings (report.py)
    w, v = np.linalg.eigh(U @ U.T)
    z = g.standard_normal((n, len(U))) @ (v * np.sqrt(np.maximum(w, 0))).T
    t = rho ** .5 * z[:, :1, None] + (1 - rho) ** .5 * g.standard_normal((n, TRIALS, 3))
    top = np.argsort(-t[..., 0], 1)[:, :5]
    net = np.take_along_axis(t.mean(-1), top, 1).max(1)
    best = np.array([z[:, rule == k].max(1) for k in range(3)])
    return [float((q > net).mean()) for q in best] + [float((best.max(0) > net).mean())] + [float(np.mean(U[rule == k] @ U[0])) for k in range(3)]


def cross():
    """After the results: how alike the rules and the network trade, and what that means for the order of the arms."""
    b, S = bars(), stored()
    names, like = list(b["bin_names"]), lambda x, y: float((x * y).sum() / np.sqrt((x * x).sum() * (y * y).sum()))
    out = dict(textbook={})
    for name, (rule, p) in TEXTBOOK.items():
        v = {}
        for lab, kind, net, F, seeds in (("A", "A", "hygiene", range(-10, -1), (0,)), ("G", "A", "noprobe", range(-10, -1), (0, 1)), ("B", "B", "hygiene", range(-10, -5), (0, 1, 2)), ("B, the network before D-073", "B", "old", range(-10, -5), (0, 1, 2))):
            v[lab] = []
            for f in F:
                i = names.index(f"{lab[0]}{f}")
                x = own_returns(trades(rule, p, b["bin_c"][i]), b["bin_o"][i], b["bin_c"][i])
                v[lab].append(float(np.mean([like(x, S[kind, net, f, s]) for s in seeds])))
        out["textbook"][name] = v
    J = [(f, s) for f in (-2, -4, -6, -8, -10) for s in range(8)]
    r = np.array(pool(cross_one, J, "blocks with random settings beside the network"))
    out.update(jobs=len(J), rules_win=dict(zip((*SPACE, "any"), r[:, :4].mean(0).tolist())), by_block=[r[[j[0] == f for j in J], 3].mean() for f in (-2, -4, -6, -8, -10)], likeness=dict(zip(SPACE, r[:, 4:].mean(0).tolist())))
    dump(out, "cross")


def pool(f, jobs, label):
    t0 = time.time()
    with ProcessPoolExecutor(PROCS) as ex:
        R = list(ex.map(f, jobs, chunksize=max(1, min(8, len(jobs) // (8 * PROCS)))))
    print(label, len(jobs), "jobs,", f"{time.time() - t0:.0f} s", flush=True)
    return R


if __name__ == "__main__":
    what, N = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 0
    if what in ("prep", "check", "nets", "boards", "cross"):
        dict(prep=prep, check=check, nets=nets, boards=boards, cross=cross)[what]()
    elif what == "time":
        for f, a in ((null_one, 0), (design_one, 0), (real_one, ("bin", 0, "ta_rsi")), (typical_one, ("bin", 0, "ta_ma_cross"))):
            t = time.time()
            f(a)
            print(f.__name__, f"{time.time() - t:.2f} s")
    elif what == "null":
        dump(pool(null_one, range(N), "markets without memory"), "null")
    elif what == "random":
        dump(pool(random_one, range(N), "markets without memory, random settings"), "null_random")
    elif what == "single":
        R = pool(single_one, range(N), "markets without memory, one random setting")
        np.save(DATA / "single.npy", np.array([[m[r] for r in SPACE] for m in R], dtype=np.float32))
    elif what == "designs":
        np.save(DATA / "designs.npy", np.array(pool(design_one, range(N), "markets without memory"), dtype=np.float32))
    elif what == "real":
        J = [(m, i, r) for m in ("bin", "bit") for i in range(len(bars()[m + "_o"])) for r in SPACE]
        dump(dict(sweeps=pool(real_one, J, "real sweeps"), typical=[dict(market=m, block=i, rule=r, sharpe=q) for (m, i, r), q in zip(J, pool(typical_one, J, "blocks with 200 random settings"))]), "real")
