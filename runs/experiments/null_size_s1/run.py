"""null_size_s1: see SPEC.md. python run.py <processes> <markets per block> -> out/samples.json; python run.py time: seconds of one sample"""
import ctypes
import glob
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
os.environ["NT_BLOCK_TF"] = "1"
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parents[2] / "src")]
from fast import entries, rank, scores, shifted  # noqa: E402

STRATEGIES = ("calibrated_quantile", "vol_regime_long", "vol_target")                     # the default; two of the project's volatility strategies
SCORES, K, COSTS = ("percentile_total_return", "percentile_sharpe_net"), 100, (0.0, 1e-3)   # rank by return and by Sharpe ratio; the project's number of random runs; per side
CK, G = Path("D:/Разобрать/nt/neural_trade"), "D:/Разобрать/nt/nt_exp_333/runs/scenarios/monitor_v2_noprobe/*-noprobe__f{f}__s*"
KEEP = {}


def cells():
    """One stored cell of the default network (the lowest seed) for each of the 23 Binance blocks that the night's studies may score."""
    sys.path.insert(0, str(HERE.parent / "unseen_days_s2"))
    from plan import BLOCKS
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))
    J = [(t + f, sorted(glob.glob(str(CK / f"runs/scenarios/{study}/*-hygiene__f{f}__s*")), key=lambda d: d.rsplit("__s", 1)[1])[0])
         for t, study in (("A", "funnel_night_v1_screen"), ("B", "funnel_night_v1_confirm")) for f in F[t]]
    return J + [(k, sorted(glob.glob(G.format(f=k[1:])), key=lambda d: d.rsplit("__s", 1)[1])[0]) for k in BLOCKS if k[0] == "G"]


def flip(bars, seed, hour=60):
    """The same bars with the direction of every hour drawn at random: the moves inside the hour, the volatility and the ranges stay. seed None: the bars, rebuilt by the same code."""
    from neural_trade.strategy import Bars
    n = len(bars.close)
    before = np.concatenate([[bars.open[0]], bars.close[:-1]])
    o, h, l, c = (np.log(getattr(bars, k) / before) for k in ("open", "high", "low", "close"))  # noqa: E741
    s = np.ones(n) if seed is None else np.random.default_rng([23, *seed]).choice([-1.0, 1.0], n // hour + 1)[np.arange(n) // hour]
    o2, c2 = s * o, s * c
    h2, l2 = np.maximum(np.where(s > 0, h, -l), np.maximum(o2, c2)), np.minimum(np.where(s > 0, l, -h), np.minimum(o2, c2))
    close = bars.open[0] * np.exp(np.cumsum(c2))
    b = np.concatenate([[bars.open[0]], close[:-1]])
    return Bars(b * np.exp(o2), b * np.exp(h2), b * np.exp(l2), close, bars.breaks)


def block(d):
    if d not in KEEP:
        from neural_trade.experiments.scorer import BlockSignals, load_block
        from neural_trade.strategy import build_backtest_config, build_strategy
        KEEP.clear()
        cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
        oos, bars, extra = load_block(Path(d) / "predictions_oos.npz")
        S = BlockSignals.build(cal, oos)
        KEEP[d] = S.oos, bars, {k: build_strategy(k, None, calibration=S.cal) for k in STRATEGIES}, build_backtest_config({"bar_minutes": float(extra["bar_minutes"])})
    return KEEP[d]


def one(a):
    """The ranks of the three strategies on market ``seed`` of one block (None: the real market). ``check``: beside them, the ranks from the project's own functions."""
    from neural_trade.strategy import random_same_frequency, run_backtest
    from neural_trade.strategy.backtest import TIMING_NULL_MARGIN, TIMING_NULL_SEED, _mean_fill_size, fill_events
    i, key, d, seed, check = a
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    S, bars, strat, cfg = block(d)
    M, out = flip(bars, None if seed is None else (i, seed)), dict(block=key, seed=seed)
    n, year = len(M.close), cfg.periods_per_year
    r = M.close / np.concatenate([[M.open[0]], M.close[:-1]]) - 1.0
    for name, st in strat.items():
        res = run_backtest(S, M, st, cfg)
        own, fills, u = np.diff(res.equity) / res.equity[:-1], np.zeros(n), res.summary
        if res.mode == "exposure":
            m = min(TIMING_NULL_MARGIN, n // 4)
            ev = fill_events(res)
            P, F = shifted(ev, np.random.default_rng(TIMING_NULL_SEED).integers(m, n - m + 1, size=K))
            at = np.flatnonzero(np.isfinite(ev))
            fills[at] = np.abs(np.diff(np.r_[0.0, ev[at]]))
            fills[n - 1] += abs(ev[at[-1]]) if len(at) else 0.0
        else:                                                                            # rate, holding time and size as random_same_frequency sets them
            rate = min(1.0, u["n_trades"] / max(1, n - int(u["exposure"] * n)))
            P, F = entries(n, rate, max(1, int(round(u["avg_hold_bars"])) or 1), _mean_fill_size(res), K)
            for t in res.trades:
                fills[t.entry_bar] += 1.0
                fills[t.exit_bar] += 1.0
        q = dict(n=int(u["n_trades"]), sd=float(own.std()), bars=n)
        for c in COSTS:
            x = own - c * fills
            ret, sh = scores(P, F, r, c, year)
            mine = float(np.expm1(np.log1p(x).sum())), float(x.mean() / (x.std() + 1e-18) * year ** .5)
            q[f"{1e4 * c:.0f}"] = dict(ret=mine[0], sharpe=mine[1], p_ret=rank(mine[0], ret), p_sharpe=rank(mine[1], sh), line_ret=float(np.sort(ret)[-5]), line_sharpe=float(np.sort(sh)[-5]))
        if check:
            z = random_same_frequency(S, M, res, cfg, seeds=K)
            q["project"] = [1.0 - z[s] / 100 for s in SCORES] + [u["total_return"], u["sharpe_net"]]
        out[name] = q
    return out


def many(a):
    i, key, d, seeds = a
    return [one((i, key, d, s, False)) for s in seeds]


if __name__ == "__main__":
    J = cells()
    assert len(J) == 23, len(J)
    if sys.argv[1] == "time":
        from neural_trade.strategy import random_same_frequency, run_backtest
        S, bars, strat, cfg = block(J[0][1])
        M = flip(bars, None)
        print("rebuilt bars, largest relative difference:", max(float(np.abs(getattr(M, k) / getattr(bars, k) - 1).max()) for k in ("open", "high", "low", "close")), J[0], cfg)
        for name, st in strat.items():
            t = time.time()
            res = run_backtest(S, M, st, cfg)
            t1 = time.time()
            q = random_same_frequency(S, M, res, cfg, seeds=5)
            print(name, f"one backtest {t1 - t:.3f} s, five random ones {time.time() - t1:.3f} s", {k: res.summary[k] for k in ("n_trades", "sharpe_net", "total_return", "exposure")}, q)
        raise SystemExit
    procs, N = int(sys.argv[1]), int(sys.argv[2])
    t0 = time.time()
    with ProcessPoolExecutor(procs) as ex:
        C = list(ex.map(one, [(i, k, d, s, True) for i, (k, d) in enumerate(J) for s in (None, 0)]))
        json.dump(C, open(HERE / "out/check.json", "w"), indent=1)
        off = lambda f: max(abs(f(q)) for c in C for q in (c[s] for s in STRATEGIES))  # noqa: E731
        print(f"{len(C)} markets with the project's own functions, {time.time() - t0:.0f} s; largest differences of the fast form: p by return {off(lambda q: q['0']['p_ret'] - 1 / 101 - q['project'][0] * 100 / 101):.3f}, "
              f"by Sharpe {off(lambda q: q['0']['p_sharpe'] - 1 / 101 - q['project'][1] * 100 / 101):.3f}; own return {off(lambda q: q['0']['ret'] - q['project'][2]):.1e}, own Sharpe {off(lambda q: q['0']['sharpe'] - q['project'][3]):.1e}", flush=True)
        R = [r for part in ex.map(many, [(i, k, d, range(s, min(s + 50, N))) for i, (k, d) in enumerate(J) for s in range(0, N, 50)]) for r in part]
    json.dump(R, open(HERE / "out/samples.json", "w"))
    print(f"{len(R)} random markets, {time.time() - t0:.0f} s")
