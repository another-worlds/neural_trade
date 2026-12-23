"""yardstick_s1, after the second independent check (11:28): set B again with all three seeds of every block, averaged as the leaderboard does (experiments/leaderboard.py: the mean over blocks
of each block's seed mean; trades at least one on the seed mean of every block; a rank only where the run traded). run.py had taken the first seed alone.
python seeds.py <processes> -> prints, out/seeds.json; without a number it reads the stored cells. Set A has one seed per block. Without TensorFlow (its modules are replaced by empty ones: the backtest does not use them)."""
import glob
import json
import re
import sys
import types
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

for name in ("tensorflow", "keras", "tensorboard"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
import numpy as np  # noqa: E402
from run import ARMS, CK, FORECAST, HERE, PRICE  # noqa: E402


def one(a):
    """Every strategy of one trained network on one block at both costs, with its rank among 100 random strategies when it traded and is asked for."""
    from neural_trade.experiments.scorer import BlockSignals, load_block
    from neural_trade.strategy import build_backtest_config, build_strategy, random_same_frequency, run_backtest
    f, arm, s, d, names, ranked = a
    cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
    oos, bars, extra = load_block(Path(d) / "predictions_oos.npz")
    S, out = BlockSignals.build(cal, oos), []
    for name in names:
        r = dict(fold=f, arm="-" if name in PRICE else arm, strategy=name, seed=s)
        for c in ("0", "10"):
            cfg = build_backtest_config({"bar_minutes": float(extra["bar_minutes"]), "fee_bps": float(c)})
            res = run_backtest(S.oos, bars, build_strategy(name, None, calibration=S.cal), cfg)
            u = res.summary
            r[c] = dict(sharpe=float(u["sharpe_net"]), total=float(u["total_return"]), n=int(u["n_trades"]))
            if (r["arm"], name, c) in ranked and r[c]["n"]:
                r[c]["rank"] = float(random_same_frequency(S.oos, bars, res, cfg, seeds=100)["percentile_total_return"])
        out.append(r)
    return out


def table(R):
    """Every row as the leaderboard would show it: seed mean inside a block, then the mean over blocks."""
    T = {}
    for k in dict.fromkeys((r["arm"], r["strategy"]) for r in R):
        q = [r for r in R if (r["arm"], r["strategy"]) == k]
        blocks = sorted({r["fold"] for r in q})
        T[k] = {}
        for c in ("0", "10"):
            m = {x: [float(np.mean([r[c][x] for r in q if r["fold"] == f])) for f in blocks] for x in ("sharpe", "total", "n")}
            rank = [[r[c]["rank"] for r in q if r["fold"] == f and "rank" in r[c]] for f in blocks]
            T[k][c] = dict(sharpe=float(np.mean(m["sharpe"])), total=100 * float(np.mean(m["total"])), geometric=100 * float(np.expm1(np.mean([np.log1p(r[c]["total"]) for r in q]))),
                           trades=m["n"], every=min(m["n"]) >= 1, rank=float(np.mean([np.mean(x) for x in rank if x])) if any(rank) else None, seeds=len({r["seed"] for r in q}))
    return T


if __name__ == "__main__":
    F = json.load(open(HERE.parent / "seriesnet_s1/folds.json", encoding="utf-8"))["B"]
    J = []
    for f in F:
        for i, (arm, study) in enumerate(ARMS["B"].items()):
            D = sorted(glob.glob(f"{CK}{study}/*-{arm}__f{f}__s*"), key=lambda d: d.rsplit("__s", 1)[1])
            assert len(D) == 3, (f, arm, D)
            for d in D:
                s = int(re.search(r"__s(\d+)", Path(d).name)[1])
                J.append((int(f), arm, s, d, FORECAST + (PRICE if i == 0 and s == 0 else ()), {("hygiene", "liberal", "0")}))
    if len(sys.argv) > 1:
        with ProcessPoolExecutor(int(sys.argv[1])) as ex:
            R = [r for q in ex.map(one, J) for r in q]
    else:
        R = json.load(open(HERE / "out/seeds.json"))["cells"]
    T, out = table(R), {}
    for c, rule in (("0", "(a) Sharpe ratio at cost 0"), ("10", "(b) Sharpe ratio at 10 bps per side")):
        hold = T[("-", "buy_and_hold")][c]["total"]
        rows = sorted((k for k in T if k[1] != "buy_and_hold" and any(T[k][c]["trades"])), key=lambda k: -T[k][c]["sharpe"])
        left = [k for k in rows if T[k][c]["every"] and T[k][c]["total"] > hold]
        print(f"\n{rule}; holding {hold:+.2f}% a block; {len(rows)} rows; first {' '.join(rows[0])}; a trade in every block and above holding: {len(left)}")
        for k in left:
            v, w = T[k][c], T[k]["10"]
            print(f"   {' '.join(k):32s} Sharpe {v['sharpe']:6.2f}, {v['total']:+6.2f}% a block, rank {v['rank']}, after 10 bps {w['total']:+.2f}% a block (compounded {w['geometric']:+.2f}%), {v['seeds']} seeds")
        above = [dict(row=" ".join(k), total=T[k][c]["total"], sharpe=T[k][c]["sharpe"], trades=T[k][c]["trades"], every=T[k][c]["every"]) for k in rows if T[k][c]["total"] > hold]
        print("   above holding: " + "; ".join(f"{r['row']} {r['total']:+.2f}%, trades {[round(n, 1) for n in r['trades']]}" for r in above if not r["every"]) + " (these did not trade in every block)")
        out[c] = dict(holding=hold, rows=len(rows), above=above, first=" ".join(rows[0]), left=[dict(row=" ".join(k), after=T[k]["10"]["total"], after_compounded=T[k]["10"]["geometric"], **T[k][c]) for k in left],
                      positive=[" ".join(k) for k in rows if T[k][c]["total"] >= 0])
    earns = [k for k in T if k[1] != "buy_and_hold" and T[k]["10"]["total"] >= 0 and any(T[k]["10"]["trades"])]
    print(f"\n(c) as (a) without the rows that lose at 10 bps: {len(earns)} rows are left {[' '.join(k) for k in earns]}")
    q = [r for r in R if (r["arm"], r["strategy"]) == ("hygiene", "liberal")]
    for s in (0, 1, 2):
        v = [r for r in q if r["seed"] == s]
        print(f"hygiene liberal, seed {s}: Sharpe {np.mean([r['0']['sharpe'] for r in v]):.2f}, {100 * np.mean([r['0']['total'] for r in v]):+.2f}% a block, trades {[r['0']['n'] for r in v]}, "
              f"rank {[r['0'].get('rank') for r in v]}, after 10 bps {100 * np.mean([r['10']['total'] for r in v]):+.2f}%")
    first = next(r for r in out["0"]["left"] if r["rank"] is None or r["rank"] >= 50)
    assert first["row"] == "hygiene liberal" and first["rank"] >= 50, first
    out |= dict(winner=first, earns_at_10=[" ".join(k) for k in earns], cells=R)
    json.dump(out, open(HERE / "out/seeds.json", "w"), indent=0)
