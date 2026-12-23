"""yardstick_s1, after the verdicts (descriptive, no rule; suggested by edge_size_s1): the cost per side at which each row of the leaderboard comes out at zero.
python breakeven.py -> prints, out/breakeven.json. Set A: rows.json (nine blocks, one seed); set B: seeds.json (five blocks, three seeds averaged inside a block).

The account loses the same share for every basis point of cost, turnover x cost, so growth(c) = growth(0) - c x paid with paid = (growth(0) - growth(10)) / 10, and the break-even cost is
growth(0) / paid. ``engine`` runs the project's own backtest at that cost for the rows that matter: the growth there must be near zero."""
import json
import os
import sys
import types
from pathlib import Path

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(v, "1")
for name in ("tensorflow", "keras", "tensorboard"):                                            # the backtest does not use them (as in seeds.py)
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run import CK, FORECAST, PRICE, cells  # noqa: E402

LONG = ("buy_and_hold", "vol_target")                                                          # always in the market, only the size changes
TAKER = 10


def blocks():
    """{set: {row: [(growth at 0, growth at 10, trades) of every block]}}"""
    A, B = {}, {}
    for r in json.load(open(HERE / "out/rows.json")):
        if r["set"] == "A":
            A.setdefault((r["arm"], r["strategy"]), {}).setdefault(r["fold"], []).append((r["0"]["growth"], r["10"]["growth"], r["0"]["n"]))
    for r in json.load(open(HERE / "out/seeds.json"))["cells"]:
        B.setdefault((r["arm"], r["strategy"]), {}).setdefault(r["fold"], []).append((np.log1p(r["0"]["total"]), np.log1p(r["10"]["total"]), r["0"]["n"]))
    return {t: {k: np.array([np.mean(v[f], 0) for f in sorted(v)]) for k, v in G.items()} for t, G in (("A", A), ("B", B))}


def summary(v):
    g0, g10, n = v.T
    pick = np.random.default_rng(0).integers(0, len(v), (10000, len(v)))
    paid, p = (g0 - g10).sum() / 10, (g0 - g10)[pick].sum(1) / 10
    d = np.where(p > 0, g0[pick].sum(1) / np.where(p > 0, p, 1), np.nan)
    return dict(blocks=len(v), trades=float(n.sum()), per_block=float(n.mean()), growth0=100 * float(g0.mean()), growth10=100 * float(g10.mean()), sides=float(1e4 * paid / n.sum()), gross=float(1e4 * g0.sum() / n.sum()),
                even=float(g0.sum() / paid), lo=float(np.nanpercentile(d, 2.5)), hi=float(np.nanpercentile(d, 97.5)))


def engine(t, arm, strategy, cost):
    """Mean growth per block of one row at one cost, by the project's own backtest (first seed on set B)."""
    from neural_trade.experiments.scorer import BlockSignals, load_block
    from neural_trade.strategy import build_backtest_config, build_strategy, run_backtest
    out = []
    for s, _, a, d, names in cells():
        if s == t and strategy in names and (a == arm or strategy in PRICE):
            cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
            oos, bars, extra = load_block(Path(d) / "predictions_oos.npz")
            S = BlockSignals.build(cal, oos)
            u = run_backtest(S.oos, bars, build_strategy(strategy, None, calibration=S.cal), build_backtest_config({"bar_minutes": float(extra["bar_minutes"]), "fee_bps": cost})).summary
            out.append(np.log1p(u["total_return"]))
    return 100 * float(np.mean(out))


if __name__ == "__main__":
    assert CK and FORECAST
    out = {}
    for t, G in blocks().items():
        rows = [dict(row=" ".join(k), arm=k[0], strategy=k[1], kind="holds" if k[1] in LONG else "few" if v[:, 2].sum() < 30 else "trades", **summary(v)) for k, v in G.items() if v[:, 2].sum()]
        rows.sort(key=lambda r: -r["even"])
        live = [r for r in rows if r["kind"] == "trades"]
        out[t] = dict(rows=rows, trading=len(live), best=live[0]["row"], best_even=live[0]["even"], above_one=sum(r["even"] >= 1 for r in live), above_taker=sum(r["even"] >= TAKER for r in live), hi_above_taker=sum(r["hi"] >= TAKER for r in live),
                      above_zero=sum(r["even"] > 0 for r in live))
        print(f"\nset {t}: {len(rows)} rows, {len(live)} that trade (30 trades or more, not always in the market); best {live[0]['row']} at {live[0]['even']:.2f} bps per side; {out[t]['above_zero']} above zero, "
              f"{out[t]['above_one']} at 1 bp or more, {out[t]['above_taker']} at {TAKER}; upper bound at {TAKER} or more: {out[t]['hi_above_taker']}")
        for r in rows:
            print(f"  {r['kind']:6s} {r['row']:34s} {r['even']:8.2f} bps per side [{r['lo']:+.2f}, {r['hi']:+.2f}], {r['per_block']:6.1f} trades a block, gross {r['gross']:+.2f} bps a trade, {r['growth0']:+.2f}% a block at 0, {r['growth10']:+.2f}% at 10")
    print("\nthe engine at the break-even cost: growth per block, % (0 = the formula is right)")
    one = {t: {} for t in "AB"}
    first = {}
    for r in json.load(open(HERE / "out/rows.json")):                                          # the engine runs the first seed, so set B needs the break-even of the first seed
        first.setdefault((r["set"], r["arm"], r["strategy"]), []).append((r["0"]["growth"], r["10"]["growth"], r["0"]["n"]))
    for t, arm, s in (("A", "-", "ta_rsi"), ("A", "hyg_noTIN", "liberal"), ("A", "hygiene", "calibrated_quantile"), ("A", "hyg_noLET", "net_edge_kelly"), ("A", "hygiene", "vol_target"), ("B", "hygiene", "liberal"), ("B", "control", "net_edge_kelly")):
        c = summary(np.array(first[(t, arm, s)], float))["even"]
        one[t][f"{arm} {s}"] = dict(cost=c, growth=engine(t, arm, s, c))
        print(f"  {t} {arm} {s}: at {c:.3f} bps per side {one[t][f'{arm} {s}']['growth']:+.4f}% a block")
    out["engine"] = one
    json.dump(out, open(HERE / "out/breakeven.json", "w"), indent=1)
