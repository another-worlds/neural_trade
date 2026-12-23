"""yardstick_s1, after the independent check of 10:36: the same rows through the leaderboard's own guard-rails (experiments/leaderboard.py): a trade in every block, a mean return above
holding's, a mean rank of at least 50 among 100 random strategies. python rails.py -> prints, out/rails.json. The rank is computed from the first place down, until a row passes.
One process, without TensorFlow (its modules are replaced by empty ones: the backtest does not use them)."""
import json
import sys
import types
from pathlib import Path

for name in ("tensorflow", "keras", "tensorboard"):
    sys.modules[name] = types.ModuleType(name)
    sys.modules[name].__path__ = []
import numpy as np  # noqa: E402
from run import HERE, PRICE, cells  # noqa: E402

from neural_trade.experiments.scorer import BlockSignals, load_block  # noqa: E402
from neural_trade.strategy import build_backtest_config, build_strategy, random_same_frequency, run_backtest  # noqa: E402


def rank(d, name, c):
    """The project's random-strategy percentile by return of one row on one block, at one cost."""
    cal, _, _ = load_block(Path(d) / "predictions_cal.npz")
    oos, bars, extra = load_block(Path(d) / "predictions_oos.npz")
    S, cfg = BlockSignals.build(cal, oos), build_backtest_config({"bar_minutes": float(extra["bar_minutes"]), "fee_bps": c})
    res = run_backtest(S.oos, bars, build_strategy(name, None, calibration=S.cal), cfg)
    return float(random_same_frequency(S.oos, bars, res, cfg, seeds=100)["percentile_total_return"])


if __name__ == "__main__":
    R, where, out = json.load(open(HERE / "out/rows.json")), {(t, f, arm): d for t, f, arm, d, _ in cells()}, {}
    for t in "AB":
        G = {}
        for r in R:
            if r["set"] == t:
                G.setdefault((r["arm"], r["strategy"]), []).append(r)
        for c in ("0", "10"):
            ret = {k: float(np.mean([np.expm1(q[c]["growth"]) for q in v])) for k, v in G.items()}
            hold = ret[("-", "buy_and_hold")]
            rows = [dict(row=" ".join(k), sharpe=float(np.mean([q[c]["sharpe"] for q in v])), percent=100 * ret[k], percent_after_costs=100 * float(np.expm1(np.mean([q["10"]["growth"] for q in v]))),
                         trades_in_every_block=all(q[c]["n"] >= 1 for q in v), beats_holding=ret[k] > hold) for k, v in G.items() if k[1] != "buy_and_hold" and any(q[c]["n"] for q in v)]
            rows.sort(key=lambda r: -r["sharpe"])
            left, winner = [r for r in rows if r["trades_in_every_block"] and r["beats_holding"]], None
            for r in left:
                arm, name = r["row"].split()
                r["ranks"] = [rank(where[(t, q["fold"], "control" if name in PRICE else arm)], name, float(c)) for q in G[(arm, name)]]
                if np.mean(r["ranks"]) >= 50:
                    winner = r["row"]
                    break
            out[f"{t} {c}"] = dict(holding_percent=100 * hold, rows=rows, winner=winner)
            print(f"\nset {t}, {c} bps per side; holding {100 * hold:+.2f}% a block; {len(rows)} rows: a trade in every block {sum(r['trades_in_every_block'] for r in rows)}, "
                  f"above holding {sum(r['beats_holding'] for r in rows)}, both {len(left)}; first by Sharpe: {rows[0]['row']}; winner: {winner}")
            for r in left:
                print(f"   {r['row']:32s} Sharpe {r['sharpe']:6.2f}, {r['percent']:+6.2f}% a block, after 10 bps {r['percent_after_costs']:+6.1f}%", f"rank {np.mean(r['ranks']):.0f} {r['ranks']}" if "ranks" in r else "")
    json.dump(out, open(HERE / "out/rails.json", "w"), indent=1)
