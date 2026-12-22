"""NT-150, the count before the work: bars that OPEN beyond the take-profit and then touch the stop, in the default
stop mode (high_low, sl_first), on stored predictions of real runs, for every registered strategy that sets both levels.

Today's rule exits such a bar on the stop (at the stop level: the open is past the take-profit, not past the stop); the
price-order rule would exit it on the take-profit at the open. In the default mode these are exactly the SL exits whose
bar opened at or beyond the take-profit, so the count reads them off the trades.

    python nt150_count.py
"""
from __future__ import annotations

import glob
import os

import numpy as np

from neural_trade.experiments.scorer import BlockSignals, load_block
from neural_trade.strategy import BacktestConfig, Strategies, build_strategy, run_backtest

RUNS = "D:/Разобрать/nt/neural_trade/runs/scenarios/"
LAYOUTS = {"reference (bundled 30-day file)": RUNS + "reference_default/*/",
           "Binance timed (funnel_night_v1_confirm)": RUNS + "funnel_night_v1_confirm/*/"}
LOOSE = {"enhanced_multi_horizon": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0},
         "liberal": {"min_agreement": 0.0, "min_signal_strength": 0.0, "min_confidence": 0.0,
                     "require_direction_alignment": False}}
COSTS = {"c0": {}, "c13": {"fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}}


def both_levels(strategies, signals, cal):
    """The registered strategies whose orders on this block carry both a take-profit and a stop."""
    out = []
    for name in sorted(strategies):
        strat = build_strategy(name, LOOSE.get(name), calibration=cal)
        if getattr(strat, "mode", None) == "exposure" or type(strat).__name__.endswith("Exposure"):
            continue
        try:
            res = run_backtest(signals, BARS[0], strat, BacktestConfig(random_seeds=0))
        except Exception:      # noqa: BLE001 - exposure strategies and the like
            continue
        if any(r.get("tp") is not None and r.get("sl") is not None for r in res._trace if r["kind"] == "order"):
            out.append(name)
    return out


BARS = [None]


def main():
    total, rows = 0, []
    for layout, pattern in LAYOUTS.items():
        cells = sorted(d for d in glob.glob(pattern) if os.path.exists(d + "predictions_oos.npz"))
        for d in cells:
            frame, bars, extra = load_block(d + "predictions_oos.npz")
            cal, _, _ = load_block(d + "predictions_cal.npz")
            sig = BlockSignals.build(cal, frame)
            BARS[0] = bars
            names = both_levels(Strategies.list_names(), sig.oos, sig.cal)
            for name in names:
                for vname, params in (("default", {}), ("loose", LOOSE.get(name))):
                    if params is None:
                        continue
                    for cname, cost in COSTS.items():
                        strat = build_strategy(name, params, calibration=sig.cal)
                        res = run_backtest(sig.oos, bars, strat,
                                           BacktestConfig(random_seeds=0, bar_minutes=float(extra["bar_minutes"]), **cost))
                        n_sl = 0
                        hits = []
                        for t in res.trades:
                            if t.exit_reason != "SL" or t.tp is None:
                                continue
                            n_sl += 1
                            o = bars.open[t.exit_bar]
                            beyond = o >= t.tp if t.side == "LONG" else o <= t.tp
                            if beyond:
                                hits.append(t)
                        total += len(hits)
                        rows.append((layout, os.path.basename(d.rstrip("/\\")), name, vname, cname, len(res.trades), n_sl,
                                     len(hits), [(h.side, h.entry_bar, h.exit_bar, round(h.net_pnl, 2)) for h in hits]))
    print(f"{'layout':40s} {'cell':72s} {'strategy':24s} {'knobs':7s} cost trades sl_exits open_beyond_tp_then_stop")
    for r in rows:
        print(f"{r[0]:40s} {r[1]:72s} {r[2]:24s} {r[3]:7s} {r[4]:4s} {r[5]:6d} {r[6]:8d} {r[7]:6d} {r[8] if r[8] else ''}")
    cells = len({(r[0], r[1]) for r in rows})
    print(f"\nTOTAL bars that open beyond the take-profit and then touch the stop: {total} "
          f"(over {len(rows)} backtests, {cells} stored cells, strategies {sorted({r[2] for r in rows})})")


if __name__ == "__main__":
    main()
