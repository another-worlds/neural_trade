"""NT-149 speed: the engine before (the file at 3a33f6c6, loaded as a separate module) against the working tree, in one
process, interleaved, best of N each. calibrated_quantile on the 7,236-bar out-of-sample block of reference_default f-1 s0."""
import importlib.util, sys, time
import numpy as np
from neural_trade.experiments.scorer import BlockSignals, load_block
from neural_trade.strategy import BacktestConfig, build_strategy
import importlib; new = importlib.import_module("neural_trade.strategy.backtest")
spec = importlib.util.spec_from_file_location("bt_old", sys.argv[1]); old = importlib.util.module_from_spec(spec); sys.modules["bt_old"] = old; spec.loader.exec_module(old)
R = "D:/Разобрать/nt/neural_trade/runs/scenarios/reference_default/20260929T093835Z-82a848f-fe691920-default__f-1__s0/"
frame, bars, extra = load_block(R + "predictions_oos.npz"); cal, _, _ = load_block(R + "predictions_cal.npz")
sig = BlockSignals.build(cal, frame)
strat = build_strategy("calibrated_quantile", calibration=sig.cal)
N = int(sys.argv[2]) if len(sys.argv) > 2 else 15
for label, cfgkw, fn in (("run_backtest, cost 0", {}, "run_backtest"), ("run_backtest, 13 bps", {"fee_bps": 10.0, "half_spread_bps": 1.0, "slippage_bps": 2.0}, "run_backtest"),
                         ("backtest with baselines (100-seed null), cost 0", {}, "backtest")):
    t_old, t_new = [], []
    for i in range(N):
        for mod, acc in ((old, t_old), (new, t_new)) if i % 2 == 0 else ((new, t_new), (old, t_old)):
            cfgo = mod.BacktestConfig(**cfgkw)
            t0 = time.perf_counter(); r = getattr(mod, fn)(sig.oos, bars, strat, cfgo); acc.append(time.perf_counter() - t0)
    ro = getattr(old, fn)(sig.oos, bars, strat, old.BacktestConfig(**cfgkw)); rn = getattr(new, fn)(sig.oos, bars, strat, new.BacktestConfig(**cfgkw))
    same = ro.equity.tobytes() == rn.equity.tobytes() and repr(ro.summary) == repr(rn.summary) and repr(ro.baselines) == repr(rn.baselines)
    print(f"{label}: n_bars {len(bars)}, trades {rn.summary['n_trades']}, N {N} each; best old {min(t_old)*1e3:.2f} ms, best new {min(t_new)*1e3:.2f} ms, "
          f"ratio {min(t_old)/min(t_new):.2f}x (medians {np.median(t_old)*1e3:.2f} / {np.median(t_new)*1e3:.2f} ms); identical {same}")
