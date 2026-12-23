"""null_size_s1: are the ranks at 10 bps per side of the fast form those of the project's own functions? The default strategy, one random market of every block, the engine run with
its costs (fee_bps 10) for the strategy and for the 100 random ones. python check_costs.py <processes> -> prints, out/check_costs.json"""
import ctypes
import json
import sys
from concurrent.futures import ProcessPoolExecutor

import numpy as np
from run import HERE, block, cells, flip, one


def f(a):
    from neural_trade.strategy import build_backtest_config, random_same_frequency, run_backtest
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(), 0x4000)
    i, key, d = a
    S, bars, strat, _ = block(d)
    M, cfg = flip(bars, (i, 0)), build_backtest_config({"bar_minutes": 1.0, "fee_bps": 10.0})
    res = run_backtest(S, M, strat["calibrated_quantile"], cfg)
    z, q = random_same_frequency(S, M, res, cfg, seeds=100), one((i, key, d, 0, False))["calibrated_quantile"]["10"]
    return dict(block=key, project=dict(p_ret=(1 + 100 - z["percentile_total_return"]) / 101, p_sharpe=(1 + 100 - z["percentile_sharpe_net"]) / 101, ret=res.summary["total_return"], sharpe=res.summary["sharpe_net"],
                                        random_sharpe=z["random_mean_sharpe_net"], random_ret=z["random_mean_total_return"]), fast=q)


if __name__ == "__main__":
    J = cells()
    with ProcessPoolExecutor(int(sys.argv[1])) as ex:
        R = list(ex.map(f, [(i, k, d) for i, (k, d) in enumerate(J)]))
    json.dump(R, open(HERE / "out/check_costs.json", "w"), indent=1)
    for k in ("p_ret", "p_sharpe", "ret", "sharpe"):
        print(f"{k}: largest difference {max(abs(r['project'][k] - r['fast'][k]) for r in R):.4f}")
    P = np.array([r["project"]["p_sharpe"] for r in R])
    print(f"by the project's own functions the skill-free default strategy is among the best 5% by Sharpe ratio at 10 bps in {int((P <= .05).sum())} of {len(P)} blocks; "
          f"its Sharpe ratio {np.mean([r['project']['sharpe'] for r in R]):.0f} against {np.mean([r['project']['random_sharpe'] for r in R]):.0f} of the random ones, its return {np.mean([r['project']['ret'] for r in R]):+.1%} against {np.mean([r['project']['random_ret'] for r in R]):+.1%}")
