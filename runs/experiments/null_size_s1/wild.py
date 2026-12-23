"""null_size_s1: does the default strategy hold its trades in wilder minutes than random trades do? The mean squared one-minute move while a trade is open over that of the whole block,
the real market of every block. python wild.py -> prints, out/wild.json"""
import json

import numpy as np
from run import HERE, block, cells

if __name__ == "__main__":
    from neural_trade.strategy import run_backtest
    out = {}
    for key, d in cells():
        S, bars, strat, cfg = block(d)
        r = bars.close / np.concatenate([[bars.open[0]], bars.close[:-1]]) - 1.0
        held = np.zeros(len(r), bool)
        for t in run_backtest(S, bars, strat["calibrated_quantile"], cfg).trades:
            held[t.entry_bar:t.exit_bar] = True
        out[key] = dict(ratio=float((r[held] ** 2).mean() / (r ** 2).mean()), share_of_the_time=float(held.mean()))
    v = np.array([q["ratio"] for q in out.values()])
    print(f"squared one-minute move while a trade is open / in the whole block: mean {v.mean():.2f}, smallest {v.min():.2f}, largest {v.max():.2f}, above 1 in {(v > 1).sum()} of {len(v)} blocks; "
          f"a trade is open {np.mean([q['share_of_the_time'] for q in out.values()]):.0%} of the time")
    json.dump(out, open(HERE / "out/wild.json", "w"), indent=1)
