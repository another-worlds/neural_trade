# null_size_s1: the project's own luck test, tested on markets where nobody can know the direction

**Not checked by anybody else yet.** Stage 1 (CPU), 2026-12-23. [SPEC.md](SPEC.md) and the code were committed before any score (c751c7cc). Numbers: `out/report.json`,
`out/check.json`, `out/check_costs.json`, `out/wild.json`. The 4,600 single results (`out/samples.json`, 6.6 MB) are not in git; `run.py` makes them again in about 17 minutes.

## Answer

- **The leaderboard's guard-rail (rank by return, cost 0) calls a strategy without skill lucky twice as often as it promises:** 9.7% of the time instead of 5%. It needs a repair.
- **By Sharpe ratio at cost 0 the comparison is honest** for the default strategy (5.3%). For `vol_target` it is slightly loose (7.2%), just under the line set in advance.
- **By Sharpe ratio after costs it is useless.** At 10 bps per side it puts the default strategy, with worthless directions, among the best 5% in **80%** of the markets.

## The tests

23 Binance blocks of 10 days, 200 markets each in which every hour's direction is drawn at random; 100 random strategies per market, as in the project. A false alarm is a rank
among the best 5%. Intervals: 2,000 draws of the 23 blocks.

| | strategy, rank by | false alarms (promised 5.0%) | result by the rule set in advance |
|---|---|---|---|
| Z1 | default (`calibrated_quantile`), return | **9.7%** [8.1, 11.6] | **needs a repair** |
| Z2 | default, Sharpe ratio | 5.3% [4.2, 6.4] | no error of a size that matters |
| Z3 | `vol_target`, return | 6.3% [5.0, 7.5] | no error of a size that matters |
| Z4 | `vol_target`, Sharpe ratio | 7.2% [5.8, 8.5] | no error of a size that matters |

**Shown beside, not tested against a rule:**

| | by return | by Sharpe ratio |
|---|---|---|
| default at 10 bps per side | 5.2% [3.7, 7.0] | **80.0%** [69.5, 89.1] |
| `vol_target` at 10 bps | 6.0% [4.8, 7.3] | 5.9% [4.8, 7.0] |
| `vol_regime_long` at cost 0 | 2.6% [1.8, 3.3] | 5.5% [4.9, 6.2] |
| `vol_regime_long` at 10 bps | 2.7% [2.0, 3.4] | 2.2% [1.5, 3.0] |

## Why

- **9.7% by return.** The default strategy holds its trades in wilder minutes than its random twins: the squared one-minute move while a trade is open is 1.44 times that of the
  whole block (1.09 to 1.76, above 1 in 23 of 23 blocks; `wild.py`). So its return swings more widely than theirs. It lands among the best 5% too often, and among the worst 5% too
  often as well (9.6%). The mean rank is right (51.3).
- **80% by Sharpe ratio after costs.** After costs every one of these strategies loses. Among losers the Sharpe ratio is minus the loss divided by the swings, so the one with the
  larger swings looks better. With the project's own engine and functions at 10 bps, on one random market per block (`check_costs.py`): the default without skill has a Sharpe ratio
  of -94 against -110 for its random twins **at the same return of -59.6%**, and is among the best 5% in 15 of 23 blocks.

## What the guard-rail lets through

- **It asks for a mean rank of at least 50 over five blocks.** A strategy without any skill passes that 54% of the time. At 60 it is 29%, at 75 it is 5%, at 80 it is 2%.
- **How large an edge one block shows** (default strategy, 486 trades in 10 days, rank by return): an edge of 1 bps per trade is noticed 37% of the time, 2 bps 70%, 4 bps 96%.
  The measured edge of the default strategy is 0.4 to 0.5 bps per trade (`vol_sizing_s1`, STATUS question L), which one block notices 21% of the time, 10% being false alarms.

## What to change (proposal NT-458)

1. Judge luck by the Sharpe ratio **before costs**: a `percentile_sharpe_gross` beside today's `percentile_gross_return`. Costs get their own line.
2. Raise the guard-rail from 50 to 75 over five blocks, which lets 5% of the strategies without skill through.
3. Never read a net Sharpe ratio, or a rank by it, among strategies that lose. For STATUS question L this speaks **against option (b) as worded** (rank by net Sharpe at 10 bps per
   side): on today's strategies it would reward the wildest loser. Option (c) (rank at cost 0, disqualify what loses at 10 bps), or a ranking by net return, does not have this
   fault.

## How it was checked

- The fast form used here against the project's own functions, on 46 markets (the real one and one random one of every block): the share p by return differs by at most 0.010 (one of
  the 100 random strategies), by Sharpe ratio by at most 0.020; the strategy's own return and Sharpe ratio agree to 1e-12.
- The same at 10 bps on 23 random markets: 0.000 and 0.010.
- The five never-scored Binance blocks were not used.

## Limits

- One stored cell of the network per block, 23 blocks, 100 random strategies as in the project.
- The random markets have no trend. On a rising market the project's function compares an always-long strategy with random sides, which flatters it; this study does not measure by
  how much.
- An hour keeps its inner structure, so the trades inside one hour win or lose together. A market with independent minutes would show fewer false alarms.
- The numbers belong to these three strategies. Another strategy's false-alarm rate depends on how unevenly it trades over calm and wild hours.
