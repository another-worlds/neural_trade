# null_size_s1: the project's comparison with random trades, on markets where nobody can know the direction

Stage 1 (CPU), 2026-12-23. [SPEC.md](SPEC.md) and the code were committed before any score (c751c7cc). **Checked independently at 10:03** (`qa-deep`: every share and interval
recomputed, 30 markets of its own with the project's functions); the check corrected the framing and the repair proposed here, see the last section. Numbers: `out/report.json`,
`out/check.json`, `out/check_costs.json`, `out/wild.json`, `out/guard.json`. The 4,600 single results (`out/samples.json`, 6.6 MB) are not in git; `run.py` makes them again in about 17
minutes.

## Answer

The project ranks a strategy among 100 random strategies with the same habits. This study reads that rank as a test: "among the best 5%" should happen to a strategy without skill 5% of
the time.

- **By return the rank is no 5% test for the default strategy:** 9.7% false alarms (Z1, needs a repair).
- **By Sharpe ratio at cost 0** the default strategy is fine (5.3%). For `vol_target` no error beyond the line set in advance is shown, but its 7.2% [5.8, 8.5] excludes the promised 5%.
- **By Sharpe ratio after costs of 10 bps per side the rank is useless:** a strategy with worthless directions is among the best 5% in **80%** of the markets. The leaderboard uses cost 0
  (D-044), so this concerns studies that show a line at 10 bps, and STATUS question L.
- **The leaderboard's guard-rail does not read the rank as a test at all.** It asks for a mean rank of at least 50, that is, to beat the median random strategy. Half of the strategies
  without skill do that (54% over five blocks). That is what the rule says, but it is no protection against luck.

## The tests

23 Binance blocks of 10 days, 200 markets each in which every hour's direction is drawn at random; 100 random strategies per market, as in the project. A false alarm is a rank
among the best 5%. Intervals: 2,000 draws of the 23 blocks.

| | strategy, rank by | false alarms (promised 5.0%) | result by the rule set in advance |
|---|---|---|---|
| Z1 | default (`calibrated_quantile`), return | **9.7%** [8.1, 11.6] | **needs a repair** |
| Z2 | default, Sharpe ratio | 5.3% [4.2, 6.4] | no error of a size that matters |
| Z3 | `vol_target`, return | 6.3% [5.0, 7.5] | no error of a size that matters |
| Z4 | `vol_target`, Sharpe ratio | 7.2% [5.8, 8.5] | no error of a size that matters (under the 7.5% set in advance) |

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
- **80% by Sharpe ratio after costs.** After costs every one of these strategies loses. Among losers the Sharpe ratio is minus the loss divided by the swings, so of two equal losses
  the one with the larger swings looks better. With the project's own engine and functions at 10 bps, on one random market per block (`check_costs.py`): the default without skill has a
  Sharpe ratio of -94 against -110 for its random twins **at the same return of -59.6%**, and is among the best 5% in 15 of 23 blocks.

## What a guard-rail against luck would cost (`guard.py`, after the results)

Written after the independent check; the table was checked at 10:36 (the check's own version agrees within about 2 points; without skill it gets 53.9, 28.3, 10.3 and 5.2%).

The default strategy, 486 trades in a block, five blocks. "Passes" means a mean rank by return of at least the line; the columns with an edge take the random returns as normal (off by 3
ranks on average).

| line | without skill | true edge 0.5 bps per trade | 1 bps | 2 bps |
|---|---|---|---|---|
| 50, today | 54% | 86% | 98% | 100% |
| 60 | 28% | 67% | 91% | 100% |
| 70 | 10% | 39% | 75% | 99% |
| 75 | 5% | 26% | 61% | 97% |

By the Sharpe ratio before costs the line of 70 lets 8% of the strategies without skill through and 75 lets 3%, with nearly the same losses (1 bps: 72% and 56%). The measured edge of the
default strategy is 0.4 to 0.5 bps per trade (`vol_sizing_s1`); a round trip at 10 bps per side costs 20.

## What to change (proposal NT-458)

1. **For strategies with single trades,** read the rank by the Sharpe ratio before costs when it is used as a test: a `percentile_sharpe_gross` beside today's `percentile_gross_return`.
   Costs get their own line. **Not for strategies that scale their position with volatility:** 7.2% here, and up to 22.7% for a slow strategy that only scales (`timing_null_s1`), where the
   mean return errs on the safe side.
2. **Decide what the guard-rail is for.** To beat the median random strategy, 50 is right. To keep luck out, it needs 70 to 75 over five blocks, at the cost in the table.
3. **Do not compare losing strategies by their net Sharpe ratio.** For question L, option (b) as worded (rank by net Sharpe at 10 bps per side) has this property among rows with similar
   losses. On real rows it puts 7.4% of the pairs of losing rows in the wrong order, more than the 5% allowed in advance (`yardstick_s1`, measured afterwards). Option (c) (rank at cost 0,
   disqualify what loses at 10 bps), or a ranking by net return, does not have it.

## How it was checked

- The fast form used here against the project's own functions, on 46 markets (the real one and one random one of every block): the share p by return differs by at most 0.010 (one of
  the 100 random strategies), by Sharpe ratio by at most 0.020; the strategy's own return and Sharpe ratio agree to 1e-12.
- The same at 10 bps on 23 random markets: 0.000 and 0.010.
- The five never-scored Binance blocks were not used.
- The independent check, with its own markets and the project's functions, 30 markets on three blocks: 2 of 30 by return, 23 of 30 by net Sharpe at 10 bps.

## Limits

- One stored cell of the network per block, 23 blocks, 100 random strategies as in the project.
- The random markets have no trend. On a rising market the project's function compares an always-long strategy with random sides, which flatters it; this study does not measure by
  how much.
- An hour keeps its inner structure, so the trades inside one hour win or lose together. A market with independent minutes would show fewer false alarms.
- The numbers belong to these three strategies. Another strategy's false-alarm rate depends on how unevenly it trades over calm and wild hours.

## Corrections after the independent check

- The first version (af91075d) said that the leaderboard's guard-rail "calls a strategy without skill lucky twice as often as it promises". The guard-rail promises no such thing: it reads
  the mean rank against 50. The 9.7% belongs to the rank read as a 5% test.
- It proposed the Sharpe ratio before costs for every strategy, and a line of 75 without saying what that costs. Both are corrected above.
- It said that option (b) "would reward the wildest loser". Shown is only that it favours larger swings at equal losses.
