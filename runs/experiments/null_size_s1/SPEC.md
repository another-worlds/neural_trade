# SPEC: null_size_s1, is the project's own comparison with random trades honest? (stage 1, CPU)

Written 2026-12-23, 09:16, before any score of this study. (Timing the code printed the three strategies on one real block, A-10, against five random runs.)

## Why

Every report of the project says how a strategy ranks among 100 random strategies with the same habits (`strategy/backtest.py`):

- strategies with single trades: random entries and random sides at the same rate, holding time and size (`random_same_frequency`);
- strategies that hold a share of the capital: their own trades moved in time by 12 hours or more (`circular_shift_null`).

The leaderboard's guard-rail reads the rank by return, the board of re-scored strategies reads the rank by Sharpe ratio. `timing_null_s1` found tonight that a comparison of the
second kind, by Sharpe ratio, praises strategies that only shrink their position in wild markets. Does the project's own comparison do the same?

## Method

- **Blocks:** the 23 Binance blocks of 10 days that the night's studies may score, one stored cell of the default network each. The five closed blocks stay closed.
- **Strategies:** the default (`calibrated_quantile`), `vol_target` (holds less when the network expects large moves) and, shown beside, `vol_regime_long` (long in calm hours).
  Each is fitted on the cell's calibration block by the project's code. Costs 0, the project's setting; 10 bps per side beside it.
- **Markets where nobody can know the direction:** every hour of the block keeps its moves, its volatility and its ranges; its direction is drawn at random. 200 markets for each block. The
  network's forecasts stay as they are, so what it knows about volatility is still true and what it knows about direction is worthless.
- **The rank** is computed as the project does it, with the same 100 random strategies. A fast form of the project's functions is used; it is compared with the functions themselves on
  the real market and on one random market of every block.
- **False alarm:** at most 4 of the 100 random strategies are at least as good (p <= 0.05). An honest comparison does that in 5.0% of the markets (5 of 101).

## Tests

| | strategy | rank by |
|---|---|---|
| Z1 | the default | return (the leaderboard's guard-rail) |
| Z2 | the default | Sharpe ratio (the board of re-scored strategies) |
| Z3 | `vol_target` | return |
| Z4 | `vol_target` | Sharpe ratio |

Each: the share of false alarms with a 95% interval from 2,000 draws of the 23 blocks.

- **The comparison needs a repair** when the share is at least 7.5% and the lower bound is above 5%.
- **It is too strict** when the upper bound is below 5%.
- Otherwise no error of a size that matters is shown.

**Shown beside:** 10 bps per side; `vol_regime_long`; the lines 1% and 2.5%; the mean rank; how often a strategy without any skill passes the leaderboard's guard-rail (mean rank of
at least 50 over five blocks); and how large an edge per trade each comparison would notice, against the same strategy on the 200 markets themselves as the comparison.

## How to read it

- The study says nothing about any strategy's profit. It tests the yardstick.
- The hours keep their inner structure, so a strategy that lives on patterns inside the hour is right or wrong for a whole hour at a time. That is what a lucky or unlucky hour looks like.
- The random markets have no trend. A strategy that is always long is compared with random sides by the project's function, so on a rising market it would look better than it does here.
