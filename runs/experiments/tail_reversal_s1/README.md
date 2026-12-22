# tail_reversal_s1: does fading the largest moves pay for its costs? (funnel stage 1, CPU)

Pass rule, written 2026-12-23 at about 02:40, before `run.py` was run.

**Where the idea comes from.** `long_linear_s1`: a logistic on raw trailing returns, in its most confident 1% of the month's
minutes, made +30 bps [+17, +42] gross over the next 4 hours on 91 months (Bitstamp, 2018-2025-07). That number is not a
strategy: its confidence threshold and its median came from the same month, entries were at the signal bar's close, and
neighbouring minutes share one event. Earlier work: sigma-scaled extreme-move rules on 2022-2025 gave up to +9.6 bps on 170
trades, intervals over 0 (research 2026-09-29, section 1.5); the reversal is an edge in the tails that weakens with the years
(T09); NT-398 tested ordinary, not extreme, moves.

**Rule family.** At minute t the return over the last L minutes is among the largest moves of the past: |r_L| >= the q quantile
of |r_L| over the previous 180 days (known at t). Take the opposite side at the open of minute t+1, hold H minutes, leave at the
open. One position at a time. Grid (225 rules): L 15, 30, 60, 120, 240; q 0.99, 0.995, 0.998, 0.999, 0.9995; H 60, 240, 1440;
sides both, long only (after drops), short only (after rallies).

**Choice.** Nested walk-forward: for each year 2019..2025 the rule with the highest t statistic of net profit per trade over all
earlier data (from 2017-07, at least 40 trades), at 10 bps per side; it then trades that year. Nothing after the year's start is
used.

**Passes** when, at 10 bps per side, all hold:
1. the walk-forward's net profit per trade over 2019-01..2025-07-20 is above 0 with a 95% lower bound (bootstrap over months)
   above 0;
2. it beats the 95th percentile of random entries: the same number of trades in each month, the same holds, random times and
   random sides;
3. the result stays above 0 when every entry is one minute later;
4. on the Binance year (2025-10-01..2026-10-01 without the five never-scored blocks) the rule chosen on all data to 2025-07-20
   has a net profit above 0.

Reported beside it: every rule of the grid (so the number of tries is visible), the deflated Sharpe ratio, costs of 0, 2, 5 and
10 bps per side, buy-and-hold over the same days.
