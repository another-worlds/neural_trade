# SPEC: horizon_s1, is there a holding time between a quarter of an hour and a day at which the direction signal covers its costs?

Funnel stage 1 (CPU, minutes). The commit that adds this file, `run.py` and `check.py` is the registration; no number of this study on real prices existed before it.

## Why

`beyond_rsi_s1` (15:29) found the best direction formula of the night: a linear one that reads the state of the market beside the price and learns from years of minutes. Its surest calls earn 1.8 bps in 15 minutes, a round trip costs 20. A move grows with
the root of the time and the cost does not, so the same skill would be worth ten times as much over a day. Skill usually fades with the horizon. **The question for money is which of the two is faster.** `edge_size_s1` asked it at 15, 60 and 240 minutes with
an older formula and found few trades and no gain; nobody has looked beyond four hours with a formula that learns minutes.

## Forecasts

- **Horizons:** 15, 30, 60, 120, 240, 480, 720 and 1440 minutes, all counted from the price one minute after the last one the formula has read.
- **Inputs:** those of `beyond_rsi_s1` (29 signed ones, 14 of the state) and the price change over the last 3, 7 and 30 days, each over its usual size; the signed inputs and their products with the state, 480 columns. No constant, so the formula has no
  opinion about up or down as such.
- **What it learns:** the price change in units of its usual size (the root mean square of the last day's minutes times the root of the horizon), cut at 3. Every tenth Bitstamp minute before the year it is tested in; the last answer ends a day before
  that year. 2019 to 2025.
- **One setting per horizon,** the penalty (0.1, 1, 10, 100, 1000): the smallest squared error on 2019 and 2020. Squared error, not correlation, because the forecast must also have the right size: a promise of 20 bps must be worth 20.
- Everything is decided every fifth minute.

## Rules (Bitstamp, 2021-01-01 to 2025-07-19; runs of 30 days drawn with replacement, 20,000 draws)

- **Z1, by horizon.** The strictest tenth of the calls: those whose promise in bps is above the line that a tenth of the forecasts of the 365 days before the tested year exceed. Their mean gain before costs, with a 99.4% interval (eight horizons). Lower end above
  20 bps: **pays**. Upper end below 20 bps: **does not pay**. Otherwise: **cannot be said**.
- **Z2, the algorithm.** One account that knows its costs: buy (or sell short) when the best of the eight horizons promises more than the round trip of 20 bps, turn round when the other side promises that and more, leave when no horizon promises a further gain.
  It has no threshold to choose: the cost is the threshold. It holds when the yearly net result at 10 bps a side is above zero with a 97.5% interval.
- **Z3, the same without short sales** (coins or cash) holds when its Sharpe ratio is above that of holding bitcoin with a 97.5% interval.

## What it can see

Measured on a market without direction, made for this purpose: the real candles, each turned upside down or not by a coin (`python run.py null 1 <folder>`, and seeds 2 and 3). Sizes, volume and the hours stay, the direction is gone. There the whole script finds correlations
between -0.025 and +0.001 (the longest horizons lean about 0.01 below zero), nothing that pays, and an account that makes no trade or few, as it should. The half width of Z1's interval there, the middle one of three markets:

| minutes | 15 | 30 | 60 | 120 | 240 | 480 | 720 | 1440 |
|---|---|---|---|---|---|---|---|---|
| half width, bps | 1 | 1.5 | 3 | 4 | 11 | 19 | 24 | 36 |

So up to two hours the answer will be clear either way. At four hours "pays" needs about 31 bps and "does not pay" at most 9. **From eight hours on the study can only find a gain of 40 to 56 bps a call and cannot exclude one of 20 unless the calls lose;** the correlation over all
calls is the sharper tool there and stands beside.

## Beside the rules (exploratory)

- Correlation of the forecast with the move (95%) and AUC by horizon. A check of the script: at 15 minutes the AUC must be near the 0.545 of `beyond_rsi_s1`.
- The strictest 2%; purchases and sales apart; the gain without the market's drift; an RSI of 30 minutes, reversed, its strictest tenth (line set on the tested years themselves).
- The account at 0, 0.5, 1, 2 and 5 bps a side, each with its own cost as the threshold; by year; the number of round trips; the deepest fall.
- The 23 Binance blocks that may be scored: calls whose end lies inside the block; the account closes at the end of each block.

## Known before, expected

Known: AUC near 0.545 at 15 minutes for nearly this formula; nothing that pays at 15, 60 and 240 minutes with an older one; slow trend rules with a Sharpe ratio of 1.37 against 1.16 for holding since 2019, not shown to be better. Expected: "does not pay" up to
two or four hours, "cannot be said" beyond; the account makes few trades and Z2 and Z3 do not hold.

## What it would mean

- **A horizon pays or Z2 holds:** a lead for the next stage. It needs days nobody has looked at (question B: Binance minutes of 2017 to 2025), and a check at the worst prices of the minutes.
- **Up to four hours nothing pays:** the direction of the project's horizons (10 to 20 minutes) cannot be turned into money by holding longer. What is left is a cheaper trade or a different kind of forecast.

## Checks made before the registration (`check.py`)

- Forecasts before a given minute do not change when every price and volume after it changes (largest difference 0).
- The learned answer and the move that is paid are the same number in two units; one move and one step were computed by hand.
- The rule with costs on an example of nine steps made by hand, with and without short sales.
