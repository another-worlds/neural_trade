# SPEC: edge_size_s1, do the forecasts of direction and of size together find trades that pay? (stage 1, CPU)

Written 2026-12-23, 12:55, before any score of this study.

## Why

Every money figure for direction tonight picked trades by **confidence** and found 0.4 to 3 bps against a cost of 20. Confidence leaves out the size: a sure call in a calm hour is worth 5 bps of
movement, a less sure one in a wild hour 200. What a trade can earn is the **expected move** = forecast size x forecast direction, and the size is what the night forecasts best (`har_plus_s1`). So:
are there minutes whose expected move is larger than the cost, and do they pay?

## Data

Bitstamp minutes from 2017 to 2025-07-20 (`nt_hyp_data/deep/bitstamp`, `harplus/bitstamp`), tested month by month from 2019-01; then the 23 open Binance blocks. The closed Binance blocks are not
read for a score, nor for the scale of the size.

## Model, for holding times h of 15, 60 and 240 minutes

The move starts one minute after the last price the model has read: r = close[t+1+h] / close[t+1] - 1 (`delay_s1`).

1. **Size.** HAR: least squares of the log of the realised variance of that move on the logs of the mean squared return over 15, 60, 240 and 1440 minutes and the hour, on the previous 365 days
   (at least 60), every fifth minute, fitted again every month. One factor sets the mean of (r / size)^2 to 1 on the same days.
2. **Direction.** Least squares of r / size (cut at 5) on the 17 indicators with a sign (all of `ind` but the two volatility ratios), without a constant, so that the model has no opinion on
   its own and purchases and sales are treated alike; on every fifth minute of **all** earlier months from 2017-04 on. Each indicator is divided by its spread of 2017-04 to 2018-03 and cut at 4.
3. **An honest size of the edge.** Each earlier quarter is forecast by a model fitted on the other earlier quarters; the slope of the result on that forecast, between 0 and 1, multiplies the
   forecast. Without it a fit on noise would promise moves that are not there.
4. **Expected move** = slope x size x direction.
5. **Trade.** When it is larger than the round trip of 20 bps (10 per side) and no trade is open: buy or sell at close[t+1], close at close[t+1+h]. One trade at a time for each h. Nothing is
   chosen on tested days: the threshold is the cost itself.

## Rules

Months are the unit: 10,000 resamples of the months of 2019-01 to 2025-07, seed 0; p is the share of resamples with a mean at or below zero.

| | statement | passes when |
|---|---|---|
| E1 | h = 15: the trades earn after 20 bps | mean net per trade above 0, p below the Holm limit for three tests (0.025 / 3, / 2, / 1) |
| E2 | h = 60: the same | the same |
| E3 | h = 240: the same | the same |
| E4 | the expected move picks better than confidence: h = 15, the 1% of the tested minutes with the largest expected move against the 1% with the largest direction forecast, gross bps in the direction of the forecast | difference above 0, 95% interval above 0 |

- With fewer than 30 trades a test of E1 to E3 is not judged and does not pass.
- A pass of E1 to E3 is a lead only when the mean net per trade since 2022 is above 0 as well; otherwise "it paid once".

**What I expect:** E4 passes. E1 and E2 find few minutes. E3 finds mostly what `tail_reversal_s1` found, purchases after large falls, and does not pass its limit.

**Power (an estimate):** in wild hours a four-hour move has a spread of about 250 bps; 200 trades give a standard error of 18, so E3 can see a net gain of 45 bps and more, E2 of about 22.

## Shown beside, no rule

- By year; since 2022; purchases and sales apart; the account with the whole of it in every trade against holding bitcoin; how many trades fall on the days of the crash rule.
- **The cost at which the signal begins to pay:** the same rule at 0, 1, 2, 3, 5, 7.5 and 10 bps per side, each with its own cost as the threshold: trades and net result a year.
- Gross bps of the 5%, 1%, 0.2% and 0.05% strictest minutes, by expected move and by confidence.
- The worst prices of the entry and the exit minute in the place of the closes.
- The 23 Binance blocks: direction and size from Bitstamp, one scale of the size from the block's calibration days (without closed days); trades that end inside the block.

## Checks before the scores are read

- r equals the stored later moves.
- The forecasts of 2020-06 do not change when every price after that month is replaced by nothing.
- The rule that skips minutes while a trade is open, on an example made by hand.

## Limits known in advance

- The days of 2019 to 2025 have been scored many times tonight, and the crash rule comes from them. The indicators are textbook ones and nothing here is chosen on tested days, but a pass is a lead.
- `ok` drops the minutes with more than two missing ones in the four hours after them (0.15%), which a trader cannot know.
- A fill at the close of the next minute is not a quote. On Bitstamp in 2019 and 2020 the spread was several bps.
