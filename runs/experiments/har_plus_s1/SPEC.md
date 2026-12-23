# SPEC: har_plus_s1, can the simple formula for the size of moves be made better? (stage 1, CPU)

Written 2026-12-23, 12:06, before any score of this study.

## Question

The size of the next move is the one thing that this project forecasts well and can test with few data. A plain regression on past variance (HAR) beats the default network on 23 of 23 blocks,
is level with the deep networks trained on eight years (`unseen_days_s2`), and can be served since tonight (`VARIANCE_CALIBRATION: har`, NT-438). It reads four averages of squared one-minute
returns (15, 60, 240 and 1,440 minutes) and the hour, and is fitted on the 30,000 calibration minutes. **Do the same bars carry more: the high and the low, the volume, the sign of the last
moves? And do more days to fit on help?**

## Arms

Every arm is a regression of the log of the realised variance to come (10, 15, 20 minutes) and then one scale per horizon, fitted by CRPS on the calibration minutes, as the served formula does.
The calibration minutes end 79 minutes before the scored block.

| arm | reads | fitted on |
|---|---|---|
| `served` | the project's formula to the letter (`calibration/har.py`, floors of 1e-12) | calibration minutes |
| `har` (the control) | the same columns; every variance gets a floor of 1% of its mean on the fitted minutes, because a quiet stretch without a trade gives a variance of zero and its log is an outlier | calibration minutes |
| `short` | `har`, the variance of the last 5 minutes, weekend or not | calibration minutes |
| `range` | `short` and the variance from high and low (Parkinson) over 5, 15, 60 and 240 minutes | calibration minutes |
| `volume` | `short` and the volume of 5, 15, 60, 240 and 1,440 minutes over the mean of its last 7 days | calibration minutes |
| `sign` | `short` and the return of the last 15, 60 and 240 minutes over its own volatility, with its sign and without | calibration minutes |
| `all` | all these columns | calibration minutes |
| `har_year` | the columns of `har` | the 365 days that end with the calibration minutes, every fifth minute |
| `all_year` | the columns of `all` and the variance of the last 7 days, which three calibration weeks cannot weigh | the same 365 days |
| `trees_year` | the columns of `all_year`; boosted trees (scikit-learn, 200 trees of 31 leaves, rate 0.05, at least 500 minutes in a leaf, L2 1) in the place of the straight line; 15 minutes only | the same 365 days |

## Data

- **Bitstamp, the 261 blocks of `freshness_s1`** (14,851 minutes each, 2018-03 to 2025-07-20).
- **Binance, 23 blocks:** the 14 seen ones and the 9 of `unseen_days_s2`. The five closed blocks are not scored; days of them lie in calibration blocks, as in the project's own cells. A year of
  Binance days does not exist before these blocks, so `har_year`, `all_year` and `trees_year` take their coefficients from Bitstamp's last 365 days (to 2025-07-20) and only the scale from Binance.

All these blocks were scored tonight for HAR and for networks. **What is already known and may colour the expectation:** a linear layer on eleven such columns (among them high-low variance
and volume), trained on eight Bitstamp years and moved to Binance, scored 0.0953 on the 14 seen blocks against 0.0952 for HAR. So the last arms may gain nothing on Binance.

## Tests

CRPSS at 15 minutes: how much smaller the CRPS is than that of a Gaussian with one constant spread (of the calibration minutes on Bitstamp, of the training days on Binance, as in the earlier
reports).

| | difference | data | passes when |
|---|---|---|---|
| H1 | `all` - `har` | 261 Bitstamp blocks | mean at least +0.002, lower bound above 0 |
| H2 | `all_year` - `all` | 261 Bitstamp blocks | the same |
| H3 | `trees_year` - `all_year` | 261 Bitstamp blocks | the same |
| H4 | `all` - `har` | 23 Binance blocks | the same |

+0.002 is the effect that `shape_s1` asked for, about a third of HAR's lead over the network. 95% intervals: on Bitstamp runs of 6 neighbouring blocks are resampled 10,000 times; on Binance a
paired t interval with the break-even correlation of D-090. Four tests, no correction for their number: this is a first stage, and a pass is a lead.

**Shown beside, no rule:** every arm against `har` on both markets, 10 and 20 minutes, every year; `served` - `har`; on Binance also the default network with one scale and the deep size networks,
from the stored scores; how often the 99% interval holds.

**Before any score** the script must reproduce the stored HAR scores of `unseen_days_s2` with the arm `served` on the 23 Binance blocks, to 1e-6.

## If it passes

A proposal, not a default: the columns go into `calibration/har.py` behind a setting, then a stage 3 on the blocks that no choice has used (question B).
**Not claimed:** the size says nothing about direction, and `size_money_s1` found no profit in it. It serves intervals, the probability of a large move, limits and stops.
