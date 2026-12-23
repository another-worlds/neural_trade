# SPEC: learned_periods_s1, are periods found by gradient better than the textbook and than a search? (stage 1, CPU)

Written 2026-12-23 before any result on the long history. The project's purpose is to replace the manual search of indicators (VISION), so
this is its central claim, tested where data are plentiful: a year of training minutes for every test quarter.

## What is known before

On 30 training days of Binance (9 folds) learned periods gave SeriesNet +0.0009 AUC: nothing shown. In `policynet_s1` the network with learned
periods made less than the one with textbook periods (Sharpe 0.90 against 0.98): nothing shown either.

## Data

Bitstamp BTC/USD minutes, 2017 to 2025-07-20 (the protected part is cut off), UTC, one anchor every 5 minutes. 26 test quarters, 2019 Q1 to
2025 Q2. Before each: a gap of one day, 30 days of validation, a gap of one day, 365 days of training.

## Period sets

Direction: 19 indicators (4 RSI, 4 distances to an average, 3 Bollinger positions, 3 volume flows, 3 stochastics, 2 volatility ratios: 21
periods). Size: 5 memories of realised variance, 4 of Parkinson's, 2 of volume.

| set | how the periods are found |
|---|---|
| `textbook` | `seriesnet.DIR_INIT`, `VAR_INIT` |
| `learned` | gradient descent from the textbook periods, together with the weights; the epoch with the lowest validation loss |
| `search` | the best of 200 random sets (each period log-uniform from 4 to 1,440 bars) and the textbook set, by validation loss |
| `search_train` | the same, picked by training loss (shown) |
| `start` | the first random set of the quarter (shown) |
| `learned_start` | gradient descent from `start` (shown): can the gradient repair a bad start? |

**The same final model for every set:** the indicators at these periods, standardised on the training block, clipped at 4, a logistic
regression (L2 0.001) solved to the optimum on the training block; for size a regression of the log variance by QLIKE, with hour and weekend,
and one scale per horizon from the validation block. So only the periods differ.

## Tests (paired by quarter, t interval over 26 quarters)

| | difference | passes when |
|---|---|---|
| L1 | `learned` - `textbook`, AUC of moves beyond 5 bps, mean of 10, 15, 20 minutes | mean at least +0.002, lower bound above 0 |
| L2 | `learned` - `search`, the same | lower bound above 0 (upper bound below 0: the search is better) |
| L3 | `learned` - `textbook`, CRPSS at 15 minutes | mean at least +0.002, lower bound above 0 |
| L4 | `learned` - `search`, the same | as L2 |

+0.002 is a quarter of what better inputs gave tonight (+0.008, `ind_skip_s2` stage 1).

**Shown beside:** 2022 to 2025 alone; `learned_start` - `start`; how far the periods moved; how much they differ from one quarter to the next; the
seconds each method took; the break-even correlation (neighbouring quarters share three quarters of their training year, D-090).

## Note of 2026-12-23, 05:17: the solver of the size regression was replaced before the main run

A trial of 13 processes was stopped at 05:13: one size fit took 28 to 44 s on the loaded processor, against 0.7 to 1.0 s for direction. Two
quarters had been finished (2019 Q1 and 2020 Q2) and their scores printed. The new `newton_qlike` keeps the product of the rows and the weights
instead of recomputing it at every trial step. On two sets it reaches the same loss as the old one to 13 digits, and the weights differ by less
than 2e-9. Nothing else changed: the sets, the seeds, the tests and the 24 other quarters are as registered. The two finished quarters are kept.
