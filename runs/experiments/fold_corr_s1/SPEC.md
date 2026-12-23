# SPEC: fold_corr_s1, how strongly do folds that share training days really correlate? (stage 1, CPU, stored scores)

Written 2026-12-23, 13:35, before any correlation between blocks was computed.

## Why

A verdict over five folds takes their differences as independent. D-090 therefore prints the break-even correlation of every verdict and calls it **fragile** when that lies below the mean share of common training
minutes. The share stands in for the correlation, which five to nine folds cannot measure; D-090's note says so. Four verdicts of the project carry the label (`loss_prune_v1`, which set two defaults in D-057,
and `capacity_v1`), and two of tonight's (`stored_audit_s1`). **261 consecutive blocks of `freshness_s1` and `har_plus_s1` can measure it, for linear models. Hypothesis: the real correlation is far below the share.**

## Data

No fit. Stored scores of 261 blocks of 14,851 minutes, one after the other, Bitstamp, 2018-03 to 2025-07-20. Window = the days a model is fitted on:

| window | common training minutes of blocks 1, 2, 3, 6, 8 places apart |
|---|---|
| 30 days (`layout`, `fresh`) | 66 %, 31 %, 0, 0, 0 |
| 20.8 days (`har`, `all`) | 50 %, 1 %, 0, 0, 0 |
| 90 days (`long_90`) | 89 %, 77 %, 66 %, 31 %, 8 % |
| 365 days (`long_365`, `har_year`, `all_year`) | 97 %, 94 %, 92 %, 83 %, 77 % |

Differences per block, 15 minutes:

- **direction, AUC:** indicators - returns on the windows `layout`, `fresh`, `long_90`, `long_365`; `refit` - `layout` and `long_365` - `layout` on the indicators; the skill itself, indicators on `layout` - 0.5;
- **size, CRPSS:** `all` - `har`, `all_year` - `har_year`, `trees_year` - `har_year`, `har_year` - `har`; `refit` - `layout` of the size model.

## Measures

- **Correlation at distance L:** mean of z(i) z(i+L), z = the difference minus its mean over all blocks, over its standard deviation. Intervals resample runs of 12 neighbouring values, 10,000 times.
- **Coverage:** how often the 95 % t interval over n neighbouring blocks contains (a) the mean over all 261 and (b) the mean over the year around it (the 36 blocks nearest to its middle). Beside it n blocks spread evenly
  over the 7.4 years.

## Rules

| | rule | holds when |
|---|---|---|
| R1 | common training minutes add little correlation: the same model pair on the same scored days, 365-day windows (77 to 92 % common) minus 30- or 20.8-day windows (nothing common), mean over distances 3 to 8; mean of the direction pair (indicators - returns) and the size pair (`all...` - `har...`) | upper bound of the interval below +0.30. The share would say +0.85 |
| R2 | neighbouring folds with 66 % common training minutes correlate far below that: mean of the correlations at distance 1 over the four pairs on 30-day windows (indicators - returns on `layout` and on `fresh`, `refit` - `layout`, the skill itself) | upper bound below +0.33, half the share |
| R3 | the t interval over five neighbouring folds keeps most of its promise: coverage (a), mean over all twelve pairs, 52 separate groups | at least 90 % |

**Shown beside, no rule:** every pair at distances 1 to 36; coverage at n = 5, 9 and 14; the break-even correlations of the project's fragile verdicts against the measured correlation.

**Expected:** R1 and R2 hold (about +0.05 and +0.10). R3 is open: the effects drift over the years, and that counts against (a).

## What follows

- R1 and R2 hold: a proposal to the lead that D-090's label compares the break-even correlation with the measured one (upper bound) in the place of the share.
- R3 fails: a verdict over neighbouring folds says little about other years; its SPEC should spread the folds.
- **Not covered:** folds of a network that reuse one seed (the second source of correlation in D-090), Binance, and network training. A linear model forgets nothing and has one optimum.
