# learned_periods_s1: REPORT (stage 1, CPU, 2026-12-23)

**Answer.** Periods learned by gradient descent are not shown to be better than the textbook ones, and a plain random search does at least as well.
Over 26 quarters with a year of training minutes each, **all four tests fail**:

- **Learned against textbook:** AUC +0.0011 [-0.0000, +0.0021], better in 17 of 26 quarters. The test asked for +0.002.
- **Learned against the best of 200 random sets:** -0.0011 [-0.0025, +0.0003]. Since 2022 the search is ahead: -0.0023 [-0.0042, -0.0004], and learned
  periods are better in only 3 of 14 quarters.
- **For the size of the move the periods hardly matter:** every set lies between 0.1114 and 0.1119 of CRPSS.

This is the project's central idea (VISION: a network that replaces the manual search of indicators), tested where data are plentiful, with the same final
model for every set of periods. Which inputs the model gets matters several times more than their periods.

| test | difference | result | quarters up | passes |
|---|---|---|---|---|
| L1 | `learned` - `textbook`, AUC, at least +0.002 | +0.0011 [-0.0000, +0.0021] | 17 of 26 | **no** |
| L2 | `learned` - `search`, AUC, above 0 | -0.0011 [-0.0025, +0.0003] | 10 of 26 | **no** |
| L3 | `learned` - `textbook`, CRPSS at 15 minutes, at least +0.002 | +0.0002 [+0.0000, +0.0004] | 18 of 26 | **no** |
| L4 | `learned` - `search`, CRPSS, above 0 | +0.0002 [-0.0000, +0.0004] | 16 of 26 | **no** |

SPEC, code and report script: commit 6f122e3e, 04:07. A note of 05:17 replaced the solver of the size regression (same loss to 13 digits; commit 3c2079da)
after a trial had finished two quarters; they were kept. Runs until 05:43. Table: `out/report.txt`; every quarter: `out/<quarter>.json`.

## The six sets

| periods | AUC, 26 quarters | since 2022 | CRPSS | seconds a quarter, direction |
|---|---|---|---|---|
| `textbook` | 0.5550 | 0.5396 | 0.1117 | 0 |
| `learned`, from the textbook | 0.5560 | 0.5406 | 0.1119 | 31 |
| `start`: one random set | 0.5561 | 0.5429 | 0.1114 | 0 |
| `learned_start`, from that random set | 0.5567 | 0.5423 | 0.1117 | 31 |
| `search`: best of 200 random sets by validation loss | 0.5571 | 0.5429 | 0.1117 | 335 |
| `search_train`: the same, by training loss | **0.5573** | **0.5433** | 0.1119 | 335 |

Shown beside the tests, not tested:

- **The textbook periods are the weak set.** One random draw is as good or better: +0.0011 [-0.0006, +0.0028] over all quarters, +0.0033 [+0.0010, +0.0055]
  since 2022. 55% of all random sets have a lower validation loss than the textbook.
- **The search beats the textbook** by +0.0021 [+0.0005, +0.0038], in 20 of 26 quarters. The break-even correlation is only 0.03, and neighbouring
  quarters share three quarters of their training year, so this is fragile.
- **The gradient moves periods only a little way.** From the textbook 1.47 octaves in the median, from a random start it adds +0.0007 [-0.0005, +0.0018].
- **What the better sets have in common** is long memory: the medians of the searched sets reach 811 minutes (RSI), 679 (distance to an average) and 486
  (volume flow); the learned ones stop at 251, 126 and 237.
- **The periods are not a discovery one can read off.** The learned ones differ by 0.68 octaves from one quarter to the next, the searched ones by 1.79:
  many different sets do equally well.

## Limits

- 21 periods for direction, 11 for size, a linear final model. Learned products of indicators were studied in `seriesnet_s1` and `policynet_s1`; there the
  periods inside the products did matter for the trading network.
- One gradient setting (from `seriesnet_s1`), one random start per quarter.
- AUC differences of 0.001 to 0.002 have no trading value by themselves.

## What follows for the project

- **Do not expect the gain from learning periods.** Keep them learnable, but start from a spread-out set that reaches a day, not from the textbook.
- **Report a random search with the same final model beside every claim about learned indicators.** 200 random sets cost 6 minutes of CPU a block.
- **A better use of the gradient:** several random starts, the best by training loss, then a refit on fresh data ([freshness_s1](../freshness_s1/REPORT.md)).
