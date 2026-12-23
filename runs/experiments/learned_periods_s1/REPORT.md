# learned_periods_s1: REPORT (stage 1, CPU, 2026-12-23)

**Answer.** One early-stopped gradient run from the textbook periods is not shown to beat them, and a random search with ten times the compute does at
least as well, for a logistic on 21 periods. Over 26 quarters with a year of training minutes each, **all four tests fail**:

- **Learned against textbook:** AUC +0.0011 [-0.0000, +0.0021], better in 17 of 26 quarters. The test asked for +0.002.
- **Learned against the best of 200 random sets:** -0.0011 [-0.0025, +0.0003]. Since 2022 the search is ahead: -0.0023 [-0.0042, -0.0004],
  and learned periods are better in only 3 of 14 quarters. Its break-even correlation is 0.03, so this is fragile.
- **For the size of the move the periods hardly matter:** every set lies between 0.1114 and 0.1119 of CRPSS.

This is the project's central idea (VISION: a network that replaces the manual search of indicators), tested where data are plentiful, with the same final
model for every set of periods. Which inputs the model gets matters several times more than their periods.

| test | difference | result | quarters up | passes |
|---|---|---|---|---|
| L1 | `learned` - `textbook`, AUC, at least +0.002 | +0.0011 [-0.0000, +0.0021] | 17 of 26 | **no** |
| L2 | `learned` - `search`, AUC, above 0 | -0.0011 [-0.0025, +0.0003] | 10 of 26 | **no** |
| L3 | `learned` - `textbook`, CRPSS at 15 minutes, at least +0.002 | +0.0002 [+0.0000, +0.0004] | 18 of 26 | **no** |
| L4 | `learned` - `search`, CRPSS, above 0 | +0.0002 [-0.0000, +0.0004] | 16 of 26 | **no** |

SPEC and code: commit 6f122e3e, 04:07. `report.py` was first committed in 3c2079da (05:36), after 12 quarters had been written; it implements the SPEC's
rules unchanged. A note of 05:17 replaced the solver of the size regression (same loss to 13 digits; commit 3c2079da)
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

- **For direction the textbook periods are weak:** 55% of the random sets have a lower validation loss, and one random draw scores +0.0011 [-0.0006,
  +0.0028] over all quarters, +0.0033 [+0.0010, +0.0055] since 2022. **For size they are not:** they beat 70% of the random sets, and a random draw scores
  lower (-0.0003 [-0.0006, -0.0001]).
- **The search beats the textbook** by +0.0021 [+0.0005, +0.0038], in 20 of 26 quarters. The break-even correlation is only 0.03, and neighbouring
  quarters share three quarters of their training year, so this is fragile.
- **The gradient moves the periods** by 1.47 octaves in the median (a factor of 2.8), less than the search's choice (1.98). From a random start it adds
  +0.0007 [-0.0005, +0.0018].
- **The searched sets are longer because the search box is:** their medians reach 811 minutes (RSI), 679 (distance to an average) and 486 (volume flow);
  the learned ones stop at 251, 126 and 237. Among the 200 random sets longer periods do not go with a lower validation loss (median rank correlation
  +0.04 and -0.01, measured by the independent check).
- **The periods are not a discovery one can read off.** The learned ones differ by 0.68 octaves from one quarter to the next, the searched ones by 1.79:
  many different sets do equally well.

## Limits

- 21 periods for direction, 11 for size, a linear final model. Learned products of indicators were studied in `seriesnet_s1` and `policynet_s1`; on the
  real market neither shows a gain from learned periods.
- One gradient setting (from `seriesnet_s1`), one random start per quarter.
- AUC differences of 0.001 to 0.002 have no trading value by themselves.

## What follows for the project

- **Do not expect a gain from one short gradient run on a linear model.** Whether the gradient matches a search at an equal budget is the question of
  [learned_fair_s1](../learned_fair_s1/SPEC.md).
- **Report a random search with the same final model beside every claim about learned indicators.** 200 random sets cost 6 minutes of CPU a block.
- **A better use of the gradient:** several random starts, the best by training loss, then a refit on fresh data ([freshness_s1](../freshness_s1/REPORT.md)).

## Corrections (after an independent check, 07:45)

The check reproduced every number. It softened the first sentence (one short run, one kind of model), limited "the textbook is weak" to direction, withdrew
"what the better sets have in common is long memory", marked the lead of the search since 2022 as fragile, and corrected the date of `report.py`.
