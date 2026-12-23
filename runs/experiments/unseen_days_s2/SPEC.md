# SPEC: unseen_days_s2, the night's best direction model on days no model of the night has seen (stage 2, confirmation)

Written 2026-12-23, 05:50, before any score of this study. A pass is a lead for the project's network (its own stage 3 still needs new data, question B).

## Why

On the 14 Binance blocks that all studies of this night used (sets A and B of funnel_night_v1), exploratory (`deep_history_s1/extra_report.py`):

| model | AUC, moves beyond 5 bps, mean of 10, 15, 20 minutes |
|---|---|
| the project's default network | 0.5307 |
| a logistic on 19 scale-free indicators with long memory, fitted on the block's own 30 days | 0.5433 |
| the same, refitted on all 72 days up to the block | 0.5453 |
| the deep network of deep_history_s1, trained on Bitstamp 2017 to 2025, no tuning | 0.5453 |
| the mean of the last two | 0.5486, +0.0179 [+0.0118, +0.0240] over the default network, 14 of 14 |

Those blocks have now been looked at many times. This study scores the same models, unchanged, on other days.

## Days

The Binance file has more scored days than sets A and B. None of the days below was scored by any model of this night:

- **9 blocks G** (`G-10` to `G-2`): the OOS blocks of acc_recheck_v1's own grid, 2025-12-28 to 2026-09-12, 14,851 minutes each. The project scored its networks
  there in November and December (the choice of the hygiene bundle), so the default network has stored predictions: `monitor_v2_noprobe`, 2 seeds a block.
- **4 blocks E** (`E0` to `E3`): 2025-11-05 13:56 to 2025-12-16 20:00. They lie in training blocks of the first folds, so the default network cannot be scored there.

The five never-scored blocks and the lockbox stay closed: nothing is scored on them. As in the project's own cells, parts of them lie inside the 72
training days or the calibration minutes of some G blocks.

`report.py` was run on three blocks of the old set (`A-10`, `A-5`, `A-2`) before this file was committed: every number equals the stored one (the default
network's AUC and CRPSS with and without the scale, `refit`, the layout, the deep network, their mean).

## Models

| name | what it is |
|---|---|
| `deep` | the odd mixer of deep_history_s1 (`sym`, new stop rule), trained on Bitstamp 2017-01-02 to 2025-05-19, 3 seeds, the mean of their logits; never sees Binance prices |
| `refit` | L2 logistic (0.001) on the 19 indicators, trained on every 2nd minute from 103,437 to 80 minutes before the block (blocks E: from the start of the file) |
| `both` | `deep` over its standard deviation on the 30,000 calibration minutes + `refit` over its standard deviation on its training rows |
| `size` | the size mixer of deep_history_s1 (3 stored networks), one scale per horizon from the calibration minutes |
| `net` | the default network, the mean score of its 2 seeds; for size with the same one scale per horizon |

## Tests (paired by block, t interval)

| | difference | blocks | passes when | expected from the seen blocks |
|---|---|---|---|---|
| U1 | `both` - `net`, AUC | 9 | mean at least +0.010, lower bound above 0 | +0.018, half-width 0.008 |
| U2 | `refit` - `net`, AUC | 9 | mean at least +0.005, lower bound above 0 | +0.015, half-width 0.010 |
| U3 | `both` - `refit`, AUC | 13 | lower bound above 0: the deep network adds to the simple model | +0.003, half-width 0.002 |
| U4 | `size` - `net`, CRPSS at 15 minutes | 9 | mean at least +0.005, lower bound above 0 | +0.008, half-width 0.004 |

**Beside them:** `deep` alone and each of its seeds; the linear model trained on the years; today's skip (8 trailing returns) under the project's layout; every
block; what the most confident 5% and 1% of `both` earn per trade before costs, and the cost per side they can pay (the threshold from the calibration minutes).

**What the blocks share (D-090).** `deep` and `size` are the same 3 networks in every block, so their advantage is a statement about these networks and
three seeds. Neighbouring G blocks share 57% of the 72 training days of `refit`. The report gives the break-even correlations.

**Budget:** about 12 GPU minutes (4 direction trainings, inference of the size networks). Cap 30.
