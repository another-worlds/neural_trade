# SPEC: other_years_s3, does a simple formula predict the size of moves better than the network in other years too? (NT-438, criterion 6; funnel stage 3)

Written 2026-12-23, 13:57, before any cell of this study ran. The scoring code (`report.py`) is committed with it.

## Question

On 23 Binance blocks of one year (2025-10 to 2026-09) a plain regression on past variance (HAR) predicts the size of the next move better than the variance head of today's default network, on every block. The setting that puts
it in the head's place exists since tonight (`VARIANCE_CALIBRATION: har`, NT-438), off by default. **Does this hold in other years?** `fold_corr_s1` says why one year is not enough: effects change over the years, and an
interval over neighbouring blocks does not cover that.

Beside it, three things nobody has measured for today's network outside that year: does training add anything to the direction, what is the direction worth, and what does the default strategy earn.

## Data and blocks

Bitstamp BTC/USD minutes, 2021 to 2025-07 (NT-308: the long file is not Binance). 15 blocks of 14,851 minutes, as evenly spread over 4.4 years as the grid of the 261 blocks of `freshness_s1` allows (`plan.py`, `folds.json`):

| block | trained from | scored from | | block | trained from | scored from | | block | trained from | scored from |
|---|---|---|---|---|---|---|---|---|---|---|
| b108 | 2021-01-05 | 2021-03-18 | | b161 | 2022-07-06 | 2022-09-16 | | b214 | 2024-01-04 | 2024-03-16 |
| b119 | 2021-04-29 | 2021-07-10 | | b171 | 2022-10-17 | 2022-12-28 | | b225 | 2024-04-26 | 2024-07-07 |
| b129 | 2021-08-10 | 2021-10-21 | | b182 | 2023-02-08 | 2023-04-21 | | b236 | 2024-08-18 | 2024-10-28 |
| b140 | 2021-12-02 | 2022-02-11 | | b193 | 2023-06-01 | 2023-08-12 | | b246 | 2024-11-29 | 2025-02-09 |
| b151 | 2022-03-25 | 2022-06-05 | | b203 | 2023-09-12 | 2023-11-23 | | b257 | 2025-03-22 | 2025-06-02 |

- The layout is the project's: 43,200 minutes of training, 30,000 of validation, 30,000 of calibration, 14,851 scored, the usual gaps.
- **Nothing is shared** (D-090): no minute belongs to two folds in any role (the nearest two are 30,143 minutes apart), and every fold has its own seed (0 to 14). The label "fragile" therefore compares with 0; the break-even
  correlation is given all the same.
- Days that an earlier network study of the project scored on this file are left out (2023-01-13 to 03-05, 2023-12-08 to 2024-03-02, 2025-06-25 on).
- A minute without a trade record is a flat bar with no volume, as in every Bitstamp study of the night (420 such minutes in all 15 files).

**What has been seen on these days:** HAR and two logistics were scored on them this night among 261 blocks (`har_plus_s1`, `freshness_s1`). No network's variance was, and nothing about HAR's form was chosen from them: it is the
project's formula of NT-309, to the letter. The idea that HAR beats the head comes from Binance and from the 2023 blocks that are left out here.

## One training, three variances

One cell per block: the shipped default network, `DETERMINISTIC_GRU: true` (D-082), batch 1024, at most 14 epochs, as in `funnel_night_v1`. From the same trained network:

| | variance served |
|---|---|
| `none` | the head's own (today's default) |
| `scale` | the head's, times one factor per horizon fitted by CRPS on the calibration block |
| `har` | HAR, fitted on the calibration block, with its own factor |

Score: CRPSS, one minus the CRPS over that of a Gaussian with the training block's constant mean and spread, as in all earlier numbers. All three readouts are centred on zero, and the factor is fitted the same way, so the score sees the variance alone. The project serves the head around the network's own forecast of the move and fits the factor there; that reading stands beside, without a rule. (Made explicit at 14:02, before any cell.)

## Rules

Paired by block, t interval over 15 blocks. Two hypotheses, so each interval has 97.5% (stricter than Holm). Stage 3: confirmed only when the **lower bound reaches the minimum effect** (OPERATING_MODEL).

| | difference at 15 minutes | confirmed when the lower bound is at least | on Binance, 23 blocks |
|---|---|---|---|
| V1 | `har` - `none` | +0.005 | +0.0152 [+0.0107, +0.0196] |
| V2 | `har` - `scale` | +0.002 | +0.0073 [+0.0054, +0.0092] |
| guard-rail for both | `har` - `none` at 10 and at 20 minutes: lower bound of the 95% interval above -0.002 | | |

- All 15 cells are needed. With fewer the study is reported without a verdict. A cell that the preflight or the monitor stops is not replaced by another block.
- **Power**, with Binance's mean and spread: V1 0.90, V2 0.98; at three quarters of the effect 0.49 and 0.70; at half of it 0.09 and 0.18. "Not confirmed" will therefore not mean "refuted".

**D1, direction:** training adds nothing: the network's AUC (moves beyond 5 bps, mean of three horizons) minus that of the logistic on 8 returns that it starts from. "Equal" when the 95% interval lies within ±0.004. On Binance
-0.0006 [-0.0022, +0.0010] on 14 blocks. If it holds here too, the direction of this network can be studied with logistics on the CPU. The chance to show it, if the true difference is 0: 0.78 with a spread of 0.0045 between blocks, 0.95 with 0.003.

**Beside, no rule:** `scale` - `none`; both forecasts centred on the network's own forecast of the move, as they would be served; how often the central 90 and 99% hold; the direction on today's and on the later move, against
19 indicators; growth of the default strategy at cost 0, its gross gain per round trip, buy and hold; every block.

## What the result would mean

- **V1 confirmed:** the evidence that criterion 6 of NT-438 asks for, from other years and another exchange. Whether the default changes is the lead's decision; the five closed Binance blocks stay untouched.
- **V1 confirmed, V2 not:** the factor alone may be enough.
- **V1 not confirmed:** HAR's lead may belong to the Binance year. Then the default stays, and question B (Binance minutes of 2017 to 2025) decides.
- Not claimed in any case: a better direction, or money. In the default strategy the forecast of the variance sets only the stop.

## Cost

15 cells, about 10.5 minutes each: a cell takes 8 to 8.6 minutes on the fast path now, of which about 5 are training steps, and the reproducible mode costs about a third more per step (NT-312). Together about 160 GPU minutes, cap
180 for the finished cells; starts that the memory guard stops are reported beside. **The first cell (b182) is the pilot of D-082** and runs alone among the last cells of `planted_indicator_v1`: the other 14 enter the queue only after it. If it takes more than 12 minutes, a note
here says what follows, before any score. The order of the cells mixes the years.

## Before any score

`python report.py selftest` runs the same code on a stored Binance cell: it reproduces the stored scores of the head, of the scaled head and of HAR (largest difference 7.5e-07), the AUC of both logistics, and the engine's own numbers for
HAR and for the head (`out/selftest.txt`). `python plan.py verify` lets the project's own code place all 15 folds: every one trains, tunes, calibrates and scores on the planned minutes (`out/verify.txt`). `python report.py check` prints
differences from the plan and from the engine, no score.
