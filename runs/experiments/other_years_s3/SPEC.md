# SPEC: other_years_s3, does a simple formula predict the size of moves better than the network in other years too? (NT-438, criterion 6; funnel stage 3)

Written 2026-12-23, 13:57, before any cell of this study ran. The scoring code (`report.py`) is committed with it. Corrected while the pilot cell was training, before any score was read: the last section lists what changed.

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
- No scored block touches days that an earlier network study of the project scored on this file (2023-01-13 to 03-05, 2023-12-08 to 2024-03-02, 2025-06-25 on). Two folds use some of them before their scored block: b182 trains and
  validates from 2023-02-08 to 03-31, b214 trains, validates and calibrates from 2024-01-04 to 03-15.
- A minute without a trade record is a flat bar with no volume, as in every Bitstamp study of the night (420 such minutes in all 15 files).

**What has been seen on these days:** HAR and two logistics were scored on them this night among 261 blocks (`har_plus_s1`, `freshness_s1`). The project's default network was not scored here. Another network of the night was:
`deep_history_s1` scored its forecasts of size on these years, every fifth minute, and beat a linear layer of HAR's kind by +0.0012. Nothing about HAR's form was chosen from these days: it is the project's formula of NT-309, to
the letter. The idea that HAR beats the head comes from Binance and from the 2023 blocks that are left out here.

## One training, three variances

One cell per block: the shipped default network in its shipped, fast mode (`DETERMINISTIC_GRU: false`; why not the reproducible one: "Cost"), batch 1024, at most 14 epochs, as in `funnel_night_v1`. From the same trained network:

| | variance served |
|---|---|
| `none` | the head's own (today's default) |
| `scale` | the head's, times one factor per horizon fitted by CRPS on the calibration block |
| `har` | HAR, fitted on the calibration block, with its own factor |

Score: CRPSS, one minus the CRPS over that of a Gaussian with the training block's constant mean and spread, as in all earlier numbers. All three readouts are centred on zero, and the factor is fitted the same way, so the score sees the variance alone. The project serves the head around the network's own forecast of the move and fits the factor there; that reading stands beside, without a rule. (Made explicit at 14:02, before any cell.) On 14 Binance blocks the two readings differ by at most 0.0005 per block. This branch does not hold the setting `VARIANCE_CALIBRATION`
itself: `report.py` applies the same fit to the stored predictions.

## Rules

Paired by block, t interval over 15 blocks. Two hypotheses, so each interval has 97.5% (stricter than Holm). Stage 3: confirmed only when the **lower bound reaches the minimum effect** (OPERATING_MODEL).

| | difference at 15 minutes | confirmed when the lower bound is at least | on Binance, 23 blocks |
|---|---|---|---|
| V1 | `har` - `none` | +0.005 | +0.0152 [+0.0107, +0.0196] |
| V2 | `har` - `scale` | +0.002 | +0.0073 [+0.0054, +0.0092] |
| guard-rail for both | `har` - `none` at 10 and at 20 minutes: lower bound of the 95% interval above -0.002 | | |

- All 15 cells are needed. With fewer the study is reported without a verdict. A cell that the preflight or the monitor stops is not replaced by another block.
- **Power**, with Binance's mean and spread: V1 0.90, V2 0.98; at three quarters of the effect 0.49 and 0.70; at half of it 0.09 and 0.18. "Not confirmed" will therefore not mean "refuted". That spread is one of a single year. If it is one and a half times as large across the years, as `fold_corr_s1` makes likely, V1 has 0.54 and V2 0.72 at the full effect.

**D1, direction:** training adds nothing: the network's AUC (moves beyond 5 bps, mean of three horizons) minus that of the logistic on 8 returns that it starts from. "Equal" when the 95% intervals of both lie within ±0.004: for today's move and for the later move, because today's carries the jump of the last trade's price (`bounce_audit_s1`).
On Binance, one seed per block as here: +0.0006 [-0.0017, +0.0030] on 14 blocks. If it holds here too, inputs for the direction can be screened with logistics on the CPU first. The chance to show it for one move, if the true
difference is 0: 0.88 at Binance's spread for one seed (0.0041), 0.78 at 0.0045.

**Beside, no rule:** `scale` - `none`; both forecasts centred on the network's own forecast of the move, as they would be served; how often the central 90 and 99% hold; the direction on today's and on the later move, against
19 indicators; growth of the default strategy at cost 0, its gross gain per round trip, buy and hold; every block.

## What the result would mean

- **V1 confirmed:** the evidence that criterion 6 of NT-438 asks for, from other years and another exchange. Whether the default changes is the lead's decision; the five closed Binance blocks stay untouched.
- **V1 confirmed, V2 not:** the factor alone may be enough.
- **V1 not confirmed:** HAR's lead may belong to the Binance year. Then the default stays, and question B (Binance minutes of 2017 to 2025) decides.
- Not claimed in any case: a better direction, or money. In the default strategy the forecast of the variance sets only the stop.

## Cost

**The pilot decided the mode (14:20, before any score was read).** Registered was the reproducible mode of D-082, with b182 alone as its pilot and the rule that a note follows if it takes more than 12 minutes. It took 14.4 minutes:
1.28 s per training step, against 0.74 to 0.93 s for the last eight cells in the fast mode, about 55% more. The machine was not quiet in either case. Fifteen such cells would need about 215 GPU minutes; the project allows about three hours
for one study. D-082 names this case itself: above +50% the rule is looked at again before the study runs.

**All 15 cells train in the fast mode, b182 again among them.** D-082 wants the reproducible mode so that the noise between two trainings does not enter a paired difference. Here every difference is taken inside one training:
the three variances come from the same network, and D1 compares it with formulas that have no randomness. So the rules, the 15 blocks with one seed each (D-070) and the power stay as they were. What is lost: a cell trained
again will not repeat bit for bit; the stored predictions are the evidence. Fewer blocks in the reproducible mode would have broken D-070, more hours the project's limit.

15 cells of about 8.5 minutes, together about 130 GPU minutes, with the pilot about 145. Cap 180 for everything the study runs, starts that the memory guard stops included. The pilot is no cell of the study
(`cell_specs/pilot_b182.yaml`); its numbers will stand beside those of b182, without a rule. The order of the cells mixes the years.

## Before any score

`python report.py selftest` runs the same code on a stored Binance cell: it reproduces the stored scores of the head, of the scaled head and of HAR (largest difference 7.5e-07), the AUC of both logistics, and the engine's own numbers for
HAR and for the head (`out/selftest.txt`). `python plan.py verify` lets the project's own code place all 15 folds: every one trains, tunes, calibrates and scores on the planned minutes (`out/verify.txt`). `python report.py check` prints
differences from the plan and from the engine, no score.

## Corrections before any score (14:15, after an independent check of this SPEC and of `report.py`)

No cell had finished and no score had been read. Rules V1, V2 and the guard-rail are untouched. What changed:

- D1 became stricter: both moves instead of today's alone.
- `report.py` now compares every setting of a cell with the plan and with the first cell, the code it was trained from, and its first training minute; and it says so when the engine's own HAR is missing, instead of passing it over. Tried on
  the pilot's settings and on wrongly set copies: each one was seen.
- D1's Binance number was that of three averaged seeds on five of the blocks (-0.0006 [-0.0022, +0.0010]); this study trains one. With it the chance of D1 was restated.
- Three statements were too wide: which days are left out, that no network had been scored on them, and that the power holds for other years.
- The cap counts all runs, as OPERATING_MODEL has it.
- The mode of training, after the pilot ("Cost"). The report's own checks on the pilot: its minutes are the planned ones, and the engine's own HAR agrees to 1.1e-08.
