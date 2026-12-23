# REPORT: direction_formula_s1, the direction formula as a module, and is its probability worth more than the network's?

Rules: `SPEC.md` (b3c62efa, before any number). Stage 1, CPU. `direction_formula.py` needs numpy and pandas only; `run.py` makes `scale.json` and `out/blocks.json` (3 minutes), `run.py report` makes `out/report.{json,txt}`, `parity.py` explains the failed control (40 s). Checked independently at 17:29 (`qa-deep`, the thirteenth check): the 43 inputs rebuilt in plain Python, no look-ahead, the reason of the failed control and F2 on all 23 blocks reproduced with own code; one sentence corrected (last section).

**Answer.** The formula is now one file that a lead can take over. **Its first control failed as it was written; the reason is found and harmless.** Its probability is honest on Bitstamp since 2021, and on the 23 Binance blocks it is worth more than the network's on 22 of 23. The network's own calibrated P(up) is there not shown to beat 50%; its ranking of the minutes is above chance (AUC 0.530).

## The control F0 failed

F0 asked that the new build give the AUC of `length_s1` on all 254 blocks, by block within 0.003 and on average within 0.0005. It gave up to 0.0212 more (+0.0006 on average). Nothing below was read until the reason was known.

**The reason: the two builds let old minutes fade differently.** `length_s1` let the memory fade once per ten-day block, and minutes that entered with a block entered with full weight. So everything from 2017 to the end of 2018, which enters with the first block, counted alike. The module weighs every minute by its own age, as the SPEC had said it would.
`parity.py` runs the module with the old way of fading:

| AUC, difference to `length_s1` | with the old fading | with each minute's own age |
|---|---|---|
| all 254 blocks | at most 0.00006 | +0.0006 on average, at most 0.0212 |
| Bitstamp, blocks 30 to 100 (2019 and 2020) | at most 0.00005 | +0.0018, at most 0.0212 (the first block) |
| Bitstamp since 2021 | at most 0.00006 | +0.0002, at most 0.0027 |
| 23 Binance blocks | at most 0.00002 | -0.0000, at most 0.0008 |

So the inputs, the training and the scores are those of `length_s1`; only the weights of old minutes differ, and where the study's conclusions rest (since 2021, and Binance) the difference is far below them. The control's limits had been set from three blocks of later years, where the two ways are nearly the same. The module's way is the one to use.

## The rules

| | measured | |
|---|---|---|
| **F1** the probability is honest since 2021: slope of the outcome on the promised log-odds, inside [0.8, 1.25] | 0.96 [0.89, 1.06], 0.96 [0.88, 1.07], 0.96 [0.87, 1.08] at 10, 15 and 20 minutes | **holds** |
| **F2** it is worth more than the network's on Binance: cross-entropy, thousandths of a nat | +2.67 [+1.53, +3.81], 22 of 23 blocks | **holds** |

Beside them, thousandths of a nat below a coin's cross-entropy, moves beyond 5 bps, mean of three horizons:

| | Bitstamp since 2021, 160 blocks | 23 Binance blocks |
|---|---|---|
| the formula | +4.06 [+3.28, +5.00], above zero on 145 | +2.88 [+2.29, +3.46], on 23 |
| RSI 30, one slope from the year before | +2.74 [+2.15, +3.46], on 144 | +2.21 [+1.64, +2.77], on 22 |
| the network, as served | not trained there | +0.21 [-0.97, +1.39], on 17 |
| the network before its calibration | | +0.19 [-0.87, +1.26], on 15 |
| formula - RSI 30 | +1.31 [+0.98, +1.72], on 128 | +0.67 [+0.28, +1.06], on 18 |

## What it says

- **The network's probability is worth little on most blocks (median +1.0) and is badly wrong on a few.** On block A-3 it costs 10.2 thousandths. Without that block F2 is still +2.23 [+1.52, +2.93], and the network alone +0.68 [-0.01, +1.37].
- **Most of its deficit, about 2.5 thousandths, is ranking; a small part is a constant** (`constant.py`, first training of each block, made after the rules). As served it is worth +0.41 [-0.76, +1.59]. Taking out its mean log-odds gives +0.81 [+0.01, +1.61] with the mean of the block itself, which nobody knows in advance, and +0.66 [-0.24, +1.56] with the mean of the
  calibration block: not shown. Making it half as bold after that does not raise the mean (+0.74), it only narrows the spread between blocks. The formula has +2.88. A temperature, the project's calibration, cannot remove a constant: on A-3 the served P(up) averaged 0.476 while 52.7% of the moves were up (which could not have been known in advance either).
- **"Honest" is an average.** By year the slope runs from 0.77 to 0.86 in 2021 and 2025 (too bold) to 1.15 in 2022 (too timid). **On the 23 Binance blocks the formula is much too timid:** slopes of 1.68, 1.80 and 1.87. Its scale comes from the last year of Bitstamp (2024-07 to 2025-07), when its calls were nearly the weakest of all years (AUC 0.536, against
  0.552 since 2021), and on Binance they were better again (0.548). So the ranking survives a change of year and exchange, the scale does not. No Binance minute was allowed to set a scale here.
- **The size of the thing:** 2.9 thousandths of a nat are what a call of 54 to 46 is worth, if every call were of that strength.

## What follows

- **NT-520:** the module can stand in the place of the direction part's start: `inputs`, `learn`, `calibrate`, `up`. The scale belongs on the calibration block of the exchange that is traded, where the project fits the network's temperature. That was not tried here; a test needs new days (question B).
- **The served P(up) of today's network** (`direction_prob_calibrated`) is not shown to be worth more than 50% on the 23 blocks. The default strategy uses only its quantiles, so there the ranking counts and not the scale; whatever reads it as a probability is misled. A line in the evaluation report, "cross-entropy against a coin", would show this at once.

## Limits

- The 23 blocks have been scored many times today, and the formula's form was chosen on Bitstamp days that end before them (`length_s1`). F2 is no new evidence that it ranks better.
- Minutes of the five closed Binance blocks are in the training history of blocks that come after them, as days of them are in the calibration blocks of the project's own cells; nothing on them was scored. They do not matter: trained without a single one of them the formula has 0.5485 on the 23 blocks instead of 0.5484, by block at most 0.005 apart (`closed.py`).
- On Bitstamp the slope for a block uses the answers of the last minutes before it, which become known up to 19 minutes into the block: 20 of about 535,000 rows.
- F1's interval draws runs of twelve blocks with replacement; it speaks for the average since 2021, not for a year.

## Corrected after the check

The first version said that a part of the network's deficit is "a wrong constant and too much boldness". The step that takes out only the constant was left out (+0.81), and next to it the boldness costs nothing on average. The sentence above replaces it.
