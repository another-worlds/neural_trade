# delay_s1: is the direction signal still there when a trade can start? (2026-12-23)

Stage 1, CPU, one minute. SPEC and scripts were committed (0037246a, 12:21) before any score. `python report.py` (its output: `out/report.txt`); `extra.py` was written after the tests were
read. With today's start the script gives back the stored scores (SPEC, "Result of that check").

## Answer

1. **On Binance the direction numbers are honest.** From the next open the default network keeps 100% of its skill, one minute later 95% [93%, 98%], five minutes later 77% [67%, 86%]. K1 and K2
   hold. K1 could not have failed: the next open there is the last price to a tick (0.003 bps apart on average). K2 is the test, and it says that a strategy has minutes, not milliseconds, to act.
2. **On old Bitstamp minutes more than a third of the skill was never there to take.** In 2018 to 2020 only 62% [54%, 68%] is left from the next open. The rest is the jump from the last
   trade of a minute to the first trade of the next one: the indicators see it coming, and the AUC counts it, though a signal that reads the last price cannot also be filled at it. **What the jump
   is, is inferred, not shown:** it goes against the last minute and stops growing at about 3 bps, half the spread that the lag-1 correlation implies, so it is most likely the bounce between bid
   and ask. The file has no quotes, and a true reversal within seconds is not excluded. The first minute of waiting costs 35% [28%, 43%] of the skill more than the second. K3 holds. Since 2021 the
   first minute costs no more than the second.
3. **So the market did not become as much harder as it looked.** Today's metric falls from 0.59 (2019) to 0.52 (2025); from the next open it falls from 0.55 to 0.52.
4. **Trained without that jump, the linear model does a little better on Binance.** With the move counted from one minute later on eight Bitstamp years it scores +0.0023 AUC [+0.0011, +0.0035]
   more on 23 Binance blocks (16 of 23) than the same model on today's move. K4 holds, just over the +0.002 it asked for. Each side is one fit, so this is about these two models, and only up to a
   common correlation of about 0.1 between the blocks.

## Tests

| | statement | result | |
|---|---|---|---|
| K1 | the default network keeps at least 0.8 of its skill from the next open, lower bound 0.5 | 1.00 [1.00, 1.00] | **holds** |
| K2 | the same one minute later | 0.95 [0.93, 0.98] | **holds** |
| K3 | Bitstamp 2018 to 2020: the first minute costs more than the second, by at least a tenth of the skill | 0.35 [0.28, 0.43] | **holds** |
| K4 | the linear model of eight years, trained on the later move, minus the same on today's, on Binance | +0.0023 [+0.0011, +0.0035], 16 of 23 | **holds** |

## Where the move starts: AUC

| | close (today) | next open | +1 min | +2 | +5 |
|---|---|---|---|---|---|
| **Binance, 23 blocks:** default network | 0.5304 | 0.5304 | 0.5290 | 0.5273 | 0.5234 |
| 19 indicators, refitted up to the block | 0.5401 | 0.5401 | 0.5381 | 0.5364 | 0.5333 |
| linear, eight Bitstamp years, today's move | 0.5394 | 0.5394 | 0.5382 | 0.5359 | 0.5318 |
| linear, eight Bitstamp years, **later move** | **0.5417** | 0.5417 | 0.5402 | 0.5382 | 0.5343 |
| **Bitstamp 2018 to 2020,** 36 months: price indicators | 0.5876 | 0.5540 | 0.5548 | 0.5526 | 0.5450 |
| the same, trained on the later move | 0.5837 | 0.5602 | 0.5595 | 0.5570 | 0.5504 |
| trailing returns (what the default network's skip reads) | 0.5819 | 0.5494 | 0.5483 | 0.5461 | 0.5378 |
| **Bitstamp 2021 to 2025,** 55 months: price indicators | 0.5422 | 0.5362 | 0.5397 | 0.5377 | 0.5317 |

| Bitstamp, price indicators | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| today's metric | 0.584 | 0.595 | 0.584 | 0.548 | 0.551 | 0.549 | 0.532 | 0.523 |
| from the next open | 0.554 | 0.554 | 0.555 | 0.543 | 0.544 | 0.542 | 0.526 | 0.521 |
| one minute later | 0.553 | 0.555 | 0.557 | 0.546 | 0.545 | 0.547 | 0.530 | 0.525 |
| jump from the last price to the next open, mean, bps (Binance: 0.003) | 3.5 | 3.7 | 3.6 | 3.2 | 2.7 | 1.5 | 1.8 | 1.2 |
| lag-1 correlation of one-minute returns | -0.09 | -0.11 | -0.11 | -0.01 | -0.02 | +0.01 | -0.01 | 0.00 |

- **The jump in basis points:** of what the most confident 5% of calls "earned" in 2018 to 2020 in half an hour (5.2 bps), 1.9 came in the jump to the next open. The spread that the lag-1
  correlation implies was 6.5 to 8 bps in those years and is 0 to 2.4 since, which this estimate cannot tell from zero.
- **The jump goes against the last minute, up to a cap** (the independent check, 1.5 million minutes of 2018 to 2020 with trades on both sides): +0.4, +1.2, +2.1, +2.7 and +3.2 bps after a last
  minute of -1 to -4, -4 to -8, -8 to -15, -15 to -30 and below -30 bps, and the mirror image after rises. After that first
  trade the loss stops: one minute later the skill is what it is from the next open (0.5548 and 0.5540).
- **Missing minutes do not make the loss** (the same check): in the 2 to 4% of the minutes without a next trade the next open is the last price, and the skill is the same from both starts.
- **The filter does not make the loss** (`same_minutes.py`, written after the results). Every start keeps its own moves beyond 5 bps, so the minutes differ a little. Without any filter, on the same
  minutes, 62% is left as well (0.5727 and 0.5448). On the minutes whose move is beyond 5 bps from both starts 95% is left. The loss therefore sits in moves so small that a jump of 3 to 4 bps
  decides their sign, or whether they count at all. That last choice drops, by the outcome, the very minutes in which the jump mattered, so it is no estimate of the skill.
- **On Binance the edge comes slowly:** nothing in the jump, 0.2 bps in the first minute, 0.7 in the next fourteen, for the network's most confident 5%. The linear model of eight years earns
  0.2, 0.8, 1.0 and 1.2 bps in the first minute, minutes 2 to 5, 6 to 15 and 16 to 30: 3.2 bps in half an hour, and a round trip costs 20.

## The best simple model of the night for direction (written after the tests were read)

`extra.py`, today's metric:

| linear, eight years, later move, against | all 23 blocks | the 14 that earlier studies chose on | the 9 newer ones |
|---|---|---|---|
| the default network | +0.0113 [+0.0060, +0.0167], 18 of 23 | +0.0151 [+0.0099, +0.0206] | +0.0055 [-0.0040, +0.0155] |
| the 19 indicators refitted up to the block | +0.0016 [-0.0011, +0.0043] | +0.0004 [-0.0031, +0.0040] | +0.0034 [-0.0005, +0.0073] |
| the same on today's move | +0.0023 [+0.0011, +0.0035] | +0.0029 [+0.0012, +0.0046] | +0.0014 [0.0000, +0.0026] |

One line of 19 weights per horizon, never trained on a Binance minute, has the best AUC of the night on these blocks. On the nine blocks where nothing was chosen its lead over the default network is
not shown, as in `unseen_days_s2`.

## What it means for the project

- **The scorer may stay as it is on Binance data.** No AUC of the project there needs a correction.
- **Direction numbers on the long Bitstamp file need one.** Until 2020 they are too high by 0.03 to 0.04 of AUC. This concerns every run on that file whose scored days lie there (NT-308).
- **Training on old minutes should use the move from one minute later.** For the deep networks of the night, which read the raw last minute, `later_move_s2` measures it.
- **A candidate for the direction part:** the linear model of eight years, as the start of the default network's direction skip (NT-450).
- `long_linear_s1` asked whether the AUC of 2018 to 2020 is partly the bounce: a little more than a third of its skill is the jump to the next trade, most likely that bounce.

## Limits

- K4: both models are one fit each, shared by the 23 blocks, so the interval covers these two models only; it holds up to a common correlation of about 0.1 between the blocks. The blocks have been
  scored many times tonight.
- The next open stands for a fill. On Bitstamp it is the first trade of the next minute, itself on one side of a spread that the file does not show, and 2 to 4% of the minutes have no trade at all
  and carry the old price.
- The deep networks in `out/report.txt` are, on the 14 older blocks, the first ones of `deep_history_s1`, with its old stop rule. `later_move_s2` has the right ones.
- "Honest" is about where the move starts. It does not make the skill larger, and costs are not in an AUC.

## Independent check

`qa-deep`, sixth round of the night, 12:41 to 12:46, on commit 1fb7c5cb. The starts, the training days and K1 to K4 were checked in the code, the tests were not fitted again. A signal without any
model, the reversal of the last minute, scored with the checker's own AUC on raw closes and opens, shows the same picture: from the next open it keeps 36, 29 and 23% of its skill in 2018, 2019
and 2020, 46% in 2022, 70% in 2024 and 100% on Binance. The check found the words too strong, and they are corrected above: the jump had been called a bounce between bid and ask as a fact, the
model without it was said to "travel better", and K1 was not marked as a test that could not fail.
