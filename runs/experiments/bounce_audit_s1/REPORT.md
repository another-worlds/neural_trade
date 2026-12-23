# bounce_audit_s1: do the night's findings about direction on Bitstamp stand without the jump of the last price? (2026-12-23)

Stage 1, CPU, 4 minutes. **Checked independently at 13:08** (`qa-deep`: every number reproduced from the stored scores, no refit of its own; the words about A2 corrected, see the end). SPEC and scripts were committed (dfb6d14c, 12:44) before any score. `python report.py` (its output: `out/report.txt`). "Without the jump": the move is counted from
close[t+1], one minute after the last price that the model has read (`delay_s1`).

## Answer

**Two of the three findings stand, one is no longer shown** ("falls" in the table is the SPEC's word for an interval that holds zero).

| | finding | today's metric | without the jump | left | verdict |
|---|---|---|---|---|---|
| A1 | fresh training days: `refit` - `layout` (`freshness_s1`, F1), 261 blocks | +0.0055 [+0.0042, +0.0070] | +0.0054 [+0.0042, +0.0068], up in 197 | 99% | **stands** |
| A2 | learned periods against the textbook: `multi` - `textbook` (`learned_fair_s1`, P2), 26 quarters | +0.0024 [+0.0005, +0.0042] | +0.0013 [-0.0006, +0.0033], up in 16 | 57% | **falls** |
| A3 | longer training: new - old stop rule (`deep_history_s1`, S3), 67 months | +0.0043 [+0.0027, +0.0061] | +0.0036 [+0.0021, +0.0053], up in 55 | 85% | **stands** |

1. **My hypothesis for F1 was wrong.** The gain from fresh days is not the jump: it is there in every one of the eight years (+0.0032 to +0.0069), and it lost nothing, +0.0001 [-0.0003, +0.0005]. Why the Binance year does not show it stays open.
2. **The gain of learned periods over the textbook ones is no longer shown.** What it lost, +0.0010 [+0.0001, +0.0019], it lost in 2019 and 2020 (from +0.0015 to
   -0.0012); likely the periods had been chosen there to forecast the jump as well, but that rests on eight quarters. Since 2021 it is what it was, +0.0025 [-0.0000, +0.0050] against +0.0027. The search and the gradient are still equal (+0.0001 [-0.0009, +0.0011]).
3. **Most of what depth added on Bitstamp was the jump** (no rule, `S1` had failed before). Deep network minus linear model, 2020 to 2025-07: +0.0047 [+0.0022, +0.0074] on today's move,
   +0.0017 [-0.0003, +0.0037] on the later one; in 2020 alone +0.0147 and +0.0049. The loss itself is shown, +0.0030 [+0.0016, +0.0046]. With the old stop rule +0.0026 and +0.0007 [-0.0010, +0.0025]. The networks were trained on today's move here;
   trained on the later one they are level with the linear model on Binance (`later_move_s2`, L2).

## Levels (AUC)

| `freshness_s1`, training days that end before the block by | 80 minutes | 10 days | 21 | 41.8 | 90 | 180 | 365 | `refit`, 71.8 days without age |
|---|---|---|---|---|---|---|---|---|
| trained and scored on today's move | 0.5614 | 0.5601 | 0.5592 | 0.5578 | 0.5553 | 0.5526 | 0.5525 | 0.5632 |
| on the later move | 0.5486 | 0.5473 | 0.5465 | 0.5453 | 0.5435 | 0.5408 | 0.5396 | 0.5507 |

The curve of age keeps its shape. All levels are about 0.012 lower.

| `learned_fair_s1` | textbook | search | search, by training loss | gradient (`multi`) | gradient, by training loss |
|---|---|---|---|---|---|
| today's move | 0.5550 | 0.5571 | 0.5573 | 0.5573 | 0.5582 |
| the later move | 0.5457 | 0.5469 | 0.5474 | 0.5470 | 0.5475 |

Of the sets without a rule, only the search by training loss stays above the textbook: +0.0017 [+0.0002, +0.0032].

| `deep_history_s1` | linear, old stop | linear, new | deep, old | deep, new |
|---|---|---|---|---|
| today's move | 0.5428 | 0.5455 | 0.5459 | 0.5502 |
| the later move (models trained on today's) | 0.5357 | 0.5389 | 0.5369 | 0.5406 |

## What it changes

- **`learned_fair_s1`:** the sentence "both beat the textbook periods by a little" holds for today's metric only. D-092 cites it: its rule (a random search with the same number of fits beside every
  claim) rests on P1, which stands; its "+0.002 above the textbook" does not.
- **`deep_history_s1`:** "a little better than a linear layer" is not shown on the later move.
- **`freshness_s1`:** nothing, except that one possible explanation is out.
- **A search of the periods on the later move** would be a new study. Since 2021, where the jump is small, the gain is where it was, so the question is open and small.

## Deviations and limits

- **The check asked for equal scores to 1e-9.** 7 of 6,264 scores of the `fresh` part differ, by at most 4.2e-8: one pair of minutes in 24 million stands in the other order after rounding. The
  other two parts agree exactly.
- In A2 the periods are those chosen on today's move; only the final model was fitted again. In A3 nothing was trained again.
- The same history has been scored many times this night. The audit can take findings away; it confirms none.
- The intervals are those of the studies: runs of six blocks (A1), quarters (A2), runs of three months (A3). A2 with whole years as the unit: +0.0013 [-0.0017, +0.0043].

## Corrections after the independent check (13:08)

- "One falls" and "almost half of it was the jump" said more than the numbers about A2. The gain is no longer shown; the loss is barely shown and sits in eight quarters. `losses.py` (written after the
  check) gives every loss with its interval, apart for the years to 2020 and since 2021 (`out/losses.txt`).
- Not checked by the second pair of eyes: a refit of A1 and A2, and the forecasts of the deep networks themselves.
