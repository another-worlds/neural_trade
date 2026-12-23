# SPEC: auc_fair_s1, the AUC inside one block flatters whoever bets on a reversal; which claims of the night survive a fair one?

A check of the measure, stage 1 (CPU, about 10 minutes). The commit that adds this file and `run.py` is the registration; no real block has been scored with the new measure.

## Why

`forward_v1` was tried on forty invented markets without any signal (real sizes of the minutes, a coin for every direction). The formula should have an AUC of 0.5 there. It had 0.5021 (standard error 0.0007).

The reason is the measure, not the formula. An AUC compares every minute before a rise with every minute before a fall. If the two minutes lie close together, the past of the later one contains the future of the earlier one. A score that calls a rise after a fall is then right about such a pair on any market.
The further the score looks back, the more pairs are of this kind: about 2 (look-back + horizon) out of 14,851. In regressions the same thing is known as the bias of Kendall and Stambaugh. A score that follows the trend loses by it as much as the other one wins.

**Every AUC of the night, and every AUC of the project, is one inside a block.** For scores that look back equally far the bias cancels in the difference. Where one side looks back an hour and the other a day it does not.

## The fair measure

The block is cut into ten equal parts. A rise in one part is compared only with the falls that have at least two whole parts between them and it: 2,971 minutes, two days, or more. That leaves 56% of the pairs. Everything else stays: moves beyond 5 bps, the mean of 10, 15 and 20 minutes, today's move and the move from one minute later.

**Tested before this commit:** against a count of all pairs by hand (equal), and on 1,280 blocks without a signal (`out/coin.json`): a price change of 5 to 1,440 minutes read against its direction has 0.5002 to 0.5096 by the old measure and 0.4994 to 0.5002 by the fair one, all within 1.2 standard errors of 0.5.

## The claims, each by its old rule and level, both moves

| | claim | from | old value |
|---|---|---|---|
| **C1** | averages over the whole past - the same averages cut at 60 minutes | `memory_s1` H1 | +0.0024 [+0.0011, +0.0040] since 2021; +0.0040 on Binance |
| **C2** | periods up to a day - today's eight price changes | `memory_s1`, exploratory | +0.0043 [+0.0017, +0.0071] since 2021 |
| **C3** | the direction formula - RSI 30 (it looks back up to a day, the RSI an hour or two) | `length_s1` | +0.0073 since 2021, +0.0081 on Binance |
| **C4** | the formula - the network (60 minutes) | `length_s1`, `formula_net_s1` | +0.0180 on Binance, +0.0187 on 15 blocks of 2021 to 2025 |
| **C5** | RSI 30 - the network | `one_indicator_s1`, `formula_net_s1` | +0.0099, +0.0119 |
| **C6** | the formula calls two to four hours ahead as well as a quarter of an hour (levels, no interval) | `horizon_s1` | 0.5463, 0.5462 against 0.5445 |

**A claim stands** when its interval with the fair measure lies above zero on both moves; it falls when it held before and does not now. For C6 the months of 30 days are cut the same way, with one whole part (three days) between two minutes that are compared, because the horizon itself is up to a day.

## Expected

- C3, C4 and C5 stand, smaller by 0.001 to 0.002. The network's own level hardly changes.
- C1 and C2 lose 0.001 to 0.004. Either may fall.
- C6: the levels at four hours fall by 0.003 to 0.005, those at a day by more than 0.01.

## What it would mean

- **C1 or C2 falls:** the sentence "for a linear reader the 60-minute window costs 0.002 to 0.004 AUC" (STATUS, R6) has to go, and NT-520's advice to try periods up to a day loses its reason.
- **C3 to C5 stand:** the direction formula stays the lead that it was. `forward_v1` gets the fair measure in any case, before any new minute is loaded.
- **For the project:** the scorer should compute the fair AUC beside the old one wherever inputs reach back further than an hour; this is a small backlog item.
