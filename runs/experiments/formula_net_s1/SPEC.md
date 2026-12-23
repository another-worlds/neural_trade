# SPEC: formula_net_s1, the direction formula against today's network in other years, and does the network know anything that the formula does not?

Funnel stage 1 (CPU, minutes; the GPU cells belong to `other_years_s3`). The commit that adds this file and `run.py` is the registration. When it was made, 10 of the 15 cells of `other_years_s3` had been trained or were training, and no score of any of them had been read.

## Why

On 23 Binance blocks of one year the formula of `length_s1` ranks minutes better than today's network (+0.0180 AUC, 21 of 23), and an RSI of 30 minutes that nobody trained does too (+0.0099, 18 of 23). Two questions stay open for the direction part (NT-520):

1. **Does this hold in other years?** `fold_corr_s1` says that a year of neighbouring blocks speaks for itself only. `other_years_s3` trains today's network on 15 blocks of 2021 to 2025 for another purpose; its forecasts of the direction can be used here for nothing.
2. **Should the formula stand beside the network or in its place?** If the network knows something that the formula does not, the two together are better than the formula alone.

## The measurement

- **The network:** the shipped default, one training per block with its own seed, on the 30 days that the project gives it (`other_years_s3`, fast mode; the pilot is not used). On Binance the stored cells, as in the studies before.
- **The formula:** `direction_formula.py`, trained for every block on all that was known a day before it (`direction_formula_s1`, whose first control failed and is explained there). Its P(up) uses one slope per horizon from the year of Bitstamp blocks before.
- **RSI 30:** read against its direction, untrained.
- AUC of moves beyond 5 bps, mean of 10, 15 and 20 minutes; the project's outcome (from the last price of the minute) decides, the move from one minute later stands beside. Cross-entropy on the same moves in thousandths of a nat below a coin, with the calibrated P(up) that the project serves.
- **Both together:** a logistic regression on the two log-odds (the formula's, the network's), no constant, for each block and horizon fitted on the other blocks of the same exchange; the formula alone gets its slope in the same way. Blocks after the scored one take part in the fit: this asks what the network knows, it is no trading rule. First training of each block.

## Rules (t over blocks, 95%)

- **N1:** the formula is better than the network on the 15 blocks of 2021 to 2025: AUC, lower bound above zero.
- **N2:** the untrained RSI 30 is better than the network there: the same.
- **N3:** the formula's probability is worth more than the network's there: cross-entropy, lower bound above zero.
- **N4:** the network knows something that the formula does not: on all 38 blocks the two together have a lower cross-entropy than the formula alone, lower bound above zero. It is *nothing that matters* when the upper bound of the gain in AUC is below +0.005.

## Known before

- **The formulas on these 15 blocks** (`length_s1`, `memory_s1`): AUC 0.5503 for the formula, 0.5437 for RSI 30, 0.5314 for the logistic on 8 returns from which the network starts. The formula is better than that start by +0.0189 [+0.0094, +0.0284], 13 of 15, RSI 30 by +0.0123 [+0.0034, +0.0212], 12 of 15. So N1 and N2 can fail only if training
  the network adds something here that it did not add on Binance (+0.0001).
- The form of the formula and its half-life were looked at on Bitstamp since 2021, these blocks among them. The differences between its variants there were a tenth of the difference to the network. So N1 confirms the weakness of the network in other years, not the last thousandth of the formula.
- Expected: N1, N2 and N3 hold, N4 does not.

## What it would mean

- **N1 and N3 hold, N4 does not:** the direction part of today's network can be replaced; a network that starts from the formula would have to show that training adds something to it.
- **N4 holds with a gain that matters:** keep both; the network's part belongs beside the formula (a sum of the two log-odds is enough).
- **N1 fails:** the lead belongs to the Binance year or to the network's bad days there, and NT-520 needs days nobody has used before anything is built.
- Not claimed in any case: money. The surest calls of the formula earn 1 to 2 bps, a round trip costs 20.
