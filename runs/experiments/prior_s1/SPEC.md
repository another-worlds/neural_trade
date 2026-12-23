# SPEC: prior_s1, how much training does the direction stand?

Funnel stage 1 (CPU, linear models, minutes). The commit that adds this file and `run.py` is the registration. For NT-520 (what the network's direction should start from).

## Why

`one_indicator_s1` (15:06): RSI 14, read against its direction and never trained, calls the direction better than today's network on 23 Binance blocks (+0.0065 [+0.0007, +0.0123] of AUC) and better than the formula the network starts from on 160 Bitstamp
blocks since 2021 (+0.0041 [+0.0021, +0.0065]). A guess at the reason: thirty days hold about 3,000 independent moves, and with an AUC of 0.54 the noise of eight fitted weights is a good part of the signal. If that is so, a formula that is **pulled towards the
textbook** while it learns should be at least as good as the RSI, and better where there is something to learn.

## Candidates (68)

| | | how many |
|---|---|---|
| no training | RSI with 7, 10, 14, 20, 30, 45 or 60 minutes, read against its direction | 7 |
| no training | the mean of 13 textbook indicators (`one_indicator_s1`), each in units of its spread on the training days, all read against their direction | 1 |
| trained | least squares on the sign of the move; inputs: the 19 indicators inside the 60-minute window (W), over the whole past (M) or with periods up to a day (L1440) as in `memory_s1`, each with RSI 14 as a twentieth; penalty 1e-4, 1e-3, 1e-2, 0.1 or 1 (in units of the inputs' variance) on the distance of the weights from **zero** or from **RSI 14 alone** (its one slope fitted on the same days); trained on the project's 30 days or on up to 365 days that end at the same minute | 60 |

**The choice:** the candidate with the highest mean AUC on the 101 Bitstamp blocks of 2018 to 2020, counted from one minute later (those years carry the jump of the last price). It is then tested on other days only.

## Measure, blocks

As in `memory_s1`: AUC of the direction on moves beyond 5 bps, mean of 10, 15 and 20 minutes, per block of 14,851 minutes, on today's move and on the later one. The formulas learn today's move, as the network does. 160 Bitstamp blocks since 2021 (runs of twelve
drawn with replacement) and the 23 Binance blocks that may be scored (t over blocks). On Binance everything is trained on Binance minutes; "up to 365 days" means there what the file holds.

## Rules (95% intervals; a rule holds when the lower bound is above zero on both moves; it matters from a mean of +0.005)

- **P1, training adds something to one textbook indicator:** chosen - RSI 14, Bitstamp since 2021.
- **P2, the network's direction can be repaired:** chosen - the default network, 23 Binance blocks.
- **P3, the same against its start:** chosen - the logistic on 8 returns, Bitstamp since 2021.

**Known before, and what that costs:** RSI 14, W, M and L1440 have been scored on all these blocks today, so the list of candidates was drawn up by somebody who knew them. The choice between them uses the old years only, but P2 and P3 are likely to hold for
that reason alone; P1 is the open question.

Beside the rules: the whole path over the penalty, both pulls, both lengths; the choice made afresh for every block from all blocks that ended before its training days.
