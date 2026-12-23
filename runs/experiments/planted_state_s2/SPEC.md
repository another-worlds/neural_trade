# SPEC: planted_state_s2, does today's network find an indicator that must be read together with the state of the market?

Funnel stage 2 (D-072), GPU: 4 cells of the default network, about 35 minutes (cap 60). The commit that adds this file, `market.py`, `run.py`, `states.py` and `out/refs.json` is the registration; no cell has run.

## Why

`planted_indicator_v1` planted a product of two RSIs, and today's network did not find it. `even_s1` then showed that real prices hold nothing of that kind: a product of two RSIs does not change when the market is turned over, the real signal does. What real prices do hold is a signed indicator that means more or less
depending on the state of the market (`beyond_rsi_s1`, `length_s1`: +0.0073 AUC over RSI 30 since 2021). Whether the network could find **that** nobody has tested. The advice for the direction part (NT-520) depends on it.

## The market

S20 (`market.py`): the real Binance minutes with their sizes, ranges and volumes; only the direction of each minute is redrawn. P(up) = 0.5 + 0.33 w, w = tanh(RSI 15) x (z - c), where z says whether the last ten minutes were livelier than the last fifty. In words: livelier, follow the RSI; calmer, go against it. c makes w
uncorrelated with the RSI itself. Both parts lie inside the network's window of 60 minutes. The strength was set on a trial draw (seed 100) so that the planted score has the AUC of X20 (0.5833); on the draw of the study (seed 2005) it has 0.5892.

## Known before any cell

The learners below were trained on the network's thirty days, their penalty chosen on its validation block (`out/refs.json`, four folds):

| | AUC | R, share of the edge of the planted score |
|---|---|---|
| the planted score | 0.5892 | 1 |
| 29 signed inputs with the state (435 columns), the formula of `length_s1` | 0.5689 | 0.77 |
| the 29 signed inputs alone | 0.5459 | 0.51 |
| trees on both kinds of inputs | 0.5372 | 0.42 |
| the logistic on 8 returns from which the network starts | 0.5071 | 0.08 |

**The signed inputs alone already have half of it.** An RSI measures a move against its own noise, a price change against the noise of the day; their difference holds the state. Four other states were tried on trial draws (`states.py`): for volume the same half or more, for "how one-sided was the last hour" all of it. So a market of this kind
cannot separate "products" from "several linear indicators" as sharply as X20 did; it separates the network from what plain formulas find on the same days.

## Arm, folds, seeds

The shipped default network, nothing tuned, fast path (D-082), the Binance timed layout of `planted_indicator_v1` and its four X20 folds: -9 (seed 12), -7 (13), -5 (14), -3 (15). The training blocks do not overlap, each fold has its own seed (D-090).

## Measure and rules

AUC of the served P(up) on the fold's test bars, moves beyond 5 bps, mean of 10, 15 and 20 minutes, then of the folds. R = (AUC - 0.5) / (AUC of the planted score - 0.5). Intervals: 95%, blocks of 240 minutes drawn with replacement within folds, and folds drawn too, 2,000 draws, all scores on the same draws.

- **T1, the network:** *finds the connection* = R at least 0.70 and above the signed inputs alone; *does not find it* = not above the signed inputs alone; *partly* otherwise.
- **T2, control:** the formula with the state, by the same words. If it does not find the connection on these folds, T1 says nothing about the network.
- **T3:** the formula with the state is better than the network, lower bound of the difference above zero.

Beside the rules, deciding nothing: the network against its start, the trees, the small network of `seriesnet_s1` (learned products, three seeds) on the same folds.

## Expected

T1 *does not find it* (R between 0.1 and 0.5), T2 *finds the connection*, T3 holds.

## What it would mean

- **T1 does not find it, T3 holds:** the direction part should be given its inputs (NT-520): on the same thirty days plain formulas find what the network leaves.
- **T1 finds it:** the network can do it, and on real prices it lacks days, not form. Then the history of the direction part is the first thing to change, not its inputs.
