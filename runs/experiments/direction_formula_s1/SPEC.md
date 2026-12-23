# SPEC: direction_formula_s1, the direction formula as a module, and is its probability worth more than the network's?

Funnel stage 1 (CPU, minutes). The commit that adds this file, `direction_formula.py` and `run.py` is the registration.

## Why

`length_s1` ended with a formula that ranks minutes better than the network does (AUC). Two things are missing before a lead can use it:

1. **A build that can be taken over.** The study's code hangs on five other studies. `direction_formula.py` is the same formula written anew in one file that needs numpy and pandas only: the inputs, the training on all past minutes with fading weights, P(up) for each horizon.
2. **A probability.** The project serves P(up) and trains and judges it by cross-entropy (D-006); its strategies trade on it. AUC says nothing about whether 0.55 means 55%.

## The measurement

- **The formula:** 29 signed inputs and their products with 14 inputs of the state, ridge (penalty 1) on the sign of the move over 15 minutes that starts one minute after the call, moves beyond 5 bps, every tenth minute, trained again for every block of ten days on everything known a day before it. A minute's weight
  halves every 365 days, by its own age (`length_s1` faded in steps of ten days). Scales from the first year of Bitstamp (`scale.json`).
- **P(up)** for 10, 15 and 20 minutes = 1 / (1 + exp(-slope x score)), one slope per horizon and no constant. The slopes come from scores that had been made before their answers were known: for a Bitstamp block the 36 blocks (a year) before it, for all Binance blocks the last 36 Bitstamp blocks. No Binance minute sets a slope.
- **Days of the five closed Binance blocks** (question B) are part of the training history of the scored blocks that come after them, as in `length_s1` and in the project's own cells. Nothing on them is scored or chosen.
- **The network's P(up)** is the calibrated one that the project serves (`direction_prob_calibrated`, temperature from its calibration block), from the stored cells of the 23 Binance blocks (mean over seeds where a block has three).
- **Cross-entropy** on the project's own outcome (the move from the last price of the minute), moves beyond 5 bps, mean of the three horizons, in thousandths of a nat below that of a coin (ln 2).
- Blocks as before: 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), 23 Binance blocks (t). 95%.

## Rules

- **F0, control, before anything else is read:** the new build gives the AUC of `length_s1` (half-life 365, penalty 1): by block at most 0.003 apart, on average over all blocks at most 0.0005. If it does not, nothing below is read until the reason is found.
- **F1, the probability is honest:** on the 160 blocks since 2021 the slope of the outcome on the promised log-odds (1 = honest, below 1 = too bold) has an interval inside [0.8, 1.25] at every horizon.
- **F2, it is worth more than the network's:** on the 23 Binance blocks the network's cross-entropy minus the formula's has a lower bound above zero.

## Known before, expected

- The AUC difference on the 23 blocks is known (+0.0180, 21 of 23). So F2 is no new evidence that the formula ranks better; it asks whether the ranking survives as a probability on another exchange, with slopes from Bitstamp. These blocks have been scored many times today.
- Fading by the age of each minute instead of in steps moved the AUC by 0.0001 to 0.0005 on three blocks (twelfth independent check, 16:43).
- An AUC of 0.548 is worth about 3.6 thousandths of a nat if the probability is honest, 0.530 about 1.4. Expected: F0 and F2 hold; F1 is open, because the signal faded over the years and a slope from the year before is then too bold.

## What it would mean

- **F0, F1 and F2 hold:** the next lead can put the module in the place of the direction part's start (NT-520), with its parity numbers, and test it on new days (question B).
- **F1 fails:** the ranking is usable, the probability needs a faster calibration.
- **F2 fails:** a better ranking and not a better probability; then the strategies, which read P(up), gain nothing.
