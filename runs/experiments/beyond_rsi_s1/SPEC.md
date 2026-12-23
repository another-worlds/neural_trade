# SPEC: beyond_rsi_s1, is there anything about direction beyond one RSI?

Funnel stage 1 (CPU, minutes). The commit that adds this file and `run.py` is the registration; no number of this study existed before it.

## Why

`prior_s1` found today that an RSI of 30 minutes, read against its direction and never trained, calls the direction better than today's network (+0.0099 [+0.0040, +0.0159] of AUC on 23 Binance blocks) and as well as deep networks trained on eight years of
minutes. No formula of its list, trained on 30 or 365 days, beats it by more than 0.002. All of those formulas and networks read much the same thing: how far the price has moved lately. This study asks the other question. **With years of data and a model that
can say "it depends", does anything else help:** how wild the market is, how much is traded, whether the move was straight or ragged, the hour of the day?

## Models

| | | trained on |
|---|---|---|
| **RSI 30** | reversed, as `prior_s1` chose it on 2018 to 2020 | nothing |
| **trees** | gradient boosted trees (scikit-learn, `HistGradientBoostingClassifier`) on 29 signed inputs and 14 that describe the state; every training minute also stands there mirrored (prices upside down, answer turned round), so the model has no opinion about up or down as such | all Bitstamp minutes before the year it is tested in |
| **linear, it depends** | least squares on the signed inputs and on their products with the state inputs (435 columns) | the same |
| linear (beside) | least squares on the 29 signed inputs | the same |

- **Signed inputs (29):** RSI with 7, 14, 30, 60, 120, 240, 720 minutes; the price change over 1, 2, 5, 10, 15, 30, 60, 120, 240, 480, 1440 minutes, each over its usual size; eleven more textbook indicators of `one_indicator_s1`.
- **State inputs (14):** the size of the last 10, 30, 60 and 240 minutes against the last day, the last day against ten days; the traded volume of 10 and 60 minutes against the day and of the day against ten days; how straight the move of the last 30, 60 and 240
  minutes was; the hour (two columns) and the weekend.
- Every tenth minute trains. The answer to learn is the sign of the price change over 15 minutes, counted from one minute later (the early Bitstamp years carry the jump of the last price), for changes beyond 5 bps.
- **Settings, chosen on the blocks of 2019 and 2020 only** (each year by a model trained before it, later move): trees with 4 or 16 leaves and 75, 150, 300 or 600 rounds at a learning rate of 0.03; penalties 1e-3, 1e-2, 0.1, 1, 10 for the linear models.

## Measure, blocks

As in `prior_s1`: AUC of the direction on moves beyond 5 bps, mean of 10, 15 and 20 minutes, per block of 14,851 minutes, on today's move and on the later one. The 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), and the 23 Binance blocks
that may be scored (t over blocks), there with the models trained on Bitstamp until July 2025.

## Rules (98.3% intervals, three rules; a rule holds when the lower bound is above zero on both moves; it matters from a mean of +0.005 on both)

- **B1:** trees - RSI 30, Bitstamp since 2021.
- **B2:** trees - RSI 30, 23 Binance blocks.
- **B3:** linear, it depends - RSI 30, Bitstamp since 2021.
- **"Nothing worth having is left for these inputs and models"** may be said when the upper bounds of B1 and B3 are below +0.005 on both moves.

## Beside the rules (exploratory)

The linear model; each model added to the RSI (both over their spread on the training minutes); what the most confident 5% and 1% of the calls earn in 15 minutes; how well RSI 30 does in the calm and wild, busy and quiet, straight and ragged third of a block
and by the hour of the day.

## Known before, expected

RSI 30 has been scored on all these blocks. Deep networks with similar inputs, trained on the same years, came out level with it (-0.0008 on Bitstamp since 2021, +0.0011 on Binance). Expected: a gain below +0.005, if any.

## What it would mean

- **Rules hold and matter:** the direction part of the network should learn from years, with the state of the market beside the price, and NT-520 changes its inputs accordingly.
- **Nothing worth having is left:** the network's direction can be one number, and its capacity should go to what can be forecast (the size of the move). The product of the project, the discovered indicators, then has one member for this market and horizon.
- Money is not claimed in any case: a round trip costs 20 bps.
