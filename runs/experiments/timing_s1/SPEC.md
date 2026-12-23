# SPEC: timing_s1, can the forecasts pay by choosing the minute of a trade that must happen anyway? (stage 1, CPU)

Written 2026-12-23, 07:14, before any score of this study.

## Idea

No forecast of the direction earns the 20 bps of a round trip (`unseen_days_s2`: the most confident calls earn 0.4 to 1.6 bps). But a slow strategy trades 27 times
its account a year in any case and pays its costs in any case. If the forecast only chooses **when** such a trade is made, its small edge is not eaten by costs:
a purchase waits while the network expects a fall, a sale waits while it expects a rise.

## Data and forecasts

Bitstamp BTC/USD, 2020-01-01 to 2025-07-20. The forecasts are the stored walk-forward logits of `deep_history_s1` with the new stop rule, every 5th
minute: `sym` (the deep network, mean of 2 seeds; the arm of the tests) and `lin` (the linear model on 19 indicators, shown beside it). Each year is forecast by models
trained only on earlier years. These forecasts were scored before (AUC, gross bps of the most confident bars); no waiting rule was ever run on them.

## Rule

A trade is decided at the close of a 15-minute bar. Without timing it is made at the open of the next minute. With timing:

1. look at the newest forecast (the anchor 5 minutes before); if it does not point against the trade, trade now;
2. else look again every 5 minutes and trade at the open of the minute after the first forecast that no longer points against the trade;
3. after K minutes trade anyway.

**Saving** = sign of the trade x (price without timing - price with timing) / price without timing, in bps. Costs per trade are the same in both cases and cancel.

**Trades.** (a) *Uninformed*: at every 15-minute bar one purchase and one sale of the same size; drift cancels between them, so without skill the saving is zero.
(b) *The rules*: every position change of the 188 slow rules of `slow_money_s1`, weighted by its size. (c) The best five rules as one account, 10 bps per side.

## Choice and tests

The variant (forecast horizon: the mean of 10, 15 and 20 minutes, 1 hour, or 4 hours; K: 30, 60, 240 or 720 minutes) is chosen by the largest saving of the
uninformed trades with `sym` in **2020 to 2022**. The tests use **2023-01 to 2025-07-20** only:

| | what | passes when |
|---|---|---|
| M1 | saving of the uninformed trades | mean at least +0.5 bps, lower bound above 0 |
| M2 | saving of the trades of the 188 rules | mean at least +1 bps, lower bound above 0 |

95% intervals resample calendar months (10,000 draws). M1 asks whether the forecast is worth anything as a timer; M2 whether that survives at the moments
slow rules trade, which follow a move and are not random.

**Shown beside:** every variant in both periods, `lin`, the years, the best-five account with and without timing (Sharpe, a year), the mean wait.

**What is not modelled.** Two trades of the same rule can overlap while the first still waits (their share is reported). Orders fill at the open of a minute, as everywhere this
night; the size of the account does not move the price.
