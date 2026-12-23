# SPEC: length_s1, how many days of minutes does the direction need?

Funnel stage 1 (CPU, four minutes). The commit that adds this file and `run.py` is the registration.

## Why

`beyond_rsi_s1` said that its formula "needs years": trained on the last 90 days it fell below an untrained RSI 30, on one year it was about level, on three years better. The eleventh independent check (15:52) rejected that sentence for two reasons, and both
are right. Every length used the penalty that suits years, although a short history needs a stronger one. And every formula was trained once a year, so "the last 90 days" were up to twelve months old when it was tested. **The length of the training block is a
decision the project has to make** (NT-417, NT-452: the network trains on 7 or 30 days), so the question deserves a clean measurement.

## The measurement

- **Two formulas,** least squares on the sign of the price change over 15 minutes, counted from one minute later, every tenth minute with a move beyond 5 bps: "state", the 435 columns of `beyond_rsi_s1` (29 signed inputs and their products with 14 inputs that
  describe the state of the market), and "plain", the 29 signed inputs alone.
- **Trained afresh for every tested block of ten days,** on the last 30, 90, 180, 365, 730 or 1095 days or on all of them; the last answer ends a day before the block. Beside: all days with weights that halve every 90, 365 or 1095 days.
- **Each length has its own penalty** (0.1, 1, 10, 100, 1000), chosen on the blocks of 2019 and 2020 (later move).
- Columns are scaled by the spread of the first year (2017-01 to 2018-02), so that days can be added to a sum and taken away again.
- **On Binance** the history is what our files hold: Binance minutes from October 2025 to the day before the block, and before them the Bitstamp minutes until July 2025.
- Measure and blocks as in `beyond_rsi_s1`: AUC of the direction on moves beyond 5 bps, mean of 10, 15 and 20 minutes, on today's move and on the later one; 160 Bitstamp blocks since 2021 (runs of twelve drawn with replacement), 23 Binance blocks beside (t).

## Rules (formula "state", Bitstamp since 2021, 98.3% intervals for three rules; a rule holds when the lower bound is above zero on both moves)

- **L1: thirty days find it.** Last 30 days - RSI 30.
- **L2: more history is worth something.** All days - last 30 days.
- **L3: a year is worth something.** Last 365 days - last 30 days.

## Known before, expected

From the same blocks, trained once a year: with penalty 1, 90 days -0.0023, 365 days +0.0023, 1095 days +0.0039, all +0.0028 against RSI 30 (later move). From the check, today's move, 2022 and 2024: 90 days with penalty 10 +0.0026 and +0.0015. Thirty days have
not been tried with this formula; twenty inputs on thirty days needed the strongest penalty of `prior_s1` to come near a long RSI. Expected: L1 does not hold, L2 and L3 hold. The interval of a comparison like these was about 0.0015 to each side.

## What it would mean

- **L1 fails, L2 holds:** the direction part should learn from a long history of minutes, apart from the rest of the network, which may keep its 7 or 30 days; the curve says how long.
- **L1 holds:** thirty days are enough for a part of it, and the penalty is what the network's direction lacks.
- Nothing here is about money: 10 to 20 minutes do not cover a round trip (`horizon_s1`).
