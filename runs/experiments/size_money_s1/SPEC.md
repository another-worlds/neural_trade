# SPEC: size_money_s1, is the forecast of the size of moves worth money by itself? (funnel stage 1, CPU)

Written 2026-12-23, 11:19, before any number of this study was computed. A pass is a lead, not a win (D-072).

## Question

Every study of this night says the same: the size of the next move can be forecast, its direction hardly. What is the size worth to an account that
holds bitcoin and may only choose how much (between nothing and all of it, no leverage, no short sales)?

`vol_sizing_s1` (2026-12-04) asked it for 144 days of 2026 with hourly decisions: the risk per unit of exposure fell by 7 to 10%, but the Sharpe ratio did not rise, and at 10 bps
per side it fell. 144 days cannot measure a difference of Sharpe ratios. Here: 6.5 years and one decision a day.

## Setup

- **Data:** Bitstamp BTC/USD, the 15-minute bars of `slow_money_s1`, cut at 2025-07-20. No Binance price is read. Scored: 2019-01-01 to 2025-07-20, as for the other slow
  strategies of the night. Earlier days only teach the forecast.
- **Decision:** once a day at 00:00 UTC, filled at the open of the next bar, 10 bps of the traded value per side, an account that really holds its coins (`engine.account`).
- **Position:** min(1, 50% / predicted volatility of the next 24 hours, a year). The account trades only when the new target differs from the last one by at least 0.10. The target of
  50% is fixed here; bitcoin's own volatility is about 60 to 70%.
- **Arms:**
  - `har`: log variance of the next day on the log variances of the last day, week and month (squared 15-minute returns), least squares on every earlier day since 2014, refitted daily;
  - `naive`: the mean variance of the last 30 days;
  - `hold`: all of it, always.

## Tests

Differences of daily Sharpe ratios after 10 bps per side, 95% intervals from blocks of 20 days, resampled 4,000 times, the same blocks in both arms.

| | difference | passes when |
|---|---|---|
| D1, the size forecast pays | `har` - `hold` | at least +0.10 and the lower bound above 0 |
| D2, a better forecast pays more | `har` - `naive` | the lower bound above 0 |

A constant share of bitcoin has the Sharpe ratio of holding, so D1 is also the comparison with the same average exposure.

**Power.** If the daily returns of `har` and `hold` correlate at 0.95, the difference has a standard error of about 0.12: D1 finds a true +0.35 in 8 of 10 tries and a true +0.15 in
about 2 of 10. A failure therefore means "not shown", not "worth nothing".

## Shown without a rule

- Return a year, largest drawdown, average exposure, turnover, at 0 and 10 bps; each year alone; targets of 30% and 70%.
- Bitcoin's mean return on the days after each fifth of the predicted volatility: if wild days pay more, holding less on them costs what the lower risk gains.
- How good the forecast is: the correlation of predicted and realised daily volatility.

Nothing is chosen from this study; 2019 to 2025 was seen by every other slow strategy of the night.
