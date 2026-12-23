# timing_s1: REPORT (stage 1, CPU, 2026-12-23)

Checked by an independent recomputation with its own code, 08:36: both tests, no look-ahead. Two sentences were softened after it.

**Answer.** No. Letting the network choose the minute of a trade that must happen anyway saved 3 bps a trade in 2020 to 2022 and **nothing that can be shown since 2023**.
Both tests fail.

| test | 2023-01 to 2025-07-20 | asked | passes |
|---|---|---|---|
| M1 | uninformed trades (a purchase and a sale at every 15-minute bar): +0.32 bps [-0.49, +1.15] | +0.5, lower bound above 0 | **no** |
| M2 | every trade of the 188 slow rules: +0.25 bps [-1.96, +2.35] | +1, lower bound above 0 | **no** |

The variant was chosen on 2020 to 2022 as the SPEC says: the 4-hour forecast, a wait of at most 12 hours. There it saved the uninformed trades +2.95 bps [+1.63, +4.39].

SPEC and code: commit cc29ce39 (07:14), before any score. First results: this commit. Table: `out/report.txt`; every variant: `out/report.json`.

## What the table shows

| saving of uninformed trades, bps | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|
| deep network, 4-hour forecast | +3.86 | +2.63 | +2.36 | -0.28 | +1.63 | -0.98 |
| linear model, 4-hour forecast | +1.68 | +1.74 | +0.01 | +0.04 | +0.44 | -0.19 |

- **The edge is not shown since 2023:** every one of the 12 variants of the deep network saved money in 2020 to 2022 (+0.7 to +2.9 bps, all intervals above zero), and none has an
  interval above zero since. 2024 alone gave +1.63 bps, so a saving of the size asked for is not excluded either: the interval reaches +1.15.
- **At the moments when slow rules trade, the forecast is worth even less:** +0.6 bps [-2.1, +3.8] in 2020 to 2022. These rules buy after a rise, when the forecast of a fall is
  common and often wrong.
- **What is left** is a small effect of the linear model at 10 to 20 minutes: +0.25 bps [+0.11, +0.40] since 2023 with a wait of up to 4 hours. Five of the 12
  linear variants have a lower bound above zero since 2023 (10 to 20 minutes with waits of 1, 4 and 12 hours; 1 hour with 4 and 12), all at most +0.31 bps, a thirtieth of the cost
  of one side; one variant is below zero (4 hours, wait of 30 minutes, -0.09 [-0.18, -0.01]). 24 variants were looked at.
- **In the account** of the best five rules nothing changes: Sharpe 1.67 to 1.70 since 2023, 1.39 to 1.37 since 2020.

## Limits

- With a wait of up to 12 hours, 65% of the rules' trades come while the previous trade of the same rule still waits (the volatility targets trade often and little). A real order
  book of the strategy would net them. This makes M2 an approximation; M1 does not depend on it.
- One market; fills at the open of a minute.

## What follows

Do not build an execution layer on these forecasts. A timer would need an edge of a different kind (the order book, or a rebate for waiting orders), which this project has no
data for (D-050).
