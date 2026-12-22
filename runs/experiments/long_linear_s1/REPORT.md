# long_linear_s1: indicators against trailing returns, month by month since 2018 (2026-12-23)

Stage 1, CPU, linear models only; no pass rule was set before it, so everything here is descriptive. Bitstamp BTC/USD, 91
months 2018-01 to 2025-07-20, each month predicted from the days before it. `python report.py out/*.json`.

## Answer

1. **Price indicators know a little more than trailing returns, in every period.** 30 days of training: +0.0055 [+0.0038,
   +0.0072] AUC, 75% of 91 months; a year of training: +0.0048 [+0.0037, +0.0058], 82%. This is what the default network's
   direction skip leaves on the table.
2. **Volume-flow indicators add nothing** (all 19 against the 14 price ones: no gain).
3. **The signal is fading.** AUC at 10 to 20 minutes: 0.58 to 0.59 in 2018-2020, 0.55 in 2021-2023, 0.53 in 2024, 0.52 in 2025.
4. **More history helps up to about 90 days,** then stops: 90 against 30 days +0.0014 [+0.0001, +0.0027]; a year the same; three
   years slightly worse than one (-0.0009 [-0.0017, -0.0002]). Eight days lose 0.008.
5. **It does not pay.** The most confident 5% of bars move +2 to +3 bps gross in the right direction over 10 to 20 minutes; a
   round trip costs 20.

| training | 8 days | 30 | 90 | 365 | 1095 (81 months) |
|---|---|---|---|---|---|
| price indicators, AUC | 0.5507 | 0.5584 | 0.5598 | 0.5593 | 0.5555 |
| trailing returns, AUC | 0.5487 | 0.5529 | 0.5549 | 0.5545 | 0.5512 |

| year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| price indicators, 90 days | 0.5835 | 0.5949 | 0.5840 | 0.5473 | 0.5504 | 0.5490 | 0.5312 | 0.5229 |

Early Bitstamp is a thin market whose last price bounces between bid and ask; part of the AUC of 2018-2020 is that bounce and
could never be traded.

At 4 hours the trailing-return model's most confident 1% led to `tail_reversal_s1`.
