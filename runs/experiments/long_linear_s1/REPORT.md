# long_linear_s1: indicators against trailing returns, month by month since 2018 (2026-12-23)

Stage 1, CPU, linear models only; no pass rule was set before it, so everything here is descriptive. Bitstamp BTC/USD, 91
months 2018-01 to 2025-07-20, each month predicted from the days before it. `python report.py out/*.json` (its output: `out/report.txt`).
Corrected on 2026-12-23 after an independent check, see the end.

## Answer

1. **Price indicators know a little more than trailing returns.** With 30 days of training +0.0055 [+0.0038, +0.0072] AUC, 75% of
   91 months; with a year +0.0048 [+0.0037, +0.0058], 82%; both above zero in 8 of 8 years, and with errors that allow for dependence between
   months. With 8 days of training the gain is not resolved: +0.0020 [-0.0001, +0.0042].
2. **Volume-flow indicators slightly hurt:** all 19 indicators against the 14 price ones -0.0014 [-0.0022, -0.0005], below zero in 8 of 8
   years.
3. **The signal is fading.** AUC at 10 to 20 minutes: 0.58 to 0.59 in 2018-2020, 0.55 in 2021-2023, 0.53 in 2024, 0.52 in 2025.
4. **More history helps up to about 90 days:** 90 against 30 days +0.0014 [+0.0001, +0.0027]. A year adds nothing to that. Three years
   against one is not resolved: -0.0009 [-0.0022, +0.0003] with the dependence between months allowed for. Eight days lose 0.008.
5. **It does not pay, today least of all.** The most confident 5% of bars move in the right direction by +3 to +6 bps gross over 10 to 20
   minutes in 2018-2021 and by -1 to +1 in 2022-2025; a round trip costs 20.

| training | 8 days | 30 | 90 | 365 | 1095 (81 months) |
|---|---|---|---|---|---|
| price indicators, AUC | 0.5507 | 0.5584 | 0.5598 | 0.5593 | 0.5555 |
| trailing returns, AUC | 0.5487 | 0.5529 | 0.5549 | 0.5545 | 0.5512 |

| year | 2018 | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 |
|---|---|---|---|---|---|---|---|---|
| price indicators, 90 days, AUC | 0.5835 | 0.5949 | 0.5840 | 0.5473 | 0.5504 | 0.5490 | 0.5312 | 0.5229 |
| the same, gross bps of the most confident 5% | +2.9 | +4.0 | +6.3 | +5.1 | +1.4 | -0.3 | -0.9 | +1.2 |

Early Bitstamp is a thin market whose last price probably bounces between bid and ask; part of the AUC of 2018-2020 may be that bounce, which
nobody could trade. **Tested later the same day (`delay_s1`):** a little more than a third of the skill of those years is the jump to the next trade, most likely that bounce. Counted from the next open the AUC is 0.55 in 2018 to 2020 and
0.52 in 2025.

These are linear models on Bitstamp. What the default network's own direction skip loses by reading trailing returns is measured
in `ind_skip_s2`.

At 4 hours the trailing-return model's most confident 1% led to `tail_reversal_s1`.

## Corrections (after the independent check of commit 6eb49556)

- "In every period" was too wide: with 8 days of training the gain is not resolved.
- "Volume flow adds nothing" understated it: it slightly hurts.
- "Three years slightly worse than one": withdrawn. Neighbouring months share most of a three-year training block (lag-1 correlation of the
  monthly differences 0.46), and with that allowed for the interval contains zero.
- "+2 to +3 bps" was a mean over all years; it comes from 2018-2021.
