# slow_money_s1: REPORT (funnel stage 1, CPU, 2026-12-23, exploratory)

**Answer.** Slow trend rules on 15-minute bars survive 10 bps per side, because they buy and sell 27 to 35 times their account a year (13 to 18
round trips), where the default strategy of the project makes 46 round trips a day. Over 2019-01 to 2025-07-20 the five rules with the best past made +48% a year with a Sharpe ratio of 1.37 and a drawdown of 34%, against +70%, 1.16
and 77% for buying and holding. **Three limits:**

- **They are not shown to be better than holding.** The difference in Sharpe is +0.22 [-0.41, +0.79]. The drawdown was much smaller, but this is
  one history with one bear market (2022).
- **The search adds little.** Five rules drawn at random each year have a median Sharpe of 1.24, and 14% of such draws do at least as well.
- **Buying after a crash on top of them** (`tail_reversal_s1`) adds +0.26 [+0.07, +0.48] to the Sharpe ratio when filled at the next
  minute's open, and **nothing that can be shown at the worst prices** of the two minutes: +0.06 [-0.19, +0.29].

This study has no pass rule written before its runs, so it is a benchmark and a source of ideas, not a test. Its best-five row is the manual
search that the networks of the night had to beat ([policynet_s1](../policynet_s1/REPORT.md), test F4).

## What was run

- **Data:** Bitstamp BTC/USD, 15-minute bars, 2017-01 to 2025-07-20. Long or flat, no short sales, no leverage. A signal at a bar's close trades
  at the next bar's open. 10 bps per side.
- **188 rules** (`rules.py`): moving-average crosses, momentum, Donchian channels, Bollinger breakouts, RSI trends, with periods from half a day
  to 200 days, each alone and with a volatility target of 40% or 60% a year ("@0.4", "@0.6").
- **The yearly choice:** in January the rule, the five or the twenty rules with the highest Sharpe ratio on all earlier data; they trade that
  year.
- **The account** (`engine.account`) holds coins and dollars and pays its costs when it trades (`table.py`). The first version summed bar
  returns; the differences are in the third digit.

## The table (2019-01 to 2025-07-20, 10 bps per side)

| | a year | Sharpe | drawdown | bought and sold a year, in accounts | in the market | Sharpe at 0 / 20 bps | Sharpe since 2022 |
|---|---|---|---|---|---|---|---|
| buy and hold | +70% | 1.16 | 77% | 0 | 100% | 1.16 / 1.16 | 0.76 |
| hold with a 40% volatility target | +56% | 1.30 | 61% | 3 | 67% | 1.31 / 1.30 | 1.00 |
| hold with a 60% volatility target | +57% | 1.11 | 77% | 2 | 87% | 1.12 / 1.11 | 0.76 |
| best rule of the past | +45% | 1.29 | 34% | 35 | 37% | 1.40 / 1.18 | 1.34 |
| best 5 | +48% | 1.37 | 34% | 27 | 39% | 1.46 / 1.29 | 1.11 |
| best 20 | +48% | 1.43 | 37% | 33 | 40% | 1.54 / 1.33 | 1.09 |
| all 188, equal weights | +45% | 1.30 | 44% | 100 | 48% | 1.59 / 1.00 | 0.87 |

| account by year | 2019 | 2020 | 2021 | 2022 | 2023 | 2024 | 2025 to 07-20 |
|---|---|---|---|---|---|---|---|
| buy and hold | +94% | +303% | +61% | -64% | +157% | +120% | +26% |
| best 5 | +71% | +135% | +22% | -23% | +87% | +61% | +13% |

The rules earned less than holding in six of seven years. They earned their Sharpe ratio by losing 23% instead of 64% in 2022.

**Against buying and holding** (Sharpe difference, bootstrap over blocks of 20 days): best rule +0.14 [-0.55, +0.77], best 5 +0.22 [-0.41,
+0.79], best 20 +0.27 [-0.30, +0.80], all rules +0.14 [-0.34, +0.58]. Six and a half years are too short to separate them. The independent check
repeated the intervals with blocks of 60 and 120 days: best 5 [-0.25, +0.71] and [-0.24, +0.65], the same answer.

## Is the choice worth anything?

| rules a year | chosen by past Sharpe | drawn at random: median | 5% to 95% | random draws at least as good |
|---|---|---|---|---|
| 1 | 1.28 | 1.12 | 0.64 to 1.46 | 25% |
| 5 | 1.37 | 1.24 | 1.02 to 1.42 | 14% |
| 20 | 1.42 | 1.26 | 1.16 to 1.35 | 0.3% |

One or five rules chosen by their past are not shown to be better than a random choice from the same list. With twenty the choice has some value,
about +0.16. The median single rule has a Sharpe ratio of 1.24, and 61% of the 188 beat holding. So **the parameters add little.
Whether the family (slow trend, long or flat) beats holding is not shown**: every interval against holding includes zero, and the advantage comes
from 2022 alone. The list itself was written by someone who knows that trends paid in this history; that knowledge is not
corrected for.

## Buying after a crash with the free cash (`spot_overlay.py`)

The rules hold coins 39% of the time. The purchases of `tail_reversal_s1` spend only the cash that is free then. Its yearly choice was repeated
among the 75 purchase rules.

| fills | purchases | net each | Sharpe of best 5: before, after | gain | a year | drawdown | without 2021 | since 2022 |
|---|---|---|---|---|---|---|---|---|
| next minute's open | 82 | +139 bps (t 2.7) | 1.37, 1.63 | **+0.26 [+0.07, +0.48]** | 48% to 62% | 34% to 40% | 1.44 to 1.55 | 1.12 to 1.18 |
| one minute later | 88 | +136 (t 2.9) | 1.37, 1.65 | +0.28 [+0.06, +0.52] | 48% to 63% | 34% to 42% | 1.44 to 1.53 | 1.12 to 1.17 |
| worst prices of both minutes | 82 | +66 (t 1.3) | 1.37, 1.44 | **+0.06 [-0.19, +0.29]** | 48% to 52% | 34% to 46% | 1.44 to 1.39 | 1.12 to 1.11 |

- The gain is about the same on the other cores: best 20 +0.27 [+0.08, +0.49], hold with a 40% target +0.19 [+0.08, +0.34].
- The purchases make the falls deeper, 40% instead of 34%: they buy while the price is falling.
- Most of it comes from 2021. Without that year, at the next open, the Sharpe ratio still rises by about 0.1; at the worst prices it falls.
- The purchases are the same history that suggested the idea. This is not a confirmation.

**Correction.** The first version (`combine.py`) added all 94 trades of the crash study and reported +0.31. Sixteen of them are short sales, which
a spot account cannot make and which this study rules out. `spot_overlay.py` replaces it. Its own first version spread each trade's result evenly
over its bars, which hid the falls inside a trade: it reported drawdowns of 36% and 43%. The trades are now marked at the open of every bar
(40% and 46%); the gains moved by 0.01. Both errors were found by the independent check.

## Not covered

- The Binance year: the rules need 200 days before their first signal, and what is left has blocks that must stay unread. No Binance price is read by
  this study. Until the independent check `rules.py` and `engine.py` loaded those bars without using them; the lines are gone, and `rules.json` came
  out identical.
- Taxes, the exchange's own risk, and interest on idle dollars.
- The choice of a 15-minute bar and of the families was not varied.

## Next

- Use the best-five row and the random choice of five as the two benchmarks for any trading network (policynet_s1 does the first).
- The crash purchases need better fills or a second history before they can be added ([tail_reversal_s1](../tail_reversal_s1/REPORT.md),
  "Next").

## Material line (D-084)

Net Sharpe ratio (daily) and mean P&L of a 10-day block, 2019-01-01 to 2025-07-20, for an account that holds its coins; 95% intervals, blocks of
20 days resampled (`../hyp_night_v1/cards.py`, `material.json`; picture: `slow_money_s1.png`). The arm is the five rules with the best past. The study has no pass rule, so its card says "stopped": no advantage over holding is shown.

| | Sharpe, 0 bps | Sharpe, 10 bps per side | P&L per 10-day block, 0 bps | 10 bps per side |
|---|---|---|---|---|
| `best5` | +1.46 [+0.57, +2.22] | +1.37 [+0.47, +2.14] | +1.33% [+0.47, +2.19] | +1.26% [+0.39, +2.11] |
| buy and hold | +1.16 [+0.30, +2.02] | +1.16 [+0.30, +2.02] | +2.10% [+0.51, +3.58] | +2.10% [+0.51, +3.58] |
