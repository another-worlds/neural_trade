# policynet_s1: a network that learns its indicators on money (stage 1, CPU, 2026-12-23)

Every hour the network reads 17 indicators and answers with a position between 0 and 1 (spot, no leverage). It is trained on its own net Sharpe
ratio at 10 bps per side, with no forecast in between. Rules: [README.md](README.md), the follow-up's committed (885728f9) before its run. Bitstamp
BTC/USD, walk-forward 2019 to 2025-07-20; every year's networks saw only earlier years. Numbers: `out/followup.json`, `out/exact.json`,
`out/seedluck.json`, `out/result.json`, `out/robust.json`. Corrected after an independent check (last section): the first version claimed more than
the numbers show.

## Answer

1. **Learned products of indicators are a lead, not a finding.** Four of them put the network ahead by +0.54 of annual Sharpe ratio (F1), +0.31 before
   costs (F2) and +0.44 with textbook periods (F3). All three hold on the interval fixed in advance, [+0.26, +0.88], [+0.03, +0.64] and
   [+0.07, +0.86], which counts the luck of the days only. With the luck of the seeds counted too, F1 holds narrowly, [+0.04, +1.04], and F2 and F3 do
   not. With years as the unit none of the three holds. The follow-up also ran on the same years that had suggested its rules.
2. **One year carries about half of it.** Without 2021 the three gains are +0.28 [-0.03, +0.62], +0.12 [-0.20, +0.46] and +0.27 [-0.10, +0.67].
3. **Learned periods did not help.** In the follow-up they cost 0.36 [-0.54, -0.18] of Sharpe ratio, below zero in all seven years, with 1.8 times the
   trading and no better signal shown before costs (+0.06 [-0.12, +0.25]). The first run, with other seeds, did not show a cost: -0.09 [-0.31, +0.15].
4. **No network beats the manual search.** `prod` against the best 5 of 188 manual rules (F4, effect +0.2): -0.21 [-0.69, +0.30]. The arm that turned out
   best on the test years, products on textbook periods, has 1.42 against 1.37: +0.05 [-0.43, +0.60], and it was picked on those same years.

VISION asks the learned indicators to beat (a) the same network with textbook periods and (b) rules tuned by a search. On slow trading (a) is not met:
learned periods are not shown to beat textbook ones, worse in one run and level in the other. (b) is not met either: level, not better.

## The follow-up (seeds 8 to 15, penalties 0.05, 0.2, 0.8; 840 networks)

| arm | what it is | a year | Sharpe | largest drawdown | traded per year (capital = 1) | Sharpe before costs |
|---|---|---|---|---|---|---|
| `prodf` | textbook periods, 4 learned products | +43% | **1.42** | 43% | 86 | 1.73 |
| `prod` | learned periods, 4 learned products | +33% | 1.16 | 39% | 188 | 1.82 |
| `frozen` | textbook periods, linear | +29% | 0.98 | 52% | 146 | 1.45 |
| `tanh` | learned periods, 4 hidden units without products | +20% | 0.80 | 52% | 246 | 1.67 |
| `learned` | learned periods, linear | +14% | 0.62 | 59% | 259 | 1.52 |
| manual search, best 5 of 188 rules | | +47% | 1.37 | 33% | 27 | 1.46 |
| buy and hold | | +70% | 1.16 | 77% | 0.2 | 1.16 |

| rule | what | 95%, luck of the days (the rule) | holds | with the luck of the seeds | years as the unit | without 2021 |
|---|---|---|---|---|---|---|
| F1 | `prod` - `learned`, 10 bps | +0.54 [+0.26, +0.88] | yes | [+0.04, +1.04] | +0.35 [-0.24, +0.95] | +0.28 [-0.03, +0.62] |
| F2 | the same before costs | +0.31 [+0.03, +0.64] | yes | [-0.26, +0.66] | +0.08 [-0.46, +0.63] | +0.12 [-0.20, +0.46] |
| F3 | `prodf` - `frozen`, 10 bps | +0.44 [+0.07, +0.86] | yes | [-0.17, +0.79] | +0.24 [-0.20, +0.68] | +0.27 [-0.10, +0.67] |
| F4 | `prod` - manual search, effect +0.2 | -0.21 [-0.69, +0.30] | no | [-0.88, +0.40] | -0.11 [-0.78, +0.56] | -0.48 [-0.97, +0.03] |
| no rule | `prod` - `tanh` | +0.36 [+0.06, +0.71] | | [-0.08, +0.95] | +0.22 [-0.42, +0.85] | +0.08 [-0.22, +0.38] |
| no rule | `learned` - `frozen` | -0.36 [-0.54, -0.18] | | [-0.73, -0.08] | -0.30 [-0.61, -0.00] | -0.36 [-0.58, -0.15] |
| no rule | `prod` - `prodf` | -0.26 [-0.49, -0.05] | | | | -0.36 [-0.61, -0.12] |

- **The rule's interval** resamples blocks of 20 days.
- **With the luck of the seeds** (`seedluck.py`, after the results): each draw also resamples the eight networks of every year and picks the penalty again.
  The luck of eight seeds alone moves a difference by 0.12 to 0.20 (one standard deviation).
- **Years as the unit:** a t interval over the seven yearly differences.
- **The two runs side by side,** at the same penalty: `prod` - `learned` is +0.06 with the first run's seeds and +0.45 with the follow-up's at 0.05, +0.50
  and +0.64 at 0.2; `learned` - `frozen` is +0.22 and -0.19 at 0.05, -0.08 and -0.32 at 0.2.
- **The penalty sits at the edges of its grid again:** 0.8, the top, in 5 of 7 years for `learned` and for `frozen`, and 0.05, the bottom, in 3 of 7 for
  `prodf`.
- **At the penalty 0.8 the products vanish** (largest weight 0.002). `prod` got it in 2019, 2020 and 2024, so in those years it is a linear network. Its
  difference from `learned` there, +0.14, -0.04 and -0.11, shows how far two nearly identical networks differ.

## Second checks (`exact.py`, after the results)

- **An account that holds its coins between two trades** gives the same answers: F1 +0.54, F2 +0.31, F3 +0.44, F4 -0.24; no arm's Sharpe ratio moves by
  more than 0.02.
- **By year** (F1): +0.14, -0.01, **+1.69**, -0.16, +0.51, -0.11, +0.35 for 2019 to 2025. In 2021 `prod` made +76%, `learned` +2%, buying and holding
  +61%.
- **What the products are.** In 2025 most of the largest ones pair a trend or a return with the level of volatility, with a minus sign: when the market
  is stormy, a trend counts for less. That is close to a known manual trick, a position scaled down by volatility. Given that trick,
  `frozen` reaches 1.15; `prodf` stays +0.24 above it, [-0.11, +0.68]: not shown to be more than the trick.
- **How far the periods moved** (median over 168 networks, linear arm): the one-day trend went to 0.3 days, the 14-day RSI to 4.9 days, the 28-day RSI to
  21, the fast volatility from 1 day to 1.7; the slower trends, places and returns moved by less than a quarter. The faster indicators coincide with the
  extra trading; whether they cause it was not tested.

## The first run (seeds 0 to 7, penalties 0.01, 0.05, 0.2)

| rule of README.md | result | |
|---|---|---|
| P1 `learned` - manual search, effect +0.2 | -0.48 [-0.94, +0.02] | not a lead |
| P2 `learned` - `frozen`, effect +0.1 | -0.09 [-0.31, +0.15] | not a lead |
| P3 `prod` - `learned`, effect +0.1 | +0.57 [+0.23, +0.94] | a lead; before costs +0.17 [-0.20, +0.55], so the follow-up was written |

## Limits

- One market, six and a half years, one path. F1 to F3 repeat the finding with other seeds and penalties on **the same years**; they are no
  independent confirmation. That needs other coins or another decade (question B, D-050).
- The networks' drawdowns of 39% to 43% are deeper than the manual search's 33%.
- The training seeks the Sharpe ratio, and buying and holding made more money: +70% a year against +43% at best, with a drawdown of 77%.

## What it means for the project

- **Products, not periods, gave the lead.** They scale a trend down in volatile periods, and they are not shown to exceed a plain volatility scaling. In
  `seriesnet_s1` products found a combination of indicators that was planted in a market, and on the real minutes they showed no gain: +0.0010
  [-0.0064, +0.0083] of AUC. `learned_periods_s1` tests the periods where data are plentiful.
- **A candidate, no more:** a head with explicit products may enter a stage-2 screen on the default network, beside a control that only scales by
  volatility.
- **Costs inside the loss are not enough.** Every arm was trained with 10 bps per side in its loss. The arm with learned periods still traded 1.8 times as
  much as the one with textbook periods.

## Corrections after the independent check (07:24)

The check recomputed every number with other code, refitted 20 networks bit for bit and found no look-ahead. It refused the wording, and this version
follows it: "helped" and "all three rules hold" are now a lead with its limits, "learning the periods costs money" is now "did not help", and the claim
that products are "the part worth moving into the default network" is gone. `seedluck.py` repeats its seed test with my own code.

**Protected data.** At 02:42 the self-test at the end of `data.py` summed the returns of a random position over the whole Binance file, the five blocks
that no study may score and the days after 2026-10-01 included. No forecast was scored and nothing was chosen on it; the bank's Binance half was never
used. The self-test now runs on Bitstamp only.

## Material line (D-084)

Net Sharpe ratio (daily) and mean P&L of a 10-day block, 2019-01-01 to 2025-07-20, for an account that holds its coins; 95% intervals, blocks of
20 days resampled (`../hyp_night_v1/cards.py`, `material.json`; picture: `policynet_s1.png`). The arm is `prod`, the one the rules F1, F2 and F4 were written for, not `prodf`, which turned out best on the same years.

| | Sharpe, 0 bps | Sharpe, 10 bps per side | P&L per 10-day block, 0 bps | 10 bps per side |
|---|---|---|---|---|
| `prod` | +1.80 [+0.89, +2.66] | +1.14 [+0.23, +1.99] | +1.42% [+0.66, +2.17] | +0.90% [+0.17, +1.60] |
| buy and hold | +1.16 [+0.30, +2.02] | +1.16 [+0.30, +2.02] | +2.10% [+0.51, +3.58] | +2.10% [+0.51, +3.58] |
