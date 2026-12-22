# policynet_s1: a network that learns its indicators on money (stage 1, CPU, 2026-12-23)

Every hour the network reads 17 indicators and answers with a position between 0 and 1 (spot, no leverage). It is trained on its own net Sharpe
ratio at 10 bps per side, with no forecast in between. Rules: [README.md](README.md), the follow-up's committed (885728f9) before its run. Bitstamp
BTC/USD, walk-forward 2019 to 2025-07-20; every year's networks saw only earlier years. Numbers: `out/followup.json`, `out/exact.json`,
`out/result.json`, `out/robust.json`.

## Answer

1. **Learned combinations of indicators helped; learned periods did not.** With new seeds and a new penalty grid, four learned products added
   +0.54 [+0.26, +0.88] to the annual Sharpe ratio (F1), +0.31 [+0.03, +0.64] before costs (F2), and +0.44 [+0.07, +0.86] when the periods stay at
   textbook values (F3). All three rules hold.
2. **One year carries about half of it.** Without 2021 the three gains are +0.28 [-0.03, +0.62], +0.12 [-0.20, +0.46] and +0.27 [-0.10, +0.67].
   So this is a lead that rests on one stormy year, not a proven property.
3. **Learning the periods costs money.** `learned` - `frozen` is -0.36 [-0.54, -0.18] after costs, below zero in all seven years, and +0.06
   [-0.12, +0.25] before them: the learned periods bring no better signal and trade 1.8 times as much.
4. **No network beats the manual search.** The best arm, products on textbook periods, has a Sharpe ratio of 1.42 against 1.37 for the best 5 of 188
   manual rules: +0.05 [-0.43, +0.60]. F4 (`prod` against the manual search, effect +0.2) does not hold: -0.21 [-0.69, +0.30].

VISION asks the learned indicators to beat (a) the same network with textbook periods and (b) rules tuned by a search. On slow trading the answer is
no to (a) and "level, not better" to (b).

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

| rule | difference of Sharpe ratios | 95% | holds | without 2021 |
|---|---|---|---|---|
| F1 | `prod` - `learned`, 10 bps | +0.54 [+0.26, +0.88] | yes | +0.28 [-0.03, +0.62] |
| F2 | the same before costs | +0.31 [+0.03, +0.64] | yes | +0.12 [-0.20, +0.46] |
| F3 | `prodf` - `frozen`, 10 bps | +0.44 [+0.07, +0.86] | yes | +0.27 [-0.10, +0.67] |
| F4 | `prod` - manual search, effect +0.2 | -0.21 [-0.69, +0.30] | no | -0.48 [-0.97, +0.03] |
| no rule | `prod` - `tanh` | +0.36 [+0.06, +0.71] | | +0.08 [-0.22, +0.38] |
| no rule | `learned` - `frozen` | -0.36 [-0.54, -0.18] | | -0.36 [-0.58, -0.15] |
| no rule | `prod` - `prodf` | -0.26 [-0.49, -0.05] | | -0.36 [-0.61, -0.12] |

The interval resamples blocks of 20 days. It covers the luck of the days, not of the seeds: the first run (seeds 0 to 7) gave `prod` 1.47 and
`learned` 0.90 where this one gives 1.16 and 0.62.

## Second checks (`exact.py`, after the results)

- **An account that holds its coins between two trades** gives the same answers: F1 +0.54, F2 +0.31, F3 +0.44, F4 -0.24; no arm's Sharpe ratio moves by
  more than 0.02.
- **By year** (F1): +0.14, -0.01, **+1.69**, -0.16, +0.51, -0.11, +0.35 for 2019 to 2025. In 2021 `prod` made +76%, `learned` +2%, buying and holding
  +61%.
- **What the products are.** In 2025 most of the largest ones pair a trend or a return with the level of volatility, with a minus sign: when the market
  is stormy, a trend counts for less. That is close to a known manual trick, a position scaled down by volatility. Given that trick,
  `frozen` reaches 1.15; `prodf` stays +0.24 above it, [-0.11, +0.68]: not shown to be more than the trick.
- **How far the periods moved** (median over 168 networks, linear arm): the one-day trend went to 0.3 days, the 14-day RSI to 4.9 days, the 28-day RSI to
  21; the slower trends, places and returns moved by less than a quarter. The faster indicators explain the extra trading.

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

- **Combinations before periods.** On planted markets (`seriesnet_s1`) and on slow money the gain came from products of indicators, never from learned
  periods. `learned_periods_s1` tests the periods where data are plentiful. A head with explicit products is the part worth moving into the default network.
- **Costs inside the loss are not enough.** Every arm was trained with 10 bps per side in its loss, and the learned periods still traded too much.
