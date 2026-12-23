# tail_reversal_s1: REPORT (funnel stage 1, CPU, 2026-12-23; corrected the same night after two independent checks)

**Answer.** A lead, not a strategy yet. On Bitstamp BTC/USD, 2019-01 to 2025-07-20, trading against the largest 4-hour moves made
**+124 bps net per trade [+75, +192]** at 10 bps per side, filled at the next minute's open. These are 94 trades in 44 episodes: 78 purchases
after drops (+141 bps [+44, +250]) and 16 short sales after rallies, all of them in 2021. The rule was chosen each year from earlier years
only. Three things keep it a lead:

- **The fill.** At the worst prices of the entry and the exit minute it made +66 bps (t 1.3, months resampled [-0.5, +133], so zero is not
  excluded), one minute later still +33 (t 0.8).
- **The recent years.** From 2022 on, with the Binance year, 27 trades made +72 bps (t 1.5), and +25 (t 0.6) at the worst prices.
- **The account.** It grew by 190%, buying and holding by 3,077%. The rule did better in 2021 and 2022 only. Its capital was at work 0.45%
  of the time.

The idea came from the same history, so no test on this file can confirm it.

## The pass rule

[README.md](README.md) was committed before the first run. Its text says "about 02:40"; that was a guess and it is wrong. One command wrote
the README, committed it at 02:29:52 and started `run.py` for the first time, which finished in 31 s (the session log).

| criterion (10 bps per side) | result | |
|---|---|---|
| 1. net per trade > 0 with its lower bound | +124 bps [+75, +192], months resampled | met |
| 2. above the 95th percentile of random entries | null median -20, 95th +13 | met |
| 3. > 0 one minute later | +132 on the same trades; +121 with the yearly choice repeated | met |
| 4. Binance year > 0 | +0.3 bps on 7 trades (t 0.0) | met by its sign only; it says nothing |

- **Criterion 1's interval** depends on what is resampled: months [+75, +192], single trades [+39, +220].
- **Criterion 4 used thresholds from 60 days,** not the 180 of the README, because the Binance file starts on 2025-10-01. Its first trade is on
  2025-12-01. With 180 days there is one trade.
- **The README also asked for the deflated Sharpe ratio: it is 0.007.** By that measure the result does not exceed what the best of 225 rules
  would reach by luck. Its formula takes the whole spread of the 225 ratios as luck, although purchases after drops (+76 bps on average) and
  sales after rallies (-43) differ. Two tests that repeat the search answer the other way: the whole search on trades moved to other days
  (`reality.py`, 400 repeats: 95th percentile +29, none reached +124), and the reviewer's search with the sign of each day flipped (1,000
  draws: 95th percentile +38, p 0.002).

| year | rule: look-back, quantile, hold | trades | net per trade | account | buy and hold |
|---|---|---|---|---|---|
| 2019 | 4 h, 99.8%, 1 h, purchases | 20 | +102 bps | +22% | +94% |
| 2020 | 4 h, 99.9%, 1 h, purchases | 20 | +80 | +12% | +305% |
| 2021 | 4 h, 99.9%, 4 h, both sides | 34, of them 16 short sales | +177 | +77% | +59% |
| 2022 | 4 h, 99.9%, 4 h, purchases | 6 | +113 | +7% | -64% |
| 2023 | the same | 2 | +222 | +4% | +156% |
| 2024 | the same | 8 | +97 | +8% | +121% |
| 2025 to 07-20 | the same | 4 | +12 | +0.4% | +26% |

## The fill decides (`fills.py`: every row repeats the yearly choice)

| fills | trades | net per trade | t | break-even cost per side | since 2022 with the Binance year (27 trades) |
|---|---|---|---|---|---|
| the next minute's open | 94 | +124 bps | 2.7 | 72 bps | +72, t 1.5 |
| one minute later | 100 | +121 | 2.8 | 71 | +59, t 1.3 |
| three minutes later | 116 | +81 | 1.7 | 51 | +51, t 1.1 |
| the entry minute's close | 100 | +130 | 2.7 | 75 | +60, t 1.3 |
| the entry minute's worst price | 82 | +89 | 1.8 | 54 | +35, t 0.8 |
| the worst prices of both minutes | 82 | +66 | 1.3 | 43 | +25, t 0.6 |
| the same, one minute late | 100 | +33 | 0.8 | 26 | +18, t 0.4 |

The median entry minute has a range of 70 bps. Bitstamp traded a median of 720,000 dollars in it, and 78,000 in the thinnest tenth of the
entries. The file has no order book, so real spreads in a crash are not known.

## What it is not (`gauntlet.py`, `stress.py`)

- **Not the file.** None of the 94 trades is near an artificial jump of the file or has a missing minute; without the four where one minute
  makes more than half of the drop, +127 bps.
- **Not any violent hour.** The same times with random sides: 95th percentile +60 bps. Purchases in hours with the same range but no fall:
  -22. Purchases after equally large rises: -95 [-175, -19].
- **Partly a few episodes.** Without the ten episodes that earned most, 53 trades make +70 bps (t 1.0).

On the rule fixed with hindsight (4 h, 99.9%, 4 h, purchases; 76 trades since 2017, +262 bps), so only for its shape:

- entries 5, 15, 60 and 120 minutes late make +217, +156, +75 and -39 bps;
- the gross result after 1, 2 and 4 hours is +157, +241 and +282 bps, and +383 after two days;
- the 24 neighbouring rules (look-back 3 to 12 h, hold 1 to 8 h) are all positive since 2019; thresholds from 30, 90 and 365 days give +56,
  +144 and +267;
- on the Binance year 12 neighbouring rules make from -28 to +57 bps on 7 to 48 trades.

**What a trader has to know** (`depth.py`)**.** The median trade is 1.6% under water at its worst minute. The two deepest were 16% under: 19 May 2021 (it ended
at +11.7%) and 13 March 2020 (it ended at -8.5%). 70% of the trades won. From 2022 on the drops were 5.7% to 8.4%.

---

# Follow-ups (exploratory, the same history)

## A. The ladder: the same idea with nothing chosen by result (`ladder.py`, `ladder_check.py`, `ladder_worst.py`)

The position is the share of five trailing quantiles (99% to 99.95% of the absolute moves of the last 180 days) that the drop has passed,
held for four hours after the last signal. Purchases only, 10 bps per side. All four variants that were run are shown.

| variant | 2018 to 2025-07: a year, Sharpe, drawdown | 2023 to 2025-07 | **worst prices of both minutes**, since 2018 | the same, since 2023 | Binance year |
|---|---|---|---|---|---|
| drop over 4 h | +16.1%, 1.39, 15% | +5.9%, 1.10, 5% | +6.2%, 0.61, 21% | +0.4%, 0.11 | +0.7% |
| over 2 h and 4 h | +17.8%, 1.50, 17% | +6.3%, 1.05, 5% | +5.9%, 0.58, 27% | -0.5%, -0.05 | +1.2% |
| over 1, 2 and 4 h | +14.4%, 1.23, 20% | +5.9%, 1.01, 5% | +0.5%, 0.11, 36% | -2.3%, -0.36 | +3.5% |
| over 4 h, held 1 h | +18.9%, 1.89, 13% | +8.5%, 2.18, 2% | +6.8%, 0.82, 17% | +2.1%, 0.67 | +2.4% |
| buy and hold, the same days | +33.6%, 0.77, 81% | +115%, 1.86, 28% | | | -13.8% |

The average position is 0.5% to 1.7% of the account. Some position is held in 2.6% of the minutes ("4 h"; 1.2% to 6.8% over the four variants).

- **By year ("4 h", next open):** 2018 to 2020 +12%, +12%, +9%; 2021 +77%; 2022 to 2024 +9%, +8%, +8%; 2025 to July 20 -0.3%.
- **Episodes ("4 h", 2017-07 on):** 335 in 171 weeks, 71% end with a profit. The sum of the net returns is 1.78 [1.09, 2.52], bootstrap over
  weeks; without the ten best 1.08; the worst episode -12.0%.
- **Late fills:** 1, 5 and 15 minutes late, Sharpe 1.34, 1.14, 0.92. **Costs** of 15, 20 and 30 bps per side: 1.24, 1.08, 0.77.
- **At the worst prices it earns almost nothing since 2023.** Three of four variants lie between -2.3% and +0.4% a year.

## B. Orders that wait in the book (`resting.py`)

A market order into the spike loses today's edge. So the ladder was repeated with limit orders that already wait at the levels and are moved
once a minute. An order counts as filled only when the minute trades 10 bps through its level (at the open, when the minute opens below it).
It is sold at the exit minute's low.

| variant: a year, Sharpe | market orders, next open | market orders, worst prices | waiting orders, worst exit | the same without wick fills |
|---|---|---|---|---|
| 4 h, since 2018 | +16.1%, 1.39 | +6.2%, 0.61 | +12.6%, 1.08 | +7.6%, 0.73 |
| 4 h, since 2023 | +5.9%, 1.10 | +0.4%, 0.11 | +4.3%, 0.81 | +1.4%, 0.30 |
| 2 h and 4 h, since 2018 | +17.8%, 1.50 | +5.9%, 0.58 | +12.9%, 1.07 | +6.3%, 0.61 |
| 2 h and 4 h, since 2023 | +6.3%, 1.05 | -0.5%, -0.05 | +4.3%, 0.70 | +0.7%, 0.15 |
| 4 h, held 1 h, since 2018 | +18.9%, 1.89 | +6.8%, 0.82 | +13.8%, 1.48 | +8.2%, 0.99 |
| 4 h, held 1 h, since 2023 | +8.5%, 2.18 | +2.1%, 0.67 | +5.9%, 1.70 | +2.7%, 0.84 |

**The waiting orders flatter themselves, so read the last column.** 21% to 30% of the fills are wicks: the minute opened and closed above the
level. A queue would miss these first, and they are the best ones.

| net per filled order, sold at the open | wick fills | other fills |
|---|---|---|
| 4 h, since 2018 | 217 at +98 bps | 505 at +68 |
| 4 h, since 2023 | 48 at +39 | 159 at +31 |
| 4 h, held 1 h, since 2023 | 52 at +69 | 193 at +29 |

- With no wick fills at all, a sixth (2 h and 4 h) to almost a half (4 h, held 1 h) of the recent profit is left. It is still above market
  orders at the worst prices.
- 4% to 5% of the fills since 2018, and 6% to 10% since 2023, fall into minutes that traded less than 50,000 dollars.
- The Binance year with the worst exits: -1.4% to +1.9% on 56 to 202 orders. That is zero within any reasonable error.
- Not modelled: the place in the queue, and orders the exchange rejects or delays in a crash. All 16 settings are in `out/resting.json`.

## C. Beside other positions

[slow_money_s1](../slow_money_s1/REPORT.md) adds the purchases to slow trend rules, as a spot account can trade them.

---

# Corrections

**After the first check** (qa-deep, on commit 6eb49556, with its own engine). It reproduced every number of the first report, found the data
clean and no look-ahead, and judged the claim too strong.

1. **Code.** The Binance thresholds read the never-scored blocks (`run.py`); now no price inside them is read, there or in the ladder and the
   waiting orders. The Binance year goes from +10.4 to +0.3 bps. No choice was made on it.
2. **Code.** The yearly choice could use trades closed after 1 January; now it cannot. The chosen rules and the 94 trades stay the same.
3. **Withdrawn sentences** of the first report: "paid for its costs", "so the fee is not the question" (the break-even is 43 and 26 bps per
   side at worse fills, not 72), "about +300 bps per trade in 2017-2021" (the rule fixed with hindsight; the yearly choice made +80 to +177),
   "4 to 19 trades a year" (2 to 34), "half of the rebound is over in an hour, all of it in two to four" (the gross result keeps rising to
   two days), "a thin market whose crashes overshoot more" (not tested), and the outcome of the deepest trade.
4. **Added:** buy and hold and the deflated Sharpe ratio, which the README had asked for, the trade counts by year, and the recent years on
   their own.

**After the second check** (qa-deep, on commit 27ccee35). It confirmed the two code corrections, every number of the fills table, and that the
waiting orders use no future price. What changed:

5. **Code.** The ladder and the waiting orders summed minute returns, which flatters a volatile account. Now they keep the account in coins and
   dollars minute by minute. The ladder's yearly figures fall by about 2 points (4 h: +18.1% to +16.1%, Sharpe 1.55 to 1.39), those of buy and
   hold from +39.5% to +33.6%. (Bare prices give +32.7% from 1 January 2018; the ladder's days start at 19:00 UTC, so the first 19 hours of 2018
   are missing for both.)
6. **The headline** said "buying after the largest drops" of 94 trades, 16 of which are short sales.
7. **Withdrawn:** "the four variants were written down before the run". The file that defines them is in git only together with its results.
8. **Withdrawn:** "a gap below the level" from the list of what the waiting orders leave out. It is modelled: such an order is filled at the
   open.
9. **Added:** the wick fills and the variant without them, the thin minutes, the ladder at the worst prices, the month interval at the worst
   prices, and the 60-day thresholds of the Binance year.

## Next

The test that would decide it needs a second history: Binance 2017 to 2025 (question B), or the same rule on other coins, scored once, at the
worst prices and with waiting orders. Both are free public files; downloading them is the owner's decision (D-050).

## Material line (D-084)

Net Sharpe ratio (daily) and mean P&L of a 10-day block, 2019-01-01 to 2025-07-20, for an account that holds its coins; 95% intervals, blocks of
20 days resampled (`../hyp_night_v1/cards.py`, `material.json`; picture: `tail_reversal_s1.png`). The arm `crash` is the 78 purchases alone (no short sales), filled at the next minute's open, all free cash in each; at the worst prices of the two minutes it earns about half (above).

| | Sharpe, 0 bps | Sharpe, 10 bps per side | P&L per 10-day block, 0 bps | 10 bps per side |
|---|---|---|---|---|
| `crash` | +1.42 [+0.86, +2.04] | +1.27 [+0.71, +1.91] | +0.51% [+0.26, +0.82] | +0.44% [+0.20, +0.74] |
| buy and hold | +1.16 [+0.30, +2.02] | +1.16 [+0.30, +2.02] | +2.10% [+0.51, +3.58] | +2.10% [+0.51, +3.58] |
