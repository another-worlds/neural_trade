# tail_reversal_s1: REPORT (funnel stage 1, CPU, 2026-12-23; rewritten the same night after an independent check)

**Answer.** A lead, not a strategy yet. On Bitstamp BTC/USD, 2019-01 to 2025-07-20, buying after the largest 4-hour drops made
**+124 bps net per trade [+75, +192]** at 10 bps per side, filled at the next minute's open: 94 trades in 44 episodes, the rule chosen
each year from earlier years only. Three things keep it a lead:

- **The fill.** At the worst prices of the entry and the exit minute it made +66 bps (t 1.3), one minute later still +33 (t 0.8).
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

The interval depends on what is resampled: months [+75, +192], single trades [+39, +220].

The README also asked for the deflated Sharpe ratio: it is **0.007**. By that measure the result does not exceed what the best of 225 rules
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
| the same, one minute later | 100 | +33 | 0.8 | 26 | +18, t 0.4 |

The median entry minute has a range of 70 bps. Bitstamp traded a median of 720,000 dollars in it, and 78,000 in the thinnest tenth of the
entries. The file has no order book, so real spreads in a crash are not known.

## What it is not (`gauntlet.py`, `stress.py`)

- **Not the file.** None of the 94 trades is near an artificial jump of the file or has a missing minute; without the four where one minute
  makes more than half of the drop, +127 bps.
- **Not any violent hour.** The same times with random sides: 95th percentile +60 bps. Purchases in hours with the same range but no fall:
  -22. Purchases after equally large rises: -95 [-175, -19].
- **Partly a few episodes.** Without the ten episodes that earned most, 53 trades make +70 bps (t 1.0).
- **Purchases carry it:** the 78 purchases made +141 bps [+44, +250].

On the rule fixed with hindsight (4 h, 99.9%, 4 h, purchases; 76 trades since 2017, +262 bps), so only for its shape:

- entries 5, 15, 60 and 120 minutes late make +217, +156, +75 and -39 bps;
- the gross result after 1, 2 and 4 hours is +157, +241 and +282 bps, and +383 after two days;
- the 24 neighbouring rules (look-back 3 to 12 h, hold 1 to 8 h) are all positive since 2019; thresholds from 30, 90 and 365 days give +56,
  +144 and +267;
- on the Binance year 12 neighbouring rules make from -28 to +57 bps on 7 to 48 trades.

**What a trader has to know.** The median trade is 1.6% under water at its worst minute. The two deepest were 16% under: 19 May 2021 (it ended
at +11.7%) and 13 March 2020 (it ended at -8.5%). 70% of the trades won. From 2022 on the drops were 5.7% to 8.4%.

---

# Follow-ups (exploratory, the same history)

## A. The ladder: the same idea with nothing chosen (`ladder.py`, `ladder_check.py`)

The position is the share of five trailing quantiles (99% to 99.95% of the absolute moves of the last 180 days) that the drop has passed,
held for four hours after the last signal, 10 bps per side. The four variants were written down before the run and all are shown.

| variant | 2018 to 2025-07: a year, Sharpe, drawdown | 2023 to 2025-07 | in the market | Binance year |
|---|---|---|---|---|
| drop over 4 h | +18.1%, 1.55, 12% | +6.3%, 1.18, 5% | 1.2% | +1.0% |
| over 2 h and 4 h | +19.8%, 1.68, 14% | +6.6%, 1.11, 5% | 1.4% | +1.4% |
| over 1, 2 and 4 h | +16.6%, 1.43, 17% | +6.3%, 1.09, 5% | 1.7% | +3.8% |
| over 4 h, held 1 h | +20.4%, 2.04, 11% | +8.8%, 2.24, 2% | 0.5% | +2.6% |
| buy and hold, the same days | +39.5%, 0.84, 80% | +115%, 1.87, 27% | 100% | -13.9% |

- 335 episodes in 171 weeks ("4 h"): 72% end with a profit; the sum of net returns is 1.93 [1.22, 2.68], bootstrap over weeks; without the
  ten best 1.22; the worst episode -11.5%.
- 2021 alone gave +85%; the other full years 8% to 14% each; 2025 to July 20 gave -0.2%.
- Fills 1, 5 and 15 minutes late: Sharpe 1.50, 1.29, 1.06. Costs of 15, 20 and 30 bps per side: 1.40, 1.25, 0.94.

## B. Orders that wait in the book (`resting.py`)

A market order into the spike loses today's edge. So the ladder was repeated with limit orders that already wait at the levels and are moved
once a minute. An order counts as filled only when the minute trades 10 bps through its level; it is sold at the exit minute's low.

| variant: a year, Sharpe | market orders, next open | market orders, worst prices | waiting orders, worst exit |
|---|---|---|---|
| 4 h, since 2018 | +18.1%, 1.55 | +8.1%, 0.79 | +14.8%, 1.25 |
| 4 h, since 2023 | +6.3%, 1.18 | +0.8%, 0.18 | +4.6%, 0.84 |
| 2 h and 4 h, since 2018 | +19.8%, 1.68 | +7.9%, 0.77 | +15.2%, 1.26 |
| 2 h and 4 h, since 2023 | +6.6%, 1.11 | -0.1%, 0.01 | +4.7%, 0.75 |
| 4 h, held 1 h, since 2018 | +20.4%, 2.04 | | +15.5%, 1.65 |
| 4 h, held 1 h, since 2023 | +8.8%, 2.24 | | +6.1%, 1.75 |

- Waiting orders keep about three quarters of the result where market orders at the worst prices keep an eighth of it (4 h, since 2023).
- Per filled order since 2023: +26 to +37 bps net at the open.
- The Binance year with the worst exits: -1.0% to +2.1% on 56 to 202 orders. That is zero within any reasonable error.
- Not modelled: the place in the queue, orders the exchange rejects in a crash, a gap below the level. All 12 settings are in
  `out/resting.json`.

---

# Corrections

An independent check (qa-deep, on commit 6eb49556, with its own engine) reproduced every number of the first report, found the data clean and
no look-ahead, and judged the claim too strong. What changed:

1. **Code.** The Binance thresholds read the never-scored blocks (`run.py`); now no price inside them is read, there or in the ladder and the
   waiting orders. The Binance year goes from +10.4 to +0.3 bps. No choice was made on it.
2. **Code.** The yearly choice could use trades closed after 1 January; now it cannot. The chosen rules and the 94 trades stay the same.
3. **Withdrawn sentences** of the first report: "paid for its costs", "so the fee is not the question" (the break-even is 43 and 26 bps per
   side at worse fills, not 72), "about +300 bps per trade in 2017-2021" (the rule fixed with hindsight; the yearly choice made +80 to +177),
   "4 to 19 trades a year" (2 to 34), "half of the rebound is over in an hour, all of it in two to four" (the gross result keeps rising to
   two days), "a thin market whose crashes overshoot more" (not tested), and the outcome of the deepest trade.
4. **Added:** buy and hold and the deflated Sharpe ratio, which the README had asked for, the trade counts by year, and the recent years on
   their own.

## Next

The test that would decide it needs a second history: Binance 2017 to 2025 (question B), or the same rule on other coins, scored once, at the
worst prices and with waiting orders. Both are free public files; downloading them is the owner's decision (D-050).
