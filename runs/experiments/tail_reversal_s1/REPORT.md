# tail_reversal_s1: REPORT (funnel stage 1, CPU, 2026-12-23)

**Answer.** Buying BTC after its largest 4-hour drops paid for its costs on the long history, by a rule chosen each year from earlier
years only: **+124 bps net per trade [+75, +192] at 10 bps per side, 94 trades in 2019-01..2025-07-20**, positive in each of the 7
years. The effect has shrunk: about +300 bps per trade in 2017-2021, +98 in 2024 (8 trades), +12 in 2025 (4 trades), +10 on the Binance
year 2025-10..2026-09 (7 trades). It is a lead, not a win: the idea came from the same history, and the recent trades are too few to
say whether it still pays.

The pass rule is in [README.md](README.md), committed before the first run (commit "tail_reversal_s1: the pass rule, before the first run").

| criterion (10 bps per side) | result | |
|---|---|---|
| 1. walk-forward net per trade > 0 with its lower bound | +124 bps [+75, +192] | met |
| 2. above the 95th percentile of random entries | null median -20, 95th +13 | met |
| 3. still > 0 one minute later | +132 bps | met |
| 4. Binance year > 0 (rule chosen on data to 2025-07-20) | +10 bps on 7 trades, t 0.1 | met by its sign only; statistically empty |

The rule chosen from 2022 on: the return of the last 240 minutes is a drop larger than 99.9% of the absolute 4-hour moves of the last
180 days; buy at the next minute's open; sell 240 minutes later. In 2019 and 2020 the choice was a 60-minute hold, in 2021 both sides.

## Attempts to break it (`gauntlet.py`, `reality.py`; exploratory, after the result)

On the rule 240 / 0.999 / 240 long, all years: 76 trades, +262 bps net, hit rate 0.76.

| attempt | what is left |
|---|---|
| without the 10 best trades | +160 bps, t 4.0 |
| only the first trade of each episode (3 days) | 49 episodes, +226 bps, t 3.8 |
| entry 5, 15, 60, 120 minutes late | +217, +156, +75, -39 bps |
| the same trades 1 to 30 days earlier or later | mean -12, highest +40 bps |
| 24 neighbours (look-back 3-12 h, hold 1-8 h), 2019 on | all positive, +58 to +283 bps |
| threshold from 30, 90, 365 days instead of 180 | +56, +144, +267 bps |
| the whole search of 225 rules repeated on moved trades, 400 times | median -11, 95th +29, 99th +46 bps; none reached +124 (p = 0.0025) |
| Binance year, 12 neighbouring rules, 7-48 trades each | from -24 to +54 bps net: undecided |

The deflated Sharpe ratio printed by `gauntlet.py` (0.007) is not used: it takes the spread of the 225 rules' ratios as noise, but the
rules differ for real (long +76 bps, short -43 on average), and the walk-forward is already outside its own choice. `reality.py` answers
the same question by repetition.

## What a trader has to know

- **It is rare:** 4 to 19 trades a year, about 0.5% of the time in the market.
- **It is a falling knife:** the median trade is 1.6% under water at its worst minute; the worst one was 25% (12 March 2020) and ended at
  -8%.
- **It is fast:** half of the rebound is over in an hour, all of it in two to four.
- **Only drops:** shorting after rallies loses (-43 bps on average over its 75 rules).
- **Break-even cost:** 72 bps per side for the walk-forward, so the fee is not the question. Spreads in the minutes of a crash are
  not in this data.
- **The venue:** the history is Bitstamp BTC/USD, a thin market whose crashes overshoot more. The Binance year has smaller drops: its 0.1%
  threshold is near -5%, not -10%.

## Next

The test that would decide it needs data the project does not have: Binance history 2017-2025 (question B), and the same rule on other
coins (ETH, SOL), untouched by any choice here. Both are free public files; downloading them is the owner's decision (D-050).

---

# Added after the report (2026-12-23, 03:25; exploratory, the same history)

## A. The ladder: the same idea with nothing chosen (`ladder.py`, `ladder_check.py`)

The walk-forward rule picks one of 225 rules a year. The ladder picks none: the position is the share of five trailing quantiles (99%
to 99.95% of the absolute moves of the last 180 days) that the drop has passed, held for four hours after the last signal, 10 bps per
side. The four variants were written down before the run and all are shown.

| variant | 2018 to 2025-07: a year, Sharpe, drawdown | 2023 to 2025-07 | in the market | Binance year |
|---|---|---|---|---|
| drop over 4 h | +18.1%, 1.55, 12% | +6.3%, 1.18, 5% | 1.2% | +1.1% |
| over 2 h and 4 h | +19.8%, 1.68, 14% | +6.6%, 1.11, 5% | 1.4% | +1.1% |
| over 1, 2 and 4 h | +16.6%, 1.43, 17% | +6.3%, 1.09, 5% | 1.7% | +3.5% |
| over 4 h, held 1 h | +20.4%, 2.04, 11% | +8.8%, 2.24, 2% | 0.5% | +2.3% |

- 335 episodes in 171 weeks ("4 h"): 72% end with a profit; the sum of net returns 1.93 [1.22, 2.68], bootstrap over weeks; without
  the ten best 1.22; the worst episode -11.5%.
- 2021 alone gave +85%; the other full years gave 8% to 14% each. 2025 to July 20 gave -0.2%.
- Fills 1, 5 and 15 minutes late: Sharpe 1.50, 1.29, 1.06. Costs of 15, 20 and 30 bps per side: 1.40, 1.25, 0.94.

## B. Three attacks proposed by the reviewing session (`stress.py`)

**1. Is it the file?** No.

| the 94 walk-forward trades | trades | net per trade |
|---|---|---|
| all | 94 | +124 bps |
| within 6 hours of an artificial jump of the long file (a daylight-saving change, the splice) | 0 | |
| with a missing minute, or an entry or exit minute without volume | 0 | |
| without those where one minute makes more than half of the drop | 90 | +127 bps |

**2. Is it any violent hour, or the drop?** The drop.

| entries | net per trade |
|---|---|
| the same times, random sides | 95th percentile +60 bps; none of 20,000 draws reached +124 |
| the same 4-hour range, no fall behind it, within a year | -22 bps, that is -2 before costs |
| bought after an equally large rise | -95 bps [-175, -19] |

**3. Can it be filled?** This is the weak place.

| fills | 94 trades, net | ladder "4 h", 2018 on | ladder, 2023 on |
|---|---|---|---|
| the next minute's open (the report) | +124 bps | +18.1% a year, Sharpe 1.55 | +6.3%, 1.18 |
| the average price of the minute | +127 bps | | |
| the worst: bought at the entry minute's high, sold at the exit minute's low | +59 bps [-25, +148] | +8.1%, 0.79 | +0.8%, 0.18 |

The median entry minute has a range of 70 bps, against a fee of 10. Bitstamp traded a median of 720,000 dollars in that minute, 78,000 in
the thinnest tenth of the entries. So the order type decides whether today's version pays: an order spread over the minute keeps the
result, a market order into the spike does not.

**The interval.** The report's [+75, +192] resamples months. With the single trade as the unit it is [+37, +219]; by day [+53, +201].
The widest one is the honest one to quote. Sixteen of the 94 trades are shorts (2021, both sides); the 78 purchases made +141 bps
[+44, +250].

## What changes in the conclusion

The effect is real in the history: it is not the file, not the violence, and not the choice of a rule. Its size today is small (6 to 9% a
year for about 1% of the time) and lives inside the entry minute. The deciding data stay the same: Binance history and other coins.
