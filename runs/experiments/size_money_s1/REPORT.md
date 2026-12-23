# REPORT: size_money_s1, is the forecast of the size of moves worth money by itself? (funnel stage 1, CPU, 2026-12-23)

**Answer: not shown.** An account that holds less bitcoin on days forecast to be wild had a Sharpe ratio of 1.01 after costs, against 1.16 for simply holding, over 6.5 years. Every point
estimate is below holding, but none of the differences is outside its noise. The forecast is good (0.66 correlation with the realised volatility of the next day, against 0.47 for a 30-day mean)
and it did lower the risk: 9% less than a constant share of the same average size. The days forecast to be wildest had the highest mean return (+42 bps, standard error 21), but the difference
from the other days is within noise (+27 bps, 95% interval -9 to +65). Holding less on them cost about 8 to 10% a year by the point estimate, from nothing to 19% by the interval (`noise.py`).

Plan and script committed before any number (441b7d14, and one line of the script corrected in 6625a37f); run at 11:20, 14 seconds. **Checked independently at 11:59** (`qa-deep`): the numbers
and the causality hold; two sentences here were too strong ("every sign points the other way", "the wildest days also paid best") and are corrected. Its author had recomputed it with separate
code on daily bars (`check.py`): +46.7%, +54.7% and +69.7% a year, D1 -0.11, D2 -0.09.

**D1 depends a little on how the returns inside a day are added up** (`noise.py`): summed, as the rule says, -0.15 [-0.37, +0.06]; compounded, -0.11 [-0.31, +0.09]. It fails both ways.

| 2019-01-01 to 2025-07-20, 10 bps per side | a year | Sharpe | volatility | largest drawdown | average share of bitcoin | turnover a year |
|---|---|---|---|---|---|---|
| `hold` | +69.5% | 1.16 | 65% | 77% | 1.00 | 0.2 |
| `har`, target 50% | +46.8% | 1.01 | 48% | 72% | 0.82 | 19.8 |
| `naive`, target 50% | +54.6% | 1.10 | 51% | 73% | 0.82 | 1.7 |

| test | difference of Sharpe ratios | rule | |
|---|---|---|---|
| D1, the size forecast pays (`har` - `hold`) | -0.15 [-0.37, +0.06] | at least +0.10, lower bound above 0 | **fails** |
| D2, a better forecast pays more (`har` - `naive`) | -0.08 [-0.29, +0.10] | lower bound above 0 | **fails** |

Before costs `har` has 1.05, so costs are not the reason.

## Why

| days by the forecast, in fifths | forecast volatility | realised | bitcoin's mean return on such a day |
|---|---|---|---|
| calmest | 33% | 40% | +24 bps (standard error 10) |
| second | 46% | 58% | +6 (14) |
| third | 56% | 57% | +19 (14) |
| fourth | 69% | 73% | +10 (18) |
| wildest | 110% | 86% | **+42 (21)** |

- Sizing pays when wild days do not pay more than calm ones. Here the wildest fifth had the highest mean, but the fifths are not in order (+6 and +10 in the second and the fourth against +24
  in the calmest), and the wildest fifth cannot be told from the rest: +27 bps, 95% interval -9 to +65.
- The same pattern as in `vol_sizing_s1` (144 days of 2026, hourly decisions): less risk per unit of exposure, and a timing term that costs more.

**Against the same average share held constantly** (`extra.py`, after the results, exploratory):

| | a year | Sharpe | largest drawdown |
|---|---|---|---|
| `har`, target 50%, average share 0.82 | +46.8% | 1.01 | 72% |
| 0.82 held constantly | +59.2% | 1.16 | 69% |
| `har`, target 30%, average share 0.56 | +34.1% | 1.05 | 53% |
| 0.56 held constantly | +42.2% | 1.16 | 54% |

Who wants smaller drawdowns gets them by holding less bitcoin, with no forecast. (The constant share is put back at every bar without costs, which flatters it a little.)

## What it means

- The forecast of the size stays useful where the size itself is the product: honest intervals, the probability of a large move, limits and stops. That it is
  a trading signal for a spot account was not shown.
- Repairing the variance head (NT-438, NT-457) improves the forecast. This study gives no reason to expect profit from it.

## Limits

- One coin and one history, in which bitcoin rose 32-fold; every slow strategy of the night has seen it. In a history where wild days are mostly falls the answer could turn. 2022 was
  such a year: `har` lost 59%, holding 64%.
- Power as planned: the standard error of D1 was 0.11, so a true gain of +0.15 would pass in about one of four tries. "Not shown" is not "impossible".
- One decision a day, long only, no leverage. An account that may borrow in calm times was not looked at.
- Targets of 30% and 70%: 1.05 and 1.08, both below holding.

## The hub's table

Net Sharpe ratio (daily) and mean P&L of a 10-day block, 2019-01-01 to 2025-07-20, for an account that holds its coins; 95% intervals, blocks of 20 days resampled (`../hyp_night_v1/cards.py`,
`material.json`; picture: `size_money_s1.png`).

| | Sharpe, 0 bps | Sharpe, 10 bps per side | P&L per 10-day block, 0 bps | 10 bps per side |
|---|---|---|---|---|
| `har` | +1.05 [+0.17, +1.93] | +1.01 [+0.13, +1.89] | +1.50% [+0.31, +2.61] | +1.45% [+0.25, +2.56] |
| buy and hold | +1.16 [+0.30, +2.02] | +1.16 [+0.30, +2.02] | +2.10% [+0.51, +3.58] | +2.10% [+0.51, +3.58] |

Files: `run.py` -> `out/report.json`, `out/report.txt`; `extra.py` -> `out/extra.json`, `out/extra.txt`; `noise.py` -> `out/noise.json`, `out/noise.txt`; `check.py` prints the recomputation.
