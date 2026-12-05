# nt398_hour_holds_s1: REPORT (funnel stage 1, CPU screen; NT-398, D-084 experiment 3)

> Written by the lead on 2026-12-05 from the text the `experimenter-maths` agent returned. The harness refuses a
> subagent's write of a report file. The content is the experimenter's, unchanged; only this note is the lead's.
> Lead's checks before writing it: the pass rule 1f962e30 (06:09:16 +0500) precedes the code 09fb0f1a and 0358c5e5
> (06:23) and the outputs f756516a (06:34); `git diff 1f962e30 nt398-s1 -- README.md` has one hunk, which only adds
> lines below "Tries log"; the decided numbers match `tables.txt`; the figure was looked at.

- **Question:** does any price-only side rule clear a gross edge of 20 bps per round trip at holds of 1 or 4 hours?
- **Setup:**
  - Data: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099…).
    - It was cut at block A-2's last OOS anchor (2026-09-22 08:37) before any feature was computed.
    - No later row was parsed.
  - Blocks: the same 14 disjoint dev OOS blocks as vol_sizing_s1 and NT-388 (144.4 days, 2026-01-07..09-22).
    - One stored cell per block (seed 0) supplies the block's anchors and bars, and its fold's training and calibration blocks.
    - Every arm reads prices only, so the seed does not matter.
  - Holds of 60 and 240 one-minute bars. One position at a time, next-open fills, a time exit after H bars.
- **Pass rule:** [README.md](README.md), committed alone as 1f962e30 (2026-12-05 06:09:16 +0500, pushed) before any result.
  - Code: 09fb0f1a and 0358c5e5. 0358c5e5 is a fix to analyze.py made before its first run.
  - 7297c6ef adds explain.py (after the verdicts) and a cosmetic figure fix.
  - Outputs: f756516a.
  - `results.json` records `code_head` 0358c5e5.
  - The power inputs the rule quotes (`power.py`, `power.json`) were computed before it, from the fitting blocks only.
- **Compute (CPU only, one process at a time, peak 0.49 GB):**

  | step | time |
  |---|---|
  | power inputs (training and calibration blocks only, no side applied) | seconds |
  | checks 1-4 | 359 s |
  | arms, grid, controls, exposure forms and references (about 90 backtests per block) | 73 s |
  | random-entry nulls (12 arms × 2 costs × 100 seeds × 14 blocks, one process) | 519 s |
  | analysis | 4 s |

- **Checks** ([checks.json](checks.json), [checks5.json](checks5.json)) all pass:
  1. The default strategy at cost 0 reproduces all 14 cells' stored `backtest/sharpe_net` and `backtest/total_return` exactly (difference 0).
  2. Every block is a dev OOS block that ends by 2026-09-22. Anchors, timestamps, closes, opens and the data's sha256 match.
  3. Causality: at 40 random anchors per block, each feature was recomputed from the rows up to the anchor alone, and each equals its full value.
     - r and z: equal exactly;
     - the HAR score: worst relative difference 4.8e-15;
     - the linear model: equal exactly.

     Training labels end before the calibration block, which ends before the OOS block.
  4. RV equals an exact `fsum` window sum.
  5. The engine:
     - every non-EOW trade holds exactly H bars;
     - the trades are the same at both costs;
     - every side arm shares its control's entries;
     - MOM, its grid lines and LIN enter at every flat bar where their side is not 0.

     One zero trailing-4-hour return in block A-3 shifted MOM-1h's entries by one bar against LONG-1h's. The rule allows this, and the check names it.

## Answer

1. **No price-only side rule reaches 20 bps per round trip at holds of 1 or 4 hours. No arm is a lead.**
   - The decided edges:

     | arm | E, bps |
     |---|---|
     | MOM-1h | -0.44 |
     | MOMG-1h | +0.21 |
     | REV-1h | +0.77 |
     | MOM-4h | +2.09 |

   - Both 95% upper bounds of every decided E are at most +8.0 bps (MOM-4h's fold t), and at most +5.1 at the 1-hour hold. So the screen does more than fail to show 20 bps: both intervals lie far below it.
   - At 10 bps per side every decided arm loses 10-39% of equity per 10-day block (net Sharpe -9 to -41). All four C2 comparisons are reversed.
2. **The side is still the binding constraint, now at hour holds too.**
   - On its own trades, every side rule earns less than always-long: all 6 paired differences are negative, with point estimates from -0.5 to -14.4 bps.
   - Hit rates are 0.47-0.56.
   - The ceiling is the edge with every side right. The decided rules capture -2% to +4% of their ceilings (28-57 bps), where 20 bps would need 35-71%.
3. **The fitted linear side model makes +1.4 bps (1 h) and +1.6 bps (4 h).** It is the closest price-only stand-in for the network at hour horizons. Its 1-hour line has a fold lower bound just above 0 (+0.13) and a bootstrap lower bound just below it (-0.02). The bar is 20 bps, ten times more.
4. **The only lines near or above 20 bps are long exposure in this year's predicted-volatile hours: drift, as in NT-388.**
   - MOMG-q05-4h (descriptive) has a point edge of +21.7 bps.
     - Always long on the same trades would make +29.4.
     - The August block A-3 (BTC +20.5%) carries 68% of its edge, and without A-3 it is +8.6.
   - Of the 22 descriptive lines, only LONGG-1h clears both lower bounds (+4.98 bps), and it is always long.
5. **Holding the side while it is unchanged** cuts turnover by about 4-5 times. Even so, the edge per round trip stays at or below +6.5 bps, and no such form pays at 10 bps.
6. **A concrete case for question L.** LONGG-1h has a net Sharpe at cost 0 of +3.25 [+0.20, +6.25], against +1.43 for buy-and-hold. At 10 bps it loses 7.9% per block.

## The 8 decided comparisons

How to read the table:
- **Columns:** the pooled point estimate; the 95% day-block bootstrap (154 units, 10,000 draws); the 95% fold-level t over the 14 blocks.
- **Pass:** the point is at least the minimum effect, and both lower bounds are above 0.
- **Reversed:** both upper bounds are below 0.

| id | statistic | point | day bootstrap | fold mean [t] (n) | blocks > 0 | min | verdict |
|---|---|---|---|---|---|---|---|
| C1.MOM-1h | E, bps | -0.44 | [-1.84, +0.96] | -0.44 [-2.04, +1.15] (14) | 7 | +20 | not shown |
| C2.MOM-1h | Sharpe − BHf, 10 bps | -41.79 | [-46.00, -37.69] | -43.88 [-49.00, -38.77] | 0 | +0.20 | REVERSED |
| C1.MOMG-1h | E | +0.21 | [-4.73, +5.09] | +0.04 [-4.26, +4.34] (14) | 6 | +20 | not shown |
| C2.MOMG-1h | Sharpe − BHf | -14.62 | [-18.72, -10.36] | -14.19 [-17.83, -10.54] | 0 | +0.20 | REVERSED |
| C1.REV-1h | E | +0.77 | [-2.44, +4.04] | +1.12 [-2.62, +4.87] (14) | 9 | +20 | not shown |
| C2.REV-1h | Sharpe − BHf | -19.81 | [-25.16, -14.78] | -20.51 [-27.42, -13.60] | 0 | +0.20 | REVERSED |
| C1.MOM-4h | E | +2.09 | [-3.38, +7.82] | +2.09 [-3.85, +8.02] (14) | 9 | +20 | not shown |
| C2.MOM-4h | Sharpe − BHf | -10.51 | [-14.42, -6.57] | -11.39 [-14.48, -8.30] | 0 | +0.20 | REVERSED |

C2's companion at cost 0 (Sharpe − BHf):

| arm | Sharpe − BHf at cost 0 [day bootstrap] |
|---|---|
| MOM-1h | -2.33 [-6.38, +1.71] |
| MOMG-1h | -2.07 [-5.90, +1.87] |
| REV-1h | -0.82 [-6.08, +4.14] |
| MOM-4h | -0.30 [-4.18, +3.70] |

## The arms and how each gets its side

- **One feature per hold:** the trailing log return r_L, with L = 240 (4 h) at the 1-hour hold and L = 1,440 (24 h) at the 4-hour hold.
- **z** is r_L in units of the trailing day's volatility.
- **Gate G:** NT-388's HAR large-move score is in its top 20% on the fold's calibration block.
- **Filter Z:** |z| is in its top 20% on the calibration block.

| arm | hold | enters when | side |
|---|---|---|---|
| MOM-1h (decided) | 60 | every flat bar | sign(r_240) |
| MOMG-1h (decided) | 60 | G | sign(r_240) |
| REV-1h (decided) | 60 | Z | -sign(r_240) |
| MOM-4h (decided) | 240 | every flat bar | sign(r_1440) |
| MOMG-4h (descriptive by power) | 240 | G | sign(r_1440) |
| REV-4h (descriptive by power) | 240 | Z | -sign(r_1440) |
| LONG / LONGG / LONGZ (controls) | both | as MOM / MOMG / REV | always long |

The pre-registered power rule left MOMG-4h and REV-4h descriptive. Their allowed half-widths were 20.5 and 18.3 bps, against the 14 bps the rule allowed.

## The edge and its decomposition (cost-0 trades, bps per round trip)

| arm | E [day bootstrap] | E fold [t] | ceiling | long twin | hit rate | long share | E long trades | E short trades | trades/day | sign-flip P(≥E) |
|---|---|---|---|---|---|---|---|---|---|---|
| MOM-1h | -0.44 [-1.84, +0.96] | [-2.04, +1.15] | 28.2 | +0.88 | 0.474 | 0.510 | +0.43 | -1.35 | 23.66 | 0.73 |
| MOMG-1h | +0.21 [-4.73, +5.09] | [-4.26, +4.34] | 44.9 | +4.98 | 0.482 | 0.528 | +4.93 | -5.05 | 5.28 | 0.47 |
| REV-1h | +0.77 [-2.44, +4.04] | [-2.62, +4.87] | 34.3 | +1.91 | 0.560 | 0.497 | +2.69 | -1.14 | 8.05 | 0.31 |
| MOM-4h | +2.09 [-3.38, +7.82] | [-3.85, +8.02] | 56.6 | +2.57 | 0.507 | 0.499 | +4.67 | -0.49 | 6.01 | 0.24 |
| MOMG-4h (descriptive) | +6.77 [-7.05, +20.28] | [-12.92, +23.83] | 81.8 | +12.71 | 0.493 | 0.517 | +18.83 | -6.15 | 2.01 | 0.16 |
| REV-4h (descriptive) | -7.76 [-18.94, +3.83] | [-16.15, +10.18] | 63.2 | +6.67 | 0.515 | 0.498 | -1.09 | -14.38 | 2.14 | 0.91 |
| LONG-1h | +0.86 [-0.65, +2.46] | [-0.75, +2.47] | 28.2 | +0.86 | 0.505 | 1 | +0.86 | | 23.66 | |
| LONGG-1h | +4.98 [+0.45, +9.39] | [+0.31, +8.11] | 44.9 | +4.98 | 0.521 | 1 | +4.98 | | 5.28 | |
| LONGZ-1h | +1.91 [-0.91, +4.82] | [-1.53, +4.97] | 34.3 | +1.91 | 0.514 | 1 | +1.91 | | 8.05 | |
| LONG-4h | +2.57 [-3.43, +8.86] | [-3.74, +8.89] | 56.6 | +2.57 | 0.506 | 1 | +2.57 | | 6.01 | |
| LONGG-4h | +12.71 [-0.58, +25.59] | [-1.34, +21.47] | 81.8 | +12.71 | 0.521 | 1 | +12.71 | | 2.01 | |
| LONGZ-4h | +6.67 [-4.76, +18.78] | [-12.97, +18.79] | 63.2 | +6.67 | 0.508 | 1 | +6.67 | | 2.14 | |

**Paired edge differences: each side arm minus its always-long control, on the same trades** (descriptive):

| difference | point, bps | bootstrap | fold t |
|---|---|---|---|
| MOM-1h − LONG-1h | -1.30 | [-3.28, +0.64] | [-2.71, +0.10] |
| MOMG-1h − LONGG-1h | -4.77 | [-10.62, +1.31] | [-8.30, -0.03] |
| REV-1h − LONGZ-1h | -1.14 | [-5.93, +3.49] | [-6.89, +5.70] |
| MOM-4h − LONG-4h | -0.49 | [-7.82, +6.98] | [-5.25, +4.28] |
| MOMG-4h − LONGG-4h | -5.94 | [-21.61, +9.61] | [-17.12, +7.91] |
| REV-4h − LONGZ-4h | -14.43 | [-34.25, +3.81] | [-31.63, +19.84] |

In predicted-volatile hours, BTC rose about 5 bps per hour on these blocks. MOMG's long trades gained that (+4.93), and its short trades lost it (-5.05), so its side added nothing.

## The material line (D-084 reading 2), both costs

How to read the table:
- **Net Sharpe** is pooled over the 14 blocks, with its 95% day-bootstrap interval.
- **P&L** is the mean per 10-day block, with its 95% t interval.
- **Max drawdown** is per block: the mean and the worst block.
- **BHf** is buy-and-hold at the arm's exposure.
- **Null pct** is the arm's percentile among 100 random-entry runs at the same frequency, hold and size, by net Sharpe and by gross return, as a mean over blocks.

| arm | cost | net Sharpe | P&L per block | max DD mean / worst | exposure | BHf Sharpe | null pct Sharpe / gross |
|---|---|---|---|---|---|---|---|
| MOM-1h | 0 | -0.90 [-3.77, +1.95] | -1.09% [-4.90, +2.73] | 8.20% / 14.42% | 0.984 | +1.43 | 48 / 48 |
| MOM-1h | 10 | -40.54 [-44.00, -37.26] | -39.31% [-41.66, -36.97] | 39.70% / 47.44% | 0.985 | +1.26 | 48 / 48 |
| MOMG-1h | 0 | +0.16 [-2.99, +3.30] | +0.10% [-2.55, +2.75] | 5.79% / 13.09% | 0.219 | +2.23 | 50 / 48 |
| MOMG-1h | 10 | -12.55 [-15.77, -9.32] | -10.21% [-12.90, -7.51] | 11.75% / 22.91% | 0.219 | +2.07 | 82 / 48 |
| REV-1h | 0 | +0.77 [-2.47, +4.06] | +0.65% [-2.44, +3.75] | 6.23% / 13.34% | 0.335 | +1.59 | 57 / 58 |
| REV-1h | 10 | -18.39 [-22.00, -14.83] | -14.72% [-17.87, -11.57] | 15.97% / 25.21% | 0.336 | +1.42 | 75 / 58 |
| MOM-4h | 0 | +1.13 [-1.81, +4.19] | +1.28% [-2.48, +5.05] | 6.79% / 10.52% | 0.996 | +1.43 | 53 / 53 |
| MOM-4h | 10 | -9.25 [-12.35, -6.07] | -10.54% [-13.87, -7.21] | 13.47% / 18.40% | 0.997 | +1.26 | 53 / 53 |
| MOMG-4h | 0 | +1.54 [-1.56, +4.63] | +1.51% [-2.72, +5.75] | 5.21% / 12.87% | 0.331 | +1.94 | 52 / 52 |
| MOMG-4h | 10 | -2.95 [-6.06, +0.14] | -2.63% [-6.53, +1.27] | 7.07% / 15.13% | 0.332 | +1.77 | 59 / 52 |
| REV-4h | 0 | -2.26 [-5.55, +1.05] | -1.67% [-4.64, +1.30] | 5.90% / 19.16% | 0.356 | +1.93 | 47 / 47 |
| REV-4h | 10 | -8.00 [-11.35, -4.68] | -5.88% [-9.24, -2.52] | 8.43% / 22.50% | 0.356 | +1.76 | 50 / 46 |
| LONG-1h | 0 / 10 | +1.81 / -37.95 | +2.12% / -37.34% | | 0.984 | | 55 / 55 |
| LONGG-1h | 0 / 10 | +3.25 [+0.20, +6.25] / -9.51 | +2.77% [-0.51, +6.06] / -7.87% | 4.47% / 10.04% (mean, 0 / 10) | 0.219 | | 66 / 68 at cost 0 |
| LONGZ-1h | 0 / 10 | +1.90 / -17.33 | +1.59% / -13.99% | | 0.335 | | 58 / 59 |
| LONG-4h | 0 / 10 | +1.39 / -9.00 | +1.62% / -10.24% | | 0.996 | | 54 / 54 |
| LONGG-4h | 0 / 10 | +2.88 / -1.62 | +2.66% / -1.53% | | 0.331 | | 59 / 59 |
| LONGZ-4h | 0 / 10 | +1.94 / -3.86 | +1.58% / -2.84% | | 0.356 | | 51 / 51 |
| buy-and-hold (BH-1) | 0 | +1.43 [-1.69, +4.61] | +1.67% [-2.47, +5.81] | 7.01% | 1 | | |
| buy-and-hold (BH-1) | 10 | +1.26 [-1.88, +4.44] | +1.47% [-2.67, +5.61] | 7.02% | 1 | | |
| CQ-1, the default strategy (quoted from NT-388) | 0 | +2.34 [-0.57, +5.43] | +1.93% [-0.84, +4.70] | 4.99% | | | |
| CQ-1, the default strategy (quoted from NT-388) | 10 | -96.98 [-104.17, -90.26] | -58.02% [-66.37, -49.67] | 58.05% | | | |

How to read three columns:
- **Null Sharpe percentiles of 75-90 at 10 bps are an artefact, as in NT-388.** When costs dominate, trades in volatile periods have a larger sd, so their negative Sharpe is less negative. Read the gross percentile instead: it is 46-58 for every side arm, which is random entry.
- **The fixed-hold form overstates turnover** for a side that persists. The exposure forms below show the same side held while it is unchanged.
- **The gate's realised OOS rate was 16.1% on average (7.5-33.9% by block)**, against 20% on the calibration block. The filter fired on 19.7% of bars at 1 hour (15.5-25.6%) and on 21.3% at 4 hours (6.0-39.4%).

## Power against the pre-registered estimates

Half-widths of E in bps: day bootstrap / fold t.

| arm | estimate (no skill) | realised |
|---|---|---|
| MOM-1h | 1.67 / 1.85 | 1.40 / 1.60 |
| MOMG-1h | 4.47 / 4.96 | 4.91 / 4.30 |
| REV-1h | 3.43 / 3.84 | 3.24 / 3.75 |
| MOM-4h | 6.40 / 7.05 | 5.60 / 5.94 |
| MOMG-4h (x 1.4 allowed: 20.5) | 12.90 / 14.65 | 13.67 / 18.38 |
| REV-4h (x 1.4 allowed: 18.3) | 11.52 / 13.07 | 11.39 / 13.17 |

The calculation held. MOMG-4h's realised fold-level half-width (18.4) needed the allowance, as the rule expected. C2's realised half-widths were 3.1-6.9.

## The grid, the linear model and the exposure forms (descriptive)

- **MOM lookbacks** (E, bps):

  | lookback | 1-hour hold | 4-hour hold |
  |---|---|---|
  | L60 | -1.52 [-2.91, -0.16] | -0.70 |
  | L240 | -0.44 (decided) | +0.36 |
  | L1440 | +0.50 | +2.09 (decided) |

  The trailing hour reverses slightly over the next hour (bootstrap upper bound below 0, fold upper bound +0.14).
- **MOMG by gate share q:**

  | q | 1-hour hold | 4-hour hold |
  |---|---|---|
  | 50% | +1.67 | +3.90 |
  | 20% | +0.21 | +6.77 |
  | 5% | -3.96 | +21.70 [-3.85, +46.27] |

  The q = 5% line at 4 hours has a long twin of +29.42 (X1).
- **REV by filter level p:**

  | p | 1-hour hold | 4-hour hold |
  |---|---|---|
  | 0.50 | +0.07 | -4.61 |
  | 0.80 | +0.77 | -7.76 |
  | 0.95 | +1.45 | -19.97 [-38.04, -1.41] |

  The p = 0.95 line at 4 hours has a long twin of +20.31 (X1).
- **The linear side model:**

  | line | E [bootstrap] | fold t | long twin | hit rate | net Sharpe, cost 0 / 10 bps |
  |---|---|---|---|---|---|
  | LIN-1h | +1.41 [-0.02, +2.90] | [+0.13, +2.69] | +0.86 | 0.523 | +2.95 / -36.84 |
  | LIN-4h | +1.57 [-4.25, +7.50] | [-2.27, +5.40] | +2.57 | 0.533 | |

- **Exposure forms** (the side held while unchanged, re-decided every H bars):

  | line | edge per round trip, bps | fills/day | P&L summed over 14 blocks, 10 bps | net Sharpe, 10 bps |
  |---|---|---|---|---|
  | MOM-X-1h | -1.90 | 6.1 | -179% | -11.3 |
  | MOMG-X-1h | -2.72 | 3.4 | -63% | -6.4 |
  | REV-X-1h | +4.89 (fold [-1.06, +11.90]) | 4.2 | -45% | -5.1 |
  | MOM-X-4h | +6.47 | 1.3 | -26% | -1.56 [-4.59, +1.53] |
  | MOMG-X-4h | -9.17 | 1.4 | -30% | -3.4 |
  | REV-X-4h | -5.66 | 1.1 | -20% | -2.4 |

## Exploratory (after the verdicts; README tries log; no verdict)

- **X1, the two 4-hour lines near ±20 bps:**

  | line | E, bps | trades | long twin | side minus long twin | A-3's share of the edge | E without A-3 |
  |---|---|---|---|---|---|---|
  | MOMG-q05-4h | +21.70 | 119 | +29.42 | -7.72 | 68% (BTC +20.5% in that block) | +8.55 |
  | REV-p95-4h | -19.97 | 126 | +20.31 | -40.28 | 65% (short on all 18 of its A-3 trades) | -8.15 |

  Both lines are the August drift, not side information. NT-388 X2 saw the same.
- **X2:** of the 22 descriptive fixed-hold lines:
  - LONGG-1h is the only one that clears both lower bounds, and it is always long;
  - none has both upper bounds below 0;
  - one has a point edge of at least 20 bps (MOMG-q05-4h).

  By chance one would expect about 0.55 per side, if the lines were independent; they are not.

## Tries (D-072)

- **Decided:** 8 comparisons (4 arms × C1 and C2).
- **Descriptive:**
  - 22 fixed-hold lines: 2 underpowered 4-hour arms, 4 lookback lines, 8 level lines, 6 controls and 2 LIN lines;
  - 6 exposure forms;
  - the decomposition of the 12 arms;
  - 6 sign-flip nulls;
  - 6 paired differences;
  - random-entry nulls for 12 arms × 2 costs;
  - Sharpe − BHf at cost 0 for 12 arms;
  - per-block tables and realised gate and filter rates.
- **Exploratory after the verdicts:** X1 (2 lines), X2.
- **Design space covered:**
  - 3 side rules: trend, trend in predicted-volatile hours, contrarian on large moves;
  - 3 lookbacks;
  - 3 gate levels and 3 filter levels;
  - 1 fitted linear model;
  - 2 holds;
  - the held form;
  - 2 costs.

## Deviations

There are none from the README's definitions. Notes:
- **A-3.** One zero trailing-4-hour return at a decision bar shifted MOM-1h's entries by one bar relative to LONG-1h from that bar on. So MOM-1h − LONG-1h is not on identical trades in A-3. Check 5 names this, and the long twin is exact.
- **Nulls.**
  - A control reuses its arm's 100 draws when their matched rate, hold and size are equal, since the null depends only on them. LONG-1h on A-3 got its own draws.
  - On A-10 every side arm's cost-0 null was also computed by `random_same_frequency` itself and was equal.
- **LIN's inputs** add 1e-14 inside the two logarithms, as NT-388's HAR inputs do. This is numerically irrelevant: RV is about 1e-7.
- **Process.**
  - `checks.py` and the arms part of `run_screen.py` ran from the working tree a few minutes before the code commit 09fb0f1a. The committed files are the ones that ran.
  - The only edit between the arms run and that commit rewrote the null functions, and the nulls then ran from the committed version.
  - The analysis ran after 0358c5e5.
- **CQ-1** is quoted from NT-388's `results.json`, not re-run, because it reads the network and its seeds.
- **Independence.** The day bootstrap treats days as independent, and the fold t treats blocks as independent, yet the set A and set B blocks of one fold are adjacent. That is why the rule needs both intervals.

## Folds and months

- **Scored:** the same 14 OOS blocks as vol_sizing_s1 and NT-388.
  - Set A, folds -10..-2: 01-07..01-17, 02-07..02-17, 03-10..03-20, 04-10..04-20, 05-11..05-21, 06-11..06-21, 07-12..07-22, 08-12..08-22, 09-12..09-22 (2026).
  - Set B, folds -10..-6: 01-17..01-28, 02-17..02-28, 03-20..03-31, 04-20..04-30, 05-21..05-31.
- **Read for fitting only:** each fold's training block (the HAR and linear models) and its calibration block (every threshold).
  - The power inputs were computed on the calibration blocks, side-free.
- **Not read:** the lockbox (test fold -1). No row after 2026-09-22 08:37 was parsed.
- The roughly 222 unscored days before the lockbox stay unscored.

## What it means for the backlog (recommendation)

- **Stop this line at stage 1. Run no stage 2 on the GPU for side prediction at 1-4 hour holds.**
  - Price-only side information at these holds is bounded far below the bar. The four decided rules' upper bounds are at most +8 bps, and at most +5 at 1 hour.
  - No rule beats always-long on its own trades.
  - The multi-scale logistic, the closest price-only stand-in for a network, makes +1.4 to +1.6 bps.
  - At 15 minutes the network was level with a 13-feature logistic (acc_recheck_v1, NT-309). Reaching 20 bps would need roughly ten times the side information any price rule shows here.
- **Stage 2, if the lead wants it anyway** (estimates):
  - the default network with horizons of about 60, 120 and 240 minutes (configuration, D-022);
  - a window or learned indicator periods long enough to see a 4-24 hour trend;
  - 1 seed on at least 5 dev folds of the Binance timed layout. At the funnel's about 6.2 minutes per cell, that is roughly 30-60 GPU-minutes for 5-9 cells, more if the window grows;
  - plus an implementer check that the scorer, the strategies and the purge gap (max(2 × 240, W + 240) bars) handle hour horizons.

  Not recommended on this evidence.
- **What remains of the hour-scale route:**
  - (a) Long exposure in HAR-predicted volatile hours has now shown three times (vol_sizing_s1 E2, NT-388, here LONGG). It is one year's drift, and the August block carries most of it. It is a hypothesis for a new pre-registered screen on 2022-2025 Binance minutes, if question B brings them.
  - (b) Lower costs: the edges here are 0-6 bps per round trip, so even 2 bps per side would take most of them.
  - (c) Holds of days: 10-day blocks cannot resolve them.
- **Question L:** LONGG-1h ranks above buy-and-hold and the default strategy at cost 0 (net Sharpe +3.25), yet loses 7.9% per block at 10 bps. This is the third case this week where a cost-0 ranking would promote a rule that cannot pay.

## Files

All in `runs/experiments/nt398_hour_holds_s1/`:
- **The pass rule and tries log:** README.md.
- **The code:** power.py, nt398_lib.py, checks.py, run_screen.py, analyze.py, explain.py, figure.py.
- **The outputs:** power.json, checks.json, checks5.json, cells.json, nulls.json, results.json, tables.txt, explain.json, explain.txt, nt398_hour_holds_s1.png.

The per-block per-bar arrays and trade tables (83 MB) stay outside the repository, in `D:/Разобрать/nt/nt398_scratch` (`NT398_SCRATCH`). `run_screen.py` rebuilds them in about 1.5 minutes, plus about 9 minutes for the nulls.
