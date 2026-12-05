# nt388_big_moves_s1: REPORT (funnel stage 1, CPU screen; NT-388, D-084 experiment 2)

> Written by the lead on 2026-12-05 from the text the `experimenter-maths` agent returned. The harness refuses a
> subagent's write of a report file. The content is the experimenter's, unchanged; only this note is the lead's.
> Lead's checks before writing it: the pass rule 2b3ec030 (2026-12-04 18:34:11 +0500) precedes the code 64870781 and
> the outputs e9d90291 (2026-12-05 05:37:10 +0500); `git diff 2b3ec030 e9d90291 -- README.md` has one hunk, which only
> adds lines below "Tries log"; the figure was looked at.

- **Question:** is there a rule that trades rarely, only when a large move is predicted, with a gross edge per round trip large enough to survive 10 bps per side?
- **Setup:**
  - Data: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099…), the Binance timed layout, 60-bar window, horizons 10/15/20 minutes.
  - Network: the default network (the D-073 bundle), as the 24 `hygiene` cells of funnel_night_v1:
    - set A: folds -10..-2, seed 0;
    - set B: folds -10..-6, seeds 0-2.
  - Blocks: the same 14 disjoint dev OOS blocks as vol_sizing_s1, 144.4 days, 2026-01-07..09-22.
- **Pass rule:** [README.md](README.md), committed alone as 2b3ec030 (2026-12-04 18:34:11 +0500, pushed) before any result. Code is 64870781 and outputs are e9d90291. `results.json` records `code_head` 2b3ec030, the HEAD when the analysis ran with the scripts not yet committed; the scripts that produced every output were committed unchanged as 64870781.
- **Compute (CPU only):**

  | step | time |
  |---|---|
  | checks | 2 min 50 s |
  | arms, grid and references (116 backtests per cell) | 203 s |
  | random-entry nulls (20,800 backtests, one process, peak 0.47 GB) | 525 s |
  | analysis | about 40 s |

  The first nulls run (three worker processes) was killed after 3 cells by the 2026-12-04 18:50 machine pause (D-085). It was re-run as one process; no definition changed.
- **Checks** ([checks.json](checks.json), [checks5.json](checks5.json)) all pass:
  1. The default strategy at cost 0 reproduces all 24 stored `backtest/sharpe_net` and `backtest/total_return` values exactly (difference 0).
  2. Every block is a dev OOS block that ends by 2026-09-22; timestamps, closes and the data's sha256 match.
  3. Causality: at 40 random anchors per block, every price signal recomputed from the rows up to the anchor equals its full-file value (worst relative difference 1e-14). Train labels end before the cal block, which ends before the OOS block.
  4. RV equals an exact `fsum` window sum (worst relative difference 1.2e-9).
  5. The engine:
     - every non-EOW trade holds exactly H bars;
     - the trades are the same at both costs;
     - H-LONG, H-NETm and H-REVa share their entries in 23 of 24 cells; in A-3 s0 a side rule gives no side at one H-LONG entry, which the check allows;
     - the seed-independent arms trade identically on the three seeds of each set B block.

## Answer

1. **No rule reaches 20 bps per round trip. No arm is a lead.**
   - The best decided arm is the direction-free control H-LONG, at +4.8 bps.
   - Every rule that picks a side is at or below 0.
   - At 10 bps per side every arm loses 3-8% of equity per 10-day block (net Sharpe -9 to -20), so every C2 is reversed.
2. **The gate works; the side is the binding constraint.**
   - The gate roughly doubles the move per trade. The oracle ceiling (the edge with every side right) is 28-33 bps on the gated 15-bar trades. That compares with about 15 bps for an average 15-minute move (acc_recheck_v1) and 15.5 bps on the default strategy's trades.
   - 20 bps would need 61-70% of the ceiling. The arms capture between -8% (H-NET) and +17% (H-LONG). Hit rates are 0.43-0.55.
   - The trades of every arm rose on average: the long twin is +3.4 to +5.6 bps. Every side rule turned that drift into about 0 or less, with point estimates 3.9-7.1 bps below always-long.
   - For the network's median split (same trades as H-LONG) and for the breakout, both intervals of that difference exclude 0 (descriptive).
3. **The only signal near the bar is drift, not skill.**
   - H-LONG's edge comes from BTC rising in the windows HAR expected to be volatile: +4.8 bps per 15 bars there, against BTC's average of +0.17 bps (X2). This matches vol_sizing_s1 E2.
   - It is uneven: the August block A-3 carries 45% of it, and without A-3 and A-2 the edge is +3.0 bps.
4. **A cost-0 yardstick would rank this rule high.** At cost 0, H-LONG has a net Sharpe of +4.70 [+1.79, +7.47] with a 2.3% mean drawdown, against buy-and-hold +1.43 and the default strategy +2.34. At 10 bps it loses 6.7% per block. This is a concrete case for question L.

## The 12 decided comparisons (q = 5%, H = 15)

- **Columns:** the pooled point estimate; the 95% day-block bootstrap (154 units, 10,000 draws); the 95% fold-level t over the 14 blocks.
- **Pass:** point at least the minimum effect and both lower bounds above 0.
- **Reversed:** both upper bounds below 0.

| id | statistic | point | day bootstrap | fold mean [t] (n) | blocks > 0 | min | verdict |
|---|---|---|---|---|---|---|---|
| C1.H-LONG | E, bps | +4.83 | [+2.05, +7.39] | +6.04 [+1.41, +10.67] (14) | 10 | +20 | not shown |
| C2.H-LONG | Sharpe − BHf, 10 bps | -17.29 | [-22.23, -11.44] | -13.52 [-20.47, -6.58] | 1 | +0.20 | REVERSED |
| C1.H-NET | E | -2.25 | [-4.85, +1.29] | +2.71 [-5.05, +10.46] (14) | 8 | +20 | not shown |
| C2.H-NET | Sharpe − BHf | -23.03 | [-31.04, -13.84] | -16.99 [-27.40, -6.59] | 2 | +0.20 | REVERSED |
| C1.H-REV | E | -1.53 | [-6.04, +4.23] | +4.83 [-8.20, +17.85] (14) | 9 | +20 | not shown |
| C2.H-REV | Sharpe − BHf | -15.50 | [-22.10, -7.86] | -10.60 [-18.80, -2.40] | 4 | +0.20 | REVERSED |
| C1.H-BRK | E | -1.16 | [-8.54, +4.68] | -1.83 [-10.04, +6.37] (13) | 5 | +20 | not shown |
| C2.H-BRK | Sharpe − BHf | -12.91 | [-17.54, -7.53] | -10.16 [-16.12, -4.20] | 2 | +0.20 | REVERSED |
| C1.N-NET | E | -0.06 | [-2.92, +3.21] | -0.44 [-5.50, +4.63] (14) | 7 | +20 | not shown |
| C2.N-NET | Sharpe − BHf | -21.87 | [-28.87, -14.36] | -18.40 [-26.95, -9.84] | 0 | +0.20 | REVERSED |
| C1.R-REV | E | -0.33 | [-6.03, +6.26] | +7.04 [-9.98, +24.06] (14) | 8 | +20 | not shown |
| C2.R-REV | Sharpe − BHf | -12.87 | [-18.97, -5.84] | -8.81 [-15.57, -2.05] | 3 | +0.20 | REVERSED |

H-BRK made no trade on A-4, so its E fold line has 13 blocks.

## The arms and how each gets its side

Every gate is the top 5% of its score over the fold's calibration block. Every arm exits at time, 15 bars after entry, with no stop.

| arm | gate | side |
|---|---|---|
| H-LONG | HAR logistic P(\|r15\| > 20 bps), fitted on the training block | always long (the direction-free control) |
| H-NET | HAR | the network's calibrated weighted P(up) beyond `calibrated_quantile`'s cal lines (0.9 / 0.1) |
| H-REV | HAR | against the trailing 15-bar move, when \|z15\| is at least its cal 0.8 quantile |
| H-BRK | HAR arms a 15-bar watch | the side of the first close at least 1 trailing sigma (sqrt(RV60) x sqrt(15)) away |
| N-NET | the network's h1 sigma over the close | as H-NET |
| R-REV | trailing RV60 (fitting-free) | as H-REV |

## The edge and its decomposition (cost-0 trades, bps per round trip)

| arm | E [day bootstrap] | ceiling | long twin | hit rate | long share | trades/day | sign-flip P(≥E) | break-even per side |
|---|---|---|---|---|---|---|---|---|
| H-LONG | +4.83 [+2.05, +7.39] | 29.2 | +4.83 | 0.548 | 1.000 | 4.66 | 0.0002 | +2.41 |
| H-NET | -2.25 [-4.85, +1.29] | 29.0 | +4.61 | 0.495 | 0.392 | 4.17 | 0.93 | -1.12 |
| H-REV | -1.53 [-6.04, +4.23] | 31.8 | +4.74 | 0.525 | 0.436 | 2.26 | 0.76 | -0.77 |
| H-BRK | -1.16 [-8.54, +4.68] | 30.9 | +5.59 | 0.433 | 0.563 | 1.49 | 0.65 | -0.58 |
| N-NET | -0.06 [-2.92, +3.21] | 28.4 | +3.40 | 0.515 | 0.475 | 4.55 | 0.51 | -0.03 |
| R-REV | -0.33 [-6.03, +6.26] | 32.7 | +5.06 | 0.550 | 0.422 | 1.74 | 0.56 | -0.17 |
| H-NETm (median split, descriptive) | -1.52 [-4.34, +1.58] | 29.2 | +4.83 | 0.498 | 0.413 | 4.66 | 0.86 | -0.76 |
| H-REVa (every gated bar, descriptive) | +0.88 [-2.72, +4.62] | 29.2 | +4.86 | 0.543 | 0.460 | 4.65 | 0.27 | +0.44 |
| CQ-1, the default strategy with its own exits (reference) | +0.40 [-0.09, +0.92] | 15.5 | +0.16 | 0.586 | 0.488 | 46.3 | | +0.20 |

**Paired edge differences** (same day draws; descriptive; bootstrap, then fold t):

| difference | point, bps | bootstrap | fold t (n) |
|---|---|---|---|
| H-NET − H-LONG | -7.08 | [-11.06, -2.01] | [-9.61, +2.94] |
| H-NETm − H-LONG (same trades) | -6.35 | [-10.83, -1.57] | [-9.90, -0.04] |
| H-REV − H-LONG | -6.36 | [-11.86, +0.51] | [-13.20, +10.77] |
| H-REVa − H-LONG (same trades) | -3.94 | [-8.92, +1.03] | [-12.88, +4.51] |
| H-BRK − H-LONG | -5.99 | [-12.73, -0.37] | [-15.37, -1.14] (13) |
| N-NET − H-NET | +2.19 | [-1.05, +5.34] | [-8.09, +1.80] |
| R-REV − H-REV | +1.20 | [-2.32, +4.75] | [-7.34, +11.76] |
| H-NET − H-NETm (the cal lines against the median split) | -0.73 | [-3.13, +1.89] | [-0.78, +4.06] |

## The material line (D-084 reading 2), both costs

- **Net Sharpe** is pooled, with its 95% day-bootstrap interval.
- **P&L** is the mean per 10-day block with its 95% t interval.
- **Max drawdown** is per block, mean and worst.
- **BHf** is buy-and-hold at the arm's exposure, per block.
- **Null pct** is the arm's percentile among 100 random-entry runs at the same frequency, holding time and size, by net Sharpe and by gross return: mean over blocks.

| arm | cost | net Sharpe | P&L per block | max DD mean / worst | exposure | BHf Sharpe | null pct Sharpe / gross |
|---|---|---|---|---|---|---|---|
| H-LONG | 0 | +4.70 [+1.79, +7.47] | +2.39% [-0.11, +4.88] | 2.30% / 3.73% | 0.049 | +3.38 | 69 / 73 |
| H-LONG | 10 | -14.02 [-17.51, -10.46] | -6.72% [-11.35, -2.09] | 7.76% / 29.83% | 0.049 | +3.27 | 97 / 73 |
| H-NET | 0 | -2.07 [-4.84, +1.10] | -0.93% [-3.04, +1.18] | 3.26% / 13.47% | 0.043 | +3.50 | 49 / 50 |
| H-NET | 10 | -19.63 [-25.22, -13.90] | -8.32% [-14.98, -1.65] | 8.99% / 43.71% | 0.043 | +3.40 | 95 / 49 |
| H-REV | 0 | -0.88 [-3.47, +2.28] | -0.33% [-2.15, +1.48] | 2.57% / 9.55% | 0.024 | +3.50 | 56 / 57 |
| H-REV | 10 | -12.11 [-16.04, -7.89] | -4.63% [-8.79, -0.48] | 5.42% / 27.04% | 0.024 | +3.39 | 89 / 57 |
| H-BRK | 0 | -0.53 [-3.68, +2.16] | -0.18% [-1.25, +0.90] | 2.05% / 4.79% | 0.016 | +3.57 | 43 / 40 (13 blocks) |
| H-BRK | 10 | -9.43 [-12.89, -6.15] | -3.17% [-5.02, -1.31] | 3.91% / 12.96% | 0.016 | +3.47 | 83 / 40 (13 blocks) |
| N-NET | 0 | -0.05 [-2.92, +3.12] | +0.00% [-2.11, +2.11] | 2.92% / 14.18% | 0.047 | +3.03 | 52 / 52 |
| N-NET | 10 | -18.95 [-23.21, -14.55] | -8.44% [-14.12, -2.76] | 9.06% / 38.26% | 0.047 | +2.92 | 90 / 52 |
| R-REV | 0 | -0.15 [-2.91, +3.07] | -0.04% [-1.66, +1.58] | 2.10% / 8.95% | 0.018 | +3.31 | 57 / 57 |
| R-REV | 10 | -9.67 [-12.98, -6.07] | -3.44% [-6.66, -0.22] | 4.14% / 21.06% | 0.018 | +3.20 | 87 / 57 |
| buy-and-hold (BH-1) | 0 | +1.43 [-1.71, +4.60] | +1.67% [-2.47, +5.81] | 7.01% / 9.89% | 1 | | |
| buy-and-hold (BH-1) | 10 | +1.26 [-1.89, +4.43] | +1.47% [-2.67, +5.61] | 7.02% / 9.90% | 1 | | |
| CQ-1 (default strategy) | 0 | +2.34 [-0.57, +5.43] | +1.93% [-0.84, +4.70] | 4.99% / 13.52% | | | |
| CQ-1 (default strategy) | 10 | -96.98 [-104.17, -90.26] | -58.02% [-66.37, -49.67] | 58.05% / 85.68% | | | |

**How to read three columns:**
- **The null's Sharpe percentile at 10 bps (83-97) is an artefact.** When costs dominate, an arm whose trades fall in volatile periods has a larger sd, so its negative Sharpe is less negative than that of random entries in calm periods (vol_sizing_s1 E4). Read the gross-return percentile, which is 40-73 and the same at both costs.
- **BHf's Sharpe of about +3.4 is above BH-1's +1.43** because BHf's exposure follows each block's gate rate (X1).
- **The realised gate rate varies widely.** At q = 5% the HAR gate fired on 4.41% of OOS bars on average, but 0.54-24.22% by block. A calibration-block quantile does not hold its rate when volatility shifts.

## The grid (descriptive, 48 lines: 6 arms × q ∈ {10, 5, 2, 1}% × H ∈ {15, 60})

- **No line reaches a point E of 20 bps.** The highest is +17.97 (H-LONG, q = 1%, H = 60).
- **The long-only edge grows with the holding time and with a stricter gate:**

  | H-LONG setting | E, bps | bootstrap | fold t | trades/day | net Sharpe at 10 bps | P&L at 10 bps |
  |---|---|---|---|---|---|---|
  | q = 5%, H = 60 | +10.18 | [+0.02, +18.82] | | | | |
  | q = 2%, H = 60 | +16.73 | [+3.87, +27.13] | [-10.25, +51.05] | 0.85 | -0.64 | -4.2% over 144 days |
  | q = 1%, H = 60 | +17.97 | [+0.03, +29.51] | [-14.21, +62.50] | 0.64 | -0.33 | -1.9% over 144 days |

  The ceiling at H = 60 is 51-59 bps.
- **3 of 48 lines clear both lower bounds:**
  - the decided H-LONG line;
  - N-NET at q = 1%, H = 15: +8.09 [+2.11, +14.90], fold [+1.43, +22.26] over 11 blocks, 159 weighted trades;
  - N-NET at q = 1%, H = 60: +16.48 [+3.59, +31.22], fold [+0.39, +38.01], 83 weighted trades.
- Every other side rule is negative or noisy at every setting.

## Exploratory (after the verdicts; README tries log; no verdict)

- **X1, BHf against BH-1.**
  - BH-1's per-day sums scaled by H-LONG's per-block exposure f_b give a pooled Sharpe of +3.40, which reproduces BHf's +3.38. With one common f it would be BH-1's +1.43.
  - f_b runs from 0.008 to 0.242. The gate fired on 24% of A-3's bars, a block in which BTC rose 20.5% (Pearson +0.62, Spearman -0.02: one block drives it).
  - So BHf weighs blocks by how often the gate fired. No verdict changes: C2 is reversed by 13-23 Sharpe.
- **X2, how broad H-LONG's edge is.**
  - E > 0 on 10 of 14 blocks.
  - A-3 holds 240 of the about 673 weighted trades and 45% of the pooled edge; A-2 holds 20%. Without both, E is +2.97 bps.
  - BTC's unconditional 15-bar drift on these blocks is +0.17 bps, so the gated windows rose about 28 times faster than BTC on average.
- **X3, N-NET at q = 1%.**
  - It trades on 11 blocks.
  - Without its largest block, E is +7.07 bps (H = 15) and +11.78 bps (H = 60).
  - Per-block values are very noisy, for example +47.7 bps on 0.7 weighted trades.
  - These are 2 of the 42 non-decided grid lines, picked after the fact. Neither reaches 20 bps.

## Seed spread on set B (descriptive)

| arm | within-block seed sd of E | across-block sd of the seed means |
|---|---|---|
| H-NET | 4.6 bps | 17.5 |
| N-NET | 5.8 bps | 6.8 |

## Tries (D-072)

- **Decided:** 12 comparisons (6 arms × C1 and C2).
- **Descriptive:**
  - 2 unfiltered variants;
  - 42 further grid lines, each with E and its 2 intervals, the ceiling, the long twin, trades per day, and Sharpe and P&L at both costs;
  - the per-arm decomposition (ceiling, long twin, hit rate, long share, break-even);
  - 6 sign-flip nulls;
  - 9 paired edge differences;
  - random-entry nulls for 6 arms × 2 costs;
  - 6 cost-0 companions of C2;
  - per-block tables;
  - the set B seed spread of the 2 NET arms.
- **Exploratory after the verdicts:** X1-X3.
- **Design space covered:**
  - 3 gate sources;
  - 4 side rules plus 2 unfiltered variants;
  - 4 gate levels;
  - 2 holding times;
  - 2 costs.

## Deviations

None from the README's definitions. Notes:
- **The nulls re-run.** The first run (three workers) was killed by the 2026-12-04 18:50 pause. It was re-run as one resumable process, and every decided number is unchanged.
- **A-4 has no null for H-BRK.** H-BRK made no trade there, and `random_same_frequency` returns no percentile without trades. That block is left out of H-BRK's null lines, as Noise (b) does for E's fold line.
- **D-066 cells.** A-10 s0 (h1 and h2), B-10 s2 (h1 and h2) and B-7 s2 (h2) have no direction signal on those horizons. The network's weighted P(up) uses the remaining horizons, as the engine does.
- **Independence.** The day bootstrap treats days as independent and the fold t treats blocks as independent, yet set A and set B blocks of one fold are adjacent in time. As in vol_sizing_s1, the rule therefore needed both intervals.

## Folds and months

- **Scored:** the same 14 OOS blocks as vol_sizing_s1:
  - set A, folds -10..-2: 01-07..01-17, 02-07..02-17, 03-10..03-20, 04-10..04-20, 05-11..05-21, 06-11..06-21, 07-12..07-22, 08-12..08-22, 09-12..09-22 (2026);
  - set B, folds -10..-6: 01-17..01-28, 02-17..02-28, 03-20..03-31, 04-20..04-30, 05-21..05-31.
- **Read for fitting only:** each fold's training block (the HAR logistic) and calibration block (every threshold and line).
- **Not read:** the lockbox, test fold -1.
- The unscored spans before the lockbox (about 222 days, vol_sizing_s1 REPORT) stay unscored.

## What it means for the backlog (recommendation)

- **Stop this line at stage 1, with no stage 2 or 3 for these rules.**
  - **The constraint is the side.** The gate makes the move per trade about twice as large. But no available side source does better than always long on those trades: the network's P(up) (at its own lines or at the median), the contrarian rule and the breakout. None comes near 20 bps.
  - **The bar is out of reach at 15 minutes.** At 10 bps per side the 20 bps round trip is about two thirds of what a perfect side would earn.
- **The one pattern near the bar is long-only exposure in predicted-volatile hours** (H-LONG at q ≤ 2%, H = 60: +17-18 bps, 0.6-0.9 trades a day, near break-even at 10 bps).
  - It is drift in one year (the gated windows rose about 28 times faster than BTC on average; 45% of the edge sits in one August block), as vol_sizing_s1 E2 saw. The 2022-2025 research note found no stable relation.
  - It is not a lead under the rule.
  - A CPU stage 3 on the about 222 unscored days would cost minutes of CPU plus a SPEC and qa-deep. It could not confirm 20 bps: about 190 trades with a per-trade sd near 90 bps give a 95% half-width of about 13 bps or more (an estimate). I do not recommend it.
  - If wanted, it is a new hypothesis for a new pre-registered screen on the 2022-2025 history, after question B brings Binance minutes for those years.
- **N-NET at q = 1%** was picked after the fact among 48 lines, on 83-159 trades. A stage 3 would need about 15 new deterministic GPU cells on fresh folds (about 2-3 GPU-hours, vol_sizing_s1's estimate). Not worth it on this evidence; it is recorded here only.
- **For the project.** On BTC/USDT 1-minute at 15-60 minute holds, a taker cost of 10 bps per side is out of reach for every signal the project has. A material payoff needs one of:
  - a much stronger side signal on large moves;
  - holds of hours to days, where moves dwarf the cost;
  - lower costs (maker fills, which the engine does not simulate).

  This bears on question L: a cost-0 ranking (D-044) ranks H-LONG above buy-and-hold and the default strategy, yet it loses 6.7% per block at 10 bps.

## Files

All in `runs/experiments/nt388_big_moves_s1/`:
- **The pass rule and tries log:** README.md.
- **The code:** nt388_lib.py, checks.py, run_screen.py, analyze.py, explain.py, figure.py.
- **The outputs:** checks.json, checks5.json, cells.json, nulls.json, results.json, tables.txt, explain.json, explain.txt, nt388_big_moves_s1.png.

The per-cell per-bar arrays and trade tables (42 MB) stay outside the repository in `D:/Разобрать/nt/nt388_scratch` (`NT388_SCRATCH`). `run_screen.py` rebuilds them in about 3.5 minutes.
