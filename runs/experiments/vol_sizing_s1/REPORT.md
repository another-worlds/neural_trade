# vol_sizing_s1: REPORT (funnel stage 1, CPU screen; D-084 reading 4(a))

_Written by the lead from the text `experimenter-maths` returned; the harness refuses a subagent's report file._

- **Question:** does sizing positions by predicted volatility pay off, and is the network's sigma worth more than HAR's for it?
  - Part 1: volatility targeting (VT), which takes no view on direction.
  - Part 2: the default strategy `calibrated_quantile` sized by sigma.
- **Setup:**
  - Data: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099…), the Binance timed layout, 60-bar window, horizons 10/15/20 minutes.
  - Network: the default network (the D-073 bundle), as the 24 `hygiene` cells of funnel_night_v1: set A folds -10..-2 with seed 0, set B folds -10..-6 with seeds 0-2.
  - Blocks: 14 disjoint dev OOS blocks, 144 days, 2026-01-07..09-22.
- **Pass rule:** [README.md](README.md), committed alone as c346b583 (17:41:15, pushed) before any result. Code is 5136f52c, outputs 499add34.
- **Compute:** CPU only. The arms took 41 s, the nulls 8 minutes.
- **Checks before any result** ([checks.json](checks.json)) all pass:
  - the default strategy at cost 0 reproduces all 24 stored `backtest/sharpe_net` and `backtest/total_return` values exactly (difference 0);
  - HAR reproduces the funnel's set-B `size_har` exactly;
  - every block is a dev OOS block ending by 2026-09-22, and timestamps, closes and data sha256 match.

## Answer

1. **Sizing by predicted volatility cuts risk, but it did not pay off.**
   - VT lowered risk per unit of exposure by 7% (network), 10% (HAR) and 8% (EWMA), on 14 of 14 blocks.
   - Against buy-and-hold at the same mean exposure, its net Sharpe fell:
     - at cost 0, by 0.51, 0.69 and 0.57 (not shown);
     - at 10 bps per side, by 1.8, 2.3 and 1.6 (reversed). Hourly decisions with a 0.10 band trade 1.1-1.6x the equity per day.
   - Why (exploratory E1-E2):
     - The sizing term was worth +0.09 to +0.13 Sharpe, but the timing term cost 0.60 to 0.82.
     - In these months BTC rose more in the hours HAR expected to be volatile. The top quintile of predicted volatility returned +3.3 bps per next hour and the bottom -1.0 (difference +4.25 bps, se 2.61), while VT held only 0.55 exposure in the top quintile.
2. **The network's sigma is worth less than HAR's for sizing.**
   - RE(network) - RE(HAR) = -0.030 [-0.043, -0.018], below 0 on 12 of 14 blocks: reversed.
   - Part 2 agrees: network sizing leaves 3.6% more risk per unit of size than HAR sizing (E3).
   - The network also trails the naive EWMA on RE: +0.070 against +0.082 (not decided).
3. **Sizing the default strategy:**
   - At cost 0 the Sharpe changes by +0.08 (network) and +0.23 (HAR) against the same trades at a constant size: not shown.
   - At equal mean size it cuts risk by 10% and 13% (E3), and the mean max drawdown per block by 0.45 and 0.48 points (descriptive).
   - At 10 bps every arm loses about half its equity per 10-day block. The strategy's gross edge is +0.48 bps per round trip (E5) at 46 trades a day, against 20 bps of cost per round trip.
4. **What the rule's four passes mean:**
   - H1.net.RE, H1.HAR.RE and H1.EWMA.RE show the mechanism, and it is real.
   - H2.CQ.S10 is an artefact:
     - Both arms lose about half their equity per block, and the network-sized arm loses more money.
     - Its Sharpe is less negative only because its risk is spread less evenly. E4 splits its +2.0 into a mean term of -5.6 and a risk term of +7.6.

## The 18 decided comparisons (band 0.10)

Columns: the pooled point estimate; the 95% day-block bootstrap (154 units, 10,000 draws); the 95% fold-level t over the 14 blocks. **Pass:** point at least the minimum effect and both lower bounds above 0. **Reversed:** both upper bounds below 0.

| id | comparison | point | day bootstrap | fold mean [t] | blocks > 0 | min | verdict |
|---|---|---|---|---|---|---|---|
| H1.net.RE | RE(VT-net) - 1 | +0.070 | [+0.049, +0.092] | +0.076 [+0.036, +0.115] | 14/14 | +0.05 | **PASS** |
| H1.HAR.RE | RE(VT-HAR) - 1 | +0.100 | [+0.073, +0.130] | +0.112 [+0.050, +0.174] | 14/14 | +0.05 | **PASS** |
| H1.EWMA.RE | RE(VT-EWMA) - 1 | +0.082 | [+0.054, +0.114] | +0.105 [+0.026, +0.184] | 14/14 | +0.05 | **PASS** |
| H1.net.S0 | Sharpe VT-net - BHm-net, cost 0 | -0.509 | [-1.025, -0.001] | -0.413 [-1.212, +0.386] | 6/14 | +0.20 | not shown |
| H1.HAR.S0 | the same, HAR | -0.694 | [-1.416, +0.015] | -0.530 [-1.608, +0.548] | 5/14 | +0.20 | not shown |
| H1.EWMA.S0 | the same, EWMA | -0.572 | [-1.317, +0.136] | -0.359 [-1.330, +0.612] | 7/14 | +0.20 | not shown |
| H1.net.S10 | VT-net - BHm-net, 10 bps | -1.823 | [-2.384, -1.284] | -1.795 [-2.753, -0.837] | 0/14 | +0.20 | REVERSED |
| H1.HAR.S10 | the same, HAR | -2.279 | [-3.032, -1.548] | -2.206 [-3.427, -0.984] | 1/14 | +0.20 | REVERSED |
| H1.EWMA.S10 | the same, EWMA | -1.603 | [-2.373, -0.860] | -1.512 [-2.632, -0.392] | 2/14 | +0.20 | REVERSED |
| H2.VT.RE | RE(VT-net) - RE(VT-HAR) | -0.030 | [-0.043, -0.018] | -0.036 [-0.064, -0.008] | 2/14 | +0.02 | REVERSED |
| H2.VT.S0 | Sharpe VT-net - VT-HAR, cost 0 | +0.203 | [-0.281, +0.683] | +0.125 [-0.383, +0.633] | 10/14 | +0.20 | not shown |
| H2.VT.S10 | the same, 10 bps | +0.475 | [-0.043, +0.981] | +0.419 [-0.203, +1.041] | 10/14 | +0.20 | not shown |
| H2.CQ.S0 | Sharpe CQ-net - CQ-HAR, cost 0 | -0.239 | [-0.840, +0.363] | +0.040 [-0.675, +0.754] | 11/14 | +0.20 | not shown |
| H2.CQ.S10 | the same, 10 bps | +2.016 | [+1.132, +2.881] | +1.479 [+0.037, +2.920] | 12/14 | +0.20 | PASS (artefact, E4) |
| H3.net.S0 | Sharpe CQ-net - CQm-net, cost 0 | +0.075 | [-0.558, +0.723] | +0.044 [-0.675, +0.764] | 6/14 | +0.20 | not shown |
| H3.HAR.S0 | Sharpe CQ-HAR - CQm-HAR, cost 0 | +0.228 | [-0.674, +1.129] | +0.010 [-1.035, +1.054] | 6/14 | +0.20 | not shown |
| H3.net.S10 | the same, network, 10 bps | -6.405 | [-7.628, -5.241] | -7.632 [-10.923, -4.342] | 0/14 | +0.20 | REVERSED (sign effect, E4) |
| H3.HAR.S10 | the same, HAR, 10 bps | -8.087 | [-9.575, -6.672] | -9.076 [-12.863, -5.290] | 0/14 | +0.20 | REVERSED (sign effect, E4) |

**The Part 2 lines at 10 bps.** For a losing strategy, lower risk means a more negative Sharpe. E4 shows the P&L term of H3.S10 is -0.13 and -0.08, with intervals around 0: the whole difference comes from risk.

## The material line (D-084 reading 2), band 0.10

How to read the tables:
- **Net Sharpe:** with its 95% day-block bootstrap interval.
- **P&L:** the sum of the 14 block returns, and the mean per block with a 95% t interval.
- **Max drawdown:** per block, mean and worst.
- **Turnover:** traded notional divided by initial equity, per day.
- **Null percentile:** at cost 0 only, the arm's net Sharpe within 100 draws, as a mean over blocks with a 95% t interval. Part 1's null shifts the arm's own exposure path in time; Part 2's uses size-matched random entries.

**Part 1**

| arm | cost | net Sharpe | P&L sum | P&L per block | max DD mean / worst | exposure | turnover/day | null pct |
|---|---|---|---|---|---|---|---|---|
| VT-net | 0 | +0.78 [-2.54, +4.01] | +10.5% | +0.75% [-2.70, +4.20] | 6.19% / 10.03% | 0.902 | 1.40 | 45.5 [26.8, 64.1] |
| VT-HAR | 0 | +0.58 [-2.78, +3.87] | +7.1% | +0.51% [-2.60, +3.62] | 5.98% / 10.53% | 0.870 | 1.57 | 41.4 [22.7, 60.0] |
| VT-EWMA | 0 | +0.61 [-2.60, +3.77] | +7.5% | +0.53% [-2.45, +3.51] | 5.95% / 10.14% | 0.866 | 1.10 | 47.2 [27.9, 66.5] |
| BHm-net | 0 | +1.29 [-2.01, +4.47] | +18.6% | +1.33% [-2.38, +5.04] | 6.31% / 9.14% | 0.901 | 0.18 | |
| BHm-HAR | 0 | +1.27 [-2.01, +4.45] | +17.7% | +1.26% [-2.27, +4.80] | 6.09% / 8.72% | 0.869 | 0.17 | |
| BHm-EWMA | 0 | +1.18 [-2.06, +4.32] | +16.4% | +1.17% [-2.26, +4.60] | 6.12% / 8.78% | 0.866 | 0.17 | |
| BH-1 | 0 | +1.28 [-1.99, +4.43] | +20.9% | +1.49% [-2.77, +5.75] | 7.01% / 9.89% | 1.000 | 0.20 | |
| VT-net | 10 | -0.71 [-4.07, +2.54] | -9.5% | -0.68% [-4.22, +2.86] | 6.72% / 11.31% | 0.902 | 1.39 | |
| VT-HAR | 10 | -1.18 [-4.54, +2.08] | -15.1% | -1.08% [-4.22, +2.06] | 6.54% / 11.70% | 0.870 | 1.56 | |
| VT-EWMA | 10 | -0.59 [-3.81, +2.54] | -8.2% | -0.58% [-3.57, +2.40] | 6.29% / 10.98% | 0.866 | 1.10 | |
| BHm-net | 10 | +1.12 [-2.17, +4.30] | +16.1% | +1.15% [-2.56, +4.86] | 6.32% / 9.14% | 0.902 | 0.18 | |
| BHm-HAR | 10 | +1.10 [-2.19, +4.28] | +15.2% | +1.09% [-2.45, +4.62] | 6.10% / 8.73% | 0.870 | 0.17 | |
| BHm-EWMA | 10 | +1.01 [-2.23, +4.16] | +13.9% | +0.99% [-2.44, +4.42] | 6.13% / 8.79% | 0.867 | 0.17 | |
| BH-1 | 10 | +1.11 [-2.18, +4.27] | +18.0% | +1.29% [-2.97, +5.54] | 7.02% / 9.90% | 1.001 | 0.20 | |

**Part 1 paired, VT minus matched buy-and-hold, per block (fold t):**
- At cost 0:
  - P&L -0.58% [-1.32, +0.16] for net, -0.75% [-1.83, +0.33] for HAR, -0.63% [-1.70, +0.43] for EWMA.
  - Max drawdown lower by 0.12, 0.11 and 0.17 points (intervals include 0), with lower drawdown on 10, 10 and 11 of 14 blocks.
- At 10 bps: P&L -1.83% [-2.58, -1.08], -2.16% [-3.23, -1.10] and -1.58% [-2.69, -0.47].
- VT's target sits at the cap on 56-59% of its decisions.

**Part 2**

| arm | cost | net Sharpe | P&L sum | P&L per block | max DD mean / worst | mean size | turnover/day | null pct |
|---|---|---|---|---|---|---|---|---|
| CQ-1 (default, size 1) | 0 | +2.34 [-0.67, +5.37] | +27.0% | +1.93% [-0.84, +4.70] | 4.99% / 13.52% | 1.000 | 93.6 | 64.4 [48.0, 80.9] |
| CQ-net | 0 | +2.41 [-0.53, +5.35] | +20.5% | +1.46% [-0.51, +3.43] | 3.62% / 7.08% | 0.825 | 75.6 | 64.0 [48.3, 79.8] |
| CQ-HAR | 0 | +2.65 [-0.35, +5.66] | +20.8% | +1.48% [-0.49, +3.45] | 3.38% / 6.46% | 0.783 | 71.6 | 64.4 [47.6, 81.2] |
| CQm-net | 0 | +2.33 [-0.65, +5.34] | +21.9% | +1.56% [-0.66, +3.78] | 4.07% / 9.76% | 0.825 | 75.5 | |
| CQm-HAR | 0 | +2.42 [-0.61, +5.45] | +21.4% | +1.53% [-0.60, +3.66] | 3.86% / 9.29% | 0.783 | 71.5 | |
| buy-and-hold | 0 | +1.43 [-1.70, +4.56] | +23.4% | +1.67% [-2.47, +5.81] | 7.01% / 9.89% | | | |
| CQ-1 | 10 | -96.98 [-104.21, -90.33] | -812% | -58.0% [-66.4, -49.7] | 58.05% / 85.68% | 1.000 | 57.8 | |
| CQ-net | 10 | -102.63 [-110.22, -95.46] | -719% | -51.4% [-58.8, -44.0] | 51.39% / 78.95% | 0.825 | 50.9 | |
| CQ-HAR | 10 | -104.65 [-112.17, -97.44] | -694% | -49.6% [-56.8, -42.4] | 49.62% / 77.30% | 0.783 | 49.2 | |
| CQm-net | 10 | -96.23 [-103.36, -89.54] | -718% | -51.3% [-58.8, -43.8] | 51.30% / 78.96% | 0.825 | 50.9 | |
| CQm-HAR | 10 | -96.56 [-103.73, -89.85] | -693% | -49.5% [-56.8, -42.2] | 49.53% / 77.56% | 0.783 | 49.2 | |
| buy-and-hold | 10 | +1.26 [-1.87, +4.39] | +20.6% | +1.47% [-2.67, +5.61] | 7.02% / 9.90% | | | |

**Part 2 notes:**
- The default strategy trades 46 times a day.
- Turnover at 10 bps is lower than at cost 0 because it is counted against initial equity, and equity shrinks.
- Sized minus constant, per block at cost 0:
  - P&L -0.10% and -0.05% (not significant);
  - max drawdown -0.45 points [-0.91, +0.02] for network sizing (lower on 12 of 14 blocks) and -0.48 [-0.95, -0.006] for HAR sizing (lower on 11 of 14).
- The size cap binds on 32% (network) and 35% (HAR) of sized entries.

## Exploratory (after the verdicts; README tries log; no verdict)

- **E1. VT's Sharpe difference at cost 0, split into sizing and timing (day bootstrap):**
  - sizing: +0.090 [-0.129, +0.351] (network), +0.127 [-0.183, +0.498] (HAR), +0.097 [-0.148, +0.422] (EWMA);
  - timing: -0.599 [-1.168, -0.055], -0.820 [-1.637, -0.040], -0.669 [-1.524, +0.109];
  - the fold-level intervals all include 0.
- **E2. The return after each of VT-HAR's 3,402 decisions:**
  - Mean next-60-bar return by quintile of predicted volatility: -0.98, -1.43, +0.81, +0.47 and +3.28 bps (se 0.98 to 2.42).
  - Top minus bottom: +4.25 bps (se 2.61).
  - The mean absolute return rises from 16.5 to 45.1 bps, so HAR ranks the size of moves well.
  - VT's target per quintile: 1.00, 1.00, 1.00, 0.85, 0.55.
  - Correlation of the target with the next return, per block: -0.035 [-0.080, +0.010], negative on 9 of 14 blocks.
- **E3. Risk at equal trades and mean size, cost 0:**
  - sd(constant) / sd(sized) = 1.101 [1.076, 1.128] for network sizing and 1.133 [1.099, 1.170] for HAR sizing, on 14 of 14 blocks.
  - Network sizing carries 3.6% [1.4%, 6.0%] more risk per unit of mean size than HAR sizing (fold interval [-1.5%, +7.7%]).
- **E4. Part 2 at 10 bps, split into a mean term and a risk term:**
  - CQ-X minus CQm-X: mean term -0.13 (network) and -0.08 (HAR), with intervals of about ±2 to ±3; risk term -6.3 and -8.0.
  - CQ-net minus CQ-HAR: mean term -5.55 [-6.88, -4.29], risk term +7.57 [+5.73, +9.44].
- **E5. Break-even cost per round trip at cost 0, pooled over 24 cells:** CQ-1 +0.48 bps (above 0 in 18 of 24 cells), CQ-net +0.42, CQ-HAR +0.40.

## Seed spread on set B (descriptive)

- **H2.VT.RE:** the spread across seeds within a block (sd 0.018) is as large as the spread across blocks (sd 0.016 of the seed means), as D-070 warns.
- **H1.net.RE:** 0.018 within blocks against 0.054 across blocks.

## Noise against the README's estimates

Realised 95% half-widths, bootstrap and then fold:

| comparison | bootstrap | fold | README estimate |
|---|---|---|---|
| overlay against matched buy-and-hold | 0.51-0.76 | 0.80-1.22 | 0.6-0.9 |
| between two overlays | 0.48-0.51 | 0.51-0.62 | about 0.3 |
| RE lines | 0.013-0.030 | 0.028-0.079 | a few hundredths |

The README's estimate between two overlays was too optimistic.

## Folds and months

- **Scored by this screen (OOS, 2026):**
  - set A, folds -10..-2: 01-07 12:43..01-17 20:13, 02-07 11:16..02-17 18:46, 03-10 09:49..03-20 17:19, 04-10 08:22..04-20 15:52, 05-11 06:55..05-21 14:25, 06-11 05:28..06-21 12:58, 07-12 04:01..07-22 11:31, 08-12 02:34..08-22 10:04, 09-12 01:07..09-22 08:37;
  - set B, folds -10..-6: 01-17 20:14..01-28 03:44, 02-17 18:47..02-28 02:17, 03-20 17:20..03-31 00:50, 04-20 15:53..04-30 23:23, 05-21 14:26..05-31 21:56.
- **Read for fitting only:** each fold's training block (for HAR) and calibration block (for sigma*, the strategy's lines and var_scale), all between 2025-10-27 and 2026-09-11.
- **Not read:** the lockbox, test fold -1's OOS block, 2026-10-02 17:08..10-12 23:59.
- **Not scored here, before the lockbox (about 222 days):**
  - 2025-10-01..2026-01-07 12:42 (98.5 days, of which the first month or two only serves as fitting history);
  - five 10.3-day spans (acc_recheck_v1's blocks): 01-28 03:45..02-07 11:15, 02-28 02:18..03-10 09:48, 03-31 00:51..04-10 08:21, 04-30 23:24..05-11 06:54, 05-31 21:57..06-11 05:27;
  - three 20.6-day spans (acc_recheck_v1's blocks plus set B's unrun folds): 06-21 12:59..07-12 04:00, 07-22 11:32..08-12 02:33, 08-22 10:05..09-12 01:06;
  - 09-22 08:38..10-02 17:07 (10.4 days).
- **Other studies touched some of these spans:**
  - acc_recheck_v1 part B;
  - the funnel's CPU confirmation scored price-only models on all of set B;
  - NT-370's H1 and H2 grids each cover half of every acc_recheck block.

## Tries

- **Decided:** the 18 comparisons above.
- **Descriptive only:** 12 band-0.25 lines, 6 HAR-minus-EWMA lines and 4 CQ-X-minus-CQ-1 lines; each arm's own numbers; 16 paired P&L and drawdown lines; the cost-0 nulls; the per-block tables; the seed spread.
- **Exploratory, logged after the verdicts:** E1-E5.
- **Design space covered:** one decision cadence (60 bars), two bands (0.10 and 0.25), two costs (0 and 10 bps).

## Deviations

There are none from the README's definitions. Two notes:
- **D-066 cells.** Three of the 24 cells have D-066's "no usable direction signal": A-10 s0 (h1, h2), B-10 s2 (h1, h2) and B-7 s2 (h2). The default strategy trades on the remaining horizons there, as the engine does.
- **Independence.** The day bootstrap treats days as independent, and the fold t treats blocks as independent, yet set A and set B blocks of the same fold are adjacent in time. That is why the rule needed both intervals to clear 0.

## What it means for the backlog (recommendation)

- **Stop this line at stage 1, with no stage 2 or 3.**
  - **The network's sigma.** Its mechanism comparison against HAR is reversed (RE -0.030). A stage 3 for it would need about 15 new deterministic cells (at least 5 fresh folds x 3 seeds; D-046, D-070, D-082). By the funnel's 6.2 minutes per cell plus 34% for the deterministic mode, that is about 2-3 GPU-hours (an estimate), spent on a hypothesis this screen reversed.
  - **The material VT line.** On 144 days the 95% half-widths are 0.5-1.2 Sharpe and the point estimates are negative. The roughly 220 unscored days before the lockbox would not resolve +0.20. A material VT verdict needs years of Binance minutes (question B).
- **What the screen does establish (a lead, not a win):**
  - Sizing by sigma reliably lowers risk per unit of exposure, by 7-13% on every block.
  - HAR is the best of the three sources and needs no GPU.
  - If the desk wants a risk overlay:
    - use HAR's sigma;
    - decide at most daily, or widen the band (hourly with band 0.10 trades 1.1-1.6x equity per day);
    - confirm the risk claim, not a payoff claim, as a pre-registered CPU stage 3 on the unscored spans: minutes of CPU plus a SPEC and qa-deep.
- **Where the payoff is blocked:**
  - The default strategy's gross edge is +0.48 bps per round trip at 46 trades a day. At 10 bps per side it loses about half its equity every 10 days, whatever the sizing.
  - A win at realistic costs needs an edge in the tens of bps per trade: far fewer trades, on larger predicted moves. acc_recheck_v1 section 7 found the predictability in size and barrier targets.
  - That is a new item, not this one.
- **This does not rule VT out for good.** The timing loss rests on one year in which BTC rose more in volatile hours (t about 1.6). The 2026-09-29 research note found no clear relation either way on 2022-2025.

## Files

All in `runs/experiments/vol_sizing_s1/`:
- the pass rule and tries log: README.md;
- the code: vs1_lib.py, checks.py, run_screen.py, analyze.py, explain.py, figure.py;
- the outputs: checks.json, cells.json, nulls.json, results.json, tables.txt, explain.json, explain.txt, vol_sizing_s1.png.

The per-bar arrays (154 MB) stay outside the repository: set `VS1_SCRATCH` to choose where, and `run_screen.py` rebuilds them in about a minute.
