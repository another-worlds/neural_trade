# vol_sizing_s1: does sizing by predicted volatility pay off? (funnel stage 1, CPU screen)

D-084 reading 4(a); the funnel's stage 1 (D-072, OPERATING_MODEL "The funnel for exploratory work"). Role:
`experimenter-maths`. Branch `vol-sizing-s1` from `origin/remediation/plan` 001691d2, worktree
`D:/Разобрать/nt/nt_exp_vs1`. CPU only, stored predictions, no GPU job, no SPEC and no QA at this stage.

**This section (everything above "Tries log") is the pass rule. It is committed alone, before any result of this
screen is computed, and it does not change afterwards.** A pass is a lead, not a win (D-084 reading 3): a win needs
stage 3 on folds that no choice used, judged by the paired comparator.

## The question

1. **Direction-free volatility targeting.** Hold BTC long with exposure e_t = min(1, sigma* / sigma_hat_t), against
   buy-and-hold at a constant exposure equal to the targeted arm's average exposure. sigma_hat from (i) the network's
   served variance head, (ii) HAR on the bars, (iii) a naive trailing realised volatility. Does it pay off, and is the
   network's sigma worth more than HAR's?
2. **The default strategy sized by sigma_hat.** `calibrated_quantile` (D-009) on the same predictions, with constant
   size against size min(1, sigma* / sigma_hat_t) (network against HAR).

Setup: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099...), the Binance timed
layout (train 43,200, val 30,000, cal 30,000, OOS 14,851 minutes), 60-bar window, horizons 10/15/20 minutes.

## Data

- **Cells (read-only, main checkout `runs/scenarios/`):** the `hygiene` arm (the D-073 bundle, the default network) of
  - `funnel_night_v1_screen`, set A, folds -10..-2, seed 0 (9 cells);
  - `funnel_night_v1_confirm`, set B, folds -10..-6, seeds 0, 1, 2 (15 cells).
- **14 disjoint OOS blocks, all dev folds, about 144.4 days:**

  | fold | set A OOS (seed 0) | set B OOS (seeds 0-2) |
  |---|---|---|
  | -10 | 2026-01-07 12:43 .. 01-17 20:13 | 2026-01-17 20:14 .. 01-28 03:44 |
  | -9 | 2026-02-07 11:16 .. 02-17 18:46 | 2026-02-17 18:47 .. 02-28 02:17 |
  | -8 | 2026-03-10 09:49 .. 03-20 17:19 | 2026-03-20 17:20 .. 03-31 00:50 |
  | -7 | 2026-04-10 08:22 .. 04-20 15:52 | 2026-04-20 15:53 .. 04-30 23:23 |
  | -6 | 2026-05-11 06:55 .. 05-21 14:25 | 2026-05-21 14:26 .. 05-31 21:56 |
  | -5 | 2026-06-11 05:28 .. 06-21 12:58 | not run |
  | -4 | 2026-07-12 04:01 .. 07-22 11:31 | not run |
  | -3 | 2026-08-12 02:34 .. 08-22 10:04 | not run |
  | -2 | 2026-09-12 01:07 .. 09-22 08:37 | not run |

  Each fold also reads its own training block (HAR's fit) and its calibration block (sigma*, the strategy's entry
  lines, var_scale), both before its OOS block.
- **Excluded:** the test fold -1 (OOS about 2026-10-02..10-12, the Binance year's lockbox block) was never run by these
  scenarios and is not read. NT-370's held-out cells (`monitor_oos_v1_bt_h1`, `_bt_h2`) are not used: each of their OOS
  blocks overlaps a set A or set B block by half, so pooling them would count those bars twice.
- **Seeds:** on a fold with several seeds, an arm's per-bar returns are the mean over the seeds' per-bar returns (an
  equal split of capital across the seed models). Every statistic below is computed on those averaged returns.
- **Known before this rule was written** (other studies): the funnel's size Spearman of the hygiene sigma and of HAR
  on set B (hygiene minus HAR -0.012 [-0.028, +0.003]); acc_recheck_v1 part B's zero-cost backtest of the old control
  network on other folds (net Sharpe -4.4, about 600 trades per block; buy-and-hold +1.47). **Not looked at:** the
  stored backtest numbers of these 24 cells, BTC's returns over the 14 blocks, any result of this screen.

## The three sigma sources (sigma_hat = sigma in $ / the close, return units)

- **net:** the network's served variance head, `PredictionFrame.sigma(h)` = sqrt(variance_scaled) x pred_scale.
- **HAR:** acc_recheck_v1 part B's HAR (`runs/experiments/acc_recheck_v1/analyze_binance.py`, as reused by the funnel's
  `baselines_setB.py`): least squares of log(y^2 + 1) on log RV over 15/60/240/1,440 one-minute bars plus 24 hour
  dummies, fitted on the fold's training-block anchors, Duan smearing; sigma = sqrt(exp(design x coef) x smear). One
  fit per horizon used.
- **EWMA:** the project's model-free twin, `SignalFrame.sigma_ewma` (EWMA of squared one-bar log returns of the frame's
  closes, half-life 60 bars, x sqrt(h) x close; NaN for the first 240 bars of a frame).

## Part 1: volatility targeting (exposure mode, the project's `vol_target`, NT-077)

- **VT-X** for X in {net, HAR, EWMA}: target e_t = min(1, sigma* / sigma_hat_t), sigma_hat from horizon h2 (20
  minutes); sigma* = the median of sigma_hat over the fold's calibration block (per source). Cap 1: Binance spot, no
  leverage, long only. Decisions at the close every 60 bars, from bar 240 (every arm waits the EWMA's 240 bars); filled
  at the next open when |target - held exposure| > band. **Band 0.10 is the primary; band 0.25 is secondary.**
- **BHm-X:** buy-and-hold at a constant exposure w = VT-X's mean exposure over its active bars (per fold and seed, ex
  post), traded by the same engine with the same warmup, cadence and band (it drifts with the price).
- **BH-1:** buy-and-hold at exposure 1 from the same bar (reference only).
- Engine: `strategy.backtest.run_exposure_backtest` with its defaults (next-open fills, the block closed out at its last
  close and costed). **Active bars:** bar 241 (the first fill) to the block's end; bars before it are left out of every
  Part 1 statistic.

## Part 2: the default strategy sized by sigma (discrete mode)

- **CQ-1:** `calibrated_quantile` exactly as the scorer builds it (`experiments.scorer.BlockSignals` and
  `fit_and_backtest`: var_scale and entry lines from the cal block, entry quantile 0.9, max_hold 15, stop 2 sigma,
  calibrated P(up), size 1). At cost 0 it must reproduce each cell's stored `backtest/sharpe_net` and
  `backtest/total_return`.
- **CQ-X** for X in {net, HAR}: the same trades, with the entry's size min(1, sigma* / sigma_hat_t), sigma_hat from h1
  (15 minutes, the strategy's horizon) at the decision bar, sigma* = the calibration-block median of sigma_hat. Only
  the size changes; entries, exits and stops are CQ-1's (the stop keeps the network's sigma).
- **CQm-X:** CQ-1's trades at a constant size equal to CQ-X's mean entry size (per fold and seed, ex post).
- References: the project's `buy_and_hold` (exposure 1 from bar 0) and the size-matched random null
  (`random_same_frequency`, 100 seeds).
- All bars of the block are active.

## Costs

0 (D-044, the default) and **10 bps per side** (`fee_bps` 10, no spread or slippage): the sensitivity line.

## Metrics (per arm, pooled over the active bars of the 14 blocks)

- **Net Sharpe:** mean / population sd of per-bar net returns x sqrt(525,600) (`strategy.performance.sharpe`).
- **P&L:** the sum over the 14 blocks of each block's net total return (each block starts at equity 1).
- **Max drawdown:** per block, from the block's equity curve; the mean over blocks and the worst block.
- **Turnover:** traded notional / initial equity per day; also rebalances or trades per day.
- **Exposure:** Part 1 mean exposure; Part 2 mean entry size and the share of entries the cap binds.
- **RE (Part 1 only), the risk efficiency:** sd(BHm-X gross per-bar returns) / sd(VT-X gross per-bar returns). If the
  expected return does not depend on volatility (the premise of volatility targeting), RE is VT-X's Sharpe divided by
  buy-and-hold's at any drift, and RE - 1 is the gain from sizing alone. Unlike a realised Sharpe difference, it does not
  depend on the sign or size of the blocks' drift.

## Noise (D-012)

- **(a) Day-block bootstrap.** Units: consecutive 1,440-bar days of each block's active bars (the last, shorter day is a
  unit of its own). 10,000 resamples of the units with replacement (numpy seed 20261204), the same draw for every arm,
  so differences are paired. The 95% percentile interval of the pooled statistic.
- **(b) Fold level.** The statistic computed on each block alone (14 values, or 14 paired differences); the 95% t
  interval of their mean (13 df).

## The pass rule

A comparison **passes** when all three hold:
1. its pooled point estimate is at least its minimum effect;
2. the lower bound of interval (a) is above 0;
3. the lower bound of interval (b) is above 0.

It is **reversed** when the upper bounds of (a) and (b) are both below 0, and **not shown** otherwise. Minimum effects:
Sharpe differences +0.20 (annualised), RE - 1 +0.05, RE differences +0.02.

## The 18 decided comparisons (band 0.10)

| id | comparison | min effect |
|---|---|---|
| H1.net.RE, H1.HAR.RE, H1.EWMA.RE | RE(VT-X) - 1 | +0.05 |
| H1.net.S0, H1.HAR.S0, H1.EWMA.S0 | Sharpe(VT-X) - Sharpe(BHm-X), cost 0 | +0.20 |
| H1.net.S10, H1.HAR.S10, H1.EWMA.S10 | the same at 10 bps | +0.20 |
| H2.VT.RE | RE(VT-net) - RE(VT-HAR) | +0.02 |
| H2.VT.S0, H2.VT.S10 | Sharpe(VT-net) - Sharpe(VT-HAR), cost 0 / 10 bps | +0.20 |
| H2.CQ.S0, H2.CQ.S10 | Sharpe(CQ-net) - Sharpe(CQ-HAR), cost 0 / 10 bps | +0.20 |
| H3.net.S0, H3.HAR.S0 | Sharpe(CQ-X) - Sharpe(CQm-X), cost 0 | +0.20 |
| H3.net.S10, H3.HAR.S10 | the same at 10 bps | +0.20 |

- H1: does volatility targeting pay off, per source. H2: is the network's sigma worth more than HAR's. H3: does sizing
  the default strategy pay off.
- **Reported, not decided:** every band-0.25 line; HAR minus EWMA; each arm's own Sharpe, P&L, drawdown, turnover and
  exposure with intervals; P&L and drawdown differences (fold-level t); BH-1 and the default's own buy-and-hold line;
  the null percentiles at cost 0 (Part 1: the circular-shift timing null, 100 shifts, `circular_shift_null`; Part 2:
  the size-matched random null); per-fold tables; the seed spread on set B.
- **Tries:** 18 decided comparisons, as above; every other line is descriptive and labelled so. Arms: VT-net, VT-HAR,
  VT-EWMA, BHm-X, BH-1 at bands 0.10 and 0.25 (one cadence, 60 bars); CQ-1, CQ-net, CQ-HAR, CQm-X, buy-and-hold.
  Metrics: those above. Anything tried after this commit is appended to the tries log below, with its time, and is
  exploratory.

## Checks before any result is read

1. CQ-1 at cost 0 reproduces every cell's stored `backtest/sharpe_net` and `backtest/total_return` (to 1e-9).
2. HAR's h1 Spearman with |y_h1| reproduces the funnel's `baselines_setB.json` `size_har` on set B (to 1e-9).
3. Every OOS anchor is a dev-fold anchor of its cell (`extra__block` "test" with role "dev", fold -10..-2) and ends
   before 2026-10-01.

If a check fails, the screen stops and reports.

## Expected precision (estimates, before any result)

- One annualised Sharpe over 144 days has a standard error of about 1.6 (Lo 2002, iid).
- A paired Sharpe difference between a long-only overlay and matched buy-and-hold should have a 95% half-width of about
  0.6 to 0.9; between two overlays, about 0.3. So +0.20 can pass only if the realised effect is several times larger.
  A "not shown" on the S lines is expected even if volatility targeting helps a little.
- RE uses second moments and pairs the same returns; its half-width should be a few hundredths, so the RE lines can
  resolve the minimum effects.

## Outputs

`runs/experiments/vol_sizing_s1/`: this README, the scripts, `results.json`, one figure (equity and drawdown of the
arms at both costs, `visualization/theme.py`, PNG). The REPORT text goes to the lead (the harness refuses a
subagent's report file).

## Tries log

(Appended after the pass-rule commit; never edited above this line.)

- **2026-12-04 ~17:55, exploratory (after the verdicts were read; no pass rule, nothing here changes a verdict).**
  The S lines look driven by the sign of the base Sharpe: with a positive drift, risk reduction raises a Sharpe; with a
  losing strategy (Part 2 at 10 bps) it lowers it. `explain.py` tests that reading with four diagnostics:
  - E1: the Part 1 Sharpe difference at cost 0 split into the sizing term (RE - 1) x Sharpe(BHm-X) and the timing term
    Sharpe(VT-X) - RE x Sharpe(BHm-X), per source, band 0.10, with the same day bootstrap;
  - E2: the volatility-return relation behind the timing term: at VT-HAR's decision bars, the next 60 bars' BTC return
    by quintile of log(sigma_hat / sigma*) (HAR, h2), pooled; and per block the correlation of VT-HAR's target with
    that return (t over the 14 blocks);
  - E3: Part 2's risk per unit of size: sd(CQm-X) / sd(CQ-X) at cost 0 (same trades, same mean size), and sd per unit
    of mean entry size of CQ-net against CQ-HAR, with the day bootstrap;
  - E4: the same split as E1 for Part 2 at 10 bps: Sharpe(CQ-X) - Sharpe(CQm-X) against (sd ratio - 1) x Sharpe(CQm-X).
- **2026-12-04 ~17:57, exploratory:** E5, the default strategy's break-even cost at cost 0: the engine's gross P&L over
  its traded notional per cell (`breakeven_cost_bps`, a round trip), pooled over the 24 cells, for CQ-1, CQ-net and
  CQ-HAR.
