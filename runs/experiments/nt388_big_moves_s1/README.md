# nt388_big_moves_s1: fewer trades, on large predicted moves (funnel stage 1, CPU screen)

NT-388 (P1), D-084's experiment 2; the funnel's stage 1 (D-072, OPERATING_MODEL "The funnel for exploratory work").
Role: `experimenter-maths`. Branch `nt388-s1` from `origin/remediation/plan` 0f8b13ba, worktree
`D:/Разобрать/nt/nt_exp_388`. CPU only, stored predictions, no GPU job, no SPEC and no QA at this stage.

**This section (everything above "Tries log") is the pass rule. It is committed alone, before any result of this
screen is computed, and it does not change afterwards.** A pass is a lead, not a win (D-084 reading 3): a win needs
stage 3 on spans that no choice used, judged by the paired comparator.

## The question

vol_sizing_s1 (D-084 experiment 1) found that the default strategy's gross edge is +0.48 bps per round trip at 46
trades a day, so at 10 bps per side it loses about half its equity in each 10-day block. In this market the size of
a move is more predictable than its sign: on acc_recheck_v1's Binance blocks a HAR logistic ranks moves larger than
20 bps at AUC 0.70-0.73, against a direction AUC of 0.527 (acc_recheck_v1 REPORT 6.2, 6.3).

**Is there a rule that trades rarely, only when a large move is predicted, with a gross edge per round trip large
enough to survive 10 bps per side?**

A large predicted move does not give the side of the trade. Every arm below states where its side comes from, and one
arm takes no view on the side (always long).

Setup: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099...), the Binance timed
layout (train 43,200, val 30,000, cal 30,000, OOS 14,851 minutes), 60-bar window, horizons 10/15/20 minutes; the
default network (the D-073 bundle).

## Data

- **Cells (read-only, main checkout `runs/scenarios/`):** the same 24 cells as vol_sizing_s1 (`vs1_lib.CELLS`), the
  `hygiene` arm of
  - `funnel_night_v1_screen`, set A, folds -10..-2, seed 0 (9 cells);
  - `funnel_night_v1_confirm`, set B, folds -10..-6, seeds 0, 1, 2 (15 cells).
- **The same 14 disjoint OOS blocks as vol_sizing_s1, all dev folds, about 144.4 days:**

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

  Each fold also reads its own training block (the HAR logistic's fit) and its calibration block (every threshold),
  both before its OOS block. No other span is read, so the unscored spans before the lockbox (vol_sizing_s1 REPORT
  "Folds and months", about 222 days) stay fresh for a stage 3.
- **Excluded:** the test fold -1 (OOS about 2026-10-02..10-12, the lockbox block) is not read.
- **Seeds:** on a set B block, an arm's per-bar returns are the mean over the three seeds' per-bar returns (an equal
  split of capital across the seed models), and each seed's trades weigh 1/3 in the trade statistics.
- **Known before this rule was written:** vol_sizing_s1's results on these blocks: the default strategy's edge
  (+0.48 bps per round trip, 46 trades a day); buy-and-hold's net Sharpe (+1.28 to +1.43 at cost 0); that BTC rose
  more in the hours HAR expected to be volatile (top quintile of predicted volatility +3.3 bps per next hour, t about
  1.6, mean absolute next-hour move 45 bps against 16.5 bps in the bottom quintile); that the network's sigma ranks
  size below HAR's. acc_recheck_v1's AUCs on its own, interleaved blocks. **Not looked at:** any trade, rate or
  return of the arms below on these blocks.

## Signals (all causal: bar t reads CSV rows up to its anchor a_t)

c is the CSV close, r1 the one-minute log return, and RV_k(a) the mean of r1^2 over the k returns ending at row a
(acc_recheck_v1 `cpu_recheck/cpu-unsigned/unsigned.py`, `roll_mean`).

### Size: is a large move predicted? (the gate)

- **HAR:** acc_recheck_v1's `har_lr` (`unsigned.py` lines 60-65, 116-120): a logistic regression (StandardScaler,
  C = 1, max_iter 3,000) of big20 = 1{|c[a+15] / c[a] - 1| > 20 bps} on [log(RV_15 + 1e-14), log(RV_60 + 1e-14),
  log(RV_240 + 1e-14), log(RV_1440 + 1e-14), sin(2 pi hour / 24), cos(2 pi hour / 24), weekend], fitted on the fold's
  training-block anchors (train start + 59 + i). The score is its decision function.
- **NET:** the network's served h1 sigma over the close, `PredictionFrame.sigma("h1") / last_close` (OOS from
  `predictions_oos.npz`, cal from `predictions_cal.npz`).
- **RV (naive, fitting-free):** RV_60(a_t).

**The gate holds at bar t when the score is at least tau, the (1 - q) quantile of the same score over the fold's
calibration-block anchors** (30,000 bars, ending before the OOS block). The primary level is **q = 5%**.

### Side: which way?

- **LONG:** always long. The direction-free control.
- **NET:** the network's calibrated, confidence-weighted P(up) w_t (`SignalFrame.weighted_direction`, var_scale from
  the cal block, as `calibrated_quantile` reads it): long when w_t is above `calibrated_quantile`'s cal-block upper
  line (the 0.9 quantile of w over the cal block), short when below its lower line (the 0.1 quantile), no trade
  between them. These are the default strategy's own entry lines (D-009).
- **REV (contrarian):** z_t = (log c[a_t] - log c[a_t - 15]) / (sqrt(RV_60(a_t)) x sqrt(15)). Short when z_t is
  positive and long when negative, only when |z_t| is at least the 0.8 quantile of |z| over the cal block (20% of
  bars, the default strategy's entry share); no trade otherwise. Why: on acc_recheck_v1's Binance dev folds the
  contrarian score -r15 reached direction AUC 0.527-0.528, level with the network and a 13-feature logistic; the
  filter keeps the 20% largest moves relative to the past hour's volatility, where a reversal would be largest.
- **BRK (breakout, the side of the first move):** a gated bar t, with the book flat and no watch armed, arms a watch:
  the reference close c_t and the band b_t = 1.0 x sqrt(RV_60(a_t)) x sqrt(15) (return units; acc_recheck_v1's barrier
  normalisation with k = 1). At each later bar t' with t < t' <= t + 15 and the book flat, the first close with
  c_t' / c_t - 1 >= +b_t enters long and the first with c_t' / c_t - 1 <= -b_t enters short (decided at t', filled at
  the open of t' + 1), and the watch is disarmed. Without a breakout by bar t + 15 the watch expires after that bar's
  check, and the next gated bar (t + 15 itself included) may arm a new one. A watch never re-arms while one is armed.

## The arms (6)

| arm | gate (q = 5%) | side | its question |
|---|---|---|---|
| **H-LONG** | HAR | LONG | the direction-free control: does the timing alone pay? |
| **H-NET** | HAR | NET | the network's direction, the default strategy's entries, only on large predicted moves |
| **H-REV** | HAR | REV | the minute-scale reversal after a large move, on large predicted moves |
| **H-BRK** | HAR | BRK | momentum after a one-sigma breakout in a predicted volatile period |
| **N-NET** | NET | NET | the network's own outputs only, for size and side |
| **R-REV** | RV | REV | the naive, fitting-free rule |

**Engine:** `strategy.backtest.run_backtest` on the stored OOS bars (next-open fills; one position at a time; size 1,
all equity; no breaks in these blocks). At bar t's close a flat book (t <= n - 2) enters when the arm's gate and
side say so. **Exit: time, H = 15 bars** (`Order.max_hold` 15: filled at the open of the entry bar + 15); no stop,
no target, no exit signal; a position still open at the block's end is closed at its last close (EOW, as the
engine does). Decisions start at bar 0: every signal is defined there.

## Costs

0 (D-044, the default) and **10 bps per side** (`fee_bps` 10, no spread or slippage): the sensitivity line. The
trades are the same at both costs (no decision reads the equity).

## References

- **BHf (buy-and-hold at the arm's exposure):** the engine's buy-and-hold with size f, decided at bar 0 and filled at
  bar 1's open, f = the arm's mean |position| over the block's bars (per cell), held to the block's end, at the same
  cost.
- **Random entry at the same frequency and holding time:** `strategy.backtest.random_same_frequency`, 100 seeds
  (the arm's trade rate over its flat bars, its mean holding time and size, a random side), at both costs.
- **BH-1:** the project's `buy_and_hold` (exposure 1). **CQ-1:** the default strategy (vol_sizing_s1's CQ-1).

## Metrics (per arm, pooled over the 14 blocks)

- **E, the gross edge per round trip (bps):** sum over trades of w x e / sum of w, with e = gross P&L / entry
  notional x 1e4 = side x (exit mid / entry mid - 1) x 1e4 (the cost-0 run's trades) and w = 1 / (the block's number
  of seeds).
- **Trades per day:** the weighted trade count over the 144.4 days.
- **Net Sharpe:** mean / population sd of per-bar net returns x sqrt(525,600), and 0 when the returns are all 0
  (`strategy.performance.sharpe`).
- **P&L:** the sum over the 14 blocks of each block's net total return (each block starts at equity 1); also the
  mean per block with its 95% t interval.
- **Max drawdown:** per block, from the block's equity curve; the mean over blocks and the worst block.
- **Exposure:** the mean |position| over all bars.

## Noise (D-012)

- **(a) Day-block bootstrap.** Units: consecutive 1,440-bar days of each block from bar 0 (the last, shorter day is a
  unit of its own; 154 units). A trade belongs to the unit of its entry bar. 10,000 resamples of the units with
  replacement (numpy `default_rng(388)`), the same draws for every arm and reference, so differences are paired. The
  95% percentile interval of the pooled statistic; for E each draw is sum K_u S_u / sum K_u N_u (S_u the weighted
  sum of e, N_u the weighted trade count of unit u).
- **(b) Fold level.** The statistic on each block alone (14 values, or 14 paired differences); the 95% t interval of
  their mean. A block where the arm has no trade is left out of E's fold line, and the line states its count.

## The pass rule

Each arm has two decided comparisons, **12 in total**:

| id | statistic | minimum effect |
|---|---|---|
| C1.<arm> | E, the gross edge per round trip | +20 bps |
| C2.<arm> | Sharpe(arm, 10 bps) - Sharpe(BHf, 10 bps) | +0.20 |

A comparison **passes** when all three hold: its pooled point estimate is at least its minimum effect; the lower
bound of (a) is above 0; the lower bound of (b) is above 0. It is **reversed** when the upper bounds of (a) and (b)
are both below 0, and **not shown** otherwise. **An arm is a lead when C1 and C2 both pass.**

## Reported, not decided

- Each arm's net Sharpe, P&L, drawdown, exposure and trades per day at both costs, beside BHf, BH-1, CQ-1 and the
  random-entry null (its mean net Sharpe and P&L, and the arm's percentile among the 100 seeds by net Sharpe and by
  gross return, per block, the mean over blocks with a 95% t interval).
- C2's companion at cost 0: Sharpe(arm, 0) - Sharpe(BHf, 0).
- **Decomposition of E per arm:** the oracle ceiling (the mean |exit mid / entry mid - 1| x 1e4 over the arm's own
  trades: the edge with every side right); the long twin (the mean of exit mid / entry mid - 1 over the same trades:
  the edge if every trade were long); the hit rate (e > 0); the long share; the break-even cost per side, E / 2.
- **Sign-flip null at the arm's own trades:** each trade's side replaced by an independent fair coin, 10,000 draws
  (numpy `default_rng(3881)`); the share of draws with an edge at least E. It ignores the dependence between trades.
- **Paired edge differences** with the same day draws: H-NET - H-LONG, H-REV - H-LONG, H-BRK - H-LONG, N-NET - H-NET,
  R-REV - H-REV.
- **Two unfiltered variants** (primary setting): H-NETm (HAR gate; long above the cal median of w, short below) and
  H-REVa (HAR gate; against the trailing 15-bar move on every gated bar). With H-LONG they share the gate's entries,
  so their edges are paired on the same trades.
- **The grid:** every arm at q in {10%, 5%, 2%, 1%} and H in {15, 60} bars (H = 60: max_hold 60). The scores, the
  side rules and their cal-block lines are unchanged (REV's trailing move and BRK's watch stay at 15 bars); only tau
  and the holding change. Per line: E with its two intervals, the oracle ceiling, the long twin, trades per day, net
  Sharpe and P&L at both costs. 8 settings x 6 arms = 48 lines, 6 of them the decided arms.
- Per-block tables; the seed spread of the NET arms on set B.
- **Tries:** 12 decided comparisons; every other line above is descriptive and labelled so. Anything tried after this
  commit is appended to the tries log below, with its time, and is exploratory.

## Checks before any result is read

1. CQ-1 at cost 0 reproduces every cell's stored `backtest/sharpe_net` and `backtest/total_return` (to 1e-9);
   vol_sizing_s1's check 1, reused.
2. Every OOS anchor is a dev-fold anchor of its cell (block "test", role "dev", fold -10..-2), its timestamp and close
   equal the CSV's, the CSV's sha256 matches, and the block ends before 2026-10-01; vol_sizing_s1's check 3, reused.
3. **Causality:** at 40 random anchors per block (numpy `default_rng(38803)`), every price signal (the HAR score,
   RV_60, z) recomputed from the CSV rows up to a_t alone equals its full-file value (to a relative 1e-12); the
   training block's last label (last anchor + 15) lies before the calibration block's first anchor, and the
   calibration block's last anchor before the OOS block's first.
4. At the same anchors, the four RV_k equal an exact window sum (`math.fsum` of the window's squared one-minute log
   returns) to a relative 1e-6 or an absolute 1e-16.
5. **Engine (after the run, pass or fail only):** every trade that is not EOW holds exactly H bars; the trades are the
   same at both costs; H-LONG, H-NETm and H-REVa have the same entry bars in every cell where both side rules give a
   side at every bar where H-LONG enters (the check names the cells where they do not).

If a check fails, the screen stops and reports.

## Expected precision and the prior (estimates, before any result)

- **E's noise:** at q = 5% the gated arms should trade about 1 to 8 times a day (a few hundred to about a thousand
  trades over 144 days) with a per-trade sd of about 30-60 bps, so E's 95% half-width should be about 3-8 bps. A
  true edge of 20 bps would clear both lower bounds easily; the point criterion binds.
- **C2's noise:** two Sharpe ratios over 144 days that move little together: a 95% half-width of about 4-5. C2 can
  pass only with an arm's net Sharpe at 10 bps near +6 or more, which at these trade rates needs a gross edge of
  roughly 25-35 bps.
- **The prior is against a pass at H = 15.** From vol_sizing_s1 E2, the mean absolute 15-bar move in the top 5% of
  predicted volatility should be about 25-35 bps, so 20 bps of edge needs the side right on most of the move. The
  default strategy's edge is about 3% of the mean 15-minute move (0.48 bps against about 14.6 bps). A pass needs a
  direction signal far stronger on large moves than any measured so far, or a timing that catches a drift; the
  descriptive grid shows how E and the ceiling scale with q and H.

## Outputs

`runs/experiments/nt388_big_moves_s1/`: this README, the scripts, `checks.json`, `cells.json`, `nulls.json`,
`results.json`, `tables.txt` and one figure (equity at both costs and the distribution of the edge per trade,
`visualization/theme.py`, PNG). The per-bar arrays and trades stay outside the repository
(`D:/Разобрать/nt/nt388_scratch`, or `NT388_SCRATCH`). The REPORT text goes to the lead (the harness refuses a
subagent's report file).

## Tries log

(Appended after the pass-rule commit; never edited above this line.)

- **2026-12-04 ~18:48, exploratory (after the verdicts were read: no lead; nothing here changes a verdict).**
  `explain.py`:
  - X1: why BHf's pooled Sharpe (+3.4 at cost 0) sits above BH-1's (+1.4): per block, the BHf size f_b against
    BTC's block return, and BHf's pooled Sharpe recomputed with one common f (the pooled mean of f_b);
  - X2: how broad H-LONG's edge is: per-block E, the blocks that carry it, and E without the two largest blocks;
    beside it, BTC's mean 15-bar return over all OOS bars (the unconditional drift), to separate the gate's timing
    from the months' drift;
  - X3: the grid's two N-NET lines at q = 1% whose two lower bounds clear 0 (H = 15 and H = 60): their trades per
    block, per-block E, E without the largest block, and how many of the 42 non-decided grid lines clear both lower
    bounds (the count of such lines expected by chance is the caveat).
- **2026-12-05 ~05:25, process (no new try, no definition changed).** The machine pause of 2026-12-04 18:50 (D-085)
  killed the first nulls run (three worker processes) after 3 of 24 cells, before it wrote anything. The nulls were
  re-run as one resumable process (`run_screen.py --nulls`, 525 s, peak 0.47 GB), and `analyze.py` was re-run with
  them; every decided number is unchanged. One cell has no null: H-BRK made no trade on A-4 (`random_same_frequency`
  returns no percentile without trades), so that block is left out of H-BRK's null lines and the tables say so, as
  "Noise" (b) does for E's fold line.
