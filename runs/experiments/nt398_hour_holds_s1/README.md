# nt398_hour_holds_s1: side signals at holds of 1 and 4 hours (funnel stage 1, CPU screen)

NT-398 (P1), D-084's experiment 3; the funnel's stage 1 (D-072, OPERATING_MODEL "The funnel for exploratory work").
Role: `experimenter-maths`. Branch `nt398-s1` from the local `remediation/plan` a459a739, worktree
`D:/Разобрать/nt/nt_exp_398`. CPU only, prices only: no GPU job, no network training, no SPEC and no QA at this stage.

**This section (everything above "Tries log") is the pass rule. It is committed alone, before any result of this
screen is computed, and it does not change afterwards.** A pass is a lead, not a win (D-084 reading 3): a win needs
stage 3 on spans that no choice used, judged by the paired comparator.

## The question

vol_sizing_s1 and nt388_big_moves_s1 (D-084 experiments 1 and 2) found that at 15-60 minute holds no signal the
project has pays at 10 bps per side. The default strategy's gross edge is +0.48 bps per round trip. The best gated
rule, always long on the top 5% of HAR-predicted large moves, makes +4.8 bps, and that is drift. Every side rule was
at or below 0: the side is the binding constraint. NT-388's report names holds of hours to days, where moves dwarf the
cost, as one route to a material payoff.

**Does any price-only side rule clear a gross edge of 20 bps per round trip at holds of 1 or 4 hours?**

The network's horizons are configuration (D-022), so it could be trained at hour horizons on the GPU. This screen asks
first, cheaply, whether prices carry side information of that size at those holds at all.

Setup: Binance BTC/USDT 1-minute (`nt_fwd_data/BTCUSDT_1m_2025-10_onward.csv`, sha256 b2b28099...), the Binance timed
layout's 14 dev OOS blocks (train 43,200, val 30,000, cal 30,000, OOS 14,851 minutes); holds of 60 and 240 one-minute
bars.

## Data

- **The same 14 disjoint OOS blocks as vol_sizing_s1 and NT-388, all dev folds, about 144.4 days:**

  | fold | set A OOS | set B OOS |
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

- **One stored cell per block** (seed 0 of the `hygiene` arm of `funnel_night_v1_screen` / `_confirm`, `vs1_lib.CELLS`)
  supplies the block's anchors, its bars and its fold's training and calibration blocks. Every arm reads prices only,
  so the seed does not matter.
- **Fitting:** each fold's training block (the HAR logistic, the linear side model) and its calibration block (every
  threshold), both before its OOS block. A trailing feature at a bar reads the CSV rows up to its anchor; at the first
  OOS bars that reaches back at most 1,440 rows, into the 80-row gap and the fold's own calibration block.
- **Not read:** the test fold -1 (the lockbox block, OOS about 2026-10-02..10-12), and every CSV row after the last
  anchor of block A-2 (2026-09-22 08:37): the data are cut there before any feature is computed. No arm is evaluated
  on the about 222 unscored days before the lockbox (vol_sizing_s1 REPORT "Folds and months"), so they stay fresh for
  a stage 3.
- **Known before this rule was written** (all on these 14 blocks):
  - vol_sizing_s1: the default strategy's edge (+0.48 bps per round trip, 46 trades a day); buy-and-hold's net Sharpe
    (+1.28 to +1.43 at cost 0, +1.67% per block); the next-60-bar return by quintile of HAR-predicted volatility (top
    quintile +3.28 bps, bottom -0.98; mean absolute move 16.5 to 45.1 bps).
  - NT-388: every grid line at 15- and 60-bar holds. Among them, the always-long edge in HAR-predicted volatile hours
    at H = 60: +7.3 bps at q = 10%, +10.2 at q = 5%, +16.7 to +18.0 at q <= 2% (drift; the August block A-3 carries
    much of it). Its 15-bar contrarian and breakout sides at H = 60 were near 0 with wide intervals. The HAR gate's
    realised OOS rate at q = 10% was 8.35% of bars on average, 1.7-29.2% by block.
  - The power inputs below, computed from the fitting blocks without a side.
  - **Not looked at:** any trade, rate or return of the trailing-4h or trailing-24h side rules below, or of the linear
    side model, on any block, at any hold.

## Signals (all causal: bar t reads CSV rows up to its anchor a_t)

c is the CSV close, lc = log c, r1 the one-minute log return, and RV_k(a) the mean of r1^2 over the k returns ending
at row a (NT-388's `roll_mean`).

- **The trailing move:** r_L(a) = lc[a] - lc[a - L]. **One lookback per hold:** L = 240 (4 h) for the 1-hour hold and
  L = 1,440 (24 h) for the 4-hour hold.
- **The trailing move in volatility units:** z_L(a) = r_L(a) / (sqrt(RV_1440(a)) x sqrt(L)).
- **HAR score:** NT-388's, unchanged (its README "Size"): a logistic regression (StandardScaler, C = 1, max_iter
  3,000) of big20 = 1{|c[a+15] / c[a] - 1| > 20 bps} on [log(RV_15 + 1e-14), log(RV_60 + 1e-14), log(RV_240 + 1e-14),
  log(RV_1440 + 1e-14), sin(2 pi hour / 24), cos(2 pi hour / 24), weekend], fitted on the fold's training-block
  anchors. The score is its decision function.
- **Gate G (q = 20%):** the HAR score is at least its 0.80 quantile over the fold's calibration-block anchors: the top
  fifth of predicted volatility (vol_sizing_s1 E2 found the largest moves in that quintile).
- **Filter Z (p = 0.80):** |z_L| is at least its 0.80 quantile over the calibration-block anchors: the largest fifth
  of trailing moves, relative to the trailing day's volatility (NT-388's REV share).

## The arms

| arm | hold H | enters at a flat bar t when | side | its question |
|---|---|---|---|---|
| **MOM-1h** | 60 | r_240 != 0 | sign(r_240) | does the trailing 4-hour move continue over the next hour? |
| **MOMG-1h** | 60 | G and r_240 != 0 | sign(r_240) | the same, in predicted-volatile hours only |
| **REV-1h** | 60 | Z (L = 240) and r_240 != 0 | -sign(r_240) | do the largest 4-hour moves revert over the next hour? |
| **MOM-4h** | 240 | r_1440 != 0 | sign(r_1440) | does the trailing 24-hour move continue over the next 4 hours? |
| MOMG-4h (descriptive, power) | 240 | G and r_1440 != 0 | sign(r_1440) | as MOMG-1h |
| REV-4h (descriptive, power) | 240 | Z (L = 1,440) and r_1440 != 0 | -sign(r_1440) | as REV-1h |

**The always-long controls** take the same entries with the side always long: LONG-1h and LONG-4h (every flat bar),
LONGG-1h and LONGG-4h (gate G), LONGZ-1h and LONGZ-4h (filter Z). Each shows the drift on its arm's own entries. They
are references and are never decided: the always-long edge in predicted-volatile hours on these blocks is already
known from NT-388, so a decision on it would rest on a seen result.

**Engine:** `strategy.backtest.run_backtest` on the stored OOS bars (next-open fills; one position at a time; size 1,
all equity; no breaks in these blocks). At bar t's close a flat book (t <= n - 2) enters when the arm says so. **Exit:
time, after H bars** (`Order.max_hold` = H: filled at the open of the entry bar + H). No stop, no target and no exit
signal. The book is flat during the exit bar and may enter again at its close. A position still open at the block's
end is closed at its last close (EOW). Decisions start at bar 0. So an arm that enters at every flat bar holds a
position H / (H + 1) of the time, and every trade is one round trip.

## Costs

0 (D-044, the default) and **10 bps per side** (`fee_bps` 10, no spread or slippage). The trades are the same at both
costs (no decision reads the equity).

## References

- **BHf (buy-and-hold at the arm's exposure):** the engine's buy-and-hold with size f, decided at bar 0, filled at bar
  1's open and held to the block's end, at the same cost; f = the arm's mean |position| over the block's bars.
- **Random entry at the same frequency and hold:** `strategy.backtest.random_same_frequency`, 100 seeds (the arm's
  trade rate over its flat bars, its mean holding time and size, a random side), at both costs. An arm and its control
  share entries, so they share this null; the control's own null is run only where check 5 finds different entries.
- **BH-1:** the project's `buy_and_hold` (exposure 1). **CQ-1** (the default strategy): quoted from NT-388's
  `results.json`, not re-run (it reads the network and its seeds).

## Metrics (per arm, pooled over the 14 blocks)

- **E, the gross edge per round trip (bps):** the mean over trades of e = gross P&L / entry notional x 1e4 = side x
  (exit mid / entry mid - 1) x 1e4, from the cost-0 run's trades.
- **Trades per day:** the trade count over the 144.4 days.
- **Net Sharpe:** mean / population sd of the per-bar net returns x sqrt(525,600), and 0 when the returns are all 0.
- **P&L:** the sum over the 14 blocks of each block's net total return (each block starts at equity 1); also the mean
  per block with its 95% t interval.
- **Max drawdown:** per block, from the block's equity curve; the mean over blocks and the worst block.
- **Exposure:** the mean |position| over all bars.

## Noise (D-012)

- **(a) Day-block bootstrap.** Units: consecutive 1,440-bar days of each block from bar 0 (the last, shorter day is a
  unit of its own; 154 units). A trade belongs to the unit of its entry bar. 10,000 resamples of the units with
  replacement (numpy `default_rng(398)`), the same draws for every arm and reference, so differences are paired. The
  95% percentile interval of the pooled statistic; for E each draw is sum K_u S_u / sum K_u N_u (S_u the sum of e and
  N_u the trade count of unit u).
- **(b) Fold level.** The statistic on each block alone (14 values, or 14 paired differences); the 95% t interval of
  their mean. A block where an arm has no trade is left out of E's fold line, and the line states its count.

## Power (computed before this rule, from the fitting blocks only)

`power.py` (committed with the code; output `power.json`) fitted each fold's HAR logistic on its training block and
every threshold on its calibration block, and ran each arm's entry rule on the **calibration block's bars alone**, as
the engine would (EOW at that block's last bar). It applied no side: each trade's move entered only as its square, the
noise of a side that is independent of the move. No OOS bar was indexed. Scaled to the OOS block length (x 14,851 /
30,000):

| arm | trades per OOS block | trades over 14 blocks | per day | RMS move per trade, bps | mean abs move (the ceiling), bps | 95% half-width of E, day bootstrap / fold t (no skill), bps | x 1.4 | 20 bps as a share of the ceiling |
|---|---|---|---|---|---|---|---|---|
| MOM-1h (= LONG-1h) | 243.6 | 3,410 | 23.6 | 49.9 | 32.0 | 1.67 / 1.85 | 2.6 | 0.63 |
| MOMG-1h (= LONGG-1h) | 68.3 | 956 | 6.6 | 70.5 | 49.6 | 4.47 / 4.96 | 6.9 | 0.40 |
| REV-1h (= LONGZ-1h) | 85.4 | 1,196 | 8.3 | 60.5 | 39.2 | 3.43 / 3.84 | 5.4 | 0.51 |
| MOM-4h (= LONG-4h) | 61.9 | 866 | 6.0 | 96.1 | 63.9 | 6.40 / 7.05 | 9.9 | 0.31 |
| MOMG-4h (= LONGG-4h) | 25.4 | 355 | 2.5 | 124.0 | 86.5 | 12.90 / 14.65 | 20.5 | 0.23 |
| REV-4h (= LONGZ-4h) | 21.9 | 307 | 2.1 | 103.0 | 68.2 | 11.52 / 13.07 | 18.3 | 0.29 |

- **The allowance x 1.4** applies to the larger of the two half-widths. It covers what this calculation leaves out: the
  edge and the drift vary between blocks, and a threshold fitted on the calibration block fires at rates that vary
  several-fold between OOS blocks. On NT-388's six q = 10%, H = 60 lines the realised fold-level half-width was 1.18 to
  1.61 times the day-bootstrap one (median 1.24), against about 1.1 here.
- **Rule: an arm is decided only when its allowed half-width is at most 14 bps.** A true edge of 20 bps then clears
  both lower bounds with a probability of about 0.8 or more. It passes the point criterion with about 0.5, and with
  about 0.92 or more at a true 30 bps.
- **MOMG-4h (20.5) and REV-4h (18.3) cannot resolve 20 bps: they are descriptive only.** The 4-hour hold is decided
  by MOM-4h alone.
- **C2's noise:** two Sharpe ratios over 0.40 years that move little together give a 95% half-width of about 4.4
  with independent returns; NT-388's C2 lines realised 5-10. Net Sharpe at 10 bps is about (E - 20) / RMS x
  sqrt(trades per year), and BHf's is about +1.3 to +3.4 (NT-388 X1). So C2 can pass only with E of roughly 23-26 bps
  (MOM-1h), 27-35 (REV-1h), 29-39 (MOMG-1h) or 33-43 (MOM-4h): C2 binds harder than C1 (estimates).

## The pass rule

The four decided arms have two decided comparisons each, **8 in total**:

| id | statistic | minimum effect |
|---|---|---|
| C1.<arm> | E, the gross edge per round trip | +20 bps |
| C2.<arm> | Sharpe(arm, 10 bps) - Sharpe(BHf, 10 bps) | +0.20 |

for <arm> in MOM-1h, MOMG-1h, REV-1h, MOM-4h.

A comparison **passes** when all three hold: its pooled point estimate is at least its minimum effect; the lower bound
of (a) is above 0; the lower bound of (b) is above 0. It is **reversed** when the upper bounds of (a) and (b) are both
below 0, and **not shown** otherwise. **An arm is a lead when C1 and C2 both pass.**

**Label (it changes no verdict):** a lead whose paired edge difference against its always-long control (same trades;
"Reported, not decided") has a day-bootstrap lower bound at or below 0 is reported as "drift-explained".

## Reported, not decided

- **The material line (D-084 reading 2)** for the six side arms and the six controls at both costs: net Sharpe, P&L
  (sum and per block), max drawdown, exposure and trades per day, beside BHf; for the side arms also the random-entry
  null (its mean net Sharpe and P&L, and the arm's percentile among the 100 seeds by net Sharpe and by gross return,
  per block, the mean over blocks with a 95% t interval). BH-1 at both costs; CQ-1 quoted.
- C2's companion at cost 0: Sharpe(arm, 0) - Sharpe(BHf, 0).
- **Decomposition of E per arm:** the ceiling (the mean |exit mid / entry mid - 1| x 1e4 over the arm's trades: the
  edge with every side right); the long twin (the same trades taken long); the hit rate (e > 0); the long share; E on
  the long trades and on the short trades; the break-even cost per side, E / 2.
- **Sign-flip null at the arm's own trades:** each trade's side replaced by an independent fair coin, 10,000 draws
  (numpy `default_rng(3981)`); the share of draws with an edge at least E. It ignores the dependence between trades.
- **Paired edge differences,** with the same day draws: each side arm minus its always-long control, on the same trades
  (MOM - LONG, MOMG - LONGG, REV - LONGZ, at both holds).
- **The grid** (each line: E with its two intervals, the ceiling, the long twin, trades per day, net Sharpe and P&L at
  both costs):
  - MOM at L in {60, 240, 1,440} x H in {60, 240} (6 lines, 2 of them decided);
  - MOMG at q in {50%, 20%, 5%} and REV at p in {0.50, 0.80, 0.95}, each x H in {60, 240} (12 lines, 2 decided);
    the score, z and the lookback are unchanged, only the cal-block threshold moves;
  - the six controls at their arms' settings.
- **The exposure forms** MOM-X, MOMG-X and REV-X at both holds (6 lines; the primary settings): the same side
  information held while it is unchanged. An `ExposureStrategy` decides at every bar t with t % H == 0; its target is
  the arm's side when the arm's entry condition holds at t, and 0 otherwise. Band 0.5 (a change of target trades;
  price drift does not), filled at the next open, closed at the block's last close. Per line: the edge per round trip
  (the engine's `breakeven_cost_bps`, gross P&L / traded notional x 2 x 1e4), fills per day, net Sharpe and P&L at
  both costs. Its holding time is endogenous and longer than H.
- **The linear side model** LIN-1h and LIN-4h (2 lines; the closest price-only stand-in for a network at hour
  horizons). Model: a logistic regression (StandardScaler, C = 1, max_iter 3,000) of 1{c[a+H] > c[a]} on [z_15, z_60,
  z_240, z_1440, log(RV_60 / RV_1440), log RV_1440, sin and cos of the hour, weekend], with z_L as above. It is fitted on
  the fold's training-block anchors whose label ends inside that block (a + H at most its last anchor). Side: long when
  its decision function is above the median of the function over the cal-block anchors, short below. It enters at
  every flat bar, hold H. Same line contents as the grid.
- Per-block tables; the realised share of OOS bars under G and Z per block.
- **Tries:** 8 decided comparisons; every other line above is descriptive and labelled so. Anything tried after this
  commit is appended to the tries log below, with its time, and is exploratory.

## Checks before any result is read

1. CQ-1 at cost 0 reproduces each of the 14 cells' stored `backtest/sharpe_net` and `backtest/total_return` (to
   1e-9): the bars and signals load as the scorer built them (vol_sizing_s1's check 1).
2. Every OOS anchor is a dev-fold anchor of its cell (block "test", role "dev", fold -10..-2), its timestamp and close
   equal the CSV's, the CSV's sha256 matches, the block ends before 2026-10-01, and no CSV row after A-2's last anchor
   is kept in memory (vol_sizing_s1's check 3).
3. **Causality:** at 40 random anchors per block (numpy `default_rng(39803)`), r_240, r_1440, z_15, z_60, z_240,
   z_1440, the HAR score and the linear model's decision function, recomputed from the CSV rows up to a_t alone, equal
   their full values (to a relative 1e-12). The training block's last label lies before the calibration block's first
   anchor, and the calibration block's last anchor before the OOS block's first.
4. At the same anchors, RV_15, RV_60, RV_240 and RV_1440 equal an exact window sum (`math.fsum` of the window's squared
   one-minute log returns) to a relative 1e-6 or an absolute 1e-16.
5. **Engine (after the run, pass or fail only):** every trade that is not EOW holds exactly H bars; the trades are the
   same at both costs; each side arm and its control have the same entry bars in every block where the side is not 0
   at any control entry (the check names the blocks where it is); MOM, MOM's grid lines and LIN enter at every flat
   bar where their side is not 0 (consecutive entries H + 1 bars apart otherwise; the check counts the bars where the
   side is 0).

If a check fails, the screen stops and reports.

## Expected outcome and the prior (estimates, before any result)

- **The prior is against a pass at both holds.** 20 bps is 31-63% of the ceiling on the decided arms' trades. The
  best side rule measured on these blocks captured about 3% of its ceiling (the default strategy: 0.48 of 15.5 bps).
  NT-388's side rules captured -8% to +3% of theirs. A pass needs a side signal about ten times stronger than any
  measured so far.
- **The likeliest outcome is no lead, with tight intervals.** At 1 hour the half-widths of E are about 2-7 bps, so the
  screen can bound the side information at that hold to a few bps per round trip.
- **Drift:** buy-and-hold made about +23% over the 144 days. That is about +0.7 bps per 1-hour trade and +2.7 bps per
  4-hour trade, more in predicted-volatile hours (NT-388). A momentum side that is long more often than short in a
  rising year inherits part of it; the long twin and the paired differences show how much.

## Outputs

`runs/experiments/nt398_hour_holds_s1/`: this README; the scripts (`power.py`, `nt398_lib.py`, `checks.py`,
`run_screen.py`, `analyze.py`, `figure.py`); `power.json`, `checks.json`, `checks5.json`, `cells.json`,
`nulls.json`, `results.json`, `tables.txt`; one figure (`visualization/theme.py`, PNG). The per-bar arrays and trades
stay outside the repository (`D:/Разобрать/nt/nt398_scratch`, or `NT398_SCRATCH`). The REPORT text goes to the lead
(the harness refuses a subagent's report file).

## Tries log

(Appended after the pass-rule commit; never edited above this line.)

- **2026-12-05 ~06:30, process (no new try, no definition changed).**
  - `analyze.py`'s first version read an exposure for BH-1, which has no run record in `cells.json`; it was fixed
    before the first analysis run (0358c5e5), so every output comes from committed code.
  - The random-entry nulls draw once per side arm and cost; the arm's control is scored on the same 100 draws when
    its matched rate, hold and size equal the arm's (the null depends only on them), and gets its own draws
    otherwise (LONG-1h on A-3, where one zero 4-hour return shifted MOM-1h's entries by a bar). On block A-10 every
    side arm's cost-0 null was also computed by `random_same_frequency` itself and was equal.
  - The figure's "C1: 20" label overlapped the panel subtitles at the first render and was moved (cosmetic).
- **2026-12-05 ~06:33, exploratory (after the verdicts were read: no lead; nothing here changes a verdict).**
  `explain.py`:
  - X1: the two descriptive 4-hour lines whose point edge is near +-20 bps, MOMG-q05-4h (+21.7) and REV-p95-4h
    (-20.0): per block their trades, E, long twin and BTC's block return; E without the block that contributes most;
    the side minus the long twin;
  - X2: how many of the 22 descriptive fixed-hold lines clear both lower bounds, have both upper bounds below 0, or a
    point edge of at least 20 bps.
