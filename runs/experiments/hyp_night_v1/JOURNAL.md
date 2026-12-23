# The night of 2026-12-23: hypotheses and new trading networks (D-089)

The owner's request, about 01:18: «Эта сессия должна будет паниматься проверкой гипотез и разработке новых торговых сетей, проверок и алгоритмов.
Загрузи компьютер на ночть до 11 утр минимум.» Branch `nt-hyp-night`, worktree `D:/Разобрать/nt/nt_hyp_night`. The owner's page:
`presentations/10_night_networks.html`.

**Answer.** Nothing of tonight can be traded. Two plain formulas are better than the project's network on the 23 Binance blocks that may be scored: HAR for the size of a move (23 of 23), and for
its direction a linear formula of indicators and the state of the market, trained on all past minutes with weights that fade (21 of 23, `length_s1`; it needs about 100 new days before it counts
as confirmed, and more than half of its lead is the network's weakness: an untrained RSI of 30 minutes is better than the network too). The network adds little to the simple formula it starts from: a weak product of two RSIs that was really there it did not find, a strong one only in part (`planted_indicator_v1`), though on real
prices no rule of that kind worth +0.002 AUC is there (`even_s1`). Two things can be repaired in it now
(NT-438), one in the project's yardstick needs a decision (NT-458), and six ideas are worth another test (NT-451, 452, 454, 455, 457, 520). The first big sweep (NT-050) needs another design before it runs: ten development days cannot tell skill from luck (`luck_line_s1`).
Every result here is exploratory: nothing went through a stage 3 (`other_years_s3` is the first), and no default changes.

## What came out

| study | question | answer | checked by somebody else |
|---|---|---|---|
| [seriesnet_s1](../seriesnet_s1/REPORT.md) | a small network with separate parts for direction and size | size +0.0045 CRPSS over the default network at the same scale, a lead; direction fails; it finds a planted product of two RSIs (0.92 of the edge) | yes |
| [deep_history_s1](../deep_history_s1/REPORT.md) | eight years of minutes and a deep network | too little for every test (W1 to W4, S1, S2); most of the lead over a linear layer in direction was the jump of the last price (+0.0017 [-0.0003, +0.0037] without it); training longer than the old stop rule pays, +0.0043 AUC (S3; +0.0036 without the jump) | yes |
| [unseen_days_s2](../unseen_days_s2/REPORT.md) | the night's best models on nine other blocks | direction +0.0060 [-0.0085, +0.0205], not confirmed; size +0.0077 [+0.0051, +0.0104], a fragile pass, and a plain HAR gives nearly all of it | yes, `har.py` too |
| [freshness_s1](../freshness_s1/REPORT.md) | what does a training block that ends 42 days before the scored days cost? | +0.0055 AUC [+0.0042, +0.0070] on 261 Bitstamp blocks, the same without the jump of the last price; not visible on Binance (5 of 14 blocks) | yes |
| [learned_periods_s1](../learned_periods_s1/REPORT.md) | periods by gradient against the textbook and against a random search | one short gradient run beats neither (L1 to L4 fail) | yes |
| [learned_fair_s1](../learned_fair_s1/REPORT.md) | the same with the same number of model fits for both | equally good (+0.0002 AUC [-0.0009, +0.0013]); both about +0.002 over the textbook periods on today's metric (P2 passes, fragile; P3 fails), not shown without the jump of the last price (+0.0013 [-0.0006, +0.0033], `bounce_audit_s1`) | yes |
| [policynet_s1](../policynet_s1/REPORT.md) | a network trained on its own profit | learned products of indicators a lead (+0.54 of Sharpe, half of it from 2021); learned periods did not help; no network beats the manual search | yes |
| [slow_money_s1](../slow_money_s1/REPORT.md) | the manual search: 188 slow rules | +48% a year, Sharpe 1.37 after 10 bps per side; not shown better than holding (+0.22 [-0.41, +0.79]) | yes |
| [tail_reversal_s1](../tail_reversal_s1/REPORT.md) | buying after the largest 4-hour falls | +124 bps a trade on 94 trades, zero not excluded at the worst prices, +0.3 bps on the Binance year (7 trades): a lead | yes |
| [timing_null_s1](../timing_null_s1/REPORT.md) | do the slow strategies choose their moments better than random moments? | the manual search: not shown, the same search earns as much in 17% of the markets without a trend (N3 fails); the network trained on its profit: shown, thinly: trained anew on 227 such markets it never earned as much (N5 passes, p 0.0044), but the best of them came within 0.03 points and rounding alone moves its own figure by more (p up to 0.013); that it is better than holding is still not shown | yes |
| [null_size_s1](../null_size_s1/REPORT.md) | is the project's own comparison with random trades honest when it is read as a 5% test? | by return 9.7% false alarms for the default strategy (Z1, needs a repair); no error beyond the 7.5% set in advance for Z2 to Z4, though Z4's 7.2% excludes 5%; by Sharpe ratio after 10 bps useless (80%) | yes |
| [yardstick_s1](../yardstick_s1/REPORT.md) | who would win the leaderboard under each way of counting costs (question L)? | with its guard-rails: on nine blocks nobody, no row beats holding; on five blocks today's rule crowns a strategy that loses about 11% of the account per ten-day block after costs (mean of three seeds), with costs counted nobody wins. (b) and (c) cannot be told apart; (b) fails its own test (Y2: 7.4% against 5%). Added at 13:06: none of the 58 rows that trade is estimated to pay 1 bp per side (the best 0.51 and 0.78; with noise up to 1.2, one rarely trading row 5.1; Binance takes 10; `breakeven.py`) | yes, three times; each time words corrected |
| [timing_s1](../timing_s1/REPORT.md) | may the forecast choose the minute of a trade that must happen anyway? | saved 3 bps until 2022, nothing shown since (M1, M2 fail) | yes |
| [shape_s1](../shape_s1/REPORT.md) | is a Gaussian the right shape around the predicted size? | the right shape gives +0.0013 to +0.0016 CRPSS, below the +0.002 asked (S1 to S3 fail); but a Gaussian "99%" interval holds 96 to 98%, and one t shape holds 98.3 to 99.0% in calm and wild minutes and at every hour, averaged over the blocks (V1, V2 pass, V2 thinly); single blocks miss often | yes |
| [size_money_s1](../size_money_s1/REPORT.md) | is the size forecast worth money by itself (hold less bitcoin before wild days)? | not shown: Sharpe ratio 1.01 against 1.16 for holding (D1 -0.15 [-0.37, +0.06], D2 -0.08 [-0.29, +0.10], both fail; neither difference is outside its noise); the risk fell | yes |
| [long_linear_s1](../long_linear_s1/REPORT.md) | indicators against trailing returns over 91 months | price indicators +0.005 AUC; the signal fades from 0.59 (2019) to 0.52 (2025); counted from the next open from 0.55 to 0.52 (`delay_s1`) | yes |
| [delay_s1](../delay_s1/REPORT.md) | is the direction signal still there from the next open, and one minute later? | on Binance yes (100% and 95% of the network's skill, K1, which could not fail there, and K2 hold); on Bitstamp in 2018 to 2020 only 62%: the rest is the jump to the next trade, most likely the bounce between bid and ask (K3). Trained on the move from one minute later, a linear model of eight Bitstamp years scores +0.0023 AUC [+0.0011, +0.0035] more on Binance (K4, one fit per model) | yes |
| [har_plus_s1](../har_plus_s1/REPORT.md) | can the HAR formula be made better from the same bars? | on Bitstamp +0.0021 CRPSS [+0.0018, +0.0025] (H1 passes); on Binance not shown, +0.0006 [-0.0007, +0.0020] (H4 fails), a weekend column undoes it; trees fitted on a year of Bitstamp minutes are the best size forecast of the night on Binance, +0.0019 over HAR (a lead, the best of nine arms: [+0.0007, +0.0031] once that is allowed for) | yes |
| [bounce_audit_s1](../bounce_audit_s1/REPORT.md) | do the night's findings about direction on Bitstamp stand when the move is counted from one minute later? | fresh training days stand (99% of the gain is left, A1), longer training stands (85%, A3), learned periods over the textbook ones are no longer shown (+0.0013 [-0.0006, +0.0033], A2; what they lost sits in 2019 and 2020) | yes, words corrected |
| [edge_size_s1](../edge_size_s1/REPORT.md) | do direction and size together (the expected move) find trades that pay 20 bps? | no (E1 to E3 fail: 30, 130 and 75 trades in 6.5 years, none shown to pay); the expected move picks better than confidence on Bitstamp (+4.7 bps gross at the strictest 1%, E4), not shown on Binance; at cost 0 the account of the 15-minute rule would grow 266% a year (sum of the trades 151%), at 1 bp per side it loses 13% | yes, words corrected |
| [stored_audit_s1](../stored_audit_s1/REPORT.md) | do the project's own direction findings on Bitstamp (`capacity_v1`, NT-315, `loss_prune_v1`; folds of 2023 and early 2024) stand without the jump of the last price? | yes, all three (C1 to C3): counting from one minute later costs 3 to 5% of the skill on these folds, no more than a minute's wait costs on Binance; three seeds averaged +0.0150 AUC over the mean seed [+0.0047, +0.0252], the simple logistic +0.0192 over the network of that time [+0.0082, +0.0302], both fragile (nested training days, shared seeds) | yes, words corrected |
| [ensemble_s1](../ensemble_s1/REPORT.md) | does averaging several trainings help today's default network on Binance (NT-514)? | hardly: direction +0.0013 AUC [+0.0001, +0.0025] against the +0.005 asked for (E1 fails), size +0.0007 CRPSS [+0.0005, +0.0009] against +0.002 (E2 fails), and HAR stays better than the average on 14 of 14 blocks (E3). The network before D-073 gained +0.0089 on the same five blocks: its trainings disagreed, today's hardly do | recomputed by the lead of the other session, 13:36: every number agrees |
| [fold_corr_s1](../fold_corr_s1/REPORT.md) | how strongly do folds that share training days correlate (the label of D-090)? | three to eight blocks apart, common training minutes add nothing that can be seen (R1: +0.010 [-0.057, +0.075]; between direct neighbours this is open); neighbouring folds correlate all the same (+0.22 between two models' differences), and one sure reason is that effects change over months and years: the 95% interval over 5, 9 and 14 neighbouring blocks contains the mean of 7.4 years in 84, 79 and 74% of the cases (R2, R3 fail), with a year between five folds in 93%. The sign of a clear result over five neighbours is right in 91 to 100% for ten of eleven comparisons, 77% for the weakest | yes, twice (13:43 and 14:12); its proposal for the label of D-090 is withdrawn |
| `har_anchor_s1/encompass.json` | does the variance head know anything beyond HAR? | almost nothing | yes |
| [ind_skip_s2](../ind_skip_s2/REPORT.md) (NT-450) | 19 scale-free indicators as the input of the default network's direction skip | **passes its rule**, +0.0083 AUC [+0.0014, +0.0153], 13 of 14, the size of the move unchanged (-0.0007), **but only on the 14 blocks where the indicators had been chosen.** On Bitstamp since 2021 the same change excludes a gain of that size, -0.0004 [-0.0029, +0.0018]; nine other Binance blocks are too few to tell, -0.0043 [-0.0196, +0.0109] (formula only). Training adds nothing to the logistic start on the 14 blocks. No stage 3 | yes, 14:12; the first version's "+0.003 on other days" was wrong and is withdrawn |
| [memory_s1](../memory_s1/REPORT.md) | does calling the direction need more than the last hour? | a little: averages over the whole past instead of the network's 60 minutes give +0.0024 AUC [+0.0011, +0.0040] since 2021 (H1 holds, below the +0.005 that counts as worth having), on Binance +0.0040 [+0.0012, +0.0067]; periods up to four hours and longer price changes add nothing (H2, H3 fail). It explains why the first comparison of `ind_skip_s2` on other days showed a gain | yes, 15:12, one sentence corrected; the means and intervals also by the lead of the other session, 14:51 |
| [luck_line_s1](../luck_line_s1/REPORT.md) | how good does the best of many settings look when none of them can do anything (NT-050, NT-523)? | on the ten development days that NT-050 plans, the best of 17 blind settings has a Sharpe ratio of 6.5 to 9.6 on average for a classic rule; for the network a formula gives 4 to 5, without the luck that the search itself adds; one sweep in twenty passes 13.5 to 16.8 (L2, L3 hold). Like for like only RSI is clearly luckier than the network. When nobody can do anything, the best of the three rules beats the network in 92% of the sweeps, where equal luck would give 75%; one rule alone in 87, 63 and 63%, where equal luck would give 50%. Three seeds halve the network's part of it (L4, barely). The tested check is too kind to a search that learns from its results (L1 fails), and real days choose a little (L5 fails). AUC and CRPS skill tell the old network from today's, the Sharpe ratio does not (L6) | yes, 15:12, four sentences corrected |
| [later_move_s2](../later_move_s2/REPORT.md) | the deep direction networks trained on the move from one minute later | both tests fail: +0.0018 AUC [+0.0008, +0.0028] over the same networks on today's move, all five seeds, against the +0.003 asked for; level with the linear model trained the same way, -0.0002 [-0.0023, +0.0019] | yes |
| [one_indicator_s1](../one_indicator_s1/REPORT.md) | is the network's direction worth more than one textbook indicator that nobody trained? | no: RSI 14, read against its direction, has an AUC of 0.5370 on the 23 Binance blocks, the network 0.5304 (O1, network - RSI 14, -0.0065 [-0.0123, -0.0007], fails); on Bitstamp since 2021 it beats the network's starting formula too (O2 fails). RSI 14 was not picked innocently: `luck_line_s1` had pointed at it | yes, 15:12, words corrected |
| [prior_s1](../prior_s1/REPORT.md) | does training add anything to one indicator? | of 68 candidates the years 2018 to 2020 pick an RSI of 30 minutes that nobody trained. It beats the network by +0.0099 AUC [+0.0040, +0.0159], on 18 of 23 blocks (P2), and RSI 14 by +0.0043 since 2021 (P1). With thirty days of training the strongest penalty is the best one | yes, 15:52, two sentences corrected |
| [beyond_rsi_s1](../beyond_rsi_s1/REPORT.md) | does the direction hold more than one RSI? | a little: a linear formula that multiplies the indicators by the state of the market has +0.0032 AUC [+0.0018, +0.0047] over RSI 30 since 2021 (B3 holds, below the +0.005 that counts as worth having); trees show as much, not proven (B1, B2 fail by a hair) | yes, 15:52, two answers corrected |
| [length_s1](../length_s1/REPORT.md) | how many days of minutes does that formula need? | thirty are too few (L1 fails, -0.0040 [-0.0082, -0.0001] against RSI 30); more are worth +0.008 (L2, L3 hold); on Bitstamp since 2021 half a year passes the RSI, on Binance no length under three years shows it. Best of what was tried are all minutes with weights that halve every 90 to 365 days: +0.0073 [+0.0058, +0.0090] over RSI 30 since 2021 and, on the 23 Binance blocks, +0.0180 [+0.0103, +0.0258] over today's network, 21 of 23 (more than half of it is the network's weakness: it stands 0.0099 below the untrained RSI 30). The surest 5% of its calls earn 1.2 to 2.4 bps, a round trip costs 20 | yes, 16:42, four sentences corrected |
| [horizon_s1](../horizon_s1/REPORT.md) | does holding a trade longer cover its costs? | up to two hours no, and that is shown; from four hours to a day it cannot be said (Z1). An account that trades only when the promise exceeds the costs loses 124% a year as a sum of its days (Z2, Z3 fail); without costs it makes 143%, at 1 bp a side it loses 11%. The registered check failed, because the formula had learned the size of the move; a second look with one that learns the sign finds a direction at four hours to a day in 2019 and 2020 (S1 holds), not that it pays (S2 cannot be said) | yes, 16:42, words corrected; the second look at eight hours was not recomputed |
| [planted_indicator_v1](../planted_indicator_v1/REPORT.md) | does the default network find a signal that is really there? | a product of two RSIs: no (X20, 0.5352 where 0.5833 is possible: 42% of the edge, and its logistic start alone has 40%); the stronger one partly (X35, 60%, start 49%). A plain indicator it keeps (R10, 78%), from nothing it invents nothing (N0, 0.4953). On the same thirty days a small network with learned products finds 92 and 102%, trees 80 and 98%. The 54 learned periods move by 3 to 5% | yes, 16:42, five sentences corrected |
| [even_s1](../even_s1/REPORT.md) | does the direction have a part that does not turn over with the price, like a product of two RSIs? | none that adds to the formula: 554 such columns +0.0002 AUC [-0.0004, +0.0005] since 2021, the 28 products of RSIs +0.0000 [-0.0005, +0.0004] (W1, W2 fail), nothing on Binance. A made-up product worth +0.0023 comes out of the same run as +0.0014 and +0.0019, so one of that size is excluded, a smaller one is not. Alone such columns are better than a coin (0.5104, W3 holds). On the thirty days of the planted markets a formula finds the product at once (94 and 96% of the edge) | yes, 17:29: "there is none" refused; the second look (17:31) not yet |
| [direction_formula_s1](../direction_formula_s1/REPORT.md) | the formula of `length_s1` in one file for the next lead; is its probability worth more than the network's? | yes: +2.67 thousandths of a nat of cross-entropy [+1.53, +3.81] on the 23 Binance blocks, 22 of 23 (F2); the network's served P(up) is there not shown to be worth more than a coin's, +0.21 [-0.97, +1.39]. Honest on average on Bitstamp since 2021 (F1), much too timid on Binance: its scale should be fitted where it is used. The first control failed as written (F0): the file weighs each old minute by its own age, `length_s1` by ten-day steps; with the old way it reproduces `length_s1` to 0.00006 | yes, 17:29, one sentence corrected |
| [formula_net_s1](../formula_net_s1/SPEC.md) | does the formula's lead over the network hold in 2021 to 2025, and does the network know anything the formula does not? | rules registered at 17:07, before any score of the 15 cells was read; waits for them | |
| [planted_state_s2](../planted_state_s2/SPEC.md) | does today's network find an indicator that must be read together with the state of the market, the kind of connection that real prices do hold? | the cells are queued | |
| [other_years_s3](../other_years_s3/SPEC.md) (NT-438, criterion 6) | does HAR in the place of the variance head hold in other years, and does training add to the direction there? Stage 3: 15 Bitstamp blocks of 2021 to 2025 that share nothing, one training with its own seed each | registered at 13:57 (c4592b4c), three gaps in the report script closed before any score (b9bd468e). The pilot cell took 14.4 minutes in the reproducible mode, 55% more per step than the fast one, so all 15 cells train in the fast mode (92029f15). Running; the rules are applied once, when all cells are there | the design: yes, 14:12 |

## What to repair now

1. **One sigma scale per horizon, fitted on the calibration block.** It returns 55% of the gap between the default network as served and HAR. No training. The scaled number is good
   for CRPS only: it is about 15% below the standard deviation, so it must not set sizes, stops or probabilities of large moves (`shape_s1`).
2. **HAR in the place of the variance head.** At the same scale HAR is better than the network on 23 of 23 blocks, +0.0073 CRPSS [+0.0054, +0.0092]. Both
   are in NT-438 (`VARIANCE_CALIBRATION`), on branch `nt-438`; the head to merge since 09:10 is 0a35af0a.
3. **The rank among random trades** (`strategy/backtest.py`, `null_size_s1`): where it is read as a test, use the Sharpe ratio before costs for strategies with single trades, and the mean
   return for slow strategies that scale with volatility. The leaderboard's guard-rail only asks to beat the median random strategy, which 54% of the strategies without skill do over five
   blocks. A line of 75 lets 5% through and still passes 97% of the strategies with a true edge of 2 bps per trade (61% at 1 bps). Which of the two it should do is a decision. NT-458.

## How much new data would confirm each lead (`power.py`)

Years of new market data after which a test would detect the lead in 4 cases out of 5, if its true size is what tonight measured. The leads were picked because they looked good, so their true
size is probably smaller and more data will probably be needed. Checked at 10:36 and 11:28: the formula and the rows reproduce, one figure was wrong (38 years, now 28).

| lead | new data needed |
|---|---|
| HAR in the place of the variance head | 5 blocks of 10 days (7 weeks): exactly the five blocks that no choice has used |
| the direction formula with a fading memory (`length_s1`), over the default network | 10 blocks (about 100 days). 71 days have passed since our Binance file ends (2026-10-12) |
| size networks trained on eight years, over HAR | 18 blocks (half a year) |
| the best blend for direction | 80 blocks (2.3 years), to tell it from zero; at the measured +0.006 it can pass its own minimum effect of +0.010 with no amount of data |
| buying after a crash | 7.2 years, for the 78 purchases, each counted as its own case. All 94 trades fall into 44 episodes; keeping the trades of one month together does not widen their interval. The lead rests on a few of them: without the ten best episodes +70 bps, t 1.0 |
| learned products in the network trained on profit | 11.5 years with the luck of the seeds that the study measured (4.5 without it, about 28 if each year counts as one case) |
| five slow rules over buy and hold | 101 years |

**Consequence for question B.** Binance minutes of 2017 to 2025 hold the same days as the Bitstamp file that every study of tonight used. They can test changes of the
network, whose arms were never scored on those days. They cannot confirm the trading leads, only their fills. Those need years of new bitcoin data, or other coins, which is
wider than the MVP (VISION) and the owner's decision. Other coins usually fall on the same days as bitcoin (expected, not measured here), so for the crash rule only those of their crashes that
bitcoin did not share would be new evidence.

**For question L (costs in the yardstick), measured on real rows** (`yardstick_s1`: six networks times nine strategies on nine blocks, 57 rows with holding; repeated on five blocks, 19 rows).
With the leaderboard's own guard-rails, on the first set nobody wins under any option, because no strategy beats holding, not even at cost 0. On the second, today's rule (Sharpe ratio at cost 0)
crowns a strategy (`liberal` on `hygiene`; mean of three seeds: Sharpe 6.2, +1.1% a block, rank 88) that loses about 11% of the account per 10-day block at 10 bps per side; with the costs
counted, by (b) or by (c), nobody wins. So the numbers say: count the costs. They do not
separate (b) from (c), and (b) failed its own test: 7.4% of the pairs of losing rows stand in the opposite order to their money, 5% was allowed in advance. After costs any order, by money
too, is mostly the order of the number of trades, so networks stay judged by CRPS and AUC under every option. The evidence for a difference between the rules is one row on five blocks, and
its three seeds differ much (Sharpe 9.3, 5.0, 4.2).

## Proposed backlog lines (numbers NT-451 to NT-459)

- **NT-451, stage 2, GPU.** Train the direction part of the default network past the epoch that the total validation loss picks. S3 above is measured on
  another network. Arms: today's rule; the epoch by direction BCE (`EPOCH_SELECT_METRIC`, NT-103); a longer patience. Metric: AUC on moves beyond 5 bps.
- **NT-452, stage 1 then 2.** Refit on training, validation and calibration days after the epoch choice, or shorten those blocks (beside NT-430). On Binance the gain
  is not visible, so the first step is a power estimate, not a GPU run.
- **NT-453, rule.** Every claim that learned indicators help shows a random search over the same periods with the same final model and the same number of
  fits beside it. It is VISION's manual-search baseline; tonight the search was at least as good.
- **NT-454, stage 2.** Four learned products of indicators in the direction path, against the same path without them and against a control that only
  scales by volatility.
- **NT-455, CPU, small.** Freeze the crash rule of `tail_reversal_s1` as one script and one SPEC now, and count its trades forward from today. About 12 trades a year come, so an
  answer takes years on one coin. Binance minutes of 2017 to 2025 would check only its fills.
- **NT-456, infrastructure.** A cell of the default network on the Binance timed layout raises the machine's commit charge by 20 to 30 GB for a minute or two, 4 to 5.5
  minutes after its start, when the loss weights are calibrated (the GPU pool grows from 3.3 to 10 GB). 9 of the 14 starts of such cells tonight were stopped
  because the page file filled disk C:, four of them around that moment and five in the first three minutes. Find what the calibration allocates and bound it.
- **NT-457, stage 2, no training.** Serve the size of the move as a t with 4.5 degrees of freedom and one scale per horizon in the place of a Gaussian. On the 42 stored cells it
  has the CRPS of the scaled Gaussian and more (0.0633 against 0.0618; as served 0.0528), and its "99%" interval holds 98.7% against 96.2%; averaged over blocks also in calm and wild
  minutes and at every hour (98.3 to 99.0%), though a single block often misses. Needs a t formula in the scorer, and a test on blocks that `shape_s1` has not used.
- **NT-458, a metric, small, after a decision.** `percentile_sharpe_gross` beside `percentile_gross_return`, a test on markets with random hour directions (`null_size_s1/run.py`), and the
  guard-rail's line if it is to keep luck out (`guard.py` has the price of 60, 70 and 75). Not for strategies that scale with volatility: there the score is the mean return
  (`timing_null_s1`).
- **NT-459, small.** A seed ensemble whose members serve a HAR (`VARIANCE_CALIBRATION: har`) is refused by name, because `EnsemblePredictor` hands no price history to its members. Hand
  it over, or serve one HAR for the ensemble.

**Added in the afternoon, without numbers** (the next lead session gives them, or folds them into the items named):

- **To NT-520, the direction part.** Two candidates are fixed: RSI 30 (one number, no training), and the formula of `length_s1` (29 signed inputs and their products with 14 state inputs; ridge, learns the sign of the
  move; all minutes with weights that halve every 90 to 365 days; trained again every ten days, seconds on a CPU). It is one file with numpy and pandas only, ready to take over: `direction_formula_s1/direction_formula.py` (`inputs`, `learn`, `calibrate`, `up`). Its probability has the right scale on Bitstamp since 2021 and is much too timid on Binance, so the scale belongs on the calibration block of the exchange that is traded. The products that help are those of a signed indicator with the state of the market. Products of two signed indicators, which this list asked for until 17:05, add nothing measurable on real prices (`even_s1`).
- **A yardstick line, small:** the AUC of a reversed RSI of 30 minutes, untrained, beside every AUC of direction. The logistic on 8 returns, the baseline so far, is a weaker opponent (`one_indicator_s1`, `prior_s1`).
- **The planted markets X20 and X35 test what a network is able to represent, not what is good on real prices:** their rule does not change when the market is turned over, and the candidate formula cannot see it, by construction. S20 (`planted_state_s2`) has a rule that turns over. `planted_market.py` and `market.py` write them again.
- **A line in the evaluation report, small:** the cross-entropy of the served P(up) against a coin (ln 2), on moves beyond the deadband, with its interval. On the 23 Binance blocks today's network is not shown to be better than a coin by it (`direction_formula_s1`), and no table of the project says so. A temperature cannot remove a constant from the forecast; an offset fitted on the
  calibration block could.
- **To NT-417 and NT-452:** for a linear direction formula thirty days are too few; best of what was tried is all history with fading weights (`length_s1`). The length of the network's own block was not tested.
- **To NT-454:** learned products in a part of their own, with its own stop, find the planted rule on the thirty days on which the default network does not. They also find the whole of a rule that depends on the state of the market (S20: AUC 0.5910 where the planted score has 0.5892), more than the formula with 435 columns (0.5689).
- **To question B:** fetch the minutes after 2026-10-12 too. If the lead of the formula stays as large, six new blocks (62 days) show it in half of the cases, seven (72 days) in 6 of 10, ten (103 days) in 8 of 10 (`power.py`).

## For the next lead session

- **Merge** the head of `nt-hyp-night` once `other_years_s3/REPORT.md` is there (D-033). The records of 14:51 (NT-450, NT-520, NT-524, the notes to D-082 and D-090) already carry the corrected numbers.
- **NT-438 (6):** `other_years_s3` is the stage 3 for HAR in the variance head's place; its rules V1 and V2 say what follows for the default.
- **NT-050:** change the design first (`luck_line_s1`, "What follows"): more development days, networks searched by AUC or CRPS skill, no reading of the order of the arms on the development days. **NT-523:** the line of luck can stand beside the break-even cost.
- **D-092's note** says the gain of the learned periods "holds only for a move counted from the last traded price". Better: "is shown only for". Since 2021 the move from one minute later gives +0.0025, not shown (seventh check).
- **A small thing in two scripts:** `ref = c.mean()` in `ind_skip_s2/features.py` and `memory_s1/run.py` reads the whole price series. It is an offset that cancels out of a
  variance, so only the rounding depends on it: no input moves by more than 8e-7 (found by an independent check).
- **Folders of this session:** the worktrees `nt_hyp_night` and `nt_438` and the data in `nt_hyp_data` stay until the reports are merged. `nt_hyp_ci` holds nothing of its own (two regenerated files of the hub are modified) and may go.

## What went wrong tonight

- **Claims that were too strong,** all corrected in the reports after independent checks: the size gain of `seriesnet_s1` (+0.0133, of which +0.0045 is left at
  the same scale); "the products win in all three tests" (one of three once the luck of the seeds counts); "learned periods help the network trained on
  profit" (they cost Sharpe); "new inputs, not years, made the difference" (not isolated).
- **The owner's page** said more than the reports in 11 places; an independent check found them at 08:36, before the page was sent, and they are corrected.
- **`null_size_s1` was told to the owner too strongly** (09:53): that the leaderboard's test promises 5% and errs in 9.7%. The guard-rail is a median rule and promises no such thing. An
  independent check found it at 10:03; corrected here and to the owner.
- **Question L was answered too strongly to the owner** (10:25: "the first row loses 26%, count costs by (b)"). The leaderboard's guard-rails had been left out: neither that row nor the one
  that (b) puts first would win. An independent check found it at 10:36; corrected to the owner at 10:37, and here.
- **One seed where the leaderboard averages three.** The figures of that winner (Sharpe 9.3, rank 96, a loss of 12.1%) came from the first seed of each block. All three give 6.2, 88 and about 11%.
  An independent check found it at 11:28, together with two smaller mistakes: a t interval divided by the normal quantile (38 years instead of 28 in the table above), and a sentence of `shape_s1` that
  said "it holds its intervals" where only the average over blocks does.
- **Two last results told too plainly** (to the owner at 11:56, corrected at 12:02). "On none of 227 markets without a trend did the network reach its real result" is true, but the best market missed it by
  0.03 points, and the order of rounding moves the result by up to 2.6. And "the wildest days paid best" is within noise. The independent check of 11:59 found both.
- **An explanation told as a fact** (to the owner at 12:33 and on the page of 12:41): that the jump on old Bitstamp minutes is the bounce between bid and ask. The file has no quotes. The independent
  check of 12:46 found it; the loss of skill stands, its cause is an inference.
- **Two more sentences told too plainly** (to the owner at 13:12 and 13:20, corrected at 13:31): that no row of the leaderboard pays 1 bp per side (the estimate says so, the intervals of 14 of the 58 rows reach it), and that the jump of the last
  price is 3 to 5% of the skill in 2023 and early 2024 (that is what a minute's wait costs, jump or not). The independent check of 13:26 found both.
- **A gain on other days that was none** (to the owner at 13:44, corrected at 14:24). The 19 indicators were said to keep about +0.003 AUC on days that had not chosen them. The comparison had used stored scores of indicators that look back
  further than the network's 60 minutes. With the network's own inputs nothing is left. The independent check of 14:12 asked the question, `memory_s1` gave the reason.
- **Two networks on other days** (to the owner at 14:38, corrected at 14:50). `luck_line_s1` compared ten networks "on the same blocks"; two of them had been scored on the neighbouring blocks. The luck of the network's best setting is 4.2, not 7.2. Found by
  the study itself, because a ratio came out too small for chance; its script now refuses networks that score different minutes.
- **Unequal luck** (to the owner between 14:50 and 15:08, corrected at 15:20). That a rule beats the network in 92% of the blind sweeps was told as if equal luck gave half; it is the best of three, equal luck gives 75%. And RSI 14, told as an
  indicator that nobody had chosen, had been pointed at by `luck_line_s1` on the same blocks. The tenth check found both.
- **Three sentences about history** (to the owner at 15:36, corrected at 15:56): that the direction formula needs years, that no short formula exists, and that RSI 30 is the largest gain chosen on other days. The eleventh check found them; `length_s1` then
  measured it: half a year is enough.
- **Half a year, and the products** (to the owner between 16:05 and 16:30, corrected at 16:42 and 17:00). "Half a year is enough" holds on Bitstamp only; "the network finds no connection of two indicators" only for the weak one; more than half of the formula's lead is the network's own weakness. The twelfth check found these. And one advice contradicted
  itself: give the direction part the products of two indicators, and use a formula that cannot see them. `even_s1` settled it: no such product worth +0.002 AUC is there on real prices.
- **"The network loses nothing by it"** (to the owner at 17:00 and 17:04, corrected at 17:30). The first look of `even_s1` could not have seen a weak rule: a product of two RSIs worth +0.005 would have come out as +0.0005. The thirteenth check showed it with a simulation. A second look with fitted weights, and with made-up rules in the same run to say what it can see, gave the answer its limit (17:39).
- **A formula that learned the wrong thing.** `horizon_s1` fitted the size of the move where its direction was wanted. Its registered check showed it (an AUC of 0.532 where 0.545 was expected), and a second look with rules of its own followed.
- **"42% of the possible"** was told to the owner at 16:13 before the network's own start had been compared; it has 40%. Corrected a minute later.
- **A control that failed as it was written.** `direction_formula_s1` asked its new module for the AUC of `length_s1` on every block within 0.003; the first blocks of 2019 were up to 0.021 apart. The two ways of letting old minutes fade differ there, which the control had not foreseen. The reason was shown before any result was read, and the REPORT keeps the failure.
- **Low priority that was none.** Eight scripts of the night asked Windows for a low priority with a call that failed silently, so the CPU studies ran at normal priority until 10:01,
  though the other session had been told otherwise. The call is corrected.
- **A test that passed too easily.** `timing_null_s1` was planned with the Sharpe ratio as its score. Checked on markets without a trend after its two passes, it raised three times
  the false alarms it promised. It was replaced; the manual search then failed.
- **Rounding.** The training of `policynet_s1`'s best network, repeated on the same data, gives a Sharpe ratio of 1.36 or 1.45 against the stored 1.42, depending on the order in which
  numbers are added. Its second decimal means nothing.
- **Protected days.** At 02:42 a self-test in `policynet_s1/data.py` computed the profit of a random position over the whole Binance file, the five closed blocks included.
  Nothing was chosen from it. The code was changed and the REPORT says so.
- **Closed blocks in calibration.** The five never-scored Binance blocks (question B) were scored by nothing. Days of them lie in training, validation and
  calibration blocks of other folds, as in the project's own cells, and stored prediction files of five blocks hold rows inside them. No later script may
  score those rows. The runbook lists them (NT-474).
- **The GPU did not work all night.** It worked 4.6 of the 6.1 hours between 02:00 and 08:05, and 3.5 of those hours gave a finished job. From 08:05 it stood still: a
  cell and the other session's checks do not fit into memory together.

## The machine

- `gpu_queue.py` runs the cells of `queue.jsonl` one at a time, watches memory and disk C:, and logs every start in `queue_log.tsv`; `caps.json` holds the minutes
  each study may use. It starts a cell below 51 GB of commit charge, with six quiet minutes after it.
- **Low priority means the slow cores on this machine.** The processor (i9-13900F) has 8 fast cores (logical 0 to 15) and 16 efficiency cores (16 to 31). Measured at 11:03: a busy process
  below normal priority gets the efficiency cores only (0% of the samples on the fast ones), at normal priority the fast ones only. From 10:01 to 11:02 the 16 to 24 low-priority processes of
  `timing_null_s1` filled every efficiency core while the fast ones stood at 0 to 45%, so the study crawled and the background threads of other programs waited. Since then they are pinned
  (`ProcessorAffinity`), half to processors 0 to 11 and half to 16 to 27, and the rest is left free.
- The market files, prediction files and the bank of indicators stay on this machine: `D:/Разобрать/nt/nt_hyp_data/`. Every study's REPORT names the script that rebuilds them.
