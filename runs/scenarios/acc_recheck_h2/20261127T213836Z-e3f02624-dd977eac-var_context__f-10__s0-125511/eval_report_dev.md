# Evaluation report - dev split - run `20261127T213836Z-e3f02624-dd977eac-var_context__f-10__s0-125511`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.4772 | 0.6514 | 0.5975 |
| accuracy | 0.4966 | 0.5325 | 0.5095 |
| balanced accuracy | 0.4970 | 0.5290 | 0.5071 |
| precision (up) | 0.5061 | 0.5339 | 0.5185 |
| recall / sensitivity (up) | 0.4743 | 0.6797 | 0.6044 |
| specificity (down) | 0.5198 | 0.3783 | 0.4098 |
| F1 (up) | 0.4896 | 0.5981 | 0.5581 |
| MCC | -0.0060 | 0.0608 | 0.0144 |
| AUC | 0.4943 | 0.5388 | 0.5106 |
| Brier | 0.2500 | 0.2492 | 0.2498 |
| ECE (positive class) | 0.0093 | 0.0209 | 0.0116 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2091 / 2041 / 2209 / 2318 | 3376 / 2947 / 1793 / 1591 | 3188 / 2961 / 2056 / 2087 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4792 | 0.5283 | 0.6490 |
| Gaussian readout of the raw heads: MCC | 0.0173 | 0.0256 | 0.0158 |
| Gaussian readout of the raw heads: AUC | 0.5243 | 0.5288 | 0.5234 |
| Gaussian readout of the raw heads: Brier | 0.2499 | 0.2520 | 0.2564 |
| Gaussian readout of the raw heads: ECE | 0.0340 | 0.0535 | 0.0768 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.43 | 178.57 |
| RMSE ($), raw heads | 125.62 | 156.24 | 181.83 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.69 | 118.17 |
| MAE ($), raw heads | 82.61 | 103.61 | 122.40 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0052 | -0.0237 | -0.0368 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0044 | -0.0231 | -0.0372 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0384 | 0.0381 | 0.0401 |
| corr, Spearman, raw heads | 0.0321 | 0.0330 | 0.0290 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -1.57 | -1.34 | 10.49 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.5104 | 0.5365 | 0.6552 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 61.92 | 76.72 | 89.12 |
| CRPSS vs constant variance | 0.1519 | 0.1411 | 0.1379 |
| NLL | 6.1273 | 6.3454 | 6.4951 |
| PIT KS | 0.0917 | 0.0984 | 0.0955 |
| var / err^2 Spearman | 0.3446 | 0.3279 | 0.3161 |
| coverage of the 90% interval | 0.8914 | 0.8849 | 0.8774 |
| width of the 90% interval ($) | 345.92 | 419.80 | 477.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0116 | [-0.0438, 0.0208] | NOISE |
| h1 | 0.0311 | [-0.0058, 0.0642] | NOISE |
| h2 | 0.0210 | [-0.0116, 0.0561] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8189 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.7536 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.5982 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6815 | 0.7315 | 0.7886 | 0.4584 |
| expected if the two signs were independent | 0.4992 | 0.5128 | 0.5288 | 0.2322 |

- P(up) unanimity (all three horizons call the same side): 0.5404

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0060 vs 0.0008 (-0.0067): does not beat, noise (boot z -0.21) | 0.0608 vs 0.0176 (+0.0431): beats, noise (boot z +1.54) | 0.0144 vs 0.0411 (-0.0267): does not beat, noise (boot z -0.85) |
| logreg_lags | direction/auc | 0.4943 vs 0.5127 (-0.0185): does not beat, noise (boot z -0.96) | 0.5388 vs 0.5147 (+0.0240): beats, noise (boot z +1.63) | 0.5106 vs 0.5271 (-0.0164): does not beat, noise (boot z -0.84) |
| logreg_lags | direction/brier | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -0.47) | 0.2492 vs 0.2498 (+0.0007): beats, noise (DM z +1.43) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.66) |
| logreg_lags | direction/ece_pos | 0.0093 vs 0.0173 (+0.0080): beats, noise (boot z +0.93) | 0.0209 vs 0.0174 (-0.0035): does not beat, noise (boot z -0.33) | 0.0116 vs 0.0170 (+0.0054): beats, noise (boot z +0.78) |
| logreg_lags | direction/acc | 0.4966 vs 0.4986 (-0.0020): does not beat, noise (DM z -0.13) | 0.5325 vs 0.5060 (+0.0265): beats, noise (DM z +1.73) | 0.5095 vs 0.5179 (-0.0084): does not beat, noise (DM z -0.50) |
| logreg_lags | direction/bal_acc | 0.4970 vs 0.5004 (-0.0034): does not beat, noise (boot z -0.22) | 0.5290 vs 0.5086 (+0.0204): beats, noise (boot z +1.52) | 0.5071 vs 0.5202 (-0.0131): does not beat, noise (boot z -0.85) |
| class_prior | direction/mcc | -0.0060 vs 0.0000 (-0.0060): does not beat, noise (boot z -0.29) | 0.0608 vs 0.0000 (+0.0608): beats (boot z +2.66) | 0.0144 vs 0.0000 (+0.0144): beats, noise (boot z +0.63) |
| class_prior | direction/auc | 0.4943 vs 0.5000 (-0.0057): does not beat, noise (boot z -0.43) | 0.5388 vs 0.5000 (+0.0388): beats (boot z +2.54) | 0.5106 vs 0.5000 (+0.0106): beats, noise (boot z +0.71) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0000): beats, noise (DM z +0.42) | 0.2492 vs 0.2501 (+0.0009): beats (DM z +2.19) | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +1.02) |
| class_prior | direction/ece_pos | 0.0093 vs 0.0131 (+0.0037): beats, noise (boot z +0.64) | 0.0209 vs 0.0150 (-0.0059): does not beat, noise (boot z -0.57) | 0.0116 vs 0.0157 (+0.0041): beats, noise (boot z +0.74) |
| class_prior | direction/acc | 0.4966 vs 0.4908 (+0.0058): beats, noise (DM z +0.34) | 0.5325 vs 0.4883 (+0.0442): beats, noise (DM z +1.82) | 0.5095 vs 0.4875 (+0.0221): beats, noise (DM z +0.90) |
| class_prior | direction/bal_acc | 0.4970 vs 0.5000 (-0.0030): does not beat, noise (boot z -0.29) | 0.5290 vs 0.5000 (+0.0290): beats (boot z +2.66) | 0.5071 vs 0.5000 (+0.0071): beats, noise (boot z +0.63) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.43 vs 154.43 (+0.00, +0.00%): does not beat | 178.57 vs 178.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.69 vs 101.69 (+0.00, +0.00%): does not beat | 118.17 vs 118.17 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.43 vs 154.55 (+0.12, +0.08%): beats, noise (DM z +1.36) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.69 vs 101.77 (+0.08, +0.08%): beats, noise (DM z +1.07) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 61.92 vs 73.01 (+11.09, +15.19%): beats (DM z +31.10) | 76.72 vs 89.33 (+12.60, +14.11%): beats (DM z +24.52) | 89.12 vs 103.37 (+14.25, +13.79%): beats (DM z +19.91) |
| const_var | variance/nll | 6.1273 vs 6.4391 (+0.3118): beats (DM z +14.94) | 6.3454 vs 6.6337 (+0.2883): beats (DM z +12.79) | 6.4951 vs 6.7746 (+0.2795): beats (DM z +10.42) |
| const_var | variance/pit_ks | 0.0917 vs 0.1872 (+0.0955): beats (boot z +21.39) | 0.0984 vs 0.1888 (+0.0904): beats (boot z +18.98) | 0.0955 vs 0.1889 (+0.0933): beats (boot z +18.02) |
| const_var | variance/corr_var_err2_spearman | 0.3446 vs 0.0000 (+0.3446): beats (boot z +12.82) | 0.3279 vs 0.0000 (+0.3279): beats (boot z +11.32) | 0.3161 vs 0.0000 (+0.3161): beats (boot z +10.66) |

## Backtest (costs included)

- n_trades: 650
- total_return: 0.0116
- sharpe_net: 2.0479
- sharpe_gross: 2.0479
- sortino: 2.8512
- max_drawdown: 0.0274
- hit_rate: 0.5754
- hit_rate_gross: 0.5754
- profit_factor: 1.0380
- avg_hold_bars: 9.1862
- exposure: 0.4021
- turnover: 1317.8952
- fees_paid: 0.0000
- traded_notional: 13178608.1903
- breakeven_cost_bps: 0.1756
- gross_edge_per_trade_bps: 0.1870
- costs_paid: 0.0000
- gross_pnl: 115.7315
- net_pnl: 115.7315

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 202.2318, indicator 1051.5170 (clip 20).
Clipped steps over the run: main 37.0000, indicator 46.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 39.0630 / 11.0964 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4401 / 3.5141 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7681 / 19.1690 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.5348 / 18.5148 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.3203 / 16.3804 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 8.5656 / 13.5701 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 33.4849 / 34.4525 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 202.2318 / 1051.5170 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 102.1220 / 79.9706 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3601.0000 / 3922.0000 / 4037.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 43.0965 / 131.8462 | 4.0000 / 10.0000 | 9.3% / 23.3% | 0.0000 | 3583.0000 / 3851.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 58.3942 / 88.4169 | 11.0000 / 10.0000 | 25.6% / 23.3% | 0.0000 | 3640.0000 / 3928.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 72.9030 / 167.1841 | 15.0000 / 14.0000 | 34.9% / 32.6% | 0.0000 | 3648.0000 / 3845.0000 / 4038.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.482 (corr skip/tower=-0.910), h1=0.407 (corr skip/tower=-0.322), h2=0.452 (corr skip/tower=-0.683).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5039, long_above 0.5088, short_below 0.4925, median 0.5016. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.16% | +2.05 | +2.74% | 650 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.45% .. +6.12%) | -0.07% | -0.11 | | |

The random null enters at the strategy's rate (0.0732 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 64% of its seeds on net return, 64% on net Sharpe and 64% on gross return.
