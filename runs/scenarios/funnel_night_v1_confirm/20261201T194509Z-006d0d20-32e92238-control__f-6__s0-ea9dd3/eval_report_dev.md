# Evaluation report - dev split - run `20261201T194509Z-006d0d20-32e92238-control__f-6__s0-ea9dd3`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8416 | 9439 | 10135 |
| n_eff of the scored moves (n scored // bars ahead) | 841 | 629 | 506 |
| true up-rate | 0.4958 | 0.4925 | 0.4926 |
| calls up (predicted up-rate) | 0.2517 | 0.3956 | 0.3559 |
| accuracy | 0.5134 | 0.5022 | 0.5144 |
| balanced accuracy | 0.5114 | 0.5006 | 0.5122 |
| precision (up) | 0.5184 | 0.4933 | 0.5098 |
| recall / sensitivity (up) | 0.2631 | 0.3962 | 0.3683 |
| specificity (down) | 0.7596 | 0.6050 | 0.6562 |
| F1 (up) | 0.3491 | 0.4395 | 0.4277 |
| MCC | 0.0262 | 0.0013 | 0.0256 |
| AUC | 0.5098 | 0.5124 | 0.5102 |
| Brier | 0.2500 | 0.2498 | 0.2500 |
| ECE (positive class) | 0.0132 | 0.0070 | 0.0142 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0042 | 0.0075 | 0.0074 |
| TP / FP / TN / FN | 1098 / 1020 / 3223 / 3075 | 1842 / 1892 / 2898 / 2807 | 1839 / 1768 / 3374 / 3154 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4041 | 0.3941 | 0.2896 |
| Gaussian readout of the raw heads: MCC | 0.0526 | 0.0203 | 0.0192 |
| Gaussian readout of the raw heads: AUC | 0.5272 | 0.5004 | 0.5066 |
| Gaussian readout of the raw heads: Brier | 0.2535 | 0.2585 | 0.2633 |
| Gaussian readout of the raw heads: ECE | 0.0446 | 0.0657 | 0.0940 |


**No usable direction signal on h0, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.23 | 124.13 | 141.53 |
| RMSE ($), raw heads | 103.26 | 126.59 | 146.56 |
| RMSE ($), zero prediction | 102.23 | 124.13 | 141.53 |
| MAE ($), served | 67.02 | 82.29 | 95.11 |
| MAE ($), raw heads | 68.27 | 84.82 | 100.19 |
| MAE ($), zero prediction | 67.02 | 82.29 | 95.11 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0203 | -0.0400 | -0.0725 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0207 | -0.0389 | -0.0656 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0345 | 0.0139 | 0.0117 |
| corr, Spearman, raw heads | 0.0347 | 0.0054 | 0.0045 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.43 | -8.57 | -16.87 |
| mean realised ($) | -2.19 | -3.30 | -4.34 |
| share predicted up, raw heads | 0.4031 | 0.3877 | 0.2734 |
| share realised up | 0.4918 | 0.4926 | 0.4983 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 50.68 | 61.85 | 71.32 |
| CRPSS vs constant variance | 0.0908 | 0.0915 | 0.0879 |
| NLL | 5.9375 | 6.1555 | 6.3172 |
| PIT KS | 0.0799 | 0.0682 | 0.0615 |
| var / err^2 Spearman | 0.2375 | 0.2286 | 0.1970 |
| coverage of the 90% interval | 0.8972 | 0.8921 | 0.8893 |
| width of the 90% interval ($) | 302.50 | 367.90 | 418.76 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0025 | [-0.0378, 0.0368] | NOISE |
| h1 | 0.0323 | [-0.0083, 0.0706] | NOISE |
| h2 | -0.0023 | [-0.0368, 0.0341] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6228 | n/a (beta = 0: served delta is 0) | 0.6010 |
| abs(d h1) <= abs(d h2) | 0.7792 | n/a (beta = 0: served delta is 0) | 0.5814 |
| full chain h0 <= h1 <= h2 | 0.4852 | n/a (beta = 0: served delta is 0) | 0.3140 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7380 | 0.7497 | 0.8090 | 0.5278 |
| expected if the two signs were independent | 0.5511 | 0.5280 | 0.5751 | 0.2980 |

- P(up) unanimity (all three horizons call the same side): 0.6272

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0262 vs 0.0487 (-0.0225): does not beat, noise (boot z -0.68) | 0.0013 vs 0.0355 (-0.0343): does not beat, noise (boot z -1.93) | 0.0256 vs 0.0510 (-0.0255): does not beat, noise (boot z -0.84) |
| logreg_lags | direction/auc | 0.5098 vs 0.5319 (-0.0221): does not beat, noise (boot z -1.17) | 0.5124 vs 0.5258 (-0.0134): does not beat, noise (boot z -1.37) | 0.5102 vs 0.5346 (-0.0244): does not beat, noise (boot z -1.44) |
| logreg_lags | direction/brier | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -1.12) | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.50) | 0.2500 vs 0.2492 (-0.0008): does not beat, noise (DM z -0.82) |
| logreg_lags | direction/ece_pos | 0.0132 vs 0.0054 (-0.0078): does not beat, noise (boot z -0.97) | 0.0070 vs 0.0077 (+0.0007): beats, noise (boot z +0.12) | 0.0142 vs 0.0084 (-0.0058): does not beat, noise (boot z -0.72) |
| logreg_lags | direction/acc | 0.5134 vs 0.5245 (-0.0111): does not beat, noise (DM z -0.66) | 0.5022 vs 0.5186 (-0.0164): does not beat, noise (DM z -1.85) | 0.5144 vs 0.5262 (-0.0118): does not beat, noise (DM z -0.79) |
| logreg_lags | direction/bal_acc | 0.5114 vs 0.5243 (-0.0130): does not beat, noise (boot z -0.84) | 0.5006 vs 0.5176 (-0.0170): does not beat, noise (boot z -1.93) | 0.5122 vs 0.5254 (-0.0131): does not beat, noise (boot z -0.88) |
| class_prior | direction/mcc | 0.0262 vs 0.0000 (+0.0262): beats, noise (boot z +1.10) | 0.0013 vs 0.0000 (+0.0013): beats, noise (boot z +0.05) | 0.0256 vs 0.0000 (+0.0256): beats, noise (boot z +1.05) |
| class_prior | direction/auc | 0.5098 vs 0.5000 (+0.0098): beats, noise (boot z +0.64) | 0.5124 vs 0.5000 (+0.0124): beats, noise (boot z +0.76) | 0.5102 vs 0.5000 (+0.0102): beats, noise (boot z +0.62) |
| class_prior | direction/brier | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.17) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.52) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.51) |
| class_prior | direction/ece_pos | 0.0132 vs 0.0014 (-0.0119): does not beat, noise (boot z -1.51) | 0.0070 vs 0.0054 (-0.0015): does not beat, noise (boot z -0.20) | 0.0142 vs 0.0085 (-0.0058): does not beat, noise (boot z -0.72) |
| class_prior | direction/acc | 0.5134 vs 0.5042 (+0.0093): beats, noise (DM z +0.80) | 0.5022 vs 0.5075 (-0.0053): does not beat, noise (DM z -0.30) | 0.5144 vs 0.4926 (+0.0217): beats, noise (DM z +0.82) |
| class_prior | direction/bal_acc | 0.5114 vs 0.5000 (+0.0114): beats, noise (boot z +1.10) | 0.5006 vs 0.5000 (+0.0006): beats, noise (boot z +0.05) | 0.5122 vs 0.5000 (+0.0122): beats, noise (boot z +1.05) |
| zero_delta | delta/rmse | 102.23 vs 102.23 (+0.00, +0.00%): does not beat | 124.13 vs 124.13 (+0.00, +0.00%): does not beat | 141.53 vs 141.53 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 67.02 vs 67.02 (+0.00, +0.00%): does not beat | 82.29 vs 82.29 (+0.00, +0.00%): does not beat | 95.11 vs 95.11 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 102.23 vs 102.24 (+0.01, +0.01%): beats, noise (DM z +1.00) | 124.13 vs 124.15 (+0.02, +0.01%): beats, noise (DM z +1.02) | 141.53 vs 141.55 (+0.03, +0.02%): beats, noise (DM z +1.01) |
| mean_delta | delta/mae | 67.02 vs 67.03 (+0.01, +0.01%): beats, noise (DM z +0.99) | 82.29 vs 82.30 (+0.01, +0.01%): beats, noise (DM z +0.72) | 95.11 vs 95.12 (+0.01, +0.01%): beats, noise (DM z +0.28) |
| const_var | variance/crps | 50.68 vs 55.74 (+5.06, +9.08%): beats (DM z +23.73) | 61.85 vs 68.08 (+6.23, +9.15%): beats (DM z +17.78) | 71.32 vs 78.19 (+6.87, +8.79%): beats (DM z +13.69) |
| const_var | variance/nll | 5.9375 vs 6.1318 (+0.1943): beats (DM z +11.39) | 6.1555 vs 6.3275 (+0.1720): beats (DM z +6.38) | 6.3172 vs 6.4611 (+0.1439): beats (DM z +3.92) |
| const_var | variance/pit_ks | 0.0799 vs 0.1567 (+0.0768): beats (boot z +19.70) | 0.0682 vs 0.1561 (+0.0879): beats (boot z +20.60) | 0.0615 vs 0.1556 (+0.0941): beats (boot z +16.98) |
| const_var | variance/corr_var_err2_spearman | 0.2375 vs 0.0000 (+0.2375): beats (boot z +9.34) | 0.2286 vs 0.0000 (+0.2286): beats (boot z +8.67) | 0.1970 vs 0.0000 (+0.1970): beats (boot z +6.99) |

## Backtest (costs included)

- n_trades: 519
- total_return: 0.0179
- sharpe_net: 2.9165
- sharpe_gross: 2.9165
- sortino: 4.0126
- max_drawdown: 0.0242
- hit_rate: 0.5491
- hit_rate_gross: 0.5491
- profit_factor: 1.0606
- avg_hold_bars: 11.9249
- exposure: 0.4168
- turnover: 1054.7974
- fees_paid: 0.0000
- traded_notional: 10547761.8981
- breakeven_cost_bps: 0.3389
- gross_edge_per_trade_bps: 0.3548
- costs_paid: 0.0000
- gross_pnl: 178.7132
- net_pnl: 178.7132

## Training health

12 epoch(s). Pre-clip gradient norm maximum over the run: main 202.0851, indicator 236.1219 (clip 20).
Clipped steps over the run: main 55.0000, indicator 67.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 43.4694 / 29.6688 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3545.0000 / 3884.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 7.2259 / 19.9269 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3573.0000 / 3838.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0641 / 11.2361 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3586.0000 / 3862.0000 / 4043.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.3602 / 53.1880 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4253.0000 / 4592.0000 / 4835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.2273 / 24.8750 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3560.0000 / 3794.0000 / 3982.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 41.3075 / 81.6941 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3538.0000 / 3829.0000 / 4001.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 34.0884 / 79.6915 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3715.0000 / 4006.0000 / 4156.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 36.6945 / 144.6924 | 4.0000 / 8.0000 | 9.3% / 18.6% | 0.0000 | 3571.0000 / 3869.0000 / 4017.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 202.0851 / 236.1219 | 7.0000 / 9.0000 | 16.3% / 20.9% | 0.0000 | 3541.0000 / 3823.0000 / 4030.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 78.1305 / 178.9999 | 11.0000 / 9.0000 | 25.6% / 20.9% | 0.0000 | 3566.0000 / 3831.0000 / 4037.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 38.5451 / 118.0614 | 8.0000 / 13.0000 | 18.6% / 30.2% | 0.0000 | 3593.0000 / 3846.0000 / 4018.0000 | 0.0000 / 0.0000 / 0.0000 |
| 11 | 61.5804 / 150.0285 | 22.0000 / 18.0000 | 51.2% / 41.9% | 0.0000 | 3561.0000 / 3833.0000 / 3995.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.325 (corr skip/tower=-0.880), h1=0.345 (corr skip/tower=0.187), h2=0.173 (corr skip/tower=-0.565).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-21T14:26:00 .. 2026-05-31T21:56:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3976, long_above 0.5097, short_below 0.4828, median 0.4959. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.79% | +2.92 | +2.42% | 519 |
| buy and hold | -3.96% | -4.43 | +7.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.25% .. +4.79%) | -0.40% | -0.69 | | |

The random null enters at the strategy's rate (0.0599 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 75% on net Sharpe and 77% on gross return.
