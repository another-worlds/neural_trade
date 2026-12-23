# Evaluation report - dev split - run `20261223T123356Z-718e04a2-dirty-b21a7055-b171__f-2__s6-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4159 | 5563 | 6510 |
| n_eff of the scored moves (n scored // bars ahead) | 415 | 370 | 325 |
| true up-rate | 0.5189 | 0.5186 | 0.5186 |
| calls up (predicted up-rate) | 0.2303 | 0.2615 | 0.3814 |
| accuracy | 0.5085 | 0.5060 | 0.5089 |
| balanced accuracy | 0.5187 | 0.5149 | 0.5133 |
| precision (up) | 0.5595 | 0.5471 | 0.5360 |
| recall / sensitivity (up) | 0.2484 | 0.2759 | 0.3943 |
| specificity (down) | 0.7891 | 0.7539 | 0.6324 |
| F1 (up) | 0.3440 | 0.3668 | 0.4543 |
| MCC | 0.0445 | 0.0339 | 0.0274 |
| AUC | 0.5147 | 0.5061 | 0.5286 |
| AUC unmasked (every bar that moved, no deadband) | 0.5049 | 0.5016 | 0.5081 |
| Brier | 0.2501 | 0.2502 | 0.2493 |
| ECE (positive class) | 0.0273 | 0.0251 | 0.0208 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0189 | 0.0186 | 0.0186 |
| TP / FP / TN / FN | 536 / 422 / 1579 / 1622 | 796 / 659 / 2019 / 2089 | 1331 / 1152 / 1982 / 2045 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8226 | 0.8046 | 0.8207 |
| Gaussian readout of the raw heads: MCC | 0.0125 | 0.0288 | 0.0082 |
| Gaussian readout of the raw heads: AUC | 0.5187 | 0.4974 | 0.4892 |
| Gaussian readout of the raw heads: Brier | 0.2762 | 0.2649 | 0.2837 |
| Gaussian readout of the raw heads: ECE | 0.1350 | 0.0876 | 0.1447 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 11.85 | 14.70 | 17.06 |
| RMSE ($), raw heads | 12.82 | 15.66 | 19.14 |
| RMSE ($), zero prediction | 11.85 | 14.70 | 17.06 |
| MAE ($), served | 7.34 | 9.32 | 10.94 |
| MAE ($), raw heads | 8.84 | 10.71 | 13.83 |
| MAE ($), zero prediction | 7.34 | 9.32 | 10.94 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.1697 | -0.1338 | -0.2585 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0700 | -0.0761 | -0.1221 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0164 | 0.0069 | 0.0204 |
| corr, Spearman, raw heads | 0.0178 | -0.0010 | -0.0003 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 3.95 | 3.85 | 6.71 |
| mean realised ($) | 0.20 | 0.30 | 0.40 |
| share predicted up, raw heads | 0.8821 | 0.8385 | 0.8582 |
| share realised up | 0.4641 | 0.4757 | 0.4802 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 5.96 | 7.76 | 8.86 |
| CRPSS vs constant variance | 0.5641 | 0.5366 | 0.5409 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.5974 | 0.5869 | 0.5798 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.5946 | 0.5826 | 0.5747 |
| NLL | 3.8447 | 4.1324 | 4.2435 |
| PIT KS | 0.1463 | 0.1648 | 0.1501 |
| var / err^2 Spearman | 0.3137 | 0.3178 | 0.3056 |
| coverage of the 90% interval | 0.9008 | 0.8948 | 0.8926 |
| width of the 90% interval ($) | 35.48 | 43.81 | 50.51 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0248 | [-0.0876, 0.0330] | NOISE |
| h1 | -0.0166 | [-0.0647, 0.0341] | NOISE |
| h2 | 0.0483 | [0.0029, 0.0983] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5156 | n/a (beta = 0: served delta is 0) | 0.6942 |
| abs(d h1) <= abs(d h2) | 0.8091 | n/a (beta = 0: served delta is 0) | 0.6655 |
| full chain h0 <= h1 <= h2 | 0.3712 | n/a (beta = 0: served delta is 0) | 0.4372 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.2108 | 0.3322 | 0.4410 | 0.1520 |
| expected if the two signs were independent | 0.2209 | 0.3011 | 0.3950 | 0.1388 |

- P(up) unanimity (all three horizons call the same side): 0.7552

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0445 vs -0.0158 (+0.0603): beats, noise (boot z +1.56) | 0.0339 vs 0.0236 (+0.0103): beats, noise (boot z +0.24) | 0.0274 vs 0.0393 (-0.0119): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/auc | 0.5147 vs 0.5055 (+0.0092): beats, noise (boot z +0.47) | 0.5061 vs 0.5176 (-0.0114): does not beat, noise (boot z -0.57) | 0.5286 vs 0.5302 (-0.0016): does not beat, noise (boot z -0.09) |
| logreg_lags | direction/brier | 0.2501 vs 0.2497 (-0.0004): does not beat, noise (DM z -0.67) | 0.2502 vs 0.2496 (-0.0006): does not beat, noise (DM z -0.77) | 0.2493 vs 0.2494 (+0.0001): beats, noise (DM z +0.19) |
| logreg_lags | direction/ece_pos | 0.0273 vs 0.0171 (-0.0103): does not beat, noise (boot z -0.89) | 0.0251 vs 0.0138 (-0.0114): does not beat, noise (boot z -1.28) | 0.0208 vs 0.0196 (-0.0012): does not beat, noise (boot z -0.13) |
| logreg_lags | direction/acc | 0.5085 vs 0.4977 (+0.0108): beats, noise (DM z +0.44) | 0.5060 vs 0.5209 (-0.0149): does not beat, noise (DM z -0.49) | 0.5089 vs 0.5270 (-0.0181): does not beat, noise (DM z -0.64) |
| logreg_lags | direction/bal_acc | 0.5187 vs 0.4924 (+0.0264): beats, noise (boot z +1.53) | 0.5149 vs 0.5091 (+0.0058): beats, noise (boot z +0.32) | 0.5133 vs 0.5142 (-0.0008): does not beat, noise (boot z -0.05) |
| contrarian | direction/mcc | 0.0445 vs -0.0277 (+0.0722): beats (boot z +2.29) | 0.0339 vs 0.0080 (+0.0260): beats, noise (boot z +1.05) | 0.0274 vs 0.0499 (-0.0224): does not beat, noise (boot z -0.88) |
| contrarian | direction/auc | 0.5147 vs 0.4838 (+0.0309): beats, noise (boot z +1.72) | 0.5061 vs 0.5110 (-0.0049): does not beat, noise (boot z -0.31) | 0.5286 vs 0.5363 (-0.0077): does not beat, noise (boot z -0.53) |
| contrarian | direction/brier | 0.2501 vs 0.2502 (+0.0001): beats, noise (DM z +0.15) | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.39) | 0.2493 vs 0.2498 (+0.0005): beats, noise (DM z +0.95) |
| contrarian | direction/ece_pos | 0.0273 vs 0.0233 (-0.0040): does not beat, noise (boot z -0.35) | 0.0251 vs 0.0206 (-0.0045): does not beat, noise (boot z -0.76) | 0.0208 vs 0.0202 (-0.0006): does not beat, noise (boot z -0.06) |
| contrarian | direction/acc | 0.5085 vs 0.4818 (+0.0267): beats, noise (DM z +1.63) | 0.5060 vs 0.4974 (+0.0086): beats, noise (DM z +0.67) | 0.5089 vs 0.5177 (-0.0088): does not beat, noise (DM z -0.72) |
| contrarian | direction/bal_acc | 0.5187 vs 0.4866 (+0.0322): beats (boot z +2.27) | 0.5149 vs 0.5037 (+0.0112): beats, noise (boot z +0.99) | 0.5133 vs 0.5236 (-0.0103): does not beat, noise (boot z -0.84) |
| class_prior | direction/mcc | 0.0445 vs 0.0000 (+0.0445): beats, noise (boot z +1.36) | 0.0339 vs 0.0000 (+0.0339): beats, noise (boot z +1.03) | 0.0274 vs 0.0000 (+0.0274): beats, noise (boot z +0.93) |
| class_prior | direction/auc | 0.5147 vs 0.5000 (+0.0147): beats, noise (boot z +0.68) | 0.5061 vs 0.5000 (+0.0061): beats, noise (boot z +0.31) | 0.5286 vs 0.5000 (+0.0286): beats, noise (boot z +1.63) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.09) | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.22) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.05) |
| class_prior | direction/ece_pos | 0.0273 vs 0.0197 (-0.0076): does not beat, noise (boot z -1.57) | 0.0251 vs 0.0198 (-0.0053): does not beat, noise (boot z -1.02) | 0.0208 vs 0.0196 (-0.0012): does not beat, noise (boot z -0.23) |
| class_prior | direction/acc | 0.5085 vs 0.4811 (+0.0274): beats, noise (DM z +1.60) | 0.5060 vs 0.4814 (+0.0246): beats, noise (DM z +1.36) | 0.5089 vs 0.4814 (+0.0275): beats, noise (DM z +1.25) |
| class_prior | direction/bal_acc | 0.5187 vs 0.5000 (+0.0187): beats, noise (boot z +1.37) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.03) | 0.5133 vs 0.5000 (+0.0133): beats, noise (boot z +0.93) |
| zero_delta | delta/rmse | 11.85 vs 11.85 (+0.00, +0.00%): does not beat | 14.70 vs 14.70 (+0.00, +0.00%): does not beat | 17.06 vs 17.06 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 7.34 vs 7.34 (+0.00, +0.00%): does not beat | 9.32 vs 9.32 (+0.00, +0.00%): does not beat | 10.94 vs 10.94 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 11.85 vs 11.88 (+0.03, +0.27%): beats, noise (DM z +1.89) | 14.70 vs 14.76 (+0.06, +0.39%): beats, noise (DM z +1.89) | 17.06 vs 17.15 (+0.09, +0.51%): beats, noise (DM z +1.90) |
| mean_delta | delta/mae | 7.34 vs 7.40 (+0.06, +0.78%): beats (DM z +3.96) | 9.32 vs 9.38 (+0.06, +0.62%): beats (DM z +2.22) | 10.94 vs 11.03 (+0.08, +0.76%): beats (DM z +2.15) |
| const_var | variance/crps | 5.96 vs 13.68 (+7.72, +56.41%): beats (DM z +80.77) | 7.76 vs 16.74 (+8.99, +53.66%): beats (DM z +68.09) | 8.86 vs 19.30 (+10.44, +54.09%): beats (DM z +57.50) |
| const_var | variance/nll | 3.8447 vs 4.9382 (+1.0935): beats (DM z +39.51) | 4.1324 vs 5.1382 (+1.0058): beats (DM z +44.92) | 4.2435 vs 5.2791 (+1.0357): beats (DM z +37.94) |
| const_var | variance/pit_ks | 0.1463 vs 0.3461 (+0.1998): beats (boot z +45.25) | 0.1648 vs 0.3452 (+0.1804): beats (boot z +34.26) | 0.1501 vs 0.3445 (+0.1943): beats (boot z +33.42) |
| const_var | variance/corr_var_err2_spearman | 0.3137 vs 0.0000 (+0.3137): beats (boot z +12.24) | 0.3178 vs 0.0000 (+0.3178): beats (boot z +11.37) | 0.3056 vs 0.0000 (+0.3056): beats (boot z +10.60) |
| rv_gauss | variance/crps | 5.96 vs 5.55 (-0.42, -7.51%): does not beat, significantly worse (DM z -13.25) | 7.76 vs 6.99 (-0.77, -11.02%): does not beat, significantly worse (DM z -13.12) | 8.86 vs 8.21 (-0.65, -7.95%): does not beat, significantly worse (DM z -9.01) |
| rv_gauss | variance/nll | 3.8447 vs 4.1313 (+0.2866): beats, noise (DM z +1.75) | 4.1324 vs 4.3949 (+0.2625): beats, noise (DM z +1.46) | 4.2435 vs 4.6141 (+0.3707): beats, noise (DM z +1.87) |
| rv_gauss | variance/pit_ks | 0.1463 vs 0.0414 (-0.1049): does not beat, significantly worse (boot z -14.71) | 0.1648 vs 0.0495 (-0.1153): does not beat, significantly worse (boot z -12.63) | 0.1501 vs 0.0521 (-0.0980): does not beat, significantly worse (boot z -9.11) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3137 vs 0.3355 (-0.0218): does not beat, noise (boot z -1.54) | 0.3178 vs 0.3394 (-0.0216): does not beat, noise (boot z -1.40) | 0.3056 vs 0.3240 (-0.0184): does not beat, noise (boot z -1.19) |
| har | variance/crps | 5.96 vs 5.51 (-0.46, -8.27%): does not beat, significantly worse (DM z -14.45) | 7.76 vs 6.92 (-0.84, -12.17%): does not beat, significantly worse (DM z -14.86) | 8.86 vs 8.11 (-0.75, -9.26%): does not beat, significantly worse (DM z -10.96) |
| har | variance/nll | 3.8447 vs 4.0058 (+0.1611): beats, noise (DM z +1.50) | 4.1324 vs 4.1506 (+0.0182): beats, noise (DM z +0.19) | 4.2435 vs 4.2966 (+0.0532): beats, noise (DM z +0.56) |
| har | variance/pit_ks | 0.1463 vs 0.0414 (-0.1049): does not beat, significantly worse (boot z -14.63) | 0.1648 vs 0.0289 (-0.1359): does not beat, significantly worse (boot z -15.76) | 0.1501 vs 0.0270 (-0.1232): does not beat, significantly worse (boot z -12.05) |
| har | variance/corr_var_err2_spearman | 0.3137 vs 0.3525 (-0.0388): does not beat, significantly worse (boot z -3.08) | 0.3178 vs 0.3560 (-0.0382): does not beat, significantly worse (boot z -2.76) | 0.3056 vs 0.3430 (-0.0374): does not beat, significantly worse (boot z -2.54) |

## Backtest (costs included)

- n_trades: 359
- total_return: -0.0135
- sharpe_net: -4.4546
- sharpe_gross: -4.4546
- sortino: -6.0101
- max_drawdown: 0.0270
- hit_rate: 0.5042
- hit_rate_gross: 0.5042
- profit_factor: 0.8897
- avg_hold_bars: 12.6880
- exposure: 0.3067
- turnover: 715.8990
- fees_paid: 0.0000
- traded_notional: 7159220.4931
- breakeven_cost_bps: -0.3776
- gross_edge_per_trade_bps: -0.3743
- costs_paid: 0.0000
- gross_pnl: -135.1819
- net_pnl: -135.1819

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 73.0467, indicator 322.3931 (clip 20).
Clipped steps over the run: main 3.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.5880 / 25.5792 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3420.0000 / 3682.0000 / 3874.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.8570 / 7.2822 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3480.0000 / 3739.0000 / 3902.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5608 / 2.1755 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3473.0000 / 3721.0000 / 3896.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.7762 / 19.5698 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4109.0000 / 4413.0000 / 4610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 9.3182 / 19.7182 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3487.0000 / 3671.0000 / 3873.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.1302 / 25.2130 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3415.0000 / 3650.0000 / 3833.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.4131 / 11.3406 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3517.0000 / 3744.0000 / 3949.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 10.5912 / 35.1153 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3452.0000 / 3660.0000 / 3871.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 14.8414 / 15.8001 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3484.0000 / 3696.0000 / 3896.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 73.0467 / 322.3931 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3436.0000 / 3676.0000 / 3830.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.751 (corr skip/tower=0.315), h1=0.569 (corr skip/tower=0.148), h2=0.695 (corr skip/tower=0.105).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2022-12-28T13:21:00 .. 2023-01-07T20:51:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.0933, long_above 0.5164, short_below 0.4771, median 0.4918. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.35% | -4.45 | +2.70% | 359 |
| buy and hold | +1.78% | +4.02 | +2.33% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -2.07% .. +2.61%) | -0.01% | -0.03 | | |

The random null enters at the strategy's rate (0.0349 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 21% on net Sharpe and 15% on gross return.
