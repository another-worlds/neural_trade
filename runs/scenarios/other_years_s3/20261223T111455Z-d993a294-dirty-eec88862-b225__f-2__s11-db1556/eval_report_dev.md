# Evaluation report - dev split - run `20261223T111455Z-d993a294-dirty-eec88862-b225__f-2__s11-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11507 | 12072 | 12488 |
| n_eff of the scored moves (n scored // bars ahead) | 1150 | 804 | 624 |
| true up-rate | 0.5275 | 0.5326 | 0.5370 |
| calls up (predicted up-rate) | 0.5704 | 0.5533 | 0.5899 |
| accuracy | 0.5330 | 0.5342 | 0.5350 |
| balanced accuracy | 0.5292 | 0.5309 | 0.5285 |
| precision (up) | 0.5530 | 0.5604 | 0.5610 |
| recall / sensitivity (up) | 0.5980 | 0.5821 | 0.6163 |
| specificity (down) | 0.4604 | 0.4796 | 0.4407 |
| F1 (up) | 0.5746 | 0.5711 | 0.5874 |
| MCC | 0.0589 | 0.0620 | 0.0578 |
| AUC | 0.5442 | 0.5456 | 0.5452 |
| AUC unmasked (every bar that moved, no deadband) | 0.5335 | 0.5361 | 0.5372 |
| Brier | 0.2485 | 0.2486 | 0.2486 |
| ECE (positive class) | 0.0234 | 0.0293 | 0.0335 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0275 | 0.0326 | 0.0370 |
| TP / FP / TN / FN | 3630 / 2934 / 2503 / 2440 | 3743 / 2936 / 2706 / 2687 | 4133 / 3234 / 2548 / 2573 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7739 | 0.5590 | 0.7370 |
| Gaussian readout of the raw heads: MCC | 0.0464 | 0.0300 | 0.0378 |
| Gaussian readout of the raw heads: AUC | 0.5212 | 0.5259 | 0.5154 |
| Gaussian readout of the raw heads: Brier | 0.2495 | 0.2498 | 0.2514 |
| Gaussian readout of the raw heads: ECE | 0.0120 | 0.0355 | 0.0362 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 143.28 | 172.93 | 196.93 |
| RMSE ($), raw heads | 143.48 | 173.47 | 198.37 |
| RMSE ($), zero prediction | 143.28 | 172.93 | 196.93 |
| MAE ($), served | 100.51 | 121.86 | 139.38 |
| MAE ($), raw heads | 100.42 | 121.92 | 139.76 |
| MAE ($), zero prediction | 100.51 | 121.86 | 139.38 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0028 | -0.0062 | -0.0146 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0037 | -0.0068 | -0.0169 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0167 | -0.0085 | -0.0109 |
| corr, Spearman, raw heads | 0.0321 | 0.0361 | 0.0245 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 6.75 | 1.23 | 11.30 |
| mean realised ($) | 4.76 | 7.15 | 9.55 |
| share predicted up, raw heads | 0.7749 | 0.5596 | 0.7391 |
| share realised up | 0.5195 | 0.5262 | 0.5334 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 73.18 | 88.71 | 101.74 |
| CRPSS vs constant variance | 0.0200 | 0.0188 | 0.0159 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0218 | 0.0210 | 0.0187 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0164 | 0.0160 | 0.0140 |
| NLL | 6.3356 | 6.5167 | 6.6788 |
| PIT KS | 0.0288 | 0.0381 | 0.0398 |
| var / err^2 Spearman | 0.3094 | 0.3050 | 0.2887 |
| coverage of the 90% interval | 0.9065 | 0.9077 | 0.9085 |
| width of the 90% interval ($) | 453.78 | 550.37 | 633.59 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0401 | [0.0072, 0.0686] | WORKS |
| h1 | 0.0442 | [0.0144, 0.0768] | WORKS |
| h2 | 0.0521 | [0.0149, 0.0857] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4452 | n/a (beta = 0: served delta is 0) | 0.6014 |
| abs(d h1) <= abs(d h2) | 0.8100 | n/a (beta = 0: served delta is 0) | 0.5846 |
| full chain h0 <= h1 <= h2 | 0.2914 | n/a (beta = 0: served delta is 0) | 0.3169 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6513 | 0.6355 | 0.6886 | 0.4609 |
| expected if the two signs were independent | 0.5418 | 0.5071 | 0.5461 | 0.3343 |

- P(up) unanimity (all three horizons call the same side): 0.8667

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0589 vs 0.0621 (-0.0032): does not beat, noise (boot z -0.34) | 0.0620 vs 0.0594 (+0.0025): beats, noise (boot z +0.19) | 0.0578 vs 0.0624 (-0.0047): does not beat, noise (boot z -0.44) |
| logreg_lags | direction/auc | 0.5442 vs 0.5432 (+0.0011): beats, noise (boot z +0.29) | 0.5456 vs 0.5446 (+0.0010): beats, noise (boot z +0.19) | 0.5452 vs 0.5450 (+0.0002): beats, noise (boot z +0.04) |
| logreg_lags | direction/brier | 0.2485 vs 0.2485 (-0.0000): does not beat, noise (DM z -0.08) | 0.2486 vs 0.2483 (-0.0003): does not beat, noise (DM z -0.78) | 0.2486 vs 0.2482 (-0.0004): does not beat, noise (DM z -0.92) |
| logreg_lags | direction/ece_pos | 0.0234 vs 0.0209 (-0.0026): does not beat, noise (boot z -0.90) | 0.0293 vs 0.0264 (-0.0029): does not beat, noise (boot z -0.73) | 0.0335 vs 0.0321 (-0.0014): does not beat, noise (boot z -0.43) |
| logreg_lags | direction/acc | 0.5330 vs 0.5363 (-0.0033): does not beat, noise (DM z -0.74) | 0.5342 vs 0.5367 (-0.0025): does not beat, noise (DM z -0.38) | 0.5350 vs 0.5380 (-0.0030): does not beat, noise (DM z -0.59) |
| logreg_lags | direction/bal_acc | 0.5292 vs 0.5303 (-0.0011): does not beat, noise (boot z -0.25) | 0.5309 vs 0.5289 (+0.0020): beats, noise (boot z +0.30) | 0.5285 vs 0.5306 (-0.0021): does not beat, noise (boot z -0.42) |
| contrarian | direction/mcc | 0.0589 vs 0.0447 (+0.0142): beats, noise (boot z +0.75) | 0.0620 vs 0.0503 (+0.0116): beats, noise (boot z +0.74) | 0.0578 vs 0.0439 (+0.0139): beats, noise (boot z +0.93) |
| contrarian | direction/auc | 0.5442 vs 0.5280 (+0.0162): beats, noise (boot z +1.70) | 0.5456 vs 0.5359 (+0.0096): beats, noise (boot z +1.24) | 0.5452 vs 0.5321 (+0.0130): beats, noise (boot z +1.77) |
| contrarian | direction/brier | 0.2485 vs 0.2490 (+0.0004): beats, noise (DM z +0.90) | 0.2486 vs 0.2487 (+0.0001): beats, noise (DM z +0.17) | 0.2486 vs 0.2488 (+0.0002): beats, noise (DM z +0.55) |
| contrarian | direction/ece_pos | 0.0234 vs 0.0201 (-0.0034): does not beat, noise (boot z -0.87) | 0.0293 vs 0.0245 (-0.0048): does not beat, noise (boot z -1.07) | 0.0335 vs 0.0302 (-0.0033): does not beat, noise (boot z -0.70) |
| contrarian | direction/acc | 0.5330 vs 0.5304 (+0.0026): beats, noise (DM z +0.28) | 0.5342 vs 0.5331 (+0.0012): beats, noise (DM z +0.14) | 0.5350 vs 0.5296 (+0.0054): beats, noise (DM z +0.71) |
| contrarian | direction/bal_acc | 0.5292 vs 0.5211 (+0.0081): beats, noise (boot z +0.89) | 0.5309 vs 0.5243 (+0.0066): beats, noise (boot z +0.85) | 0.5285 vs 0.5214 (+0.0071): beats, noise (boot z +0.97) |
| class_prior | direction/mcc | 0.0589 vs 0.0000 (+0.0589): beats (boot z +3.07) | 0.0620 vs 0.0000 (+0.0620): beats (boot z +2.75) | 0.0578 vs 0.0000 (+0.0578): beats (boot z +2.46) |
| class_prior | direction/auc | 0.5442 vs 0.5000 (+0.0442): beats (boot z +3.58) | 0.5456 vs 0.5000 (+0.0456): beats (boot z +3.25) | 0.5452 vs 0.5000 (+0.0452): beats (boot z +2.96) |
| class_prior | direction/brier | 0.2485 vs 0.2496 (+0.0010): beats, noise (DM z +1.68) | 0.2486 vs 0.2495 (+0.0009): beats, noise (DM z +1.47) | 0.2486 vs 0.2495 (+0.0009): beats, noise (DM z +1.64) |
| class_prior | direction/ece_pos | 0.0234 vs 0.0185 (-0.0050): does not beat, noise (boot z -1.22) | 0.0293 vs 0.0234 (-0.0059): does not beat, noise (boot z -1.05) | 0.0335 vs 0.0289 (-0.0046): does not beat, noise (boot z -0.85) |
| class_prior | direction/acc | 0.5330 vs 0.5275 (+0.0055): beats, noise (DM z +0.38) | 0.5342 vs 0.5326 (+0.0016): beats, noise (DM z +0.09) | 0.5350 vs 0.5370 (-0.0020): does not beat, noise (DM z -0.12) |
| class_prior | direction/bal_acc | 0.5292 vs 0.5000 (+0.0292): beats (boot z +3.07) | 0.5309 vs 0.5000 (+0.0309): beats (boot z +2.75) | 0.5285 vs 0.5000 (+0.0285): beats (boot z +2.46) |
| zero_delta | delta/rmse | 143.28 vs 143.28 (+0.00, +0.00%): does not beat | 172.93 vs 172.93 (+0.00, +0.00%): does not beat | 196.93 vs 196.93 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 100.51 vs 100.51 (+0.00, +0.00%): does not beat | 121.86 vs 121.86 (+0.00, +0.00%): does not beat | 139.38 vs 139.38 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 143.28 vs 143.25 (-0.04, -0.03%): does not beat, noise (DM z -1.25) | 172.93 vs 172.86 (-0.07, -0.04%): does not beat, noise (DM z -1.27) | 196.93 vs 196.82 (-0.11, -0.06%): does not beat, noise (DM z -1.28) |
| mean_delta | delta/mae | 100.51 vs 100.46 (-0.05, -0.05%): does not beat, noise (DM z -1.86) | 121.86 vs 121.77 (-0.10, -0.08%): does not beat, significantly worse (DM z -2.07) | 139.38 vs 139.22 (-0.16, -0.12%): does not beat, significantly worse (DM z -2.27) |
| const_var | variance/crps | 73.18 vs 74.67 (+1.49, +2.00%): beats (DM z +6.74) | 88.71 vs 90.41 (+1.70, +1.88%): beats (DM z +6.19) | 101.74 vs 103.39 (+1.64, +1.59%): beats (DM z +4.29) |
| const_var | variance/nll | 6.3356 vs 6.3965 (+0.0609): beats, noise (DM z +1.93) | 6.5167 vs 6.5810 (+0.0643): beats (DM z +2.26) | 6.6788 vs 6.7081 (+0.0293): beats, noise (DM z +0.86) |
| const_var | variance/pit_ks | 0.0288 vs 0.0496 (+0.0208): beats (boot z +3.67) | 0.0381 vs 0.0535 (+0.0154): beats (boot z +3.44) | 0.0398 vs 0.0551 (+0.0153): beats (boot z +2.54) |
| const_var | variance/corr_var_err2_spearman | 0.3094 vs 0.0000 (+0.3094): beats (boot z +13.23) | 0.3050 vs 0.0000 (+0.3050): beats (boot z +11.37) | 0.2887 vs 0.0000 (+0.2887): beats (boot z +10.05) |
| rv_gauss | variance/crps | 73.18 vs 73.45 (+0.27, +0.36%): beats (DM z +2.10) | 88.71 vs 88.96 (+0.25, +0.28%): beats, noise (DM z +1.39) | 101.74 vs 101.94 (+0.20, +0.19%): beats, noise (DM z +0.85) |
| rv_gauss | variance/nll | 6.3356 vs 6.3657 (+0.0300): beats, noise (DM z +1.46) | 6.5167 vs 6.5616 (+0.0449): beats (DM z +2.04) | 6.6788 vs 6.7192 (+0.0405): beats, noise (DM z +1.69) |
| rv_gauss | variance/pit_ks | 0.0288 vs 0.0242 (-0.0047): does not beat, noise (boot z -1.45) | 0.0381 vs 0.0293 (-0.0088): does not beat, noise (boot z -1.75) | 0.0398 vs 0.0362 (-0.0036): does not beat, noise (boot z -0.60) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3094 vs 0.3075 (+0.0019): beats, noise (boot z +0.23) | 0.3050 vs 0.3045 (+0.0006): beats, noise (boot z +0.06) | 0.2887 vs 0.2925 (-0.0037): does not beat, noise (boot z -0.38) |
| har | variance/crps | 73.18 vs 73.05 (-0.13, -0.18%): does not beat, noise (DM z -1.22) | 88.71 vs 88.52 (-0.20, -0.22%): does not beat, noise (DM z -1.43) | 101.74 vs 101.46 (-0.29, -0.28%): does not beat, noise (DM z -1.51) |
| har | variance/nll | 6.3356 vs 6.3331 (-0.0025): does not beat, noise (DM z -0.18) | 6.5167 vs 6.5345 (+0.0178): beats, noise (DM z +1.09) | 6.6788 vs 6.6935 (+0.0148): beats, noise (DM z +0.78) |
| har | variance/pit_ks | 0.0288 vs 0.0263 (-0.0026): does not beat, noise (boot z -1.34) | 0.0381 vs 0.0301 (-0.0080): does not beat, significantly worse (boot z -2.20) | 0.0398 vs 0.0361 (-0.0037): does not beat, noise (boot z -0.70) |
| har | variance/corr_var_err2_spearman | 0.3094 vs 0.3235 (-0.0141): does not beat, noise (boot z -1.55) | 0.3050 vs 0.3145 (-0.0095): does not beat, noise (boot z -0.99) | 0.2887 vs 0.2950 (-0.0063): does not beat, noise (boot z -0.59) |

## Backtest (costs included)

- n_trades: 658
- total_return: 0.0695
- sharpe_net: 5.4584
- sharpe_gross: 5.4584
- sortino: 7.5568
- max_drawdown: 0.0638
- hit_rate: 0.5927
- hit_rate_gross: 0.5927
- profit_factor: 1.0993
- avg_hold_bars: 10.8435
- exposure: 0.4804
- turnover: 1345.1213
- fees_paid: 0.0000
- traded_notional: 13451608.5879
- breakeven_cost_bps: 1.0339
- gross_edge_per_trade_bps: 1.0635
- costs_paid: 0.0000
- gross_pnl: 695.3723
- net_pnl: 695.3723

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 45.9185, indicator 93.5032 (clip 20).
Clipped steps over the run: main 6.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.4445 / 8.2640 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3577.0000 / 3884.0000 / 4008.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.3957 / 10.6829 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3610.0000 / 3854.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.2183 / 9.2914 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3615.0000 / 3875.0000 / 4033.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.5451 / 9.0975 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4343.0000 / 4658.0000 / 4859.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 45.9185 / 45.4525 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3663.0000 / 3877.0000 / 4031.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.2303 / 75.6630 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3567.0000 / 3851.0000 / 4074.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 12.5625 / 37.7017 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3757.0000 / 4009.0000 / 4217.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 30.0877 / 26.9157 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3611.0000 / 3887.0000 / 4066.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 16.3593 / 93.5032 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3550.0000 / 3829.0000 / 3986.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.887 (corr skip/tower=-0.148), h1=0.906 (corr skip/tower=-0.319), h2=0.929 (corr skip/tower=-0.266).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2024-07-07T11:15:00 .. 2024-07-17T18:45:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4577, long_above 0.5298, short_below 0.4861, median 0.5073. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.95% | +5.46 | +6.38% | 658 |
| buy and hold | +12.25% | +7.47 | +5.72% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.45% .. +10.08%) | +0.23% | +0.23 | | |

The random null enters at the strategy's rate (0.0853 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 83% on net Sharpe and 89% on gross return.
