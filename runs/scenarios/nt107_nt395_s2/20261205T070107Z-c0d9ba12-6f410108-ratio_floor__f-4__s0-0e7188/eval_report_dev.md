# Evaluation report - dev split - run `20261205T070107Z-c0d9ba12-6f410108-ratio_floor__f-4__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5388 | 0.5855 | 0.4663 |
| accuracy | 0.5217 | 0.5229 | 0.5186 |
| balanced accuracy | 0.5222 | 0.5227 | 0.5187 |
| precision (up) | 0.5132 | 0.5203 | 0.5213 |
| recall / sensitivity (up) | 0.5614 | 0.6082 | 0.4849 |
| specificity (down) | 0.4831 | 0.4372 | 0.5524 |
| F1 (up) | 0.5362 | 0.5609 | 0.5024 |
| MCC | 0.0446 | 0.0462 | 0.0374 |
| AUC | 0.5289 | 0.5350 | 0.5287 |
| AUC unmasked (every bar that moved, no deadband) | 0.5229 | 0.5345 | 0.5306 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0116 | 0.0142 | 0.0087 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2452 / 2326 / 2174 / 1916 | 2981 / 2748 / 2135 / 1920 | 2513 / 2308 / 2848 / 2669 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.1820 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0044 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5091 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0047 |
| Gaussian readout of the raw heads: calls up | 0.0531 | 0.1506 | 0.1820 |
| Gaussian readout of the raw heads: MCC | 0.0272 | 0.0350 | -0.0044 |
| Gaussian readout of the raw heads: AUC | 0.5284 | 0.5343 | 0.5091 |
| Gaussian readout of the raw heads: Brier | 0.2508 | 0.2506 | 0.2546 |
| Gaussian readout of the raw heads: ECE | 0.0381 | 0.0387 | 0.0615 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.20 | 107.90 | 125.07 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.72 |
| MAE ($), raw heads | 60.95 | 74.50 | 87.11 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| skill vs zero, raw heads | -0.0060 | -0.0080 | -0.0250 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | 0.0041 | 0.0004 | -0.0124 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0637 | 0.0454 | 0.0139 |
| corr, Spearman, raw heads | 0.0412 | 0.0556 | 0.0163 |
| mean predicted ($), served | 0.00 | 0.00 | -0.43 |
| mean predicted ($), raw heads | -7.67 | -8.17 | -11.64 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0562 | 0.1626 | 0.1894 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0373 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.92 | 55.21 | 63.81 |
| CRPSS vs constant variance | 0.0517 | 0.0463 | 0.0428 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7887 | 5.9992 | 6.1518 |
| PIT KS | 0.0630 | 0.0637 | 0.0668 |
| var / err^2 Spearman | 0.3471 | 0.3221 | 0.3263 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8955 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.75 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0208 | [-0.0096, 0.0472] | NOISE |
| h1 | 0.0326 | [0.0016, 0.0606] | WORKS |
| h2 | 0.0242 | [-0.0115, 0.0591] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.037) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5502 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7983 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4254 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4703 | 0.5040 | 0.6073 | 0.3419 |
| expected if the two signs were independent | 0.4428 | 0.4244 | 0.5053 | 0.2849 |

- P(up) unanimity (all three horizons call the same side): 0.7861

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0446 vs 0.0405 (+0.0041): beats, noise (boot z +0.63) | 0.0462 vs 0.0507 (-0.0045): does not beat, noise (boot z -0.52) | 0.0374 vs 0.0409 (-0.0035): does not beat, noise (boot z -0.37) |
| logreg_lags | direction/auc | 0.5289 vs 0.5252 (+0.0037): beats, noise (boot z +1.77) | 0.5350 vs 0.5308 (+0.0042): beats, noise (boot z +1.37) | 0.5287 vs 0.5261 (+0.0025): beats, noise (boot z +0.54) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.02) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.46) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.22) |
| logreg_lags | direction/ece_pos | 0.0116 vs 0.0108 (-0.0008): does not beat, noise (boot z -0.12) | 0.0142 vs 0.0098 (-0.0044): does not beat, noise (boot z -0.86) | 0.0087 vs 0.0047 (-0.0040): does not beat, noise (boot z -0.93) |
| logreg_lags | direction/acc | 0.5217 vs 0.5201 (+0.0016): beats, noise (DM z +0.45) | 0.5229 vs 0.5253 (-0.0025): does not beat, noise (DM z -0.51) | 0.5186 vs 0.5204 (-0.0018): does not beat, noise (DM z -0.34) |
| logreg_lags | direction/bal_acc | 0.5222 vs 0.5202 (+0.0020): beats, noise (boot z +0.61) | 0.5227 vs 0.5253 (-0.0026): does not beat, noise (boot z -0.60) | 0.5187 vs 0.5204 (-0.0018): does not beat, noise (boot z -0.38) |
| contrarian | direction/mcc | 0.0446 vs 0.0385 (+0.0061): beats, noise (boot z +0.48) | 0.0462 vs 0.0359 (+0.0102): beats, noise (boot z +0.71) | 0.0374 vs 0.0339 (+0.0035): beats, noise (boot z +0.20) |
| contrarian | direction/auc | 0.5289 vs 0.5223 (+0.0066): beats, noise (boot z +1.15) | 0.5350 vs 0.5263 (+0.0087): beats, noise (boot z +1.36) | 0.5287 vs 0.5240 (+0.0047): beats, noise (boot z +0.50) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.81) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.08) | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.04) |
| contrarian | direction/ece_pos | 0.0116 vs 0.0104 (-0.0012): does not beat, noise (boot z -0.17) | 0.0142 vs 0.0039 (-0.0103): does not beat, noise (boot z -1.37) | 0.0087 vs 0.0028 (-0.0059): does not beat, noise (boot z -0.96) |
| contrarian | direction/acc | 0.5217 vs 0.5192 (+0.0025): beats, noise (DM z +0.35) | 0.5229 vs 0.5180 (+0.0049): beats, noise (DM z +0.61) | 0.5186 vs 0.5168 (+0.0017): beats, noise (DM z +0.19) |
| contrarian | direction/bal_acc | 0.5222 vs 0.5193 (+0.0030): beats, noise (boot z +0.47) | 0.5227 vs 0.5180 (+0.0048): beats, noise (boot z +0.66) | 0.5187 vs 0.5169 (+0.0018): beats, noise (boot z +0.20) |
| class_prior | direction/mcc | 0.0446 vs 0.0000 (+0.0446): beats (boot z +1.99) | 0.0462 vs 0.0000 (+0.0462): beats (boot z +2.04) | 0.0374 vs 0.0000 (+0.0374): beats, noise (boot z +1.55) |
| class_prior | direction/auc | 0.5289 vs 0.5000 (+0.0289): beats (boot z +2.11) | 0.5350 vs 0.5000 (+0.0350): beats (boot z +2.44) | 0.5287 vs 0.5000 (+0.0287): beats, noise (boot z +1.87) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.61) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.82) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0116 vs 0.0078 (-0.0038): does not beat, noise (boot z -0.46) | 0.0142 vs 0.0001 (-0.0141): does not beat, noise (boot z -1.50) | 0.0087 vs 0.0019 (-0.0067): does not beat, noise (boot z -0.96) |
| class_prior | direction/acc | 0.5217 vs 0.4926 (+0.0291): beats, noise (DM z +1.74) | 0.5229 vs 0.5009 (+0.0220): beats, noise (DM z +1.28) | 0.5186 vs 0.4987 (+0.0198): beats, noise (DM z +0.96) |
| class_prior | direction/bal_acc | 0.5222 vs 0.5000 (+0.0222): beats (boot z +1.99) | 0.5227 vs 0.5000 (+0.0227): beats (boot z +2.04) | 0.5187 vs 0.5000 (+0.0187): beats, noise (boot z +1.55) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.11) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.72 vs 85.71 (-0.00, -0.00%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.92) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.72 vs 85.74 (+0.02, +0.02%): beats, noise (DM z +0.58) |
| const_var | variance/crps | 44.92 vs 47.37 (+2.45, +5.17%): beats (DM z +14.95) | 55.21 vs 57.89 (+2.68, +4.63%): beats (DM z +12.73) | 63.81 vs 66.66 (+2.85, +4.28%): beats (DM z +11.45) |
| const_var | variance/nll | 5.7887 vs 5.9261 (+0.1374): beats (DM z +10.49) | 5.9992 vs 6.1233 (+0.1241): beats (DM z +8.99) | 6.1518 vs 6.2611 (+0.1093): beats (DM z +7.81) |
| const_var | variance/pit_ks | 0.0630 vs 0.1063 (+0.0433): beats (boot z +8.83) | 0.0637 vs 0.1055 (+0.0418): beats (boot z +9.76) | 0.0668 vs 0.1009 (+0.0340): beats (boot z +9.08) |
| const_var | variance/corr_var_err2_spearman | 0.3471 vs 0.0000 (+0.3471): beats (boot z +13.29) | 0.3221 vs 0.0000 (+0.3221): beats (boot z +11.50) | 0.3263 vs 0.0000 (+0.3263): beats (boot z +10.83) |
| rv_gauss | variance/crps | 44.92 vs 44.59 (-0.33, -0.74%): does not beat, significantly worse (DM z -2.93) | 55.21 vs 54.83 (-0.38, -0.69%): does not beat, significantly worse (DM z -2.26) | 63.81 vs 63.32 (-0.49, -0.77%): does not beat, significantly worse (DM z -2.11) |
| rv_gauss | variance/nll | 5.7887 vs 5.8784 (+0.0897): beats (DM z +2.22) | 5.9992 vs 6.0907 (+0.0916): beats, noise (DM z +1.96) | 6.1518 vs 6.2328 (+0.0810): beats, noise (DM z +1.67) |
| rv_gauss | variance/pit_ks | 0.0630 vs 0.0261 (-0.0369): does not beat, significantly worse (boot z -4.36) | 0.0637 vs 0.0267 (-0.0370): does not beat, significantly worse (boot z -4.15) | 0.0668 vs 0.0246 (-0.0422): does not beat, significantly worse (boot z -4.45) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3471 vs 0.3373 (+0.0098): beats, noise (boot z +1.36) | 0.3221 vs 0.3188 (+0.0034): beats, noise (boot z +0.38) | 0.3263 vs 0.3207 (+0.0056): beats, noise (boot z +0.54) |
| har | variance/crps | 44.92 vs 44.28 (-0.64, -1.45%): does not beat, significantly worse (DM z -6.69) | 55.21 vs 54.40 (-0.81, -1.48%): does not beat, significantly worse (DM z -6.06) | 63.81 vs 62.77 (-1.04, -1.66%): does not beat, significantly worse (DM z -5.92) |
| har | variance/nll | 5.7887 vs 5.7795 (-0.0092): does not beat, noise (DM z -0.61) | 5.9992 vs 5.9815 (-0.0177): does not beat, noise (DM z -1.15) | 6.1518 vs 6.1226 (-0.0292): does not beat, noise (DM z -1.73) |
| har | variance/pit_ks | 0.0630 vs 0.0172 (-0.0458): does not beat, significantly worse (boot z -9.02) | 0.0637 vs 0.0166 (-0.0471): does not beat, significantly worse (boot z -9.35) | 0.0668 vs 0.0214 (-0.0454): does not beat, significantly worse (boot z -9.29) |
| har | variance/corr_var_err2_spearman | 0.3471 vs 0.3574 (-0.0102): does not beat, noise (boot z -1.37) | 0.3221 vs 0.3401 (-0.0179): does not beat, significantly worse (boot z -1.99) | 0.3263 vs 0.3431 (-0.0169): does not beat, noise (boot z -1.70) |

## Backtest (costs included)

- n_trades: 439
- total_return: 0.0167
- sharpe_net: 2.7724
- sharpe_gross: 2.7724
- sortino: 3.7785
- max_drawdown: 0.0479
- hit_rate: 0.6401
- hit_rate_gross: 0.6401
- profit_factor: 1.0569
- avg_hold_bars: 9.4442
- exposure: 0.2792
- turnover: 882.7455
- fees_paid: 0.0000
- traded_notional: 8827349.9872
- breakeven_cost_bps: 0.3775
- gross_edge_per_trade_bps: 0.3922
- costs_paid: 0.0000
- gross_pnl: 166.6002
- net_pnl: 166.6002

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3518, indicator 43.2467 (clip 20).
Clipped steps over the run: main 6.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3518 / 6.8611 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8638 / 3.5401 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6966 / 8.8828 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 18.0844 / 26.2313 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.4510 / 20.5678 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 13.6167 / 25.8485 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.3791 / 29.9200 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.7978 / 43.2467 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 8 | gap_growth | soft | 2.0499 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.5936 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.209), h1=0.991 (corr skip/tower=0.096), h2=0.967 (corr skip/tower=0.028).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8511, long_above 0.5147, short_below 0.4830, median 0.5001. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.67% | +2.77 | +4.79% | 439 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.01% .. +4.56%) | -0.05% | -0.05 | | |

The random null enters at the strategy's rate (0.0410 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 75% on net Sharpe and 78% on gross return.
