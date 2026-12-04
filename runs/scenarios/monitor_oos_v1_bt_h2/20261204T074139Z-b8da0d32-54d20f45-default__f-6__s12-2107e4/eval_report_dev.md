# Evaluation report - dev split - run `20261204T074139Z-b8da0d32-54d20f45-default__f-6__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8359 | 9446 | 10156 |
| n_eff of the scored moves (n scored // bars ahead) | 835 | 629 | 507 |
| true up-rate | 0.5020 | 0.5047 | 0.5019 |
| calls up (predicted up-rate) | 0.5753 | 0.5503 | 0.3513 |
| accuracy | 0.5187 | 0.5150 | 0.5231 |
| balanced accuracy | 0.5184 | 0.5146 | 0.5237 |
| precision (up) | 0.5180 | 0.5179 | 0.5356 |
| recall / sensitivity (up) | 0.5937 | 0.5647 | 0.3749 |
| specificity (down) | 0.4432 | 0.4644 | 0.6725 |
| F1 (up) | 0.5532 | 0.5403 | 0.4411 |
| MCC | 0.0373 | 0.0293 | 0.0496 |
| AUC | 0.5325 | 0.5309 | 0.5355 |
| AUC unmasked (every bar that moved, no deadband) | 0.5282 | 0.5262 | 0.5241 |
| Brier | 0.2491 | 0.2492 | 0.2493 |
| ECE (positive class) | 0.0060 | 0.0033 | 0.0100 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0020 | 0.0047 | 0.0019 |
| TP / FP / TN / FN | 2491 / 2318 / 1845 / 1705 | 2692 / 2506 / 2173 / 2075 | 1911 / 1657 / 3402 / 3186 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.7095 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0507 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5361 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2498 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0224 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7726 | 0.7095 | 0.6031 |
| Gaussian readout of the raw heads: MCC | 0.0761 | 0.0507 | 0.0346 |
| Gaussian readout of the raw heads: AUC | 0.5453 | 0.5361 | 0.5240 |
| Gaussian readout of the raw heads: Brier | 0.2533 | 0.2509 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0595 | 0.0383 | 0.0539 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.72 | 122.47 | 139.07 |
| RMSE ($), raw heads | 102.56 | 123.14 | 140.29 |
| RMSE ($), zero prediction | 101.72 | 122.53 | 139.07 |
| MAE ($), served | 67.51 | 82.26 | 94.78 |
| MAE ($), raw heads | 68.37 | 82.93 | 96.33 |
| MAE ($), zero prediction | 67.51 | 82.31 | 94.78 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0009 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0164 | -0.0101 | -0.0177 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0010 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0008 | -0.0024 | -0.0148 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0845 | 0.0758 | 0.0630 |
| corr, Spearman, raw heads | 0.0639 | 0.0514 | 0.0368 |
| mean predicted ($), served | 0.00 | 0.37 | 0.00 |
| mean predicted ($), raw heads | 11.54 | 9.06 | 5.48 |
| mean realised ($) | -1.24 | -1.81 | -2.45 |
| share predicted up, raw heads | 0.7733 | 0.6969 | 0.5967 |
| share realised up | 0.5000 | 0.5000 | 0.5035 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0406 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.13 | 62.32 | 71.06 |
| CRPSS vs constant variance | 0.0957 | 0.0907 | 0.0943 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1122 | 0.1094 | 0.1058 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1052 | 0.1009 | 0.0954 |
| NLL | 5.9567 | 6.1692 | 6.2928 |
| PIT KS | 0.0769 | 0.0871 | 0.0699 |
| var / err^2 Spearman | 0.2495 | 0.2582 | 0.2399 |
| coverage of the 90% interval | 0.9050 | 0.9074 | 0.9084 |
| width of the 90% interval ($) | 322.27 | 396.11 | 456.06 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0319 | [-0.0101, 0.0750] | NOISE |
| h1 | 0.0514 | [0.0078, 0.0943] | WORKS |
| h2 | 0.0249 | [-0.0267, 0.0763] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.041 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5270 | n/a (beta = 0: served delta is 0) | 0.5950 |
| abs(d h1) <= abs(d h2) | 0.6489 | n/a (beta = 0: served delta is 0) | 0.5757 |
| full chain h0 <= h1 <= h2 | 0.3291 | n/a (beta = 0: served delta is 0) | 0.3045 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7301 | 0.7758 | 0.7022 | 0.5014 |
| expected if the two signs were independent | 0.5390 | 0.5141 | 0.4689 | 0.2757 |

- P(up) unanimity (all three horizons call the same side): 0.7441

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0373 vs 0.0484 (-0.0112): does not beat, noise (boot z -0.68) | 0.0293 vs 0.0425 (-0.0132): does not beat, noise (boot z -0.70) | 0.0496 vs 0.0441 (+0.0056): beats, noise (boot z +0.69) |
| logreg_lags | direction/auc | 0.5325 vs 0.5310 (+0.0014): beats, noise (boot z +1.38) | 0.5309 vs 0.5295 (+0.0014): beats, noise (boot z +0.84) | 0.5355 vs 0.5350 (+0.0005): beats, noise (boot z +0.22) |
| logreg_lags | direction/brier | 0.2491 vs 0.2490 (-0.0000): does not beat, noise (DM z -0.05) | 0.2492 vs 0.2495 (+0.0004): beats, noise (DM z +0.59) | 0.2493 vs 0.2495 (+0.0003): beats, noise (DM z +0.39) |
| logreg_lags | direction/ece_pos | 0.0060 vs 0.0060 (-0.0001): does not beat, noise (boot z -0.01) | 0.0033 vs 0.0136 (+0.0103): beats, noise (boot z +1.15) | 0.0100 vs 0.0125 (+0.0025): beats, noise (boot z +0.23) |
| logreg_lags | direction/acc | 0.5187 vs 0.5236 (-0.0049): does not beat, noise (DM z -0.56) | 0.5150 vs 0.5187 (-0.0037): does not beat, noise (DM z -0.33) | 0.5231 vs 0.5197 (+0.0034): beats, noise (DM z +0.86) |
| logreg_lags | direction/bal_acc | 0.5184 vs 0.5239 (-0.0055): does not beat, noise (boot z -0.67) | 0.5146 vs 0.5202 (-0.0056): does not beat, noise (boot z -0.61) | 0.5237 vs 0.5204 (+0.0033): beats, noise (boot z +0.87) |
| contrarian | direction/mcc | 0.0373 vs 0.0657 (-0.0284): does not beat, noise (boot z -1.06) | 0.0293 vs 0.0470 (-0.0177): does not beat, noise (boot z -0.65) | 0.0496 vs 0.0389 (+0.0108): beats, noise (boot z +0.48) |
| contrarian | direction/auc | 0.5325 vs 0.5476 (-0.0151): does not beat, noise (boot z -1.01) | 0.5309 vs 0.5366 (-0.0057): does not beat, noise (boot z -0.39) | 0.5355 vs 0.5322 (+0.0032): beats, noise (boot z +0.26) |
| contrarian | direction/brier | 0.2491 vs 0.2487 (-0.0003): does not beat, noise (DM z -0.72) | 0.2492 vs 0.2490 (-0.0001): does not beat, noise (DM z -0.22) | 0.2493 vs 0.2493 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0060 vs 0.0177 (+0.0116): beats, noise (boot z +1.28) | 0.0033 vs 0.0110 (+0.0077): beats, noise (boot z +0.93) | 0.0100 vs 0.0086 (-0.0015): does not beat, noise (boot z -0.19) |
| contrarian | direction/acc | 0.5187 vs 0.5306 (-0.0118): does not beat, noise (DM z -0.83) | 0.5150 vs 0.5202 (-0.0052): does not beat, noise (DM z -0.35) | 0.5231 vs 0.5176 (+0.0055): beats, noise (DM z +0.50) |
| contrarian | direction/bal_acc | 0.5184 vs 0.5312 (-0.0128): does not beat, noise (boot z -0.98) | 0.5146 vs 0.5219 (-0.0073): does not beat, noise (boot z -0.56) | 0.5237 vs 0.5183 (+0.0054): beats, noise (boot z +0.51) |
| class_prior | direction/mcc | 0.0373 vs 0.0000 (+0.0373): beats, noise (boot z +1.37) | 0.0293 vs 0.0000 (+0.0293): beats, noise (boot z +1.05) | 0.0496 vs 0.0000 (+0.0496): beats, noise (boot z +1.55) |
| class_prior | direction/auc | 0.5325 vs 0.5000 (+0.0325): beats (boot z +2.11) | 0.5309 vs 0.5000 (+0.0309): beats, noise (boot z +1.78) | 0.5355 vs 0.5000 (+0.0355): beats, noise (boot z +1.81) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0010): beats (DM z +2.05) | 0.2492 vs 0.2501 (+0.0010): beats, noise (DM z +1.54) | 0.2493 vs 0.2501 (+0.0008): beats, noise (DM z +1.48) |
| class_prior | direction/ece_pos | 0.0060 vs 0.0068 (+0.0008): beats, noise (boot z +0.09) | 0.0033 vs 0.0114 (+0.0081): beats, noise (boot z +0.87) | 0.0100 vs 0.0086 (-0.0014): does not beat, noise (boot z -0.14) |
| class_prior | direction/acc | 0.5187 vs 0.4980 (+0.0207): beats, noise (DM z +1.03) | 0.5150 vs 0.4953 (+0.0197): beats, noise (DM z +0.91) | 0.5231 vs 0.4981 (+0.0250): beats, noise (DM z +1.34) |
| class_prior | direction/bal_acc | 0.5184 vs 0.5000 (+0.0184): beats, noise (boot z +1.37) | 0.5146 vs 0.5000 (+0.0146): beats, noise (boot z +1.05) | 0.5237 vs 0.5000 (+0.0237): beats, noise (boot z +1.56) |
| zero_delta | delta/rmse | 101.72 vs 101.72 (+0.00, +0.00%): does not beat | 122.47 vs 122.53 (+0.05, +0.04%): beats, noise (DM z +1.59) | 139.07 vs 139.07 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 67.51 vs 67.51 (+0.00, +0.00%): does not beat | 82.26 vs 82.31 (+0.05, +0.06%): beats (DM z +2.56) | 94.78 vs 94.78 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.72 vs 101.72 (-0.01, -0.01%): does not beat, noise (DM z -0.28) | 122.47 vs 122.51 (+0.04, +0.03%): beats, noise (DM z +0.61) | 139.07 vs 139.04 (-0.02, -0.02%): does not beat, noise (DM z -0.27) |
| mean_delta | delta/mae | 67.51 vs 67.52 (+0.01, +0.02%): beats, noise (DM z +0.45) | 82.26 vs 82.33 (+0.07, +0.08%): beats, noise (DM z +1.25) | 94.78 vs 94.83 (+0.05, +0.05%): beats, noise (DM z +0.75) |
| const_var | variance/crps | 51.13 vs 56.54 (+5.41, +9.57%): beats (DM z +22.95) | 62.32 vs 68.54 (+6.22, +9.07%): beats (DM z +20.46) | 71.06 vs 78.46 (+7.40, +9.43%): beats (DM z +15.43) |
| const_var | variance/nll | 5.9567 vs 6.1513 (+0.1946): beats (DM z +10.48) | 6.1692 vs 6.3423 (+0.1731): beats (DM z +9.12) | 6.2928 vs 6.4735 (+0.1807): beats (DM z +7.01) |
| const_var | variance/pit_ks | 0.0769 vs 0.1516 (+0.0747): beats (boot z +16.34) | 0.0871 vs 0.1520 (+0.0650): beats (boot z +14.96) | 0.0699 vs 0.1531 (+0.0831): beats (boot z +14.02) |
| const_var | variance/corr_var_err2_spearman | 0.2495 vs 0.0000 (+0.2495): beats (boot z +9.29) | 0.2582 vs 0.0000 (+0.2582): beats (boot z +9.27) | 0.2399 vs 0.0000 (+0.2399): beats (boot z +8.41) |
| rv_gauss | variance/crps | 51.13 vs 50.59 (-0.54, -1.07%): does not beat, significantly worse (DM z -3.73) | 62.32 vs 61.62 (-0.70, -1.13%): does not beat, significantly worse (DM z -2.90) | 71.06 vs 70.97 (-0.09, -0.12%): does not beat, noise (DM z -0.33) |
| rv_gauss | variance/nll | 5.9567 vs 6.0184 (+0.0618): beats (DM z +2.41) | 6.1692 vs 6.2261 (+0.0569): beats, noise (DM z +1.77) | 6.2928 vs 6.3732 (+0.0804): beats (DM z +2.46) |
| rv_gauss | variance/pit_ks | 0.0769 vs 0.0258 (-0.0511): does not beat, significantly worse (boot z -11.42) | 0.0871 vs 0.0234 (-0.0637): does not beat, significantly worse (boot z -10.20) | 0.0699 vs 0.0229 (-0.0471): does not beat, significantly worse (boot z -6.77) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2495 vs 0.2521 (-0.0026): does not beat, noise (boot z -0.28) | 0.2582 vs 0.2473 (+0.0109): beats, noise (boot z +1.04) | 0.2399 vs 0.2265 (+0.0134): beats, noise (boot z +1.01) |
| har | variance/crps | 51.13 vs 50.19 (-0.93, -1.86%): does not beat, significantly worse (DM z -8.37) | 62.32 vs 61.04 (-1.28, -2.10%): does not beat, significantly worse (DM z -7.31) | 71.06 vs 70.15 (-0.91, -1.29%): does not beat, significantly worse (DM z -4.76) |
| har | variance/nll | 5.9567 vs 5.9681 (+0.0114): beats, noise (DM z +0.58) | 6.1692 vs 6.1717 (+0.0025): beats, noise (DM z +0.10) | 6.2928 vs 6.3139 (+0.0211): beats, noise (DM z +0.77) |
| har | variance/pit_ks | 0.0769 vs 0.0310 (-0.0458): does not beat, significantly worse (boot z -13.19) | 0.0871 vs 0.0313 (-0.0558): does not beat, significantly worse (boot z -11.75) | 0.0699 vs 0.0287 (-0.0413): does not beat, significantly worse (boot z -7.40) |
| har | variance/corr_var_err2_spearman | 0.2495 vs 0.2757 (-0.0262): does not beat, significantly worse (boot z -2.70) | 0.2582 vs 0.2733 (-0.0150): does not beat, noise (boot z -1.47) | 0.2399 vs 0.2560 (-0.0161): does not beat, noise (boot z -1.23) |

## Backtest (costs included)

- n_trades: 286
- total_return: 0.0285
- sharpe_net: 4.5720
- sharpe_gross: 4.5720
- sortino: 6.4018
- max_drawdown: 0.0262
- hit_rate: 0.5629
- hit_rate_gross: 0.5629
- profit_factor: 1.1264
- avg_hold_bars: 13.3497
- exposure: 0.2572
- turnover: 584.2860
- fees_paid: 0.0000
- traded_notional: 5842822.7778
- breakeven_cost_bps: 0.9741
- gross_edge_per_trade_bps: 1.0066
- costs_paid: 0.0000
- gross_pnl: 284.5762
- net_pnl: 284.5762

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 200.9465, indicator 369.8949 (clip 20).
Clipped steps over the run: main 31.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 73.8248 / 56.7713 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3644.0000 / 3947.0000 / 4108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 16.2341 / 46.4505 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3612.0000 / 3855.0000 / 4073.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9452 / 5.3750 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3613.0000 / 3865.0000 / 4122.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 19.1110 / 36.5583 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4425.0000 / 4647.0000 / 4900.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 51.5621 / 58.6010 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3651.0000 / 3928.0000 / 4065.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 28.3518 / 22.6910 | 6.0000 / 1.0000 | 14.0% / 2.3% | 0.0000 | 3647.0000 / 3902.0000 / 4086.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 200.9465 / 369.8949 | 16.0000 / 3.0000 | 37.2% / 7.0% | 0.0000 | 3751.0000 / 4059.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 40.2182 / 77.0311 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3639.0000 / 3893.0000 / 4085.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.763), h1=0.891 (corr skip/tower=0.578), h2=0.914 (corr skip/tower=0.586).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-16T10:41:00 .. 2026-05-26T18:11:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4506, long_above 0.5206, short_below 0.4815, median 0.4992. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.85% | +4.57 | +2.62% | 286 |
| buy and hold | -2.45% | -2.59 | +5.39% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.92% .. +5.07%) | +0.15% | +0.27 | | |

The random null enters at the strategy's rate (0.0259 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 74% on net Sharpe and 85% on gross return.
