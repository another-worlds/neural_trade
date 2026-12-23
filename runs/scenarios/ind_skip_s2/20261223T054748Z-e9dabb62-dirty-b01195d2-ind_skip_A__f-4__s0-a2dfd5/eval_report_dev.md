# Evaluation report - dev split - run `20261223T054748Z-e9dabb62-dirty-b01195d2-ind_skip_A__f-4__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5136 | 0.5387 | 0.4943 |
| accuracy | 0.5283 | 0.5241 | 0.5191 |
| balanced accuracy | 0.5285 | 0.5240 | 0.5191 |
| precision (up) | 0.5203 | 0.5232 | 0.5205 |
| recall / sensitivity (up) | 0.5426 | 0.5627 | 0.5133 |
| specificity (down) | 0.5144 | 0.4854 | 0.5248 |
| F1 (up) | 0.5312 | 0.5423 | 0.5169 |
| MCC | 0.0570 | 0.0482 | 0.0381 |
| AUC | 0.5425 | 0.5349 | 0.5303 |
| AUC unmasked (every bar that moved, no deadband) | 0.5320 | 0.5319 | 0.5251 |
| Brier | 0.2489 | 0.2492 | 0.2494 |
| ECE (positive class) | 0.0098 | 0.0079 | 0.0052 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2370 / 2185 / 2315 / 1998 | 2758 / 2513 / 2370 / 2143 | 2660 / 2450 / 2706 / 2522 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2441 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0145 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5057 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0143 |
| Gaussian readout of the raw heads: calls up | 0.0841 | 0.2074 | 0.2441 |
| Gaussian readout of the raw heads: MCC | 0.0118 | 0.0346 | -0.0145 |
| Gaussian readout of the raw heads: AUC | 0.5279 | 0.5330 | 0.5057 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2502 | 0.2541 |
| Gaussian readout of the raw heads: ECE | 0.0338 | 0.0296 | 0.0603 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.53 |
| RMSE ($), raw heads | 88.13 | 107.69 | 124.68 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.75 |
| MAE ($), raw heads | 60.89 | 74.42 | 87.03 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0000 |
| skill vs zero, raw heads | -0.0045 | -0.0041 | -0.0185 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0005 |
| EV, raw heads | 0.0037 | 0.0014 | -0.0113 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0610 | 0.0518 | 0.0228 |
| corr, Spearman, raw heads | 0.0408 | 0.0579 | 0.0110 |
| mean predicted ($), served | 0.00 | 0.00 | -1.15 |
| mean predicted ($), raw heads | -6.78 | -6.39 | -8.36 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0854 | 0.2287 | 0.2452 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1379 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.99 | 55.26 | 63.88 |
| CRPSS vs constant variance | 0.0502 | 0.0454 | 0.0417 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7902 | 5.9994 | 6.1527 |
| PIT KS | 0.0656 | 0.0666 | 0.0723 |
| var / err^2 Spearman | 0.3483 | 0.3236 | 0.3275 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8964 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0481 | [0.0158, 0.0793] | WORKS |
| h1 | 0.0201 | [-0.0107, 0.0535] | NOISE |
| h2 | 0.0352 | [0.0056, 0.0709] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.138) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5346 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7957 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4092 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5093 | 0.5340 | 0.5811 | 0.3563 |
| expected if the two signs were independent | 0.4906 | 0.4828 | 0.5032 | 0.3099 |

- P(up) unanimity (all three horizons call the same side): 0.8449

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0570 vs 0.0405 (+0.0166): beats, noise (boot z +0.82) | 0.0482 vs 0.0507 (-0.0024): does not beat, noise (boot z -0.11) | 0.0381 vs 0.0409 (-0.0028): does not beat, noise (boot z -0.14) |
| logreg_lags | direction/auc | 0.5425 vs 0.5252 (+0.0172): beats, noise (boot z +1.38) | 0.5349 vs 0.5308 (+0.0041): beats, noise (boot z +0.30) | 0.5303 vs 0.5261 (+0.0042): beats, noise (boot z +0.34) |
| logreg_lags | direction/brier | 0.2489 vs 0.2495 (+0.0006): beats, noise (DM z +0.99) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.19) | 0.2494 vs 0.2494 (+0.0000): beats, noise (DM z +0.09) |
| logreg_lags | direction/ece_pos | 0.0098 vs 0.0108 (+0.0010): beats, noise (boot z +0.15) | 0.0079 vs 0.0098 (+0.0019): beats, noise (boot z +0.31) | 0.0052 vs 0.0047 (-0.0005): does not beat, noise (boot z -0.10) |
| logreg_lags | direction/acc | 0.5283 vs 0.5201 (+0.0082): beats, noise (DM z +0.82) | 0.5241 vs 0.5253 (-0.0012): does not beat, noise (DM z -0.12) | 0.5191 vs 0.5204 (-0.0014): does not beat, noise (DM z -0.14) |
| logreg_lags | direction/bal_acc | 0.5285 vs 0.5202 (+0.0083): beats, noise (boot z +0.82) | 0.5240 vs 0.5253 (-0.0013): does not beat, noise (boot z -0.11) | 0.5191 vs 0.5204 (-0.0014): does not beat, noise (boot z -0.14) |
| contrarian | direction/mcc | 0.0570 vs 0.0385 (+0.0185): beats, noise (boot z +0.93) | 0.0482 vs 0.0359 (+0.0123): beats, noise (boot z +0.52) | 0.0381 vs 0.0339 (+0.0043): beats, noise (boot z +0.18) |
| contrarian | direction/auc | 0.5425 vs 0.5223 (+0.0202): beats, noise (boot z +1.71) | 0.5349 vs 0.5263 (+0.0087): beats, noise (boot z +0.60) | 0.5303 vs 0.5240 (+0.0063): beats, noise (boot z +0.42) |
| contrarian | direction/brier | 0.2489 vs 0.2498 (+0.0009): beats, noise (DM z +1.58) | 0.2492 vs 0.2494 (+0.0003): beats, noise (DM z +0.46) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.24) |
| contrarian | direction/ece_pos | 0.0098 vs 0.0104 (+0.0006): beats, noise (boot z +0.09) | 0.0079 vs 0.0039 (-0.0040): does not beat, noise (boot z -0.62) | 0.0052 vs 0.0028 (-0.0024): does not beat, noise (boot z -0.41) |
| contrarian | direction/acc | 0.5283 vs 0.5192 (+0.0091): beats, noise (DM z +0.94) | 0.5241 vs 0.5180 (+0.0061): beats, noise (DM z +0.56) | 0.5191 vs 0.5168 (+0.0022): beats, noise (DM z +0.19) |
| contrarian | direction/bal_acc | 0.5285 vs 0.5193 (+0.0092): beats, noise (boot z +0.93) | 0.5240 vs 0.5180 (+0.0061): beats, noise (boot z +0.52) | 0.5191 vs 0.5169 (+0.0022): beats, noise (boot z +0.19) |
| class_prior | direction/mcc | 0.0570 vs 0.0000 (+0.0570): beats (boot z +2.48) | 0.0482 vs 0.0000 (+0.0482): beats (boot z +1.97) | 0.0381 vs 0.0000 (+0.0381): beats, noise (boot z +1.63) |
| class_prior | direction/auc | 0.5425 vs 0.5000 (+0.0425): beats (boot z +2.89) | 0.5349 vs 0.5000 (+0.0349): beats (boot z +2.26) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.05) |
| class_prior | direction/brier | 0.2489 vs 0.2500 (+0.0011): beats (DM z +2.10) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.69) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.47) |
| class_prior | direction/ece_pos | 0.0098 vs 0.0078 (-0.0019): does not beat, noise (boot z -0.27) | 0.0079 vs 0.0001 (-0.0078): does not beat, noise (boot z -1.14) | 0.0052 vs 0.0019 (-0.0032): does not beat, noise (boot z -0.60) |
| class_prior | direction/acc | 0.5283 vs 0.4926 (+0.0357): beats (DM z +2.09) | 0.5241 vs 0.5009 (+0.0232): beats, noise (DM z +1.29) | 0.5191 vs 0.4987 (+0.0203): beats, noise (DM z +0.95) |
| class_prior | direction/bal_acc | 0.5285 vs 0.5000 (+0.0285): beats (boot z +2.48) | 0.5240 vs 0.5000 (+0.0240): beats (boot z +1.97) | 0.5191 vs 0.5000 (+0.0191): beats, noise (boot z +1.63) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.53 vs 123.54 (+0.00, +0.00%): beats, noise (DM z +0.03) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.75 vs 85.71 (-0.04, -0.04%): does not beat, noise (DM z -0.58) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.53 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.56) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.75 vs 85.74 (-0.01, -0.02%): does not beat, noise (DM z -0.26) |
| const_var | variance/crps | 44.99 vs 47.37 (+2.38, +5.02%): beats (DM z +14.16) | 55.26 vs 57.89 (+2.63, +4.54%): beats (DM z +12.25) | 63.88 vs 66.66 (+2.78, +4.17%): beats (DM z +11.00) |
| const_var | variance/nll | 5.7902 vs 5.9261 (+0.1359): beats (DM z +10.50) | 5.9994 vs 6.1233 (+0.1239): beats (DM z +9.06) | 6.1527 vs 6.2611 (+0.1083): beats (DM z +7.86) |
| const_var | variance/pit_ks | 0.0656 vs 0.1063 (+0.0407): beats (boot z +8.25) | 0.0666 vs 0.1055 (+0.0389): beats (boot z +8.84) | 0.0723 vs 0.1009 (+0.0285): beats (boot z +6.99) |
| const_var | variance/corr_var_err2_spearman | 0.3483 vs 0.0000 (+0.3483): beats (boot z +13.32) | 0.3236 vs 0.0000 (+0.3236): beats (boot z +11.55) | 0.3275 vs 0.0000 (+0.3275): beats (boot z +10.90) |
| rv_gauss | variance/crps | 44.99 vs 44.59 (-0.40, -0.91%): does not beat, significantly worse (DM z -3.42) | 55.26 vs 54.83 (-0.43, -0.78%): does not beat, significantly worse (DM z -2.50) | 63.88 vs 63.32 (-0.56, -0.88%): does not beat, significantly worse (DM z -2.33) |
| rv_gauss | variance/nll | 5.7902 vs 5.8784 (+0.0883): beats (DM z +2.17) | 5.9994 vs 6.0907 (+0.0913): beats, noise (DM z +1.95) | 6.1527 vs 6.2328 (+0.0801): beats, noise (DM z +1.64) |
| rv_gauss | variance/pit_ks | 0.0656 vs 0.0261 (-0.0395): does not beat, significantly worse (boot z -4.76) | 0.0666 vs 0.0267 (-0.0399): does not beat, significantly worse (boot z -4.52) | 0.0723 vs 0.0246 (-0.0477): does not beat, significantly worse (boot z -4.92) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3483 vs 0.3373 (+0.0110): beats, noise (boot z +1.48) | 0.3236 vs 0.3188 (+0.0048): beats, noise (boot z +0.54) | 0.3275 vs 0.3207 (+0.0068): beats, noise (boot z +0.64) |
| har | variance/crps | 44.99 vs 44.28 (-0.71, -1.61%): does not beat, significantly worse (DM z -7.00) | 55.26 vs 54.40 (-0.86, -1.58%): does not beat, significantly worse (DM z -6.18) | 63.88 vs 62.77 (-1.11, -1.77%): does not beat, significantly worse (DM z -6.02) |
| har | variance/nll | 5.7902 vs 5.7795 (-0.0107): does not beat, noise (DM z -0.69) | 5.9994 vs 5.9815 (-0.0180): does not beat, noise (DM z -1.14) | 6.1527 vs 6.1226 (-0.0302): does not beat, noise (DM z -1.75) |
| har | variance/pit_ks | 0.0656 vs 0.0172 (-0.0484): does not beat, significantly worse (boot z -9.60) | 0.0666 vs 0.0166 (-0.0500): does not beat, significantly worse (boot z -9.86) | 0.0723 vs 0.0214 (-0.0509): does not beat, significantly worse (boot z -9.06) |
| har | variance/corr_var_err2_spearman | 0.3483 vs 0.3574 (-0.0091): does not beat, noise (boot z -1.18) | 0.3236 vs 0.3401 (-0.0165): does not beat, noise (boot z -1.80) | 0.3275 vs 0.3431 (-0.0157): does not beat, noise (boot z -1.54) |

## Backtest (costs included)

- n_trades: 664
- total_return: 0.0898
- sharpe_net: 14.5344
- sharpe_gross: 14.5344
- sortino: 20.6109
- max_drawdown: 0.0205
- hit_rate: 0.6491
- hit_rate_gross: 0.6491
- profit_factor: 1.3181
- avg_hold_bars: 9.1566
- exposure: 0.4094
- turnover: 1382.9600
- fees_paid: 0.0000
- traded_notional: 13829513.6124
- breakeven_cost_bps: 1.2983
- gross_edge_per_trade_bps: 1.3033
- costs_paid: 0.0000
- gross_pnl: 897.7410
- net_pnl: 897.7410

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 91.1718, indicator 557.3617 (clip 20).
Clipped steps over the run: main 12.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3116 / 12.0044 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8181 / 1.9921 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5231 / 2.3511 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.3729 / 12.8037 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.0420 / 81.9640 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 91.1718 / 557.3617 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.7537 / 35.6006 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.8099 / 36.1101 | 7.0000 / 2.0000 | 16.3% / 4.7% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 8 | val_far_below_baseline | soft | 0.5615 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.979 (corr skip/tower=0.281), h1=0.991 (corr skip/tower=0.256), h2=0.956 (corr skip/tower=0.215).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8827, long_above 0.5273, short_below 0.4740, median 0.5007. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +8.98% | +14.53 | +2.05% | 664 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.99% .. +5.17%) | -0.12% | -0.19 | | |

The random null enters at the strategy's rate (0.0757 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
