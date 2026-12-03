# Evaluation report - dev split - run `20261203T161318Z-31e4106a-7a34af50-noprobe__f-4__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.6842 | 0.6624 | 0.6139 |
| accuracy | 0.5294 | 0.5270 | 0.5260 |
| balanced accuracy | 0.5238 | 0.5228 | 0.5232 |
| precision (up) | 0.5327 | 0.5302 | 0.5312 |
| recall / sensitivity (up) | 0.7073 | 0.6845 | 0.6365 |
| specificity (down) | 0.3404 | 0.3610 | 0.4099 |
| F1 (up) | 0.6077 | 0.5975 | 0.5791 |
| MCC | 0.0513 | 0.0481 | 0.0476 |
| AUC | 0.5430 | 0.5355 | 0.5324 |
| AUC unmasked (every bar that moved, no deadband) | 0.5286 | 0.5298 | 0.5254 |
| Brier | 0.2492 | 0.2493 | 0.2493 |
| ECE (positive class) | 0.0201 | 0.0148 | 0.0150 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 3521 / 3089 / 1594 / 1457 | 3717 / 3294 / 1861 / 1713 | 3647 / 3219 / 2236 / 2083 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.6900 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0441 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5307 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2498 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0231 |
| Gaussian readout of the raw heads: calls up | 0.7490 | 0.6090 | 0.6900 |
| Gaussian readout of the raw heads: MCC | 0.0289 | 0.0396 | 0.0441 |
| Gaussian readout of the raw heads: AUC | 0.5318 | 0.5329 | 0.5307 |
| Gaussian readout of the raw heads: Brier | 0.2492 | 0.2498 | 0.2500 |
| Gaussian readout of the raw heads: ECE | 0.0164 | 0.0215 | 0.0229 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.89 | 121.41 | 139.57 |
| RMSE ($), raw heads | 100.19 | 121.91 | 140.12 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.09 | 84.32 | 97.53 |
| MAE ($), raw heads | 69.35 | 84.78 | 98.29 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0006 |
| skill vs zero, raw heads | -0.0059 | -0.0082 | -0.0073 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0004 |
| EV, raw heads | -0.0056 | -0.0093 | -0.0081 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0312 | 0.0289 | 0.0383 |
| corr, Spearman, raw heads | 0.0306 | 0.0330 | 0.0391 |
| mean predicted ($), served | 0.00 | 0.00 | 0.39 |
| mean predicted ($), raw heads | 6.12 | 5.60 | 9.61 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.7693 | 0.6244 | 0.7122 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0408 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.33 | 62.17 | 72.07 |
| CRPSS vs constant variance | 0.0280 | 0.0305 | 0.0251 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0457 | 0.0432 | 0.0418 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0408 | 0.0384 | 0.0373 |
| NLL | 5.9490 | 6.1447 | 6.2949 |
| PIT KS | 0.0780 | 0.0724 | 0.0795 |
| var / err^2 Spearman | 0.3246 | 0.3340 | 0.3377 |
| coverage of the 90% interval | 0.9106 | 0.9110 | 0.9135 |
| width of the 90% interval ($) | 312.56 | 389.87 | 453.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0395 | [0.0034, 0.0787] | WORKS |
| h1 | 0.0218 | [-0.0160, 0.0617] | NOISE |
| h2 | 0.0142 | [-0.0258, 0.0570] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.041) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6888 | n/a (beta = 0: served delta is 0) | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.6970 | n/a (beta = 0: served delta is 0) | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.4279 | n/a (beta = 0: served delta is 0) | 0.3065 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7230 | 0.6724 | 0.6899 | 0.4955 |
| expected if the two signs were independent | 0.6133 | 0.5477 | 0.5581 | 0.3734 |

- P(up) unanimity (all three horizons call the same side): 0.8778

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0513 vs 0.0700 (-0.0188): does not beat, significantly worse (boot z -1.96) | 0.0481 vs 0.0515 (-0.0034): does not beat, noise (boot z -0.45) | 0.0476 vs 0.0546 (-0.0070): does not beat, noise (boot z -0.86) |
| logreg_lags | direction/auc | 0.5430 vs 0.5389 (+0.0041): beats, noise (boot z +1.61) | 0.5355 vs 0.5280 (+0.0076): beats, noise (boot z +1.84) | 0.5324 vs 0.5276 (+0.0048): beats, noise (boot z +1.18) |
| logreg_lags | direction/brier | 0.2492 vs 0.2489 (-0.0003): does not beat, noise (DM z -0.62) | 0.2493 vs 0.2497 (+0.0004): beats, noise (DM z +0.70) | 0.2493 vs 0.2497 (+0.0003): beats, noise (DM z +0.52) |
| logreg_lags | direction/ece_pos | 0.0201 vs 0.0138 (-0.0063): does not beat, noise (boot z -1.18) | 0.0148 vs 0.0075 (-0.0073): does not beat, noise (boot z -0.91) | 0.0150 vs 0.0078 (-0.0073): does not beat, noise (boot z -1.02) |
| logreg_lags | direction/acc | 0.5294 vs 0.5375 (-0.0081): does not beat, noise (DM z -1.70) | 0.5270 vs 0.5282 (-0.0012): does not beat, noise (DM z -0.32) | 0.5260 vs 0.5294 (-0.0034): does not beat, noise (DM z -0.84) |
| logreg_lags | direction/bal_acc | 0.5238 vs 0.5342 (-0.0103): does not beat, significantly worse (boot z -2.21) | 0.5228 vs 0.5249 (-0.0022): does not beat, noise (boot z -0.60) | 0.5232 vs 0.5266 (-0.0034): does not beat, noise (boot z -0.86) |
| contrarian | direction/mcc | 0.0513 vs 0.0568 (-0.0055): does not beat, noise (boot z -0.29) | 0.0481 vs 0.0464 (+0.0017): beats, noise (boot z +0.10) | 0.0476 vs 0.0526 (-0.0050): does not beat, noise (boot z -0.38) |
| contrarian | direction/auc | 0.5430 vs 0.5367 (+0.0063): beats, noise (boot z +0.64) | 0.5355 vs 0.5220 (+0.0135): beats, noise (boot z +1.47) | 0.5324 vs 0.5292 (+0.0032): beats, noise (boot z +0.47) |
| contrarian | direction/brier | 0.2492 vs 0.2490 (-0.0002): does not beat, noise (DM z -0.42) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.50) | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.33) |
| contrarian | direction/ece_pos | 0.0201 vs 0.0128 (-0.0073): does not beat, noise (boot z -0.95) | 0.0148 vs 0.0077 (-0.0071): does not beat, noise (boot z -0.95) | 0.0150 vs 0.0071 (-0.0079): does not beat, noise (boot z -1.08) |
| contrarian | direction/acc | 0.5294 vs 0.5315 (-0.0021): does not beat, noise (DM z -0.26) | 0.5270 vs 0.5261 (+0.0009): beats, noise (DM z +0.11) | 0.5260 vs 0.5286 (-0.0026): does not beat, noise (DM z -0.40) |
| contrarian | direction/bal_acc | 0.5238 vs 0.5273 (-0.0034): does not beat, noise (boot z -0.39) | 0.5228 vs 0.5220 (+0.0008): beats, noise (boot z +0.10) | 0.5232 vs 0.5255 (-0.0023): does not beat, noise (boot z -0.35) |
| class_prior | direction/mcc | 0.0513 vs 0.0000 (+0.0513): beats (boot z +2.19) | 0.0481 vs 0.0000 (+0.0481): beats, noise (boot z +1.78) | 0.0476 vs 0.0000 (+0.0476): beats, noise (boot z +1.58) |
| class_prior | direction/auc | 0.5430 vs 0.5000 (+0.0430): beats (boot z +2.89) | 0.5355 vs 0.5000 (+0.0355): beats (boot z +2.06) | 0.5324 vs 0.5000 (+0.0324): beats, noise (boot z +1.74) |
| class_prior | direction/brier | 0.2492 vs 0.2498 (+0.0006): beats (DM z +2.06) | 0.2493 vs 0.2498 (+0.0005): beats, noise (DM z +1.17) | 0.2493 vs 0.2499 (+0.0005): beats, noise (DM z +1.06) |
| class_prior | direction/ece_pos | 0.0201 vs 0.0072 (-0.0129): does not beat, noise (boot z -1.32) | 0.0148 vs 0.0033 (-0.0115): does not beat, noise (boot z -1.14) | 0.0150 vs 0.0033 (-0.0117): does not beat, noise (boot z -1.09) |
| class_prior | direction/acc | 0.5294 vs 0.5153 (+0.0142): beats, noise (DM z +1.07) | 0.5270 vs 0.5130 (+0.0140): beats, noise (DM z +0.87) | 0.5260 vs 0.5123 (+0.0137): beats, noise (DM z +0.73) |
| class_prior | direction/bal_acc | 0.5238 vs 0.5000 (+0.0238): beats (boot z +2.21) | 0.5228 vs 0.5000 (+0.0228): beats, noise (boot z +1.79) | 0.5232 vs 0.5000 (+0.0232): beats, noise (boot z +1.59) |
| zero_delta | delta/rmse | 99.89 vs 99.89 (+0.00, +0.00%): does not beat | 121.41 vs 121.41 (+0.00, +0.00%): does not beat | 139.57 vs 139.61 (+0.04, +0.03%): beats, noise (DM z +1.76) |
| zero_delta | delta/mae | 69.09 vs 69.09 (+0.00, +0.00%): does not beat | 84.32 vs 84.32 (+0.00, +0.00%): does not beat | 97.53 vs 97.56 (+0.03, +0.03%): beats, noise (DM z +1.63) |
| mean_delta | delta/rmse | 99.89 vs 99.88 (-0.01, -0.01%): does not beat, noise (DM z -1.12) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -1.12) | 139.57 vs 139.58 (+0.01, +0.01%): beats, noise (DM z +0.38) |
| mean_delta | delta/mae | 69.09 vs 69.09 (-0.00, -0.01%): does not beat, noise (DM z -0.60) | 84.32 vs 84.31 (-0.01, -0.01%): does not beat, noise (DM z -0.47) | 97.53 vs 97.55 (+0.02, +0.02%): beats, noise (DM z +0.67) |
| const_var | variance/crps | 51.33 vs 52.80 (+1.48, +2.80%): beats (DM z +8.65) | 62.17 vs 64.13 (+1.96, +3.05%): beats (DM z +8.14) | 72.07 vs 73.92 (+1.85, +2.51%): beats (DM z +6.63) |
| const_var | variance/nll | 5.9490 vs 6.0313 (+0.0822): beats (DM z +4.99) | 6.1447 vs 6.2260 (+0.0813): beats (DM z +3.41) | 6.2949 vs 6.3652 (+0.0703): beats (DM z +3.38) |
| const_var | variance/pit_ks | 0.0780 vs 0.0900 (+0.0120): beats (boot z +2.10) | 0.0724 vs 0.0892 (+0.0168): beats (boot z +2.54) | 0.0795 vs 0.0876 (+0.0082): beats, noise (boot z +1.67) |
| const_var | variance/corr_var_err2_spearman | 0.3246 vs 0.0000 (+0.3246): beats (boot z +13.00) | 0.3340 vs 0.0000 (+0.3340): beats (boot z +12.61) | 0.3377 vs 0.0000 (+0.3377): beats (boot z +11.71) |
| rv_gauss | variance/crps | 51.33 vs 50.65 (-0.67, -1.33%): does not beat, significantly worse (DM z -4.91) | 62.17 vs 61.67 (-0.50, -0.82%): does not beat, significantly worse (DM z -2.75) | 72.07 vs 71.17 (-0.91, -1.27%): does not beat, significantly worse (DM z -3.66) |
| rv_gauss | variance/nll | 5.9490 vs 6.0224 (+0.0733): beats, noise (DM z +1.86) | 6.1447 vs 6.2138 (+0.0691): beats, noise (DM z +1.87) | 6.2949 vs 6.3456 (+0.0508): beats, noise (DM z +1.20) |
| rv_gauss | variance/pit_ks | 0.0780 vs 0.0259 (-0.0521): does not beat, significantly worse (boot z -7.10) | 0.0724 vs 0.0255 (-0.0469): does not beat, significantly worse (boot z -6.49) | 0.0795 vs 0.0255 (-0.0540): does not beat, significantly worse (boot z -6.83) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3246 vs 0.3223 (+0.0023): beats, noise (boot z +0.31) | 0.3340 vs 0.3282 (+0.0057): beats, noise (boot z +0.72) | 0.3377 vs 0.3329 (+0.0049): beats, noise (boot z +0.53) |
| har | variance/crps | 51.33 vs 50.39 (-0.93, -1.85%): does not beat, significantly worse (DM z -7.42) | 62.17 vs 61.36 (-0.81, -1.32%): does not beat, significantly worse (DM z -5.04) | 72.07 vs 70.84 (-1.23, -1.74%): does not beat, significantly worse (DM z -5.95) |
| har | variance/nll | 5.9490 vs 5.9605 (+0.0115): beats, noise (DM z +0.51) | 6.1447 vs 6.1575 (+0.0128): beats, noise (DM z +0.68) | 6.2949 vs 6.2965 (+0.0016): beats, noise (DM z +0.07) |
| har | variance/pit_ks | 0.0780 vs 0.0255 (-0.0525): does not beat, significantly worse (boot z -12.83) | 0.0724 vs 0.0283 (-0.0441): does not beat, significantly worse (boot z -13.74) | 0.0795 vs 0.0302 (-0.0492): does not beat, significantly worse (boot z -13.73) |
| har | variance/corr_var_err2_spearman | 0.3246 vs 0.3348 (-0.0102): does not beat, noise (boot z -1.48) | 0.3340 vs 0.3364 (-0.0024): does not beat, noise (boot z -0.30) | 0.3377 vs 0.3385 (-0.0008): does not beat, noise (boot z -0.08) |

## Backtest (costs included)

- n_trades: 398
- total_return: 0.0570
- sharpe_net: 7.3984
- sharpe_gross: 7.3984
- sortino: 10.2276
- max_drawdown: 0.0292
- hit_rate: 0.5754
- hit_rate_gross: 0.5754
- profit_factor: 1.1823
- avg_hold_bars: 11.6935
- exposure: 0.3134
- turnover: 802.2069
- fees_paid: 0.0000
- traded_notional: 8022460.0709
- breakeven_cost_bps: 1.4219
- gross_edge_per_trade_bps: 1.4174
- costs_paid: 0.0000
- gross_pnl: 570.3761
- net_pnl: 570.3761

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 39.4653, indicator 149.4467 (clip 20).
Clipped steps over the run: main 4.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.7528 / 8.9660 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1867 / 3.6560 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.5028 / 11.2669 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.3140 / 15.5397 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 8.1004 / 21.2183 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.4959 / 29.0969 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.1858 / 73.4874 | 0.0000 / 5.0000 | 0.0% / 11.6% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 39.4653 / 149.4467 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.966 (corr skip/tower=0.150), h1=0.933 (corr skip/tower=0.092), h2=0.968 (corr skip/tower=-0.171).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9683, long_above 0.5201, short_below 0.4886, median 0.5048. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.70% | +7.40 | +2.92% | 398 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.71% .. +3.77%) | -0.47% | -0.74 | | |

The random null enters at the strategy's rate (0.0390 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 97% on net Sharpe and 99% on gross return.
