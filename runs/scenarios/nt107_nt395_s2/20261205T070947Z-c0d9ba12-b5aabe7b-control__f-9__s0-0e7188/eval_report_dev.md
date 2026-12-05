# Evaluation report - dev split - run `20261205T070947Z-c0d9ba12-b5aabe7b-control__f-9__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.6232 | 0.7165 | 0.5969 |
| accuracy | 0.5364 | 0.5340 | 0.5384 |
| balanced accuracy | 0.5335 | 0.5279 | 0.5365 |
| precision (up) | 0.5387 | 0.5335 | 0.5407 |
| recall / sensitivity (up) | 0.6559 | 0.7437 | 0.6327 |
| specificity (down) | 0.4111 | 0.3122 | 0.4403 |
| F1 (up) | 0.5916 | 0.6213 | 0.5831 |
| MCC | 0.0691 | 0.0620 | 0.0744 |
| AUC | 0.5560 | 0.5571 | 0.5516 |
| AUC unmasked (every bar that moved, no deadband) | 0.5478 | 0.5508 | 0.5475 |
| Brier | 0.2491 | 0.2490 | 0.2485 |
| ECE (positive class) | 0.0282 | 0.0255 | 0.0247 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3887 / 3328 / 2323 / 2039 | 4634 / 4052 / 1839 / 1597 | 4025 / 3419 / 2690 / 2337 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.6734 | 0.6987 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0447 | 0.0640 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5308 | 0.5407 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2498 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0230 | 0.0331 |
| Gaussian readout of the raw heads: calls up | 0.6111 | 0.6734 | 0.6987 |
| Gaussian readout of the raw heads: MCC | 0.0253 | 0.0447 | 0.0640 |
| Gaussian readout of the raw heads: AUC | 0.5195 | 0.5308 | 0.5407 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2504 | 0.2507 |
| Gaussian readout of the raw heads: ECE | 0.0313 | 0.0339 | 0.0397 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.61 | 213.27 | 246.26 |
| RMSE ($), raw heads | 176.78 | 214.96 | 248.68 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.85 | 171.66 |
| MAE ($), raw heads | 123.73 | 150.42 | 174.04 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0011 | 0.0001 |
| skill vs zero, raw heads | -0.0133 | -0.0148 | -0.0196 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0011 | 0.0001 |
| EV, raw heads | -0.0120 | -0.0129 | -0.0139 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0288 | 0.0642 | 0.0754 |
| corr, Spearman, raw heads | 0.0301 | 0.0483 | 0.0652 |
| mean predicted ($), served | 0.00 | 0.45 | 0.07 |
| mean predicted ($), raw heads | 6.34 | 9.53 | 18.71 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.6053 | 0.6672 | 0.6904 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0468 | 0.0036 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 90.56 | 110.04 | 127.19 |
| CRPSS vs constant variance | 0.0196 | 0.0216 | 0.0194 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5089 | 6.7041 | 6.8520 |
| PIT KS | 0.0544 | 0.0571 | 0.0574 |
| var / err^2 Spearman | 0.2992 | 0.2827 | 0.2765 |
| coverage of the 90% interval | 0.9129 | 0.9088 | 0.9119 |
| width of the 90% interval ($) | 563.89 | 688.32 | 799.75 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0685 | [0.0460, 0.0929] | WORKS |
| h1 | 0.0793 | [0.0501, 0.1141] | WORKS |
| h2 | 0.0445 | [0.0149, 0.0755] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.047 / h2 0.004) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7527 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.7841 | 0.0275 | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.5752 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7068 | 0.7935 | 0.7690 | 0.5765 |
| expected if the two signs were independent | 0.5236 | 0.5695 | 0.5348 | 0.3642 |

- P(up) unanimity (all three horizons call the same side): 0.8029

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0691 vs 0.0691 (-0.0000): does not beat, noise (boot z -0.00) | 0.0620 vs 0.0496 (+0.0124): beats, noise (boot z +0.76) | 0.0744 vs 0.0527 (+0.0217): beats, noise (boot z +1.39) |
| logreg_lags | direction/auc | 0.5560 vs 0.5537 (+0.0023): beats, noise (boot z +0.60) | 0.5571 vs 0.5520 (+0.0051): beats, noise (boot z +0.59) | 0.5516 vs 0.5501 (+0.0014): beats, noise (boot z +0.15) |
| logreg_lags | direction/brier | 0.2491 vs 0.2483 (-0.0008): does not beat, significantly worse (DM z -2.40) | 0.2490 vs 0.2481 (-0.0009): does not beat, noise (DM z -1.75) | 0.2485 vs 0.2480 (-0.0006): does not beat, noise (DM z -0.83) |
| logreg_lags | direction/ece_pos | 0.0282 vs 0.0180 (-0.0102): does not beat, significantly worse (boot z -2.16) | 0.0255 vs 0.0061 (-0.0194): does not beat, noise (boot z -1.78) | 0.0247 vs 0.0084 (-0.0163): does not beat, noise (boot z -1.26) |
| logreg_lags | direction/acc | 0.5364 vs 0.5365 (-0.0001): does not beat, noise (DM z -0.02) | 0.5340 vs 0.5285 (+0.0055): beats, noise (DM z +0.77) | 0.5384 vs 0.5279 (+0.0105): beats, noise (DM z +1.16) |
| logreg_lags | direction/bal_acc | 0.5335 vs 0.5332 (+0.0003): beats, noise (boot z +0.08) | 0.5279 vs 0.5214 (+0.0065): beats, noise (boot z +0.90) | 0.5365 vs 0.5230 (+0.0135): beats, noise (boot z +1.78) |
| contrarian | direction/mcc | 0.0691 vs 0.0672 (+0.0019): beats, noise (boot z +0.10) | 0.0620 vs 0.0331 (+0.0289): beats, noise (boot z +1.24) | 0.0744 vs 0.0265 (+0.0479): beats, noise (boot z +1.85) |
| contrarian | direction/auc | 0.5560 vs 0.5432 (+0.0128): beats, noise (boot z +1.26) | 0.5571 vs 0.5351 (+0.0221): beats, noise (boot z +1.79) | 0.5516 vs 0.5352 (+0.0163): beats, noise (boot z +1.25) |
| contrarian | direction/brier | 0.2491 vs 0.2491 (+0.0000): beats, noise (DM z +0.16) | 0.2490 vs 0.2490 (-0.0000): does not beat, noise (DM z -0.02) | 0.2485 vs 0.2489 (+0.0004): beats, noise (DM z +0.64) |
| contrarian | direction/ece_pos | 0.0282 vs 0.0221 (-0.0060): does not beat, noise (boot z -0.71) | 0.0255 vs 0.0030 (-0.0225): does not beat, significantly worse (boot z -2.01) | 0.0247 vs 0.0035 (-0.0212): does not beat, noise (boot z -1.67) |
| contrarian | direction/acc | 0.5364 vs 0.5356 (+0.0008): beats, noise (DM z +0.09) | 0.5340 vs 0.5213 (+0.0127): beats, noise (DM z +1.31) | 0.5384 vs 0.5166 (+0.0219): beats, noise (DM z +1.70) |
| contrarian | direction/bal_acc | 0.5335 vs 0.5321 (+0.0014): beats, noise (boot z +0.16) | 0.5279 vs 0.5144 (+0.0135): beats, noise (boot z +1.32) | 0.5365 vs 0.5114 (+0.0251): beats (boot z +2.10) |
| class_prior | direction/mcc | 0.0691 vs 0.0000 (+0.0691): beats (boot z +4.03) | 0.0620 vs 0.0000 (+0.0620): beats (boot z +2.92) | 0.0744 vs 0.0000 (+0.0744): beats (boot z +3.18) |
| class_prior | direction/auc | 0.5560 vs 0.5000 (+0.0560): beats (boot z +5.20) | 0.5571 vs 0.5000 (+0.0571): beats (boot z +4.13) | 0.5516 vs 0.5000 (+0.0516): beats (boot z +3.48) |
| class_prior | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats (DM z +4.10) | 0.2490 vs 0.2498 (+0.0008): beats (DM z +2.81) | 0.2485 vs 0.2499 (+0.0014): beats (DM z +2.78) |
| class_prior | direction/ece_pos | 0.0282 vs 0.0064 (-0.0217): does not beat, significantly worse (boot z -2.16) | 0.0255 vs 0.0027 (-0.0228): does not beat, noise (boot z -1.93) | 0.0247 vs 0.0020 (-0.0227): does not beat, noise (boot z -1.73) |
| class_prior | direction/acc | 0.5364 vs 0.5119 (+0.0245): beats (DM z +2.05) | 0.5340 vs 0.5140 (+0.0200): beats, noise (DM z +1.64) | 0.5384 vs 0.5101 (+0.0283): beats, noise (DM z +1.69) |
| class_prior | direction/bal_acc | 0.5335 vs 0.5000 (+0.0335): beats (boot z +4.03) | 0.5279 vs 0.5000 (+0.0279): beats (boot z +2.93) | 0.5365 vs 0.5000 (+0.0365): beats (boot z +3.19) |
| zero_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): does not beat | 213.27 vs 213.39 (+0.12, +0.05%): beats, noise (DM z +1.81) | 246.26 vs 246.28 (+0.01, +0.01%): beats (DM z +1.98) |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): does not beat | 148.85 vs 148.95 (+0.09, +0.06%): beats (DM z +2.32) | 171.66 vs 171.67 (+0.01, +0.01%): beats (DM z +3.04) |
| mean_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): beats, noise (DM z +0.09) | 213.27 vs 213.39 (+0.12, +0.06%): beats, noise (DM z +1.56) | 246.26 vs 246.28 (+0.02, +0.01%): beats, noise (DM z +0.37) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.01%): beats, noise (DM z +1.08) | 148.85 vs 148.97 (+0.12, +0.08%): beats (DM z +2.17) | 171.66 vs 171.71 (+0.05, +0.03%): beats, noise (DM z +1.15) |
| const_var | variance/crps | 90.56 vs 92.37 (+1.81, +1.96%): beats (DM z +5.83) | 110.04 vs 112.47 (+2.43, +2.16%): beats (DM z +5.18) | 127.19 vs 129.71 (+2.52, +1.94%): beats (DM z +3.74) |
| const_var | variance/nll | 6.5089 vs 6.5876 (+0.0787): beats (DM z +4.59) | 6.7041 vs 6.7821 (+0.0780): beats (DM z +4.04) | 6.8520 vs 6.9254 (+0.0734): beats (DM z +3.28) |
| const_var | variance/pit_ks | 0.0544 vs 0.0644 (+0.0101): beats, noise (boot z +1.62) | 0.0571 vs 0.0740 (+0.0168): beats (boot z +2.38) | 0.0574 vs 0.0767 (+0.0193): beats (boot z +2.91) |
| const_var | variance/corr_var_err2_spearman | 0.2992 vs 0.0000 (+0.2992): beats (boot z +11.50) | 0.2827 vs 0.0000 (+0.2827): beats (boot z +10.10) | 0.2765 vs 0.0000 (+0.2765): beats (boot z +9.04) |
| rv_gauss | variance/crps | 90.56 vs 89.63 (-0.92, -1.03%): does not beat, significantly worse (DM z -4.86) | 110.04 vs 109.19 (-0.85, -0.78%): does not beat, significantly worse (DM z -3.25) | 127.19 vs 126.11 (-1.08, -0.86%): does not beat, significantly worse (DM z -3.38) |
| rv_gauss | variance/nll | 6.5089 vs 6.5484 (+0.0395): beats, noise (DM z +1.94) | 6.7041 vs 6.7479 (+0.0438): beats, noise (DM z +1.78) | 6.8520 vs 6.8982 (+0.0462): beats, noise (DM z +1.63) |
| rv_gauss | variance/pit_ks | 0.0544 vs 0.0166 (-0.0377): does not beat, significantly worse (boot z -7.42) | 0.0571 vs 0.0223 (-0.0348): does not beat, significantly worse (boot z -7.07) | 0.0574 vs 0.0214 (-0.0360): does not beat, significantly worse (boot z -5.80) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2992 vs 0.2978 (+0.0014): beats, noise (boot z +0.15) | 0.2827 vs 0.2798 (+0.0029): beats, noise (boot z +0.26) | 0.2765 vs 0.2753 (+0.0012): beats, noise (boot z +0.11) |
| har | variance/crps | 90.56 vs 89.55 (-1.00, -1.12%): does not beat, significantly worse (DM z -5.54) | 110.04 vs 109.05 (-0.98, -0.90%): does not beat, significantly worse (DM z -3.67) | 127.19 vs 125.84 (-1.35, -1.07%): does not beat, significantly worse (DM z -3.94) |
| har | variance/nll | 6.5089 vs 6.5174 (+0.0085): beats, noise (DM z +0.58) | 6.7041 vs 6.7066 (+0.0025): beats, noise (DM z +0.15) | 6.8520 vs 6.8489 (-0.0031): does not beat, noise (DM z -0.18) |
| har | variance/pit_ks | 0.0544 vs 0.0192 (-0.0352): does not beat, significantly worse (boot z -7.21) | 0.0571 vs 0.0285 (-0.0286): does not beat, significantly worse (boot z -6.50) | 0.0574 vs 0.0273 (-0.0302): does not beat, significantly worse (boot z -7.20) |
| har | variance/corr_var_err2_spearman | 0.2992 vs 0.3046 (-0.0054): does not beat, noise (boot z -0.64) | 0.2827 vs 0.2852 (-0.0025): does not beat, noise (boot z -0.21) | 0.2765 vs 0.2776 (-0.0011): does not beat, noise (boot z -0.09) |

## Backtest (costs included)

- n_trades: 480
- total_return: 0.0578
- sharpe_net: 5.0140
- sharpe_gross: 5.0140
- sortino: 6.8476
- max_drawdown: 0.0459
- hit_rate: 0.6229
- hit_rate_gross: 0.6229
- profit_factor: 1.1105
- avg_hold_bars: 9.0396
- exposure: 0.2922
- turnover: 1008.6501
- fees_paid: 0.0000
- traded_notional: 10085784.1291
- breakeven_cost_bps: 1.1453
- gross_edge_per_trade_bps: 1.2135
- costs_paid: 0.0000
- gross_pnl: 577.5573
- net_pnl: 577.5573

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 102.4203, indicator 150.2117 (clip 20).
Clipped steps over the run: main 11.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8449 / 5.7273 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7484 / 3.3072 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3061 / 4.4200 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.3791 / 18.6981 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.1691 / 64.6206 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 29.8410 / 55.2145 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 102.4203 / 150.2117 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 22.8752 / 26.7761 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3331.0000 / 3613.0000 / 3857.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 50.7076 / 86.3204 | 4.0000 / 6.0000 | 9.3% / 14.0% | 0.0000 | 3321.0000 / 3609.0000 / 3813.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.840 (corr skip/tower=0.247), h1=0.573 (corr skip/tower=0.206), h2=0.584 (corr skip/tower=0.095).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7415, long_above 0.5213, short_below 0.4898, median 0.5018. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.78% | +5.01 | +4.59% | 480 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.28% .. +8.82%) | +0.23% | +0.24 | | |

The random null enters at the strategy's rate (0.0457 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 84% on net Sharpe and 87% on gross return.
