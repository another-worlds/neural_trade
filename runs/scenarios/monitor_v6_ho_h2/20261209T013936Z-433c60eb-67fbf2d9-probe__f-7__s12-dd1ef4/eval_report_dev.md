# Evaluation report - dev split - run `20261209T013936Z-433c60eb-67fbf2d9-probe__f-7__s12-dd1ef4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9849 | 10764 | 11330 |
| n_eff of the scored moves (n scored // bars ahead) | 984 | 717 | 566 |
| true up-rate | 0.5129 | 0.5138 | 0.5149 |
| calls up (predicted up-rate) | 0.2924 | 0.5498 | 0.2273 |
| accuracy | 0.5171 | 0.5163 | 0.5164 |
| balanced accuracy | 0.5225 | 0.5149 | 0.5246 |
| precision (up) | 0.5514 | 0.5274 | 0.5689 |
| recall / sensitivity (up) | 0.3143 | 0.5643 | 0.2511 |
| specificity (down) | 0.7307 | 0.4655 | 0.7980 |
| F1 (up) | 0.4004 | 0.5452 | 0.3484 |
| MCC | 0.0494 | 0.0299 | 0.0586 |
| AUC | 0.5162 | 0.5289 | 0.5190 |
| AUC unmasked (every bar that moved, no deadband) | 0.5125 | 0.5236 | 0.5126 |
| Brier | 0.2495 | 0.2492 | 0.2498 |
| ECE (positive class) | 0.0198 | 0.0109 | 0.0255 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0129 | 0.0138 | 0.0149 |
| TP / FP / TN / FN | 1588 / 1292 / 3505 / 3464 | 3121 / 2797 / 2436 / 2410 | 1465 / 1110 / 4386 / 4369 |
| Gaussian readout: calls up | 0.3599 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0150 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4849 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2501 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0135 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3599 | 0.3120 | 0.3125 |
| Gaussian readout of the raw heads: MCC | -0.0150 | -0.0351 | -0.0413 |
| Gaussian readout of the raw heads: AUC | 0.4849 | 0.4754 | 0.4671 |
| Gaussian readout of the raw heads: Brier | 0.2569 | 0.2669 | 0.2687 |
| Gaussian readout of the raw heads: ECE | 0.0687 | 0.1067 | 0.1113 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 126.32 | 154.46 | 176.93 |
| RMSE ($), raw heads | 127.86 | 159.40 | 184.55 |
| RMSE ($), zero prediction | 126.33 | 154.46 | 176.93 |
| MAE ($), served | 88.27 | 108.76 | 125.56 |
| MAE ($), raw heads | 90.26 | 114.20 | 133.91 |
| MAE ($), zero prediction | 88.25 | 108.76 | 125.56 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0244 | -0.0650 | -0.0880 |
| EV, served | 0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0213 | -0.0514 | -0.0711 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0225 | -0.0198 | -0.0094 |
| corr, Spearman, raw heads | -0.0276 | -0.0444 | -0.0485 |
| mean predicted ($), served | -0.15 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -5.23 | -15.19 | -19.30 |
| mean realised ($) | 2.05 | 3.07 | 4.12 |
| share predicted up, raw heads | 0.3767 | 0.3235 | 0.3163 |
| share realised up | 0.5146 | 0.5140 | 0.5195 |
| shrink beta (served = beta x raw, fit on cal) | 0.0287 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 65.23 | 80.26 | 93.06 |
| CRPSS vs constant variance | 0.1210 | 0.1186 | 0.1112 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1306 | 0.1281 | 0.1264 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1266 | 0.1230 | 0.1210 |
| NLL | 6.1776 | 6.3824 | 6.5362 |
| PIT KS | 0.0538 | 0.0553 | 0.0652 |
| var / err^2 Spearman | 0.2987 | 0.2997 | 0.2727 |
| coverage of the 90% interval | 0.9044 | 0.9032 | 0.9040 |
| width of the 90% interval ($) | 399.35 | 495.68 | 575.89 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0003 | [-0.0328, 0.0330] | NOISE |
| h1 | 0.0452 | [0.0151, 0.0767] | WORKS |
| h2 | -0.0143 | [-0.0485, 0.0265] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.029 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7614 | n/a (beta = 0: served delta is 0) | 0.5977 |
| abs(d h1) <= abs(d h2) | 0.6946 | n/a (beta = 0: served delta is 0) | 0.5759 |
| full chain h0 <= h1 <= h2 | 0.5122 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6576 | 0.6149 | 0.7182 | 0.4011 |
| expected if the two signs were independent | 0.5562 | 0.4782 | 0.6009 | 0.2744 |

- P(up) unanimity (all three horizons call the same side): 0.6005

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0494 vs 0.0608 (-0.0114): does not beat, noise (boot z -0.64) | 0.0299 vs 0.0584 (-0.0285): does not beat, noise (boot z -1.84) | 0.0586 vs 0.0714 (-0.0128): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/auc | 0.5162 vs 0.5365 (-0.0203): does not beat, significantly worse (boot z -2.45) | 0.5289 vs 0.5439 (-0.0150): does not beat, significantly worse (boot z -2.18) | 0.5190 vs 0.5440 (-0.0251): does not beat, significantly worse (boot z -2.39) |
| logreg_lags | direction/brier | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.48) | 0.2492 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.22) | 0.2498 vs 0.2492 (-0.0006): does not beat, noise (DM z -1.71) |
| logreg_lags | direction/ece_pos | 0.0198 vs 0.0162 (-0.0036): does not beat, noise (boot z -0.43) | 0.0109 vs 0.0166 (+0.0058): beats, noise (boot z +0.57) | 0.0255 vs 0.0206 (-0.0049): does not beat, noise (boot z -0.63) |
| logreg_lags | direction/acc | 0.5171 vs 0.5257 (-0.0086): does not beat, noise (DM z -1.06) | 0.5163 vs 0.5269 (-0.0107): does not beat, noise (DM z -1.23) | 0.5164 vs 0.5260 (-0.0096): does not beat, noise (DM z -1.21) |
| logreg_lags | direction/bal_acc | 0.5225 vs 0.5293 (-0.0068): does not beat, noise (boot z -0.82) | 0.5149 vs 0.5289 (-0.0140): does not beat, noise (boot z -1.83) | 0.5246 vs 0.5324 (-0.0078): does not beat, noise (boot z -0.98) |
| contrarian | direction/mcc | 0.0494 vs 0.0329 (+0.0165): beats, noise (boot z +0.68) | 0.0299 vs 0.0507 (-0.0208): does not beat, noise (boot z -1.15) | 0.0586 vs 0.0686 (-0.0099): does not beat, noise (boot z -0.45) |
| contrarian | direction/auc | 0.5162 vs 0.5262 (-0.0100): does not beat, noise (boot z -0.86) | 0.5289 vs 0.5414 (-0.0125): does not beat, noise (boot z -1.30) | 0.5190 vs 0.5509 (-0.0320): does not beat, significantly worse (boot z -2.60) |
| contrarian | direction/brier | 0.2495 vs 0.2497 (+0.0002): beats, noise (DM z +0.36) | 0.2492 vs 0.2492 (-0.0000): does not beat, noise (DM z -0.00) | 0.2498 vs 0.2492 (-0.0006): does not beat, noise (DM z -1.18) |
| contrarian | direction/ece_pos | 0.0198 vs 0.0126 (-0.0072): does not beat, noise (boot z -1.09) | 0.0109 vs 0.0156 (+0.0047): beats, noise (boot z +0.53) | 0.0255 vs 0.0236 (-0.0018): does not beat, noise (boot z -0.15) |
| contrarian | direction/acc | 0.5171 vs 0.5168 (+0.0003): beats, noise (DM z +0.02) | 0.5163 vs 0.5247 (-0.0085): does not beat, noise (DM z -0.96) | 0.5164 vs 0.5309 (-0.0145): does not beat, noise (DM z -1.20) |
| contrarian | direction/bal_acc | 0.5225 vs 0.5165 (+0.0060): beats, noise (boot z +0.52) | 0.5149 vs 0.5253 (-0.0104): does not beat, noise (boot z -1.16) | 0.5246 vs 0.5337 (-0.0091): does not beat, noise (boot z -0.88) |
| class_prior | direction/mcc | 0.0494 vs 0.0000 (+0.0494): beats (boot z +2.26) | 0.0299 vs 0.0000 (+0.0299): beats, noise (boot z +1.23) | 0.0586 vs 0.0000 (+0.0586): beats (boot z +2.71) |
| class_prior | direction/auc | 0.5162 vs 0.5000 (+0.0162): beats, noise (boot z +1.24) | 0.5289 vs 0.5000 (+0.0289): beats (boot z +1.96) | 0.5190 vs 0.5000 (+0.0190): beats, noise (boot z +1.30) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.89) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.22) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.43) |
| class_prior | direction/ece_pos | 0.0198 vs 0.0124 (-0.0074): does not beat, significantly worse (boot z -1.98) | 0.0109 vs 0.0138 (+0.0029): beats, noise (boot z +0.42) | 0.0255 vs 0.0160 (-0.0095): does not beat, significantly worse (boot z -2.71) |
| class_prior | direction/acc | 0.5171 vs 0.5129 (+0.0042): beats, noise (DM z +0.19) | 0.5163 vs 0.5138 (+0.0024): beats, noise (DM z +0.14) | 0.5164 vs 0.4851 (+0.0313): beats (DM z +2.78) |
| class_prior | direction/bal_acc | 0.5225 vs 0.5000 (+0.0225): beats (boot z +2.26) | 0.5149 vs 0.5000 (+0.0149): beats, noise (boot z +1.23) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.71) |
| zero_delta | delta/rmse | 126.32 vs 126.33 (+0.01, +0.01%): beats, noise (DM z +0.68) | 154.46 vs 154.46 (+0.00, +0.00%): does not beat | 176.93 vs 176.93 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 88.27 vs 88.25 (-0.01, -0.01%): does not beat, noise (DM z -1.22) | 108.76 vs 108.76 (+0.00, +0.00%): does not beat | 125.56 vs 125.56 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 126.32 vs 126.36 (+0.04, +0.03%): beats, noise (DM z +1.27) | 154.46 vs 154.52 (+0.06, +0.04%): beats, noise (DM z +0.96) | 176.93 vs 177.02 (+0.09, +0.05%): beats, noise (DM z +0.98) |
| mean_delta | delta/mae | 88.27 vs 88.31 (+0.04, +0.05%): beats, noise (DM z +1.55) | 108.76 vs 108.84 (+0.08, +0.08%): beats, noise (DM z +1.59) | 125.56 vs 125.70 (+0.14, +0.11%): beats, noise (DM z +1.80) |
| const_var | variance/crps | 65.23 vs 74.21 (+8.98, +12.10%): beats (DM z +22.64) | 80.26 vs 91.06 (+10.80, +11.86%): beats (DM z +19.05) | 93.06 vs 104.70 (+11.64, +11.12%): beats (DM z +16.81) |
| const_var | variance/nll | 6.1776 vs 6.4283 (+0.2507): beats (DM z +11.95) | 6.3824 vs 6.6304 (+0.2479): beats (DM z +10.98) | 6.5362 vs 6.7702 (+0.2340): beats (DM z +10.08) |
| const_var | variance/pit_ks | 0.0538 vs 0.1593 (+0.1054): beats (boot z +20.59) | 0.0553 vs 0.1589 (+0.1036): beats (boot z +20.73) | 0.0652 vs 0.1597 (+0.0945): beats (boot z +15.23) |
| const_var | variance/corr_var_err2_spearman | 0.2987 vs 0.0000 (+0.2987): beats (boot z +11.46) | 0.2997 vs 0.0000 (+0.2997): beats (boot z +10.92) | 0.2727 vs 0.0000 (+0.2727): beats (boot z +9.43) |
| rv_gauss | variance/crps | 65.23 vs 64.81 (-0.41, -0.63%): does not beat, significantly worse (DM z -3.22) | 80.26 vs 79.86 (-0.40, -0.50%): does not beat, significantly worse (DM z -2.12) | 93.06 vs 92.03 (-1.02, -1.11%): does not beat, significantly worse (DM z -3.57) |
| rv_gauss | variance/nll | 6.1776 vs 6.2481 (+0.0705): beats (DM z +2.30) | 6.3824 vs 6.4620 (+0.0795): beats (DM z +1.98) | 6.5362 vs 6.6016 (+0.0654): beats, noise (DM z +1.49) |
| rv_gauss | variance/pit_ks | 0.0538 vs 0.0220 (-0.0318): does not beat, significantly worse (boot z -5.56) | 0.0553 vs 0.0215 (-0.0338): does not beat, significantly worse (boot z -4.88) | 0.0652 vs 0.0216 (-0.0435): does not beat, significantly worse (boot z -4.74) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2987 vs 0.3004 (-0.0017): does not beat, noise (boot z -0.24) | 0.2997 vs 0.2895 (+0.0102): beats, noise (boot z +1.31) | 0.2727 vs 0.2808 (-0.0081): does not beat, noise (boot z -0.74) |
| har | variance/crps | 65.23 vs 64.51 (-0.71, -1.10%): does not beat, significantly worse (DM z -5.36) | 80.26 vs 79.39 (-0.87, -1.10%): does not beat, significantly worse (DM z -4.80) | 93.06 vs 91.46 (-1.60, -1.75%): does not beat, significantly worse (DM z -5.49) |
| har | variance/nll | 6.1776 vs 6.1791 (+0.0015): beats, noise (DM z +0.12) | 6.3824 vs 6.3808 (-0.0016): does not beat, noise (DM z -0.10) | 6.5362 vs 6.5175 (-0.0187): does not beat, noise (DM z -1.05) |
| har | variance/pit_ks | 0.0538 vs 0.0206 (-0.0332): does not beat, significantly worse (boot z -7.42) | 0.0553 vs 0.0232 (-0.0321): does not beat, significantly worse (boot z -5.66) | 0.0652 vs 0.0228 (-0.0424): does not beat, significantly worse (boot z -5.13) |
| har | variance/corr_var_err2_spearman | 0.2987 vs 0.3115 (-0.0128): does not beat, noise (boot z -1.58) | 0.2997 vs 0.3081 (-0.0084): does not beat, noise (boot z -0.98) | 0.2727 vs 0.3029 (-0.0302): does not beat, significantly worse (boot z -2.24) |

## Backtest (costs included)

- n_trades: 575
- total_return: -0.0026
- sharpe_net: -0.1519
- sharpe_gross: -0.1519
- sortino: -0.2073
- max_drawdown: 0.0428
- hit_rate: 0.5826
- hit_rate_gross: 0.5826
- profit_factor: 0.9939
- avg_hold_bars: 10.4417
- exposure: 0.4043
- turnover: 1138.5244
- fees_paid: 0.0000
- traded_notional: 11386009.0104
- breakeven_cost_bps: -0.0451
- gross_edge_per_trade_bps: -0.0255
- costs_paid: 0.0000
- gross_pnl: -25.6848
- net_pnl: -25.6848

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 75.5854, indicator 113.2670 (clip 20).
Clipped steps over the run: main 8.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 75.5854 / 14.9633 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 4008.0000 / 4197.0000 / 4308.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.0340 / 11.0470 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3998.0000 / 4215.0000 / 4317.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.7413 / 17.3471 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3961.0000 / 4184.0000 / 4302.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.7454 / 6.6489 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4702.0000 / 4989.0000 / 5143.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.2386 / 12.4597 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3993.0000 / 4181.0000 / 4287.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.5717 / 23.0800 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3992.0000 / 4200.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.8864 / 47.5287 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4122.0000 / 4368.0000 / 4468.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.4574 / 62.2551 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3984.0000 / 4161.0000 / 4314.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 50.1743 / 113.2670 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 4030.0000 / 4214.0000 / 4312.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.480 (corr skip/tower=0.203), h1=0.730 (corr skip/tower=0.300), h2=0.575 (corr skip/tower=0.160).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-15T12:08:00 .. 2026-04-25T19:38:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3136, long_above 0.5235, short_below 0.4755, median 0.4933. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.26% | -0.15 | +4.28% | 575 |
| buy and hold | +4.15% | +3.83 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.98% .. +7.19%) | +0.40% | +0.58 | | |

The random null enters at the strategy's rate (0.0650 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 45% of its seeds on net return, 47% on net Sharpe and 45% on gross return.
