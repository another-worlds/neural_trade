# Evaluation report - dev split - run `20261208T233800Z-1ba20f8e-cc26be34-compact__f-7__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.3833 | 0.5341 | 0.3248 |
| accuracy | 0.5184 | 0.5239 | 0.5233 |
| balanced accuracy | 0.5224 | 0.5225 | 0.5303 |
| precision (up) | 0.5464 | 0.5417 | 0.5663 |
| recall / sensitivity (up) | 0.4050 | 0.5557 | 0.3539 |
| specificity (down) | 0.6399 | 0.4894 | 0.7067 |
| F1 (up) | 0.4652 | 0.5486 | 0.4356 |
| MCC | 0.0461 | 0.0451 | 0.0646 |
| AUC | 0.5279 | 0.5360 | 0.5364 |
| AUC unmasked (every bar that moved, no deadband) | 0.5274 | 0.5299 | 0.5295 |
| Brier | 0.2503 | 0.2495 | 0.2494 |
| ECE (positive class) | 0.0288 | 0.0223 | 0.0317 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 2084 / 1730 / 3074 / 3062 | 3123 / 2642 / 2532 / 2497 | 2079 / 1592 / 3836 / 3796 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3703 | 0.3697 | 0.6309 |
| Gaussian readout of the raw heads: MCC | 0.0332 | 0.0012 | 0.0244 |
| Gaussian readout of the raw heads: AUC | 0.5227 | 0.4965 | 0.5224 |
| Gaussian readout of the raw heads: Brier | 0.2498 | 0.2514 | 0.2503 |
| Gaussian readout of the raw heads: ECE | 0.0239 | 0.0352 | 0.0227 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.94 | 153.35 | 177.09 |
| RMSE ($), raw heads | 124.83 | 153.06 | 177.39 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.93 | 105.70 | 122.06 |
| MAE ($), raw heads | 85.91 | 106.13 | 121.95 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | 0.0017 | 0.0038 | -0.0034 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0020 | 0.0046 | -0.0039 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0542 | 0.0888 | 0.0848 |
| corr, Spearman, raw heads | 0.0302 | 0.0107 | 0.0532 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -0.88 | -1.81 | 8.53 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.3599 | 0.3582 | 0.6232 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.83 | 79.01 | 91.31 |
| CRPSS vs constant variance | 0.1443 | 0.1354 | 0.1333 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1582 | 0.1552 | 0.1541 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1527 | 0.1489 | 0.1476 |
| NLL | 6.1789 | 6.4057 | 6.5608 |
| PIT KS | 0.0695 | 0.0777 | 0.0793 |
| var / err^2 Spearman | 0.3052 | 0.2884 | 0.2824 |
| coverage of the 90% interval | 0.9053 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 392.92 | 486.19 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0257 | [-0.0093, 0.0632] | NOISE |
| h1 | 0.0342 | [-0.0046, 0.0702] | NOISE |
| h2 | 0.0221 | [-0.0142, 0.0584] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7436 | n/a (beta = 0: served delta is 0) | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.4918 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.2899 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6956 | 0.3701 | 0.4571 | 0.1791 |
| expected if the two signs were independent | 0.5341 | 0.4878 | 0.4559 | 0.1613 |

- P(up) unanimity (all three horizons call the same side): 0.7315

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0461 vs 0.0527 (-0.0066): does not beat, noise (boot z -0.53) | 0.0451 vs 0.0799 (-0.0347): does not beat, noise (boot z -1.61) | 0.0646 vs 0.0776 (-0.0130): does not beat, noise (boot z -0.95) |
| logreg_lags | direction/auc | 0.5279 vs 0.5297 (-0.0018): does not beat, noise (boot z -0.65) | 0.5360 vs 0.5412 (-0.0052): does not beat, noise (boot z -1.18) | 0.5364 vs 0.5441 (-0.0077): does not beat, noise (boot z -1.92) |
| logreg_lags | direction/brier | 0.2503 vs 0.2498 (-0.0005): does not beat, noise (DM z -0.76) | 0.2495 vs 0.2496 (+0.0002): beats, noise (DM z +0.27) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.14) |
| logreg_lags | direction/ece_pos | 0.0288 vs 0.0246 (-0.0042): does not beat, noise (boot z -0.73) | 0.0223 vs 0.0294 (+0.0071): beats, noise (boot z +1.14) | 0.0317 vs 0.0312 (-0.0006): does not beat, noise (boot z -0.13) |
| logreg_lags | direction/acc | 0.5184 vs 0.5148 (+0.0036): beats, noise (DM z +0.54) | 0.5239 vs 0.5245 (-0.0006): does not beat, noise (DM z -0.04) | 0.5233 vs 0.5198 (+0.0035): beats, noise (DM z +0.48) |
| logreg_lags | direction/bal_acc | 0.5224 vs 0.5231 (-0.0007): does not beat, noise (boot z -0.11) | 0.5225 vs 0.5347 (-0.0122): does not beat, noise (boot z -1.15) | 0.5303 vs 0.5314 (-0.0012): does not beat, noise (boot z -0.18) |
| contrarian | direction/mcc | 0.0461 vs 0.0416 (+0.0045): beats, noise (boot z +0.21) | 0.0451 vs 0.0705 (-0.0254): does not beat, noise (boot z -0.92) | 0.0646 vs 0.0775 (-0.0129): does not beat, noise (boot z -0.69) |
| contrarian | direction/auc | 0.5279 vs 0.5233 (+0.0045): beats, noise (boot z +0.43) | 0.5360 vs 0.5366 (-0.0006): does not beat, noise (boot z -0.06) | 0.5364 vs 0.5462 (-0.0098): does not beat, noise (boot z -1.02) |
| contrarian | direction/brier | 0.2503 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.39) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +0.54) | 0.2494 vs 0.2497 (+0.0002): beats, noise (DM z +0.42) |
| contrarian | direction/ece_pos | 0.0288 vs 0.0231 (-0.0057): does not beat, noise (boot z -1.05) | 0.0223 vs 0.0284 (+0.0061): beats, noise (boot z +1.00) | 0.0317 vs 0.0274 (-0.0044): does not beat, noise (boot z -0.58) |
| contrarian | direction/acc | 0.5184 vs 0.5089 (+0.0094): beats, noise (DM z +0.95) | 0.5239 vs 0.5205 (+0.0034): beats, noise (DM z +0.24) | 0.5233 vs 0.5216 (+0.0017): beats, noise (DM z +0.19) |
| contrarian | direction/bal_acc | 0.5224 vs 0.5178 (+0.0046): beats, noise (boot z +0.45) | 0.5225 vs 0.5307 (-0.0082): does not beat, noise (boot z -0.62) | 0.5303 vs 0.5325 (-0.0022): does not beat, noise (boot z -0.27) |
| class_prior | direction/mcc | 0.0461 vs 0.0000 (+0.0461): beats (boot z +2.06) | 0.0451 vs 0.0000 (+0.0451): beats, noise (boot z +1.76) | 0.0646 vs 0.0000 (+0.0646): beats (boot z +3.10) |
| class_prior | direction/auc | 0.5279 vs 0.5000 (+0.0279): beats (boot z +2.01) | 0.5360 vs 0.5000 (+0.0360): beats (boot z +2.39) | 0.5364 vs 0.5000 (+0.0364): beats (boot z +2.53) |
| class_prior | direction/brier | 0.2503 vs 0.2502 (-0.0001): does not beat, noise (DM z -0.12) | 0.2495 vs 0.2503 (+0.0008): beats, noise (DM z +0.86) | 0.2494 vs 0.2503 (+0.0008): beats, noise (DM z +1.05) |
| class_prior | direction/ece_pos | 0.0288 vs 0.0225 (-0.0063): does not beat, noise (boot z -1.51) | 0.0223 vs 0.0268 (+0.0045): beats, noise (boot z +0.72) | 0.0317 vs 0.0260 (-0.0057): does not beat, noise (boot z -1.58) |
| class_prior | direction/acc | 0.5184 vs 0.4828 (+0.0356): beats (DM z +2.44) | 0.5239 vs 0.4793 (+0.0446): beats (DM z +2.28) | 0.5233 vs 0.4802 (+0.0431): beats (DM z +3.08) |
| class_prior | direction/bal_acc | 0.5224 vs 0.5000 (+0.0224): beats (boot z +2.06) | 0.5225 vs 0.5000 (+0.0225): beats, noise (boot z +1.76) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +3.08) |
| zero_delta | delta/rmse | 124.94 vs 124.94 (+0.00, +0.00%): does not beat | 153.35 vs 153.35 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.93 vs 85.93 (+0.00, +0.00%): does not beat | 105.70 vs 105.70 (+0.00, +0.00%): does not beat | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.94 vs 125.18 (+0.24, +0.19%): beats, noise (DM z +1.84) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.93 vs 86.21 (+0.28, +0.32%): beats (DM z +2.56) | 105.70 vs 106.28 (+0.58, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.83 vs 74.59 (+10.76, +14.43%): beats (DM z +26.79) | 79.01 vs 91.38 (+12.38, +13.54%): beats (DM z +22.18) | 91.31 vs 105.35 (+14.04, +13.33%): beats (DM z +19.50) |
| const_var | variance/nll | 6.1789 vs 6.4531 (+0.2742): beats (DM z +9.47) | 6.4057 vs 6.6533 (+0.2477): beats (DM z +7.22) | 6.5608 vs 6.7937 (+0.2329): beats (DM z +5.54) |
| const_var | variance/pit_ks | 0.0695 vs 0.1888 (+0.1193): beats (boot z +18.53) | 0.0777 vs 0.1882 (+0.1105): beats (boot z +14.32) | 0.0793 vs 0.1886 (+0.1093): beats (boot z +12.49) |
| const_var | variance/corr_var_err2_spearman | 0.3052 vs 0.0000 (+0.3052): beats (boot z +12.32) | 0.2884 vs 0.0000 (+0.2884): beats (boot z +10.20) | 0.2824 vs 0.0000 (+0.2824): beats (boot z +9.60) |
| rv_gauss | variance/crps | 63.83 vs 63.20 (-0.63, -0.99%): does not beat, significantly worse (DM z -4.09) | 79.01 vs 77.78 (-1.23, -1.58%): does not beat, significantly worse (DM z -4.81) | 91.31 vs 89.80 (-1.50, -1.68%): does not beat, significantly worse (DM z -4.50) |
| rv_gauss | variance/nll | 6.1789 vs 6.2683 (+0.0894): beats (DM z +2.15) | 6.4057 vs 6.5126 (+0.1069): beats, noise (DM z +1.58) | 6.5608 vs 6.6740 (+0.1132): beats, noise (DM z +1.41) |
| rv_gauss | variance/pit_ks | 0.0695 vs 0.0204 (-0.0491): does not beat, significantly worse (boot z -8.52) | 0.0777 vs 0.0247 (-0.0531): does not beat, significantly worse (boot z -6.73) | 0.0793 vs 0.0225 (-0.0568): does not beat, significantly worse (boot z -6.46) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3052 vs 0.2901 (+0.0151): beats (boot z +2.00) | 0.2884 vs 0.2788 (+0.0096): beats, noise (boot z +0.94) | 0.2824 vs 0.2815 (+0.0009): beats, noise (boot z +0.07) |
| har | variance/crps | 63.83 vs 62.79 (-1.04, -1.66%): does not beat, significantly worse (DM z -7.96) | 79.01 vs 77.21 (-1.80, -2.33%): does not beat, significantly worse (DM z -8.43) | 91.31 vs 89.12 (-2.19, -2.46%): does not beat, significantly worse (DM z -8.00) |
| har | variance/nll | 6.1789 vs 6.1923 (+0.0134): beats, noise (DM z +0.44) | 6.4057 vs 6.4195 (+0.0139): beats, noise (DM z +0.28) | 6.5608 vs 6.5682 (+0.0074): beats, noise (DM z +0.14) |
| har | variance/pit_ks | 0.0695 vs 0.0243 (-0.0452): does not beat, significantly worse (boot z -9.38) | 0.0777 vs 0.0277 (-0.0501): does not beat, significantly worse (boot z -7.00) | 0.0793 vs 0.0251 (-0.0542): does not beat, significantly worse (boot z -7.98) |
| har | variance/corr_var_err2_spearman | 0.3052 vs 0.3103 (-0.0051): does not beat, noise (boot z -0.72) | 0.2884 vs 0.3016 (-0.0132): does not beat, noise (boot z -1.48) | 0.2824 vs 0.3101 (-0.0277): does not beat, significantly worse (boot z -2.41) |

## Backtest (costs included)

- n_trades: 410
- total_return: 0.0764
- sharpe_net: 8.8692
- sharpe_gross: 8.8692
- sortino: 12.1096
- max_drawdown: 0.0324
- hit_rate: 0.6146
- hit_rate_gross: 0.6146
- profit_factor: 1.2185
- avg_hold_bars: 11.5244
- exposure: 0.3182
- turnover: 846.4792
- fees_paid: 0.0000
- traded_notional: 8465529.9961
- breakeven_cost_bps: 1.8042
- gross_edge_per_trade_bps: 1.8225
- costs_paid: 0.0000
- gross_pnl: 763.6801
- net_pnl: 763.6801

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 14.6281, indicator 28.6605 (clip 20).
Clipped steps over the run: main 0.0000, indicator 2.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.7015 / 1.1420 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7590 / 1.8401 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8469 / 3.6585 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.3471 / 10.8234 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 4.7398 / 7.4635 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 5.7890 / 11.0335 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.6281 / 28.6605 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 6.9128 / 12.4213 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.837 (corr skip/tower=0.491), h1=0.890 (corr skip/tower=0.644), h2=0.982 (corr skip/tower=-0.051).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3489, long_above 0.5361, short_below 0.4521, median 0.4970. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +7.64% | +8.87 | +3.24% | 410 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.94% .. +6.33%) | +0.13% | +0.23 | | |

The random null enters at the strategy's rate (0.0405 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 90% on net Sharpe and 98% on gross return.
