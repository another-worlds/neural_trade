# Evaluation report - dev split - run `20261208T172902Z-e316be94-0e608b58-probe__f-4__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.6747 | 0.6721 | 0.6623 |
| accuracy | 0.5276 | 0.5197 | 0.5247 |
| balanced accuracy | 0.5223 | 0.5152 | 0.5207 |
| precision (up) | 0.5318 | 0.5243 | 0.5279 |
| recall / sensitivity (up) | 0.6963 | 0.6869 | 0.6825 |
| specificity (down) | 0.3483 | 0.3435 | 0.3589 |
| F1 (up) | 0.6030 | 0.5947 | 0.5954 |
| MCC | 0.0475 | 0.0324 | 0.0438 |
| AUC | 0.5418 | 0.5376 | 0.5314 |
| AUC unmasked (every bar that moved, no deadband) | 0.5295 | 0.5312 | 0.5250 |
| Brier | 0.2492 | 0.2493 | 0.2494 |
| ECE (positive class) | 0.0179 | 0.0078 | 0.0134 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 3466 / 3052 / 1631 / 1512 | 3730 / 3384 / 1771 / 1700 | 3911 / 3497 / 1958 / 1819 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4461 | 0.4851 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0139 | 0.0155 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5076 | 0.5111 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0129 | 0.0122 |
| Gaussian readout of the raw heads: calls up | 0.4752 | 0.4461 | 0.4851 |
| Gaussian readout of the raw heads: MCC | 0.0163 | 0.0139 | 0.0155 |
| Gaussian readout of the raw heads: AUC | 0.5131 | 0.5076 | 0.5111 |
| Gaussian readout of the raw heads: Brier | 0.2520 | 0.2540 | 0.2556 |
| Gaussian readout of the raw heads: ECE | 0.0328 | 0.0442 | 0.0576 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.89 | 121.41 | 139.63 |
| RMSE ($), raw heads | 100.83 | 123.07 | 142.66 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.09 | 84.32 | 97.59 |
| MAE ($), raw heads | 69.82 | 85.77 | 100.03 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0003 |
| skill vs zero, raw heads | -0.0188 | -0.0276 | -0.0442 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0004 |
| EV, raw heads | -0.0189 | -0.0285 | -0.0452 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0006 | -0.0032 | 0.0010 |
| corr, Spearman, raw heads | 0.0096 | 0.0031 | 0.0106 |
| mean predicted ($), served | 0.00 | 0.04 | 0.19 |
| mean predicted ($), raw heads | 0.12 | 2.02 | 2.02 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.4756 | 0.4468 | 0.4967 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0204 | 0.0952 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.27 | 62.37 | 72.04 |
| CRPSS vs constant variance | 0.0291 | 0.0273 | 0.0255 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0457 | 0.0432 | 0.0418 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0408 | 0.0384 | 0.0373 |
| NLL | 5.9492 | 6.1513 | 6.2938 |
| PIT KS | 0.0718 | 0.0752 | 0.0738 |
| var / err^2 Spearman | 0.3153 | 0.3257 | 0.3254 |
| coverage of the 90% interval | 0.9106 | 0.9113 | 0.9129 |
| width of the 90% interval ($) | 312.56 | 390.08 | 452.68 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0415 | [0.0071, 0.0815] | WORKS |
| h1 | 0.0486 | [0.0078, 0.0844] | WORKS |
| h2 | 0.0254 | [-0.0176, 0.0708] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.020 / h2 0.095) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7414 | n/a (beta = 0: served delta is 0) | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.7273 | 0.9512 | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.4995 | n/a (beta = 0: served delta is 0) | 0.3065 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5581 | 0.5343 | 0.5676 | 0.3735 |
| expected if the two signs were independent | 0.4901 | 0.4785 | 0.4988 | 0.3087 |

- P(up) unanimity (all three horizons call the same side): 0.8621

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0475 vs 0.0700 (-0.0225): does not beat, significantly worse (boot z -2.23) | 0.0324 vs 0.0515 (-0.0191): does not beat, noise (boot z -1.33) | 0.0438 vs 0.0546 (-0.0107): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/auc | 0.5418 vs 0.5389 (+0.0029): beats, noise (boot z +0.70) | 0.5376 vs 0.5280 (+0.0097): beats, noise (boot z +1.06) | 0.5314 vs 0.5276 (+0.0038): beats, noise (boot z +0.45) |
| logreg_lags | direction/brier | 0.2492 vs 0.2489 (-0.0004): does not beat, noise (DM z -0.70) | 0.2493 vs 0.2497 (+0.0005): beats, noise (DM z +0.69) | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.41) |
| logreg_lags | direction/ece_pos | 0.0179 vs 0.0138 (-0.0041): does not beat, noise (boot z -0.85) | 0.0078 vs 0.0075 (-0.0002): does not beat, noise (boot z -0.04) | 0.0134 vs 0.0078 (-0.0057): does not beat, noise (boot z -0.82) |
| logreg_lags | direction/acc | 0.5276 vs 0.5375 (-0.0099): does not beat, significantly worse (DM z -1.97) | 0.5197 vs 0.5282 (-0.0085): does not beat, noise (DM z -1.25) | 0.5247 vs 0.5294 (-0.0046): does not beat, noise (DM z -0.70) |
| logreg_lags | direction/bal_acc | 0.5223 vs 0.5342 (-0.0119): does not beat, significantly worse (boot z -2.41) | 0.5152 vs 0.5249 (-0.0097): does not beat, noise (boot z -1.42) | 0.5207 vs 0.5266 (-0.0058): does not beat, noise (boot z -0.91) |
| contrarian | direction/mcc | 0.0475 vs 0.0568 (-0.0093): does not beat, noise (boot z -0.49) | 0.0324 vs 0.0464 (-0.0140): does not beat, noise (boot z -0.72) | 0.0438 vs 0.0526 (-0.0088): does not beat, noise (boot z -0.58) |
| contrarian | direction/auc | 0.5418 vs 0.5367 (+0.0051): beats, noise (boot z +0.51) | 0.5376 vs 0.5220 (+0.0156): beats, noise (boot z +1.37) | 0.5314 vs 0.5292 (+0.0022): beats, noise (boot z +0.24) |
| contrarian | direction/brier | 0.2492 vs 0.2490 (-0.0002): does not beat, noise (DM z -0.50) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.44) | 0.2494 vs 0.2495 (+0.0002): beats, noise (DM z +0.24) |
| contrarian | direction/ece_pos | 0.0179 vs 0.0128 (-0.0051): does not beat, noise (boot z -0.71) | 0.0078 vs 0.0077 (-0.0001): does not beat, noise (boot z -0.01) | 0.0134 vs 0.0071 (-0.0063): does not beat, noise (boot z -0.92) |
| contrarian | direction/acc | 0.5276 vs 0.5315 (-0.0039): does not beat, noise (DM z -0.48) | 0.5197 vs 0.5261 (-0.0064): does not beat, noise (DM z -0.73) | 0.5247 vs 0.5286 (-0.0038): does not beat, noise (DM z -0.51) |
| contrarian | direction/bal_acc | 0.5223 vs 0.5273 (-0.0050): does not beat, noise (boot z -0.57) | 0.5152 vs 0.5220 (-0.0068): does not beat, noise (boot z -0.75) | 0.5207 vs 0.5255 (-0.0047): does not beat, noise (boot z -0.66) |
| class_prior | direction/mcc | 0.0475 vs 0.0000 (+0.0475): beats (boot z +2.07) | 0.0324 vs 0.0000 (+0.0324): beats, noise (boot z +1.18) | 0.0438 vs 0.0000 (+0.0438): beats, noise (boot z +1.48) |
| class_prior | direction/auc | 0.5418 vs 0.5000 (+0.0418): beats (boot z +2.81) | 0.5376 vs 0.5000 (+0.0376): beats (boot z +2.20) | 0.5314 vs 0.5000 (+0.0314): beats, noise (boot z +1.72) |
| class_prior | direction/brier | 0.2492 vs 0.2498 (+0.0006): beats, noise (DM z +1.83) | 0.2493 vs 0.2498 (+0.0006): beats, noise (DM z +1.19) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +1.03) |
| class_prior | direction/ece_pos | 0.0179 vs 0.0072 (-0.0107): does not beat, noise (boot z -1.19) | 0.0078 vs 0.0033 (-0.0044): does not beat, noise (boot z -0.57) | 0.0134 vs 0.0033 (-0.0101): does not beat, noise (boot z -1.01) |
| class_prior | direction/acc | 0.5276 vs 0.5153 (+0.0123): beats, noise (DM z +0.92) | 0.5197 vs 0.5130 (+0.0067): beats, noise (DM z +0.42) | 0.5247 vs 0.5123 (+0.0124): beats, noise (DM z +0.70) |
| class_prior | direction/bal_acc | 0.5223 vs 0.5000 (+0.0223): beats (boot z +2.09) | 0.5152 vs 0.5000 (+0.0152): beats, noise (boot z +1.19) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.49) |
| zero_delta | delta/rmse | 99.89 vs 99.89 (+0.00, +0.00%): does not beat | 121.41 vs 121.41 (-0.00, -0.00%): does not beat, noise (DM z -0.06) | 139.63 vs 139.61 (-0.02, -0.01%): does not beat, noise (DM z -0.25) |
| zero_delta | delta/mae | 69.09 vs 69.09 (+0.00, +0.00%): does not beat | 84.32 vs 84.32 (-0.00, -0.00%): does not beat, noise (DM z -0.39) | 97.59 vs 97.56 (-0.02, -0.02%): does not beat, noise (DM z -0.35) |
| mean_delta | delta/rmse | 99.89 vs 99.88 (-0.01, -0.01%): does not beat, noise (DM z -1.12) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -1.04) | 139.63 vs 139.58 (-0.05, -0.04%): does not beat, noise (DM z -0.64) |
| mean_delta | delta/mae | 69.09 vs 69.09 (-0.00, -0.01%): does not beat, noise (DM z -0.60) | 84.32 vs 84.31 (-0.01, -0.01%): does not beat, noise (DM z -0.61) | 97.59 vs 97.55 (-0.04, -0.04%): does not beat, noise (DM z -0.58) |
| const_var | variance/crps | 51.27 vs 52.80 (+1.54, +2.91%): beats (DM z +8.42) | 62.37 vs 64.13 (+1.75, +2.73%): beats (DM z +6.87) | 72.04 vs 73.92 (+1.89, +2.55%): beats (DM z +5.77) |
| const_var | variance/nll | 5.9492 vs 6.0313 (+0.0821): beats (DM z +4.40) | 6.1513 vs 6.2260 (+0.0747): beats (DM z +2.93) | 6.2938 vs 6.3652 (+0.0714): beats (DM z +2.87) |
| const_var | variance/pit_ks | 0.0718 vs 0.0900 (+0.0182): beats (boot z +3.00) | 0.0752 vs 0.0892 (+0.0140): beats (boot z +2.06) | 0.0738 vs 0.0876 (+0.0138): beats (boot z +2.30) |
| const_var | variance/corr_var_err2_spearman | 0.3153 vs 0.0000 (+0.3153): beats (boot z +12.29) | 0.3257 vs 0.0000 (+0.3257): beats (boot z +12.01) | 0.3254 vs 0.0000 (+0.3254): beats (boot z +11.12) |
| rv_gauss | variance/crps | 51.27 vs 50.65 (-0.62, -1.22%): does not beat, significantly worse (DM z -4.72) | 62.37 vs 61.67 (-0.71, -1.15%): does not beat, significantly worse (DM z -3.83) | 72.04 vs 71.17 (-0.87, -1.23%): does not beat, significantly worse (DM z -4.04) |
| rv_gauss | variance/nll | 5.9492 vs 6.0224 (+0.0732): beats (DM z +1.97) | 6.1513 vs 6.2138 (+0.0625): beats, noise (DM z +1.74) | 6.2938 vs 6.3456 (+0.0519): beats, noise (DM z +1.39) |
| rv_gauss | variance/pit_ks | 0.0718 vs 0.0259 (-0.0459): does not beat, significantly worse (boot z -6.37) | 0.0752 vs 0.0255 (-0.0497): does not beat, significantly worse (boot z -6.85) | 0.0738 vs 0.0255 (-0.0483): does not beat, significantly worse (boot z -6.16) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3153 vs 0.3223 (-0.0070): does not beat, noise (boot z -0.86) | 0.3257 vs 0.3282 (-0.0025): does not beat, noise (boot z -0.29) | 0.3254 vs 0.3329 (-0.0075): does not beat, noise (boot z -0.79) |
| har | variance/crps | 51.27 vs 50.39 (-0.87, -1.74%): does not beat, significantly worse (DM z -7.30) | 62.37 vs 61.36 (-1.02, -1.66%): does not beat, significantly worse (DM z -6.14) | 72.04 vs 70.84 (-1.20, -1.70%): does not beat, significantly worse (DM z -6.44) |
| har | variance/nll | 5.9492 vs 5.9605 (+0.0113): beats, noise (DM z +0.56) | 6.1513 vs 6.1575 (+0.0062): beats, noise (DM z +0.33) | 6.2938 vs 6.2965 (+0.0027): beats, noise (DM z +0.14) |
| har | variance/pit_ks | 0.0718 vs 0.0255 (-0.0463): does not beat, significantly worse (boot z -11.50) | 0.0752 vs 0.0283 (-0.0469): does not beat, significantly worse (boot z -14.10) | 0.0738 vs 0.0302 (-0.0436): does not beat, significantly worse (boot z -13.04) |
| har | variance/corr_var_err2_spearman | 0.3153 vs 0.3348 (-0.0195): does not beat, significantly worse (boot z -2.63) | 0.3257 vs 0.3364 (-0.0107): does not beat, noise (boot z -1.15) | 0.3254 vs 0.3385 (-0.0131): does not beat, noise (boot z -1.22) |

## Backtest (costs included)

- n_trades: 407
- total_return: 0.0675
- sharpe_net: 8.7624
- sharpe_gross: 8.7624
- sortino: 12.1597
- max_drawdown: 0.0291
- hit_rate: 0.5995
- hit_rate_gross: 0.5995
- profit_factor: 1.2220
- avg_hold_bars: 11.4889
- exposure: 0.3149
- turnover: 828.3180
- fees_paid: 0.0000
- traded_notional: 8283657.5264
- breakeven_cost_bps: 1.6304
- gross_edge_per_trade_bps: 1.6274
- costs_paid: 0.0000
- gross_pnl: 675.3030
- net_pnl: 675.3030

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 69.6695, indicator 154.8871 (clip 20).
Clipped steps over the run: main 9.0000, indicator 18.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.7528 / 11.0848 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3036.0000 / 3357.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3000 / 2.5898 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3004.0000 / 3407.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.0314 / 3.6322 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3065.0000 / 3395.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.0101 / 94.1961 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3570.0000 / 4067.0000 / 4315.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 69.6695 / 70.4616 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3059.0000 / 3392.0000 / 3620.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.5347 / 29.5418 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2984.0000 / 3353.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.5619 / 42.9797 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3141.0000 / 3535.0000 / 3747.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 67.1662 / 154.8871 | 4.0000 / 5.0000 | 9.3% / 11.6% | 0.0000 | 3042.0000 / 3356.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 28.8492 / 120.1030 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3026.0000 / 3308.0000 / 3559.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.868 (corr skip/tower=0.192), h1=0.762 (corr skip/tower=-0.017), h2=0.782 (corr skip/tower=-0.169).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.933, long_above 0.5199, short_below 0.4887, median 0.5049. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.75% | +8.76 | +2.91% | 407 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.99% .. +4.21%) | -0.44% | -0.73 | | |

The random null enters at the strategy's rate (0.0400 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 97% on net Sharpe and 100% on gross return.
