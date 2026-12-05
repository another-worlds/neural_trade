# Evaluation report - dev split - run `20261205T073429Z-c0d9ba12-2d402e84-control__f-5__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7613 | 0.6549 | 0.6094 |
| accuracy | 0.5162 | 0.5131 | 0.5095 |
| balanced accuracy | 0.5119 | 0.5107 | 0.5078 |
| precision (up) | 0.5160 | 0.5160 | 0.5143 |
| recall / sensitivity (up) | 0.7730 | 0.6654 | 0.6171 |
| specificity (down) | 0.2509 | 0.3560 | 0.3986 |
| F1 (up) | 0.6189 | 0.5813 | 0.5610 |
| MCC | 0.0280 | 0.0224 | 0.0160 |
| AUC | 0.5212 | 0.5218 | 0.5160 |
| AUC unmasked (every bar that moved, no deadband) | 0.5167 | 0.5180 | 0.5191 |
| Brier | 0.2499 | 0.2498 | 0.2497 |
| ECE (positive class) | 0.0126 | 0.0079 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3757 / 3524 / 1180 / 1103 | 3569 / 3347 / 1850 / 1795 | 3481 / 3288 / 2179 / 2160 |
| Gaussian readout: calls up | 0.7223 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0048 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4985 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0081 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7223 | 0.7359 | 0.6440 |
| Gaussian readout of the raw heads: MCC | -0.0048 | -0.0053 | -0.0034 |
| Gaussian readout of the raw heads: AUC | 0.4985 | 0.5061 | 0.4938 |
| Gaussian readout of the raw heads: Brier | 0.2523 | 0.2533 | 0.2565 |
| Gaussian readout of the raw heads: ECE | 0.0363 | 0.0476 | 0.0571 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.73 | 125.12 | 145.56 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 69.95 | 86.38 | 101.24 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0148 | -0.0181 | -0.0357 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0131 | -0.0145 | -0.0341 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0155 | -0.0021 | -0.0199 |
| corr, Spearman, raw heads | -0.0099 | -0.0006 | -0.0113 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.29 | 9.15 | 8.16 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.7302 | 0.7446 | 0.6479 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0006 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.20 | 64.31 | 74.29 |
| CRPSS vs constant variance | 0.0356 | 0.0301 | 0.0308 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9869 | 6.1923 | 6.3325 |
| PIT KS | 0.0922 | 0.0932 | 0.0878 |
| var / err^2 Spearman | 0.2741 | 0.2360 | 0.2186 |
| coverage of the 90% interval | 0.9060 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.43 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0313 | [-0.0139, 0.0773] | NOISE |
| h1 | 0.0325 | [-0.0071, 0.0736] | NOISE |
| h2 | 0.0283 | [-0.0185, 0.0705] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.001 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8265 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7215 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5713 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7126 | 0.6747 | 0.6776 | 0.5303 |
| expected if the two signs were independent | 0.6197 | 0.5755 | 0.5313 | 0.4153 |

- P(up) unanimity (all three horizons call the same side): 0.8247

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0280 vs 0.0412 (-0.0132): does not beat, noise (boot z -1.24) | 0.0224 vs 0.0409 (-0.0185): does not beat, significantly worse (boot z -2.13) | 0.0160 vs 0.0257 (-0.0097): does not beat, noise (boot z -0.64) |
| logreg_lags | direction/auc | 0.5212 vs 0.5243 (-0.0031): does not beat, noise (boot z -0.81) | 0.5218 vs 0.5249 (-0.0031): does not beat, noise (boot z -1.10) | 0.5160 vs 0.5219 (-0.0059): does not beat, noise (boot z -1.20) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.10) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.05) | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0126 vs 0.0063 (-0.0063): does not beat, noise (boot z -0.77) | 0.0079 vs 0.0070 (-0.0009): does not beat, noise (boot z -0.11) | 0.0056 vs 0.0098 (+0.0042): beats, noise (boot z +0.40) |
| logreg_lags | direction/acc | 0.5162 vs 0.5222 (-0.0060): does not beat, noise (DM z -1.13) | 0.5131 vs 0.5219 (-0.0088): does not beat, significantly worse (DM z -2.11) | 0.5095 vs 0.5149 (-0.0054): does not beat, noise (DM z -0.68) |
| logreg_lags | direction/bal_acc | 0.5119 vs 0.5190 (-0.0070): does not beat, noise (boot z -1.45) | 0.5107 vs 0.5188 (-0.0082): does not beat, significantly worse (boot z -2.02) | 0.5078 vs 0.5118 (-0.0039): does not beat, noise (boot z -0.54) |
| contrarian | direction/mcc | 0.0280 vs 0.0301 (-0.0021): does not beat, noise (boot z -0.09) | 0.0224 vs 0.0489 (-0.0264): does not beat, noise (boot z -1.61) | 0.0160 vs 0.0284 (-0.0123): does not beat, noise (boot z -0.56) |
| contrarian | direction/auc | 0.5212 vs 0.5218 (-0.0007): does not beat, noise (boot z -0.06) | 0.5218 vs 0.5273 (-0.0055): does not beat, noise (boot z -0.70) | 0.5160 vs 0.5216 (-0.0056): does not beat, noise (boot z -0.67) |
| contrarian | direction/brier | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.43) | 0.2498 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.06) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.30) |
| contrarian | direction/ece_pos | 0.0126 vs 0.0037 (-0.0089): does not beat, noise (boot z -0.91) | 0.0079 vs 0.0102 (+0.0023): beats, noise (boot z +0.29) | 0.0056 vs 0.0091 (+0.0036): beats, noise (boot z +0.33) |
| contrarian | direction/acc | 0.5162 vs 0.5168 (-0.0006): does not beat, noise (DM z -0.07) | 0.5131 vs 0.5252 (-0.0121): does not beat, noise (DM z -1.47) | 0.5095 vs 0.5162 (-0.0067): does not beat, noise (DM z -0.59) |
| contrarian | direction/bal_acc | 0.5119 vs 0.5117 (+0.0002): beats, noise (boot z +0.02) | 0.5107 vs 0.5214 (-0.0108): does not beat, noise (boot z -1.41) | 0.5078 vs 0.5122 (-0.0044): does not beat, noise (boot z -0.43) |
| class_prior | direction/mcc | 0.0280 vs 0.0000 (+0.0280): beats, noise (boot z +1.29) | 0.0224 vs 0.0000 (+0.0224): beats, noise (boot z +0.93) | 0.0160 vs 0.0000 (+0.0160): beats, noise (boot z +0.62) |
| class_prior | direction/auc | 0.5212 vs 0.5000 (+0.0212): beats, noise (boot z +1.46) | 0.5218 vs 0.5000 (+0.0218): beats, noise (boot z +1.41) | 0.5160 vs 0.5000 (+0.0160): beats, noise (boot z +0.96) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.33) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.45) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.49) |
| class_prior | direction/ece_pos | 0.0126 vs 0.0031 (-0.0095): does not beat, noise (boot z -0.89) | 0.0079 vs 0.0036 (-0.0044): does not beat, noise (boot z -0.43) | 0.0056 vs 0.0059 (+0.0003): beats, noise (boot z +0.03) |
| class_prior | direction/acc | 0.5162 vs 0.5082 (+0.0081): beats, noise (DM z +0.69) | 0.5131 vs 0.5079 (+0.0052): beats, noise (DM z +0.33) | 0.5095 vs 0.5078 (+0.0017): beats, noise (DM z +0.09) |
| class_prior | direction/bal_acc | 0.5119 vs 0.5000 (+0.0119): beats, noise (boot z +1.29) | 0.5107 vs 0.5000 (+0.0107): beats, noise (boot z +0.93) | 0.5078 vs 0.5000 (+0.0078): beats, noise (boot z +0.62) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (-0.00, -0.00%): does not beat, noise (DM z -0.36) | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (-0.00, -0.00%): does not beat, noise (DM z -0.56) | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.05) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.32) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.20 vs 54.13 (+1.93, +3.56%): beats (DM z +13.13) | 64.31 vs 66.30 (+2.00, +3.01%): beats (DM z +9.83) | 74.29 vs 76.64 (+2.36, +3.08%): beats (DM z +9.72) |
| const_var | variance/nll | 5.9869 vs 6.0733 (+0.0864): beats (DM z +7.28) | 6.1923 vs 6.2715 (+0.0792): beats (DM z +6.67) | 6.3325 vs 6.4138 (+0.0813): beats (DM z +7.08) |
| const_var | variance/pit_ks | 0.0922 vs 0.1130 (+0.0208): beats (boot z +2.52) | 0.0932 vs 0.1103 (+0.0171): beats (boot z +2.34) | 0.0878 vs 0.1107 (+0.0229): beats (boot z +2.43) |
| const_var | variance/corr_var_err2_spearman | 0.2741 vs 0.0000 (+0.2741): beats (boot z +11.25) | 0.2360 vs 0.0000 (+0.2360): beats (boot z +8.29) | 0.2186 vs 0.0000 (+0.2186): beats (boot z +7.21) |
| rv_gauss | variance/crps | 52.20 vs 51.07 (-1.14, -2.23%): does not beat, significantly worse (DM z -6.92) | 64.31 vs 62.68 (-1.62, -2.59%): does not beat, significantly worse (DM z -5.93) | 74.29 vs 72.66 (-1.62, -2.23%): does not beat, significantly worse (DM z -4.17) |
| rv_gauss | variance/nll | 5.9869 vs 6.0338 (+0.0469): beats, noise (DM z +1.25) | 6.1923 vs 6.2339 (+0.0415): beats, noise (DM z +0.97) | 6.3325 vs 6.3744 (+0.0419): beats, noise (DM z +0.94) |
| rv_gauss | variance/pit_ks | 0.0922 vs 0.0252 (-0.0670): does not beat, significantly worse (boot z -13.83) | 0.0932 vs 0.0221 (-0.0711): does not beat, significantly worse (boot z -11.08) | 0.0878 vs 0.0214 (-0.0664): does not beat, significantly worse (boot z -8.69) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2741 vs 0.2695 (+0.0047): beats, noise (boot z +0.54) | 0.2360 vs 0.2433 (-0.0073): does not beat, noise (boot z -0.71) | 0.2186 vs 0.2302 (-0.0115): does not beat, noise (boot z -0.95) |
| har | variance/crps | 52.20 vs 50.79 (-1.42, -2.79%): does not beat, significantly worse (DM z -10.42) | 64.31 vs 62.32 (-1.99, -3.19%): does not beat, significantly worse (DM z -9.41) | 74.29 vs 72.18 (-2.10, -2.91%): does not beat, significantly worse (DM z -7.37) |
| har | variance/nll | 5.9869 vs 5.9838 (-0.0031): does not beat, noise (DM z -0.09) | 6.1923 vs 6.1718 (-0.0205): does not beat, noise (DM z -0.59) | 6.3325 vs 6.3089 (-0.0235): does not beat, noise (DM z -0.66) |
| har | variance/pit_ks | 0.0922 vs 0.0316 (-0.0606): does not beat, significantly worse (boot z -13.37) | 0.0932 vs 0.0295 (-0.0636): does not beat, significantly worse (boot z -11.68) | 0.0878 vs 0.0289 (-0.0589): does not beat, significantly worse (boot z -10.97) |
| har | variance/corr_var_err2_spearman | 0.2741 vs 0.2932 (-0.0191): does not beat, significantly worse (boot z -2.34) | 0.2360 vs 0.2687 (-0.0327): does not beat, significantly worse (boot z -2.99) | 0.2186 vs 0.2569 (-0.0383): does not beat, significantly worse (boot z -3.12) |

## Backtest (costs included)

- n_trades: 257
- total_return: 0.0221
- sharpe_net: 3.1429
- sharpe_gross: 3.1429
- sortino: 4.4395
- max_drawdown: 0.0244
- hit_rate: 0.5447
- hit_rate_gross: 0.5447
- profit_factor: 1.0960
- avg_hold_bars: 12.3735
- exposure: 0.2142
- turnover: 519.9902
- fees_paid: 0.0000
- traded_notional: 5199996.4156
- breakeven_cost_bps: 0.8481
- gross_edge_per_trade_bps: 0.8802
- costs_paid: 0.0000
- gross_pnl: 220.5076
- net_pnl: 220.5076

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8547, indicator 89.4541 (clip 20).
Clipped steps over the run: main 2.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8547 / 5.5176 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5721 / 8.6846 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.8829 / 3.7977 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.8231 / 26.6791 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 18.5238 / 58.9433 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.6297 / 89.4541 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.8868 / 40.3387 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.0286 / 19.9522 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.908 (corr skip/tower=0.234), h1=0.960 (corr skip/tower=0.191), h2=0.933 (corr skip/tower=0.101).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9769, long_above 0.5126, short_below 0.4955, median 0.5027. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.21% | +3.14 | +2.44% | 257 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.11% .. +4.15%) | -0.24% | -0.42 | | |

The random null enters at the strategy's rate (0.0220 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 78% of its seeds on net return, 73% on net Sharpe and 78% on gross return.
