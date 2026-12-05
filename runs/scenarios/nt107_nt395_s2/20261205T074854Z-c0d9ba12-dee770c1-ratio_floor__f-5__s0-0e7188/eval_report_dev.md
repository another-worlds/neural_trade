# Evaluation report - dev split - run `20261205T074854Z-c0d9ba12-dee770c1-ratio_floor__f-5__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7658 | 0.6594 | 0.6123 |
| accuracy | 0.5157 | 0.5143 | 0.5094 |
| balanced accuracy | 0.5114 | 0.5117 | 0.5076 |
| precision (up) | 0.5156 | 0.5168 | 0.5140 |
| recall / sensitivity (up) | 0.7770 | 0.6710 | 0.6197 |
| specificity (down) | 0.2457 | 0.3525 | 0.3955 |
| F1 (up) | 0.6198 | 0.5839 | 0.5620 |
| MCC | 0.0268 | 0.0248 | 0.0156 |
| AUC | 0.5207 | 0.5217 | 0.5157 |
| AUC unmasked (every bar that moved, no deadband) | 0.5164 | 0.5180 | 0.5187 |
| Brier | 0.2499 | 0.2498 | 0.2498 |
| ECE (positive class) | 0.0122 | 0.0091 | 0.0056 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3776 / 3548 / 1156 / 1084 | 3599 / 3365 / 1832 / 1765 | 3496 / 3305 / 2162 / 2145 |
| Gaussian readout: calls up | 0.7402 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0058 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4954 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0071 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7402 | 0.7526 | 0.6560 |
| Gaussian readout of the raw heads: MCC | -0.0058 | -0.0096 | -0.0048 |
| Gaussian readout of the raw heads: AUC | 0.4954 | 0.5026 | 0.4920 |
| Gaussian readout of the raw heads: Brier | 0.2526 | 0.2536 | 0.2566 |
| Gaussian readout of the raw heads: ECE | 0.0370 | 0.0496 | 0.0573 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.99 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.94 | 125.22 | 145.68 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 70.03 | 86.50 | 101.31 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0190 | -0.0197 | -0.0374 |
| EV, served | -0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0169 | -0.0155 | -0.0353 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0246 | -0.0077 | -0.0255 |
| corr, Spearman, raw heads | -0.0134 | -0.0060 | -0.0141 |
| mean predicted ($), served | 0.24 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.80 | 9.74 | 8.96 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.7480 | 0.7608 | 0.6598 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0409 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.21 | 64.32 | 74.31 |
| CRPSS vs constant variance | 0.0354 | 0.0299 | 0.0305 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9865 | 6.1922 | 6.3329 |
| PIT KS | 0.0915 | 0.0935 | 0.0888 |
| var / err^2 Spearman | 0.2750 | 0.2376 | 0.2195 |
| coverage of the 90% interval | 0.9057 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.26 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0371 | [-0.0074, 0.0824] | NOISE |
| h1 | 0.0307 | [-0.0096, 0.0709] | NOISE |
| h2 | 0.0303 | [-0.0169, 0.0721] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.041 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8296 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7150 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5641 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7181 | 0.6699 | 0.6786 | 0.5338 |
| expected if the two signs were independent | 0.6316 | 0.5827 | 0.5346 | 0.4234 |

- P(up) unanimity (all three horizons call the same side): 0.8226

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0268 vs 0.0412 (-0.0144): does not beat, noise (boot z -1.37) | 0.0248 vs 0.0409 (-0.0162): does not beat, noise (boot z -1.93) | 0.0156 vs 0.0257 (-0.0101): does not beat, noise (boot z -0.69) |
| logreg_lags | direction/auc | 0.5207 vs 0.5243 (-0.0036): does not beat, noise (boot z -0.94) | 0.5217 vs 0.5249 (-0.0032): does not beat, noise (boot z -1.18) | 0.5157 vs 0.5219 (-0.0062): does not beat, noise (boot z -1.30) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.09) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.04) | 0.2498 vs 0.2497 (-0.0000): does not beat, noise (DM z -0.00) |
| logreg_lags | direction/ece_pos | 0.0122 vs 0.0063 (-0.0059): does not beat, noise (boot z -0.73) | 0.0091 vs 0.0070 (-0.0021): does not beat, noise (boot z -0.25) | 0.0056 vs 0.0098 (+0.0042): beats, noise (boot z +0.40) |
| logreg_lags | direction/acc | 0.5157 vs 0.5222 (-0.0065): does not beat, noise (DM z -1.21) | 0.5143 vs 0.5219 (-0.0077): does not beat, noise (DM z -1.93) | 0.5094 vs 0.5149 (-0.0056): does not beat, noise (DM z -0.72) |
| logreg_lags | direction/bal_acc | 0.5114 vs 0.5190 (-0.0076): does not beat, noise (boot z -1.59) | 0.5117 vs 0.5188 (-0.0071): does not beat, noise (boot z -1.82) | 0.5076 vs 0.5118 (-0.0041): does not beat, noise (boot z -0.58) |
| contrarian | direction/mcc | 0.0268 vs 0.0301 (-0.0033): does not beat, noise (boot z -0.14) | 0.0248 vs 0.0489 (-0.0241): does not beat, noise (boot z -1.48) | 0.0156 vs 0.0284 (-0.0128): does not beat, noise (boot z -0.58) |
| contrarian | direction/auc | 0.5207 vs 0.5218 (-0.0011): does not beat, noise (boot z -0.09) | 0.5217 vs 0.5273 (-0.0056): does not beat, noise (boot z -0.72) | 0.5157 vs 0.5216 (-0.0059): does not beat, noise (boot z -0.70) |
| contrarian | direction/brier | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.44) | 0.2498 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.07) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.28) |
| contrarian | direction/ece_pos | 0.0122 vs 0.0037 (-0.0085): does not beat, noise (boot z -0.88) | 0.0091 vs 0.0102 (+0.0011): beats, noise (boot z +0.13) | 0.0056 vs 0.0091 (+0.0035): beats, noise (boot z +0.33) |
| contrarian | direction/acc | 0.5157 vs 0.5168 (-0.0012): does not beat, noise (DM z -0.13) | 0.5143 vs 0.5252 (-0.0110): does not beat, noise (DM z -1.35) | 0.5094 vs 0.5162 (-0.0068): does not beat, noise (DM z -0.61) |
| contrarian | direction/bal_acc | 0.5114 vs 0.5117 (-0.0004): does not beat, noise (boot z -0.04) | 0.5117 vs 0.5214 (-0.0097): does not beat, noise (boot z -1.28) | 0.5076 vs 0.5122 (-0.0046): does not beat, noise (boot z -0.45) |
| class_prior | direction/mcc | 0.0268 vs 0.0000 (+0.0268): beats, noise (boot z +1.22) | 0.0248 vs 0.0000 (+0.0248): beats, noise (boot z +1.04) | 0.0156 vs 0.0000 (+0.0156): beats, noise (boot z +0.60) |
| class_prior | direction/auc | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.43) | 0.5217 vs 0.5000 (+0.0217): beats, noise (boot z +1.40) | 0.5157 vs 0.5000 (+0.0157): beats, noise (boot z +0.94) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.31) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.44) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.47) |
| class_prior | direction/ece_pos | 0.0122 vs 0.0031 (-0.0090): does not beat, noise (boot z -0.86) | 0.0091 vs 0.0036 (-0.0056): does not beat, noise (boot z -0.53) | 0.0056 vs 0.0059 (+0.0003): beats, noise (boot z +0.03) |
| class_prior | direction/acc | 0.5157 vs 0.5082 (+0.0075): beats, noise (DM z +0.65) | 0.5143 vs 0.5079 (+0.0063): beats, noise (DM z +0.41) | 0.5094 vs 0.5078 (+0.0015): beats, noise (DM z +0.08) |
| class_prior | direction/bal_acc | 0.5114 vs 0.5000 (+0.0114): beats, noise (boot z +1.23) | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.04) | 0.5076 vs 0.5000 (+0.0076): beats, noise (boot z +0.60) |
| zero_delta | delta/rmse | 101.99 vs 101.98 (-0.01, -0.01%): does not beat, noise (DM z -0.65) | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (-0.01, -0.01%): does not beat, noise (DM z -0.82) | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.99 vs 101.98 (-0.01, -0.01%): does not beat, noise (DM z -0.15) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.01%): beats, noise (DM z +0.17) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.21 vs 54.13 (+1.91, +3.54%): beats (DM z +13.09) | 64.32 vs 66.30 (+1.99, +2.99%): beats (DM z +9.78) | 74.31 vs 76.64 (+2.34, +3.05%): beats (DM z +9.61) |
| const_var | variance/nll | 5.9865 vs 6.0733 (+0.0868): beats (DM z +7.37) | 6.1922 vs 6.2715 (+0.0793): beats (DM z +6.75) | 6.3329 vs 6.4138 (+0.0809): beats (DM z +7.05) |
| const_var | variance/pit_ks | 0.0915 vs 0.1130 (+0.0214): beats (boot z +2.75) | 0.0935 vs 0.1103 (+0.0168): beats (boot z +2.28) | 0.0888 vs 0.1107 (+0.0219): beats (boot z +2.33) |
| const_var | variance/corr_var_err2_spearman | 0.2750 vs 0.0000 (+0.2750): beats (boot z +11.26) | 0.2376 vs 0.0000 (+0.2376): beats (boot z +8.35) | 0.2195 vs 0.0000 (+0.2195): beats (boot z +7.23) |
| rv_gauss | variance/crps | 52.21 vs 51.07 (-1.15, -2.25%): does not beat, significantly worse (DM z -6.98) | 64.32 vs 62.68 (-1.64, -2.61%): does not beat, significantly worse (DM z -5.96) | 74.31 vs 72.66 (-1.64, -2.26%): does not beat, significantly worse (DM z -4.23) |
| rv_gauss | variance/nll | 5.9865 vs 6.0338 (+0.0474): beats, noise (DM z +1.26) | 6.1922 vs 6.2339 (+0.0417): beats, noise (DM z +0.96) | 6.3329 vs 6.3744 (+0.0415): beats, noise (DM z +0.93) |
| rv_gauss | variance/pit_ks | 0.0915 vs 0.0252 (-0.0663): does not beat, significantly worse (boot z -13.35) | 0.0935 vs 0.0221 (-0.0714): does not beat, significantly worse (boot z -11.15) | 0.0888 vs 0.0214 (-0.0673): does not beat, significantly worse (boot z -8.79) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2750 vs 0.2695 (+0.0055): beats, noise (boot z +0.64) | 0.2376 vs 0.2433 (-0.0057): does not beat, noise (boot z -0.55) | 0.2195 vs 0.2302 (-0.0107): does not beat, noise (boot z -0.87) |
| har | variance/crps | 52.21 vs 50.79 (-1.43, -2.81%): does not beat, significantly worse (DM z -10.47) | 64.32 vs 62.32 (-2.00, -3.21%): does not beat, significantly worse (DM z -9.43) | 74.31 vs 72.18 (-2.13, -2.95%): does not beat, significantly worse (DM z -7.45) |
| har | variance/nll | 5.9865 vs 5.9838 (-0.0027): does not beat, noise (DM z -0.08) | 6.1922 vs 6.1718 (-0.0204): does not beat, noise (DM z -0.59) | 6.3329 vs 6.3089 (-0.0239): does not beat, noise (DM z -0.67) |
| har | variance/pit_ks | 0.0915 vs 0.0316 (-0.0599): does not beat, significantly worse (boot z -12.52) | 0.0935 vs 0.0295 (-0.0640): does not beat, significantly worse (boot z -11.77) | 0.0888 vs 0.0289 (-0.0599): does not beat, significantly worse (boot z -11.14) |
| har | variance/corr_var_err2_spearman | 0.2750 vs 0.2932 (-0.0182): does not beat, significantly worse (boot z -2.21) | 0.2376 vs 0.2687 (-0.0310): does not beat, significantly worse (boot z -2.82) | 0.2195 vs 0.2569 (-0.0374): does not beat, significantly worse (boot z -3.03) |

## Backtest (costs included)

- n_trades: 258
- total_return: 0.0186
- sharpe_net: 2.7638
- sharpe_gross: 2.7638
- sortino: 3.8325
- max_drawdown: 0.0253
- hit_rate: 0.5504
- hit_rate_gross: 0.5504
- profit_factor: 1.0817
- avg_hold_bars: 12.3953
- exposure: 0.2154
- turnover: 522.4074
- fees_paid: 0.0000
- traded_notional: 5224210.6320
- breakeven_cost_bps: 0.7116
- gross_edge_per_trade_bps: 0.7428
- costs_paid: 0.0000
- gross_pnl: 185.8785
- net_pnl: 185.8785

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 139.4522, indicator 1039.7181 (clip 20).
Clipped steps over the run: main 15.0000, indicator 17.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8603 / 12.0344 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.6218 / 8.1634 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0784 / 3.3938 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.3044 / 13.0682 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.2002 / 31.1306 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 82.7386 / 315.5137 | 7.0000 / 6.0000 | 16.3% / 14.0% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 37.7875 / 334.4051 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 139.4522 / 1039.7181 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.914 (corr skip/tower=0.219), h1=0.958 (corr skip/tower=0.226), h2=0.935 (corr skip/tower=0.126).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9817, long_above 0.5124, short_below 0.4957, median 0.5026. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.86% | +2.76 | +2.53% | 258 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.16% .. +4.15%) | -0.23% | -0.41 | | |

The random null enters at the strategy's rate (0.0221 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 75% of its seeds on net return, 69% on net Sharpe and 75% on gross return.
