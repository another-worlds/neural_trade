# Evaluation report - dev split - run `20261223T083107Z-6fbeb392-dirty-644ed43c-ind_skip_A__f-5__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.6077 | 0.5567 | 0.5678 |
| accuracy | 0.5261 | 0.5346 | 0.5351 |
| balanced accuracy | 0.5244 | 0.5337 | 0.5341 |
| precision (up) | 0.5282 | 0.5382 | 0.5378 |
| recall / sensitivity (up) | 0.6317 | 0.5899 | 0.6013 |
| specificity (down) | 0.4171 | 0.4776 | 0.4668 |
| F1 (up) | 0.5753 | 0.5628 | 0.5678 |
| MCC | 0.0499 | 0.0679 | 0.0687 |
| AUC | 0.5334 | 0.5410 | 0.5389 |
| AUC unmasked (every bar that moved, no deadband) | 0.5290 | 0.5344 | 0.5377 |
| Brier | 0.2493 | 0.2492 | 0.2494 |
| ECE (positive class) | 0.0130 | 0.0236 | 0.0272 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3070 / 2742 / 1962 / 1790 | 3164 / 2715 / 2482 / 2200 | 3392 / 2915 / 2552 / 2249 |
| Gaussian readout: calls up | 0.7396 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0056 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4957 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0080 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7396 | 0.7513 | 0.6661 |
| Gaussian readout of the raw heads: MCC | -0.0056 | -0.0097 | -0.0044 |
| Gaussian readout of the raw heads: AUC | 0.4957 | 0.5052 | 0.4932 |
| Gaussian readout of the raw heads: Brier | 0.2525 | 0.2534 | 0.2564 |
| Gaussian readout of the raw heads: ECE | 0.0367 | 0.0495 | 0.0572 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.81 | 125.15 | 145.61 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 70.00 | 86.43 | 101.29 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0165 | -0.0186 | -0.0364 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0144 | -0.0144 | -0.0339 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0201 | -0.0035 | -0.0219 |
| corr, Spearman, raw heads | -0.0138 | -0.0020 | -0.0125 |
| mean predicted ($), served | 0.03 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.74 | 9.72 | 9.48 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.7485 | 0.7595 | 0.6705 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0053 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.23 | 64.34 | 74.33 |
| CRPSS vs constant variance | 0.0350 | 0.0297 | 0.0302 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9878 | 6.1932 | 6.3336 |
| PIT KS | 0.0927 | 0.0938 | 0.0886 |
| var / err^2 Spearman | 0.2738 | 0.2359 | 0.2181 |
| coverage of the 90% interval | 0.9062 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.59 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0267 | [-0.0097, 0.0619] | NOISE |
| h1 | 0.0179 | [-0.0239, 0.0567] | NOISE |
| h2 | 0.0270 | [-0.0107, 0.0650] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.005 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8286 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7279 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5775 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6363 | 0.6161 | 0.6290 | 0.4753 |
| expected if the two signs were independent | 0.5556 | 0.5294 | 0.5220 | 0.3866 |

- P(up) unanimity (all three horizons call the same side): 0.8441

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0499 vs 0.0412 (+0.0087): beats, noise (boot z +0.42) | 0.0679 vs 0.0409 (+0.0270): beats, noise (boot z +1.21) | 0.0687 vs 0.0257 (+0.0430): beats, noise (boot z +1.76) |
| logreg_lags | direction/auc | 0.5334 vs 0.5243 (+0.0092): beats, noise (boot z +0.83) | 0.5410 vs 0.5249 (+0.0161): beats, noise (boot z +1.33) | 0.5389 vs 0.5219 (+0.0170): beats, noise (boot z +1.25) |
| logreg_lags | direction/brier | 0.2493 vs 0.2499 (+0.0006): beats, noise (DM z +0.92) | 0.2492 vs 0.2498 (+0.0006): beats, noise (DM z +0.76) | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.37) |
| logreg_lags | direction/ece_pos | 0.0130 vs 0.0063 (-0.0067): does not beat, noise (boot z -0.75) | 0.0236 vs 0.0070 (-0.0165): does not beat, noise (boot z -1.32) | 0.0272 vs 0.0098 (-0.0175): does not beat, noise (boot z -1.04) |
| logreg_lags | direction/acc | 0.5261 vs 0.5222 (+0.0040): beats, noise (DM z +0.42) | 0.5346 vs 0.5219 (+0.0127): beats, noise (DM z +1.14) | 0.5351 vs 0.5149 (+0.0202): beats, noise (DM z +1.65) |
| logreg_lags | direction/bal_acc | 0.5244 vs 0.5190 (+0.0054): beats, noise (boot z +0.55) | 0.5337 vs 0.5188 (+0.0149): beats, noise (boot z +1.38) | 0.5341 vs 0.5118 (+0.0223): beats, noise (boot z +1.89) |
| contrarian | direction/mcc | 0.0499 vs 0.0301 (+0.0198): beats, noise (boot z +0.72) | 0.0679 vs 0.0489 (+0.0190): beats, noise (boot z +0.82) | 0.0687 vs 0.0284 (+0.0404): beats, noise (boot z +1.65) |
| contrarian | direction/auc | 0.5334 vs 0.5218 (+0.0116): beats, noise (boot z +0.79) | 0.5410 vs 0.5273 (+0.0137): beats, noise (boot z +1.17) | 0.5389 vs 0.5216 (+0.0173): beats, noise (boot z +1.53) |
| contrarian | direction/brier | 0.2493 vs 0.2497 (+0.0004): beats, noise (DM z +0.82) | 0.2492 vs 0.2498 (+0.0005): beats, noise (DM z +0.81) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +0.69) |
| contrarian | direction/ece_pos | 0.0130 vs 0.0037 (-0.0093): does not beat, noise (boot z -0.94) | 0.0236 vs 0.0102 (-0.0134): does not beat, noise (boot z -1.16) | 0.0272 vs 0.0091 (-0.0181): does not beat, noise (boot z -1.11) |
| contrarian | direction/acc | 0.5261 vs 0.5168 (+0.0093): beats, noise (DM z +0.76) | 0.5346 vs 0.5252 (+0.0094): beats, noise (DM z +0.77) | 0.5351 vs 0.5162 (+0.0189): beats, noise (DM z +1.45) |
| contrarian | direction/bal_acc | 0.5244 vs 0.5117 (+0.0127): beats, noise (boot z +1.02) | 0.5337 vs 0.5214 (+0.0123): beats, noise (boot z +1.10) | 0.5341 vs 0.5122 (+0.0218): beats, noise (boot z +1.87) |
| class_prior | direction/mcc | 0.0499 vs 0.0000 (+0.0499): beats (boot z +2.05) | 0.0679 vs 0.0000 (+0.0679): beats (boot z +2.59) | 0.0687 vs 0.0000 (+0.0687): beats (boot z +2.43) |
| class_prior | direction/auc | 0.5334 vs 0.5000 (+0.0334): beats (boot z +2.14) | 0.5410 vs 0.5000 (+0.0410): beats (boot z +2.44) | 0.5389 vs 0.5000 (+0.0389): beats (boot z +2.15) |
| class_prior | direction/brier | 0.2493 vs 0.2499 (+0.0006): beats, noise (DM z +1.51) | 0.2492 vs 0.2500 (+0.0007): beats, noise (DM z +1.58) | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0130 vs 0.0031 (-0.0099): does not beat, noise (boot z -0.96) | 0.0236 vs 0.0036 (-0.0200): does not beat, noise (boot z -1.47) | 0.0272 vs 0.0059 (-0.0213): does not beat, noise (boot z -1.34) |
| class_prior | direction/acc | 0.5261 vs 0.5082 (+0.0180): beats, noise (DM z +1.20) | 0.5346 vs 0.5079 (+0.0267): beats, noise (DM z +1.51) | 0.5351 vs 0.5078 (+0.0273): beats, noise (DM z +1.41) |
| class_prior | direction/bal_acc | 0.5244 vs 0.5000 (+0.0244): beats (boot z +2.05) | 0.5337 vs 0.5000 (+0.0337): beats (boot z +2.59) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.43) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (-0.00, -0.00%): does not beat, noise (DM z -0.48) | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (-0.00, -0.00%): does not beat, noise (DM z -0.74) | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.03) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.31) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.23 vs 54.13 (+1.89, +3.50%): beats (DM z +12.84) | 64.34 vs 66.30 (+1.97, +2.97%): beats (DM z +9.65) | 74.33 vs 76.64 (+2.32, +3.02%): beats (DM z +9.52) |
| const_var | variance/nll | 5.9878 vs 6.0733 (+0.0855): beats (DM z +7.24) | 6.1932 vs 6.2715 (+0.0783): beats (DM z +6.61) | 6.3336 vs 6.4138 (+0.0802): beats (DM z +6.98) |
| const_var | variance/pit_ks | 0.0927 vs 0.1130 (+0.0203): beats (boot z +2.47) | 0.0938 vs 0.1103 (+0.0165): beats (boot z +2.24) | 0.0886 vs 0.1107 (+0.0221): beats (boot z +2.35) |
| const_var | variance/corr_var_err2_spearman | 0.2738 vs 0.0000 (+0.2738): beats (boot z +11.23) | 0.2359 vs 0.0000 (+0.2359): beats (boot z +8.28) | 0.2181 vs 0.0000 (+0.2181): beats (boot z +7.19) |
| rv_gauss | variance/crps | 52.23 vs 51.07 (-1.17, -2.29%): does not beat, significantly worse (DM z -7.08) | 64.34 vs 62.68 (-1.65, -2.64%): does not beat, significantly worse (DM z -6.03) | 74.33 vs 72.66 (-1.66, -2.29%): does not beat, significantly worse (DM z -4.27) |
| rv_gauss | variance/nll | 5.9878 vs 6.0338 (+0.0460): beats, noise (DM z +1.23) | 6.1932 vs 6.2339 (+0.0407): beats, noise (DM z +0.95) | 6.3336 vs 6.3744 (+0.0408): beats, noise (DM z +0.91) |
| rv_gauss | variance/pit_ks | 0.0927 vs 0.0252 (-0.0675): does not beat, significantly worse (boot z -13.99) | 0.0938 vs 0.0221 (-0.0717): does not beat, significantly worse (boot z -11.22) | 0.0886 vs 0.0214 (-0.0672): does not beat, significantly worse (boot z -8.79) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2738 vs 0.2695 (+0.0044): beats, noise (boot z +0.50) | 0.2359 vs 0.2433 (-0.0074): does not beat, noise (boot z -0.71) | 0.2181 vs 0.2302 (-0.0121): does not beat, noise (boot z -0.99) |
| har | variance/crps | 52.23 vs 50.79 (-1.45, -2.85%): does not beat, significantly worse (DM z -10.58) | 64.34 vs 62.32 (-2.02, -3.24%): does not beat, significantly worse (DM z -9.51) | 74.33 vs 72.18 (-2.14, -2.97%): does not beat, significantly worse (DM z -7.50) |
| har | variance/nll | 5.9878 vs 5.9838 (-0.0040): does not beat, noise (DM z -0.12) | 6.1932 vs 6.1718 (-0.0214): does not beat, noise (DM z -0.62) | 6.3336 vs 6.3089 (-0.0246): does not beat, noise (DM z -0.69) |
| har | variance/pit_ks | 0.0927 vs 0.0316 (-0.0611): does not beat, significantly worse (boot z -13.44) | 0.0938 vs 0.0295 (-0.0643): does not beat, significantly worse (boot z -11.84) | 0.0886 vs 0.0289 (-0.0597): does not beat, significantly worse (boot z -11.13) |
| har | variance/corr_var_err2_spearman | 0.2738 vs 0.2932 (-0.0194): does not beat, significantly worse (boot z -2.35) | 0.2359 vs 0.2687 (-0.0328): does not beat, significantly worse (boot z -2.98) | 0.2181 vs 0.2569 (-0.0388): does not beat, significantly worse (boot z -3.15) |

## Backtest (costs included)

- n_trades: 524
- total_return: 0.0401
- sharpe_net: 5.4688
- sharpe_gross: 5.4688
- sortino: 7.5781
- max_drawdown: 0.0399
- hit_rate: 0.5916
- hit_rate_gross: 0.5916
- profit_factor: 1.1242
- avg_hold_bars: 11.2462
- exposure: 0.3969
- turnover: 1071.8568
- fees_paid: 0.0000
- traded_notional: 10718549.7497
- breakeven_cost_bps: 0.7475
- gross_edge_per_trade_bps: 0.7660
- costs_paid: 0.0000
- gross_pnl: 400.5909
- net_pnl: 400.5909

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8478, indicator 181.6955 (clip 20).
Clipped steps over the run: main 6.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8478 / 4.2359 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5092 / 5.1743 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.3478 / 6.3922 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.9103 / 141.3176 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.7368 / 51.8229 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 29.9271 / 181.6955 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.6707 / 63.8669 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.8872 / 92.0096 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.973 (corr skip/tower=0.306), h1=0.989 (corr skip/tower=0.295), h2=0.975 (corr skip/tower=0.282).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9861, long_above 0.5218, short_below 0.4874, median 0.5040. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.01% | +5.47 | +3.99% | 524 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.98% .. +7.14%) | +0.11% | +0.18 | | |

The random null enters at the strategy's rate (0.0585 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 84% on net Sharpe and 85% on gross return.
