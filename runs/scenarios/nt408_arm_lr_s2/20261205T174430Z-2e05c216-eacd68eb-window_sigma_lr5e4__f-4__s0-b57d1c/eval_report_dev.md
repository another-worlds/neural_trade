# Evaluation report - dev split - run `20261205T174430Z-2e05c216-eacd68eb-window_sigma_lr5e4__f-4__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5336 | 0.5263 | 0.5036 |
| accuracy | 0.5185 | 0.5227 | 0.5196 |
| balanced accuracy | 0.5190 | 0.5226 | 0.5196 |
| precision (up) | 0.5104 | 0.5224 | 0.5207 |
| recall / sensitivity (up) | 0.5529 | 0.5489 | 0.5232 |
| specificity (down) | 0.4851 | 0.4964 | 0.5161 |
| F1 (up) | 0.5308 | 0.5353 | 0.5219 |
| MCC | 0.0381 | 0.0453 | 0.0393 |
| AUC | 0.5275 | 0.5345 | 0.5346 |
| AUC unmasked (every bar that moved, no deadband) | 0.5228 | 0.5328 | 0.5350 |
| Brier | 0.2494 | 0.2492 | 0.2490 |
| ECE (positive class) | 0.0092 | 0.0058 | 0.0009 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2415 / 2317 / 2183 / 1953 | 2690 / 2459 / 2424 / 2211 | 2711 / 2495 / 2661 / 2471 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.3063 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0023 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5029 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0014 |
| Gaussian readout of the raw heads: calls up | 0.2073 | 0.3343 | 0.3063 |
| Gaussian readout of the raw heads: MCC | 0.0332 | 0.0340 | 0.0023 |
| Gaussian readout of the raw heads: AUC | 0.5007 | 0.5162 | 0.5029 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2513 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0089 | 0.0226 | 0.0479 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 87.95 | 107.81 | 124.69 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.71 |
| MAE ($), raw heads | 60.67 | 74.61 | 86.70 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| skill vs zero, raw heads | -0.0003 | -0.0064 | -0.0188 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| EV, raw heads | 0.0011 | -0.0044 | -0.0155 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0338 | 0.0181 | -0.0093 |
| corr, Spearman, raw heads | 0.0162 | 0.0179 | -0.0025 |
| mean predicted ($), served | 0.00 | 0.00 | -0.03 |
| mean predicted ($), raw heads | -2.29 | -3.31 | -5.03 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.1782 | 0.3171 | 0.2881 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0063 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.72 | 54.94 | 63.39 |
| CRPSS vs constant variance | 0.0559 | 0.0510 | 0.0490 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.8050 | 6.0122 | 6.1634 |
| PIT KS | 0.0352 | 0.0332 | 0.0334 |
| var / err^2 Spearman | 0.3329 | 0.3169 | 0.3195 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8958 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.94 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0151 | [-0.0147, 0.0415] | NOISE |
| h1 | 0.0419 | [0.0126, 0.0713] | WORKS |
| h2 | 0.0467 | [0.0126, 0.0795] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.006) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7732 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7787 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.5956 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5111 | 0.5772 | 0.5999 | 0.3409 |
| expected if the two signs were independent | 0.4739 | 0.4873 | 0.4963 | 0.2771 |

- P(up) unanimity (all three horizons call the same side): 0.7504

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0381 vs 0.0405 (-0.0024): does not beat, noise (boot z -0.49) | 0.0453 vs 0.0507 (-0.0053): does not beat, noise (boot z -0.69) | 0.0393 vs 0.0409 (-0.0016): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/auc | 0.5275 vs 0.5252 (+0.0023): beats, noise (boot z +0.65) | 0.5345 vs 0.5308 (+0.0037): beats, noise (boot z +0.84) | 0.5346 vs 0.5261 (+0.0085): beats, noise (boot z +1.52) |
| logreg_lags | direction/brier | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.41) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.29) | 0.2490 vs 0.2494 (+0.0004): beats, noise (DM z +1.01) |
| logreg_lags | direction/ece_pos | 0.0092 vs 0.0108 (+0.0015): beats, noise (boot z +0.59) | 0.0058 vs 0.0098 (+0.0040): beats, noise (boot z +1.31) | 0.0009 vs 0.0047 (+0.0038): beats, noise (boot z +1.12) |
| logreg_lags | direction/acc | 0.5185 vs 0.5201 (-0.0016): does not beat, noise (DM z -0.62) | 0.5227 vs 0.5253 (-0.0027): does not beat, noise (DM z -0.73) | 0.5196 vs 0.5204 (-0.0008): does not beat, noise (DM z -0.16) |
| logreg_lags | direction/bal_acc | 0.5190 vs 0.5202 (-0.0012): does not beat, noise (boot z -0.50) | 0.5226 vs 0.5253 (-0.0027): does not beat, noise (boot z -0.69) | 0.5196 vs 0.5204 (-0.0008): does not beat, noise (boot z -0.18) |
| contrarian | direction/mcc | 0.0381 vs 0.0385 (-0.0005): does not beat, noise (boot z -0.04) | 0.0453 vs 0.0359 (+0.0094): beats, noise (boot z +0.63) | 0.0393 vs 0.0339 (+0.0054): beats, noise (boot z +0.35) |
| contrarian | direction/auc | 0.5275 vs 0.5223 (+0.0052): beats, noise (boot z +0.75) | 0.5345 vs 0.5263 (+0.0082): beats, noise (boot z +1.05) | 0.5346 vs 0.5240 (+0.0106): beats, noise (boot z +1.29) |
| contrarian | direction/brier | 0.2494 vs 0.2498 (+0.0004): beats, noise (DM z +1.15) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.66) | 0.2490 vs 0.2495 (+0.0005): beats, noise (DM z +1.21) |
| contrarian | direction/ece_pos | 0.0092 vs 0.0104 (+0.0012): beats, noise (boot z +0.30) | 0.0058 vs 0.0039 (-0.0019): does not beat, noise (boot z -0.40) | 0.0009 vs 0.0028 (+0.0019): beats, noise (boot z +0.43) |
| contrarian | direction/acc | 0.5185 vs 0.5192 (-0.0007): does not beat, noise (DM z -0.10) | 0.5227 vs 0.5180 (+0.0047): beats, noise (DM z +0.62) | 0.5196 vs 0.5168 (+0.0028): beats, noise (DM z +0.36) |
| contrarian | direction/bal_acc | 0.5190 vs 0.5193 (-0.0003): does not beat, noise (boot z -0.04) | 0.5226 vs 0.5180 (+0.0047): beats, noise (boot z +0.63) | 0.5196 vs 0.5169 (+0.0027): beats, noise (boot z +0.35) |
| class_prior | direction/mcc | 0.0381 vs 0.0000 (+0.0381): beats, noise (boot z +1.73) | 0.0453 vs 0.0000 (+0.0453): beats (boot z +1.98) | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.59) |
| class_prior | direction/auc | 0.5275 vs 0.5000 (+0.0275): beats (boot z +1.99) | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.40) | 0.5346 vs 0.5000 (+0.0346): beats (boot z +2.18) |
| class_prior | direction/brier | 0.2494 vs 0.2500 (+0.0006): beats, noise (DM z +1.25) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.48) | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.39) |
| class_prior | direction/ece_pos | 0.0092 vs 0.0078 (-0.0014): does not beat, noise (boot z -0.29) | 0.0058 vs 0.0001 (-0.0057): does not beat, noise (boot z -0.89) | 0.0009 vs 0.0019 (+0.0011): beats, noise (boot z +0.20) |
| class_prior | direction/acc | 0.5185 vs 0.4926 (+0.0259): beats, noise (DM z +1.55) | 0.5227 vs 0.5009 (+0.0218): beats, noise (DM z +1.18) | 0.5196 vs 0.4987 (+0.0209): beats, noise (DM z +0.95) |
| class_prior | direction/bal_acc | 0.5190 vs 0.5000 (+0.0190): beats, noise (boot z +1.72) | 0.5226 vs 0.5000 (+0.0226): beats (boot z +1.98) | 0.5196 vs 0.5000 (+0.0196): beats, noise (boot z +1.59) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.49) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.71 vs 85.71 (-0.00, -0.00%): does not beat, noise (DM z -0.56) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.77) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.71 vs 85.74 (+0.02, +0.03%): beats, noise (DM z +0.52) |
| const_var | variance/crps | 44.72 vs 47.37 (+2.65, +5.59%): beats (DM z +12.66) | 54.94 vs 57.89 (+2.95, +5.10%): beats (DM z +9.77) | 63.39 vs 66.66 (+3.27, +4.90%): beats (DM z +8.12) |
| const_var | variance/nll | 5.8050 vs 5.9261 (+0.1211): beats (DM z +4.43) | 6.0122 vs 6.1233 (+0.1111): beats (DM z +3.55) | 6.1634 vs 6.2611 (+0.0977): beats (DM z +2.76) |
| const_var | variance/pit_ks | 0.0352 vs 0.1063 (+0.0711): beats (boot z +10.31) | 0.0332 vs 0.1055 (+0.0723): beats (boot z +10.51) | 0.0334 vs 0.1009 (+0.0675): beats (boot z +9.27) |
| const_var | variance/corr_var_err2_spearman | 0.3329 vs 0.0000 (+0.3329): beats (boot z +12.27) | 0.3169 vs 0.0000 (+0.3169): beats (boot z +11.14) | 0.3195 vs 0.0000 (+0.3195): beats (boot z +10.39) |
| rv_gauss | variance/crps | 44.72 vs 44.59 (-0.13, -0.30%): does not beat, significantly worse (DM z -2.18) | 54.94 vs 54.83 (-0.10, -0.19%): does not beat, noise (DM z -1.26) | 63.39 vs 63.32 (-0.07, -0.12%): does not beat, noise (DM z -0.84) |
| rv_gauss | variance/nll | 5.8050 vs 5.8784 (+0.0734): beats (DM z +3.51) | 6.0122 vs 6.0907 (+0.0786): beats (DM z +3.34) | 6.1634 vs 6.2328 (+0.0694): beats (DM z +3.13) |
| rv_gauss | variance/pit_ks | 0.0352 vs 0.0261 (-0.0091): does not beat, noise (boot z -1.09) | 0.0332 vs 0.0267 (-0.0065): does not beat, noise (boot z -0.74) | 0.0334 vs 0.0246 (-0.0088): does not beat, noise (boot z -1.00) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3329 vs 0.3373 (-0.0044): does not beat, significantly worse (boot z -2.22) | 0.3169 vs 0.3188 (-0.0018): does not beat, noise (boot z -1.16) | 0.3195 vs 0.3207 (-0.0012): does not beat, noise (boot z -0.88) |
| har | variance/crps | 44.72 vs 44.28 (-0.44, -1.00%): does not beat, significantly worse (DM z -5.90) | 54.94 vs 54.40 (-0.54, -0.98%): does not beat, significantly worse (DM z -5.05) | 63.39 vs 62.77 (-0.63, -1.00%): does not beat, significantly worse (DM z -4.76) |
| har | variance/nll | 5.8050 vs 5.7795 (-0.0255): does not beat, significantly worse (DM z -2.14) | 6.0122 vs 5.9815 (-0.0307): does not beat, significantly worse (DM z -2.03) | 6.1634 vs 6.1226 (-0.0409): does not beat, significantly worse (DM z -2.46) |
| har | variance/pit_ks | 0.0352 vs 0.0172 (-0.0181): does not beat, significantly worse (boot z -4.33) | 0.0332 vs 0.0166 (-0.0166): does not beat, significantly worse (boot z -4.57) | 0.0334 vs 0.0214 (-0.0120): does not beat, significantly worse (boot z -4.42) |
| har | variance/corr_var_err2_spearman | 0.3329 vs 0.3574 (-0.0245): does not beat, significantly worse (boot z -3.77) | 0.3169 vs 0.3401 (-0.0232): does not beat, significantly worse (boot z -3.08) | 0.3195 vs 0.3431 (-0.0237): does not beat, significantly worse (boot z -2.49) |

## Backtest (costs included)

- n_trades: 626
- total_return: 0.0004
- sharpe_net: 0.1797
- sharpe_gross: 0.1797
- sortino: 0.2439
- max_drawdown: 0.0266
- hit_rate: 0.6262
- hit_rate_gross: 0.6262
- profit_factor: 1.0013
- avg_hold_bars: 9.5032
- exposure: 0.4006
- turnover: 1244.4833
- fees_paid: 0.0000
- traded_notional: 12444932.5177
- breakeven_cost_bps: 0.0069
- gross_edge_per_trade_bps: 0.0176
- costs_paid: 0.0000
- gross_pnl: 4.3223
- net_pnl: 4.3223

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 33.5838, indicator 153.4266 (clip 20).
Clipped steps over the run: main 6.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.4451 / 14.4699 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1194 / 4.1596 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.6749 / 3.6440 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.2482 / 16.6430 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 26.2961 / 73.4885 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.6647 / 22.7751 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.9449 / 22.1687 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 33.5838 / 153.4266 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.420), h1=0.991 (corr skip/tower=0.295), h2=0.975 (corr skip/tower=0.410).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7152, long_above 0.5255, short_below 0.4753, median 0.5001. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.04% | +0.18 | +2.66% | 626 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.91% .. +5.09%) | -0.02% | -0.02 | | |

The random null enters at the strategy's rate (0.0703 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 50% of its seeds on net return, 50% on net Sharpe and 50% on gross return.
