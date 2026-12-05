# Evaluation report - dev split - run `20261205T184544Z-c72b368d-f325c381-control__f-4__s0-12c749`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5408 | 0.5906 | 0.4775 |
| accuracy | 0.5203 | 0.5234 | 0.5165 |
| balanced accuracy | 0.5209 | 0.5232 | 0.5166 |
| precision (up) | 0.5119 | 0.5206 | 0.5186 |
| recall / sensitivity (up) | 0.5620 | 0.6138 | 0.4940 |
| specificity (down) | 0.4798 | 0.4327 | 0.5392 |
| F1 (up) | 0.5358 | 0.5633 | 0.5060 |
| MCC | 0.0420 | 0.0473 | 0.0332 |
| AUC | 0.5292 | 0.5348 | 0.5276 |
| AUC unmasked (every bar that moved, no deadband) | 0.5232 | 0.5343 | 0.5301 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0103 | 0.0148 | 0.0068 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2455 / 2341 / 2159 / 1913 | 3008 / 2770 / 2113 / 1893 | 2560 / 2376 / 2780 / 2622 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2287 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0124 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5028 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0104 |
| Gaussian readout of the raw heads: calls up | 0.0706 | 0.2028 | 0.2287 |
| Gaussian readout of the raw heads: MCC | 0.0244 | 0.0286 | -0.0124 |
| Gaussian readout of the raw heads: AUC | 0.5320 | 0.5381 | 0.5028 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2499 | 0.2543 |
| Gaussian readout of the raw heads: ECE | 0.0356 | 0.0307 | 0.0595 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.27 | 107.75 | 124.83 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.73 |
| MAE ($), raw heads | 60.94 | 74.41 | 87.06 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0076 | -0.0052 | -0.0211 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | 0.0021 | 0.0008 | -0.0130 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0502 | 0.0485 | 0.0123 |
| corr, Spearman, raw heads | 0.0431 | 0.0605 | 0.0041 |
| mean predicted ($), served | 0.00 | 0.00 | -0.75 |
| mean predicted ($), raw heads | -7.51 | -6.68 | -8.95 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0728 | 0.2291 | 0.2377 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0840 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.00 | 55.27 | 63.87 |
| CRPSS vs constant variance | 0.0501 | 0.0453 | 0.0419 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7892 | 5.9995 | 6.1520 |
| PIT KS | 0.0655 | 0.0677 | 0.0707 |
| var / err^2 Spearman | 0.3467 | 0.3217 | 0.3264 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8957 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.84 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0277 | [-0.0022, 0.0549] | NOISE |
| h1 | 0.0317 | [0.0006, 0.0610] | WORKS |
| h2 | 0.0243 | [-0.0102, 0.0588] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.084) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5095 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7828 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.3807 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4811 | 0.5341 | 0.6345 | 0.3397 |
| expected if the two signs were independent | 0.4433 | 0.4367 | 0.4990 | 0.2631 |

- P(up) unanimity (all three horizons call the same side): 0.7873

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0420 vs 0.0405 (+0.0015): beats, noise (boot z +0.22) | 0.0473 vs 0.0507 (-0.0034): does not beat, noise (boot z -0.38) | 0.0332 vs 0.0409 (-0.0077): does not beat, noise (boot z -0.77) |
| logreg_lags | direction/auc | 0.5292 vs 0.5252 (+0.0040): beats, noise (boot z +1.84) | 0.5348 vs 0.5308 (+0.0040): beats, noise (boot z +1.30) | 0.5276 vs 0.5261 (+0.0015): beats, noise (boot z +0.30) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.48) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.29) |
| logreg_lags | direction/ece_pos | 0.0103 vs 0.0108 (+0.0005): beats, noise (boot z +0.08) | 0.0148 vs 0.0098 (-0.0050): does not beat, noise (boot z -0.93) | 0.0068 vs 0.0047 (-0.0021): does not beat, noise (boot z -0.56) |
| logreg_lags | direction/acc | 0.5203 vs 0.5201 (+0.0002): beats, noise (DM z +0.06) | 0.5234 vs 0.5253 (-0.0019): does not beat, noise (DM z -0.39) | 0.5165 vs 0.5204 (-0.0039): does not beat, noise (DM z -0.72) |
| logreg_lags | direction/bal_acc | 0.5209 vs 0.5202 (+0.0007): beats, noise (boot z +0.20) | 0.5232 vs 0.5253 (-0.0021): does not beat, noise (boot z -0.46) | 0.5166 vs 0.5204 (-0.0038): does not beat, noise (boot z -0.78) |
| contrarian | direction/mcc | 0.0420 vs 0.0385 (+0.0034): beats, noise (boot z +0.27) | 0.0473 vs 0.0359 (+0.0113): beats, noise (boot z +0.77) | 0.0332 vs 0.0339 (-0.0006): does not beat, noise (boot z -0.04) |
| contrarian | direction/auc | 0.5292 vs 0.5223 (+0.0069): beats, noise (boot z +1.21) | 0.5348 vs 0.5263 (+0.0085): beats, noise (boot z +1.32) | 0.5276 vs 0.5240 (+0.0036): beats, noise (boot z +0.38) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.82) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.10) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.02) |
| contrarian | direction/ece_pos | 0.0103 vs 0.0104 (+0.0001): beats, noise (boot z +0.02) | 0.0148 vs 0.0039 (-0.0109): does not beat, noise (boot z -1.41) | 0.0068 vs 0.0028 (-0.0040): does not beat, noise (boot z -0.71) |
| contrarian | direction/acc | 0.5203 vs 0.5192 (+0.0011): beats, noise (DM z +0.16) | 0.5234 vs 0.5180 (+0.0054): beats, noise (DM z +0.67) | 0.5165 vs 0.5168 (-0.0003): does not beat, noise (DM z -0.03) |
| contrarian | direction/bal_acc | 0.5209 vs 0.5193 (+0.0016): beats, noise (boot z +0.26) | 0.5232 vs 0.5180 (+0.0053): beats, noise (boot z +0.72) | 0.5166 vs 0.5169 (-0.0003): does not beat, noise (boot z -0.04) |
| class_prior | direction/mcc | 0.0420 vs 0.0000 (+0.0420): beats, noise (boot z +1.88) | 0.0473 vs 0.0000 (+0.0473): beats (boot z +2.08) | 0.0332 vs 0.0000 (+0.0332): beats, noise (boot z +1.36) |
| class_prior | direction/auc | 0.5292 vs 0.5000 (+0.0292): beats (boot z +2.14) | 0.5348 vs 0.5000 (+0.0348): beats (boot z +2.43) | 0.5276 vs 0.5000 (+0.0276): beats, noise (boot z +1.80) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.61) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.81) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.35) |
| class_prior | direction/ece_pos | 0.0103 vs 0.0078 (-0.0024): does not beat, noise (boot z -0.32) | 0.0148 vs 0.0001 (-0.0147): does not beat, noise (boot z -1.54) | 0.0068 vs 0.0019 (-0.0048): does not beat, noise (boot z -0.74) |
| class_prior | direction/acc | 0.5203 vs 0.4926 (+0.0277): beats, noise (DM z +1.66) | 0.5234 vs 0.5009 (+0.0225): beats, noise (DM z +1.32) | 0.5165 vs 0.4987 (+0.0178): beats, noise (DM z +0.85) |
| class_prior | direction/bal_acc | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.88) | 0.5232 vs 0.5000 (+0.0232): beats (boot z +2.08) | 0.5166 vs 0.5000 (+0.0166): beats, noise (boot z +1.36) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.01, -0.01%): does not beat, noise (DM z -0.16) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.73 vs 85.71 (-0.02, -0.02%): does not beat, noise (DM z -0.46) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.03, +0.03%): beats, noise (DM z +0.65) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.73 vs 85.74 (+0.00, +0.01%): beats, noise (DM z +0.13) |
| const_var | variance/crps | 45.00 vs 47.37 (+2.37, +5.01%): beats (DM z +13.96) | 55.27 vs 57.89 (+2.62, +4.53%): beats (DM z +12.22) | 63.87 vs 66.66 (+2.79, +4.19%): beats (DM z +11.07) |
| const_var | variance/nll | 5.7892 vs 5.9261 (+0.1369): beats (DM z +10.47) | 5.9995 vs 6.1233 (+0.1238): beats (DM z +8.96) | 6.1520 vs 6.2611 (+0.1091): beats (DM z +7.86) |
| const_var | variance/pit_ks | 0.0655 vs 0.1063 (+0.0408): beats (boot z +8.18) | 0.0677 vs 0.1055 (+0.0379): beats (boot z +8.70) | 0.0707 vs 0.1009 (+0.0302): beats (boot z +7.91) |
| const_var | variance/corr_var_err2_spearman | 0.3467 vs 0.0000 (+0.3467): beats (boot z +13.34) | 0.3217 vs 0.0000 (+0.3217): beats (boot z +11.46) | 0.3264 vs 0.0000 (+0.3264): beats (boot z +10.82) |
| rv_gauss | variance/crps | 45.00 vs 44.59 (-0.41, -0.91%): does not beat, significantly worse (DM z -3.40) | 55.27 vs 54.83 (-0.43, -0.79%): does not beat, significantly worse (DM z -2.52) | 63.87 vs 63.32 (-0.55, -0.87%): does not beat, significantly worse (DM z -2.32) |
| rv_gauss | variance/nll | 5.7892 vs 5.8784 (+0.0893): beats (DM z +2.19) | 5.9995 vs 6.0907 (+0.0913): beats, noise (DM z +1.94) | 6.1520 vs 6.2328 (+0.0809): beats, noise (DM z +1.66) |
| rv_gauss | variance/pit_ks | 0.0655 vs 0.0261 (-0.0394): does not beat, significantly worse (boot z -4.75) | 0.0677 vs 0.0267 (-0.0410): does not beat, significantly worse (boot z -4.64) | 0.0707 vs 0.0246 (-0.0461): does not beat, significantly worse (boot z -4.86) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3467 vs 0.3373 (+0.0094): beats, noise (boot z +1.22) | 0.3217 vs 0.3188 (+0.0029): beats, noise (boot z +0.32) | 0.3264 vs 0.3207 (+0.0057): beats, noise (boot z +0.53) |
| har | variance/crps | 45.00 vs 44.28 (-0.72, -1.62%): does not beat, significantly worse (DM z -6.94) | 55.27 vs 54.40 (-0.86, -1.59%): does not beat, significantly worse (DM z -6.20) | 63.87 vs 62.77 (-1.10, -1.76%): does not beat, significantly worse (DM z -6.08) |
| har | variance/nll | 5.7892 vs 5.7795 (-0.0097): does not beat, noise (DM z -0.62) | 5.9995 vs 5.9815 (-0.0180): does not beat, noise (DM z -1.14) | 6.1520 vs 6.1226 (-0.0294): does not beat, noise (DM z -1.70) |
| har | variance/pit_ks | 0.0655 vs 0.0172 (-0.0483): does not beat, significantly worse (boot z -9.54) | 0.0677 vs 0.0166 (-0.0511): does not beat, significantly worse (boot z -10.01) | 0.0707 vs 0.0214 (-0.0493): does not beat, significantly worse (boot z -9.71) |
| har | variance/corr_var_err2_spearman | 0.3467 vs 0.3574 (-0.0106): does not beat, noise (boot z -1.36) | 0.3217 vs 0.3401 (-0.0184): does not beat, significantly worse (boot z -1.97) | 0.3264 vs 0.3431 (-0.0168): does not beat, noise (boot z -1.62) |

## Backtest (costs included)

- n_trades: 444
- total_return: 0.0360
- sharpe_net: 5.8321
- sharpe_gross: 5.8321
- sortino: 7.9834
- max_drawdown: 0.0342
- hit_rate: 0.6577
- hit_rate_gross: 0.6577
- profit_factor: 1.1287
- avg_hold_bars: 9.3694
- exposure: 0.2801
- turnover: 899.9829
- fees_paid: 0.0000
- traded_notional: 8999822.3833
- breakeven_cost_bps: 0.7993
- gross_edge_per_trade_bps: 0.8110
- costs_paid: 0.0000
- gross_pnl: 359.6878
- net_pnl: 359.6878

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 220.5013, indicator 1454.5294 (clip 20).
Clipped steps over the run: main 2.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 4.2711 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7837 / 10.3436 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7008 / 6.3537 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.9799 / 89.1119 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 17.7110 / 20.6283 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 220.5013 / 1454.5294 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.231), h1=0.992 (corr skip/tower=0.102), h2=0.967 (corr skip/tower=0.021).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8946, long_above 0.5148, short_below 0.4832, median 0.5002. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.60% | +5.83 | +3.42% | 444 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.84% .. +4.66%) | -0.05% | -0.06 | | |

The random null enters at the strategy's rate (0.0415 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 87% on net Sharpe and 89% on gross return.
