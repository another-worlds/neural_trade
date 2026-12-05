# Evaluation report - dev split - run `20261205T183946Z-c72b368d-d09ddca7-control__f-4__s0-faf2cd`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5404 | 0.5905 | 0.4793 |
| accuracy | 0.5214 | 0.5237 | 0.5180 |
| balanced accuracy | 0.5220 | 0.5235 | 0.5180 |
| precision (up) | 0.5129 | 0.5209 | 0.5201 |
| recall / sensitivity (up) | 0.5627 | 0.6140 | 0.4973 |
| specificity (down) | 0.4813 | 0.4331 | 0.5388 |
| F1 (up) | 0.5367 | 0.5636 | 0.5084 |
| MCC | 0.0442 | 0.0479 | 0.0361 |
| AUC | 0.5286 | 0.5349 | 0.5285 |
| AUC unmasked (every bar that moved, no deadband) | 0.5225 | 0.5344 | 0.5303 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0113 | 0.0151 | 0.0082 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2458 / 2334 / 2166 / 1910 | 3009 / 2768 / 2115 / 1892 | 2577 / 2378 / 2778 / 2605 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2411 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | -0.0055 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5110 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0084 |
| Gaussian readout of the raw heads: calls up | 0.0883 | 0.2186 | 0.2411 |
| Gaussian readout of the raw heads: MCC | 0.0042 | 0.0364 | -0.0055 |
| Gaussian readout of the raw heads: AUC | 0.5208 | 0.5365 | 0.5110 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2499 | 0.2538 |
| Gaussian readout of the raw heads: ECE | 0.0368 | 0.0291 | 0.0576 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.26 | 107.70 | 124.72 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.72 |
| MAE ($), raw heads | 61.00 | 74.39 | 86.87 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| skill vs zero, raw heads | -0.0073 | -0.0043 | -0.0193 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | 0.0010 | 0.0010 | -0.0111 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0412 | 0.0488 | 0.0190 |
| corr, Spearman, raw heads | 0.0313 | 0.0581 | 0.0206 |
| mean predicted ($), served | 0.00 | 0.00 | -0.88 |
| mean predicted ($), raw heads | -6.89 | -6.25 | -9.00 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0881 | 0.2388 | 0.2492 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0983 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.94 | 55.22 | 63.80 |
| CRPSS vs constant variance | 0.0512 | 0.0462 | 0.0429 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7883 | 5.9983 | 6.1508 |
| PIT KS | 0.0636 | 0.0640 | 0.0691 |
| var / err^2 Spearman | 0.3458 | 0.3215 | 0.3272 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8960 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.73 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0172 | [-0.0136, 0.0441] | NOISE |
| h1 | 0.0318 | [0.0015, 0.0611] | WORKS |
| h2 | 0.0238 | [-0.0118, 0.0582] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.098) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5099 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.8105 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.3984 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4833 | 0.5468 | 0.6387 | 0.3440 |
| expected if the two signs were independent | 0.4462 | 0.4392 | 0.4977 | 0.2643 |

- P(up) unanimity (all three horizons call the same side): 0.7895

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0442 vs 0.0405 (+0.0037): beats, noise (boot z +0.56) | 0.0479 vs 0.0507 (-0.0028): does not beat, noise (boot z -0.32) | 0.0361 vs 0.0409 (-0.0048): does not beat, noise (boot z -0.49) |
| logreg_lags | direction/auc | 0.5286 vs 0.5252 (+0.0034): beats, noise (boot z +1.64) | 0.5349 vs 0.5308 (+0.0041): beats, noise (boot z +1.39) | 0.5285 vs 0.5261 (+0.0024): beats, noise (boot z +0.50) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.03) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.46) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.19) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0108 (-0.0005): does not beat, noise (boot z -0.08) | 0.0151 vs 0.0098 (-0.0053): does not beat, noise (boot z -0.97) | 0.0082 vs 0.0047 (-0.0035): does not beat, noise (boot z -0.83) |
| logreg_lags | direction/acc | 0.5214 vs 0.5201 (+0.0014): beats, noise (DM z +0.38) | 0.5237 vs 0.5253 (-0.0016): does not beat, noise (DM z -0.33) | 0.5180 vs 0.5204 (-0.0024): does not beat, noise (DM z -0.45) |
| logreg_lags | direction/bal_acc | 0.5220 vs 0.5202 (+0.0018): beats, noise (boot z +0.54) | 0.5235 vs 0.5253 (-0.0018): does not beat, noise (boot z -0.41) | 0.5180 vs 0.5204 (-0.0024): does not beat, noise (boot z -0.49) |
| contrarian | direction/mcc | 0.0442 vs 0.0385 (+0.0057): beats, noise (boot z +0.45) | 0.0479 vs 0.0359 (+0.0119): beats, noise (boot z +0.84) | 0.0361 vs 0.0339 (+0.0023): beats, noise (boot z +0.13) |
| contrarian | direction/auc | 0.5286 vs 0.5223 (+0.0064): beats, noise (boot z +1.11) | 0.5349 vs 0.5263 (+0.0087): beats, noise (boot z +1.36) | 0.5285 vs 0.5240 (+0.0045): beats, noise (boot z +0.48) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.82) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.08) | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.06) |
| contrarian | direction/ece_pos | 0.0113 vs 0.0104 (-0.0009): does not beat, noise (boot z -0.13) | 0.0151 vs 0.0039 (-0.0112): does not beat, noise (boot z -1.43) | 0.0082 vs 0.0028 (-0.0054): does not beat, noise (boot z -0.90) |
| contrarian | direction/acc | 0.5214 vs 0.5192 (+0.0023): beats, noise (DM z +0.32) | 0.5237 vs 0.5180 (+0.0057): beats, noise (DM z +0.71) | 0.5180 vs 0.5168 (+0.0012): beats, noise (DM z +0.13) |
| contrarian | direction/bal_acc | 0.5220 vs 0.5193 (+0.0028): beats, noise (boot z +0.44) | 0.5235 vs 0.5180 (+0.0056): beats, noise (boot z +0.78) | 0.5180 vs 0.5169 (+0.0011): beats, noise (boot z +0.13) |
| class_prior | direction/mcc | 0.0442 vs 0.0000 (+0.0442): beats (boot z +1.98) | 0.0479 vs 0.0000 (+0.0479): beats (boot z +2.11) | 0.0361 vs 0.0000 (+0.0361): beats, noise (boot z +1.48) |
| class_prior | direction/auc | 0.5286 vs 0.5000 (+0.0286): beats (boot z +2.09) | 0.5349 vs 0.5000 (+0.0349): beats (boot z +2.44) | 0.5285 vs 0.5000 (+0.0285): beats, noise (boot z +1.86) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.59) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.83) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.44) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0078 (-0.0035): does not beat, noise (boot z -0.43) | 0.0151 vs 0.0001 (-0.0150): does not beat, noise (boot z -1.55) | 0.0082 vs 0.0019 (-0.0062): does not beat, noise (boot z -0.88) |
| class_prior | direction/acc | 0.5214 vs 0.4926 (+0.0289): beats, noise (DM z +1.72) | 0.5237 vs 0.5009 (+0.0228): beats, noise (DM z +1.34) | 0.5180 vs 0.4987 (+0.0192): beats, noise (DM z +0.92) |
| class_prior | direction/bal_acc | 0.5220 vs 0.5000 (+0.0220): beats (boot z +1.98) | 0.5235 vs 0.5000 (+0.0235): beats (boot z +2.11) | 0.5180 vs 0.5000 (+0.0180): beats, noise (boot z +1.48) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.00, -0.00%): does not beat, noise (DM z -0.02) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.72 vs 85.71 (-0.01, -0.01%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.73) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.72 vs 85.74 (+0.01, +0.02%): beats, noise (DM z +0.35) |
| const_var | variance/crps | 44.94 vs 47.37 (+2.43, +5.12%): beats (DM z +14.49) | 55.22 vs 57.89 (+2.67, +4.62%): beats (DM z +12.39) | 63.80 vs 66.66 (+2.86, +4.29%): beats (DM z +11.30) |
| const_var | variance/nll | 5.7883 vs 5.9261 (+0.1378): beats (DM z +10.44) | 5.9983 vs 6.1233 (+0.1249): beats (DM z +8.84) | 6.1508 vs 6.2611 (+0.1103): beats (DM z +7.79) |
| const_var | variance/pit_ks | 0.0636 vs 0.1063 (+0.0427): beats (boot z +8.60) | 0.0640 vs 0.1055 (+0.0415): beats (boot z +9.42) | 0.0691 vs 0.1009 (+0.0317): beats (boot z +8.15) |
| const_var | variance/corr_var_err2_spearman | 0.3458 vs 0.0000 (+0.3458): beats (boot z +13.12) | 0.3215 vs 0.0000 (+0.3215): beats (boot z +11.44) | 0.3272 vs 0.0000 (+0.3272): beats (boot z +10.86) |
| rv_gauss | variance/crps | 44.94 vs 44.59 (-0.35, -0.79%): does not beat, significantly worse (DM z -3.11) | 55.22 vs 54.83 (-0.38, -0.70%): does not beat, significantly worse (DM z -2.29) | 63.80 vs 63.32 (-0.49, -0.77%): does not beat, significantly worse (DM z -2.09) |
| rv_gauss | variance/nll | 5.7883 vs 5.8784 (+0.0901): beats (DM z +2.23) | 5.9983 vs 6.0907 (+0.0924): beats (DM z +1.98) | 6.1508 vs 6.2328 (+0.0820): beats, noise (DM z +1.69) |
| rv_gauss | variance/pit_ks | 0.0636 vs 0.0261 (-0.0375): does not beat, significantly worse (boot z -4.49) | 0.0640 vs 0.0267 (-0.0373): does not beat, significantly worse (boot z -4.20) | 0.0691 vs 0.0246 (-0.0445): does not beat, significantly worse (boot z -4.63) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3458 vs 0.3373 (+0.0084): beats, noise (boot z +1.16) | 0.3215 vs 0.3188 (+0.0028): beats, noise (boot z +0.31) | 0.3272 vs 0.3207 (+0.0065): beats, noise (boot z +0.62) |
| har | variance/crps | 44.94 vs 44.28 (-0.66, -1.50%): does not beat, significantly worse (DM z -6.83) | 55.22 vs 54.40 (-0.81, -1.50%): does not beat, significantly worse (DM z -6.07) | 63.80 vs 62.77 (-1.04, -1.65%): does not beat, significantly worse (DM z -5.89) |
| har | variance/nll | 5.7883 vs 5.7795 (-0.0088): does not beat, noise (DM z -0.58) | 5.9983 vs 5.9815 (-0.0169): does not beat, noise (DM z -1.10) | 6.1508 vs 6.1226 (-0.0282): does not beat, noise (DM z -1.68) |
| har | variance/pit_ks | 0.0636 vs 0.0172 (-0.0464): does not beat, significantly worse (boot z -9.27) | 0.0640 vs 0.0166 (-0.0474): does not beat, significantly worse (boot z -9.47) | 0.0691 vs 0.0214 (-0.0477): does not beat, significantly worse (boot z -9.19) |
| har | variance/corr_var_err2_spearman | 0.3458 vs 0.3574 (-0.0116): does not beat, noise (boot z -1.53) | 0.3215 vs 0.3401 (-0.0185): does not beat, significantly worse (boot z -2.04) | 0.3272 vs 0.3431 (-0.0159): does not beat, noise (boot z -1.60) |

## Backtest (costs included)

- n_trades: 440
- total_return: 0.0355
- sharpe_net: 5.7699
- sharpe_gross: 5.7699
- sortino: 7.9303
- max_drawdown: 0.0362
- hit_rate: 0.6455
- hit_rate_gross: 0.6455
- profit_factor: 1.1253
- avg_hold_bars: 9.4864
- exposure: 0.2811
- turnover: 889.8645
- fees_paid: 0.0000
- traded_notional: 8898615.8660
- breakeven_cost_bps: 0.7986
- gross_edge_per_trade_bps: 0.8090
- costs_paid: 0.0000
- gross_pnl: 355.3388
- net_pnl: 355.3388

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 76.6958 (clip 20).
Clipped steps over the run: main 4.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 7.8947 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7198 / 0.5474 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.0033 / 20.3137 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.1417 / 21.8991 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.8404 / 76.6958 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.1965 / 41.1127 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.221), h1=0.992 (corr skip/tower=0.105), h2=0.966 (corr skip/tower=0.030).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8667, long_above 0.5151, short_below 0.4832, median 0.5002. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.55% | +5.77 | +3.62% | 440 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.16% .. +4.44%) | -0.04% | -0.04 | | |

The random null enters at the strategy's rate (0.0412 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 85% on net Sharpe and 89% on gross return.
