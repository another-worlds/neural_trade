# Evaluation report - dev split - run `20261223T100303Z-178c72fd-dirty-d56cc376-default_R10__f-2__s9-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9328 | 10401 | 10940 |
| n_eff of the scored moves (n scored // bars ahead) | 932 | 693 | 547 |
| true up-rate | 0.4870 | 0.4832 | 0.4804 |
| calls up (predicted up-rate) | 0.5108 | 0.5995 | 0.7341 |
| accuracy | 0.5259 | 0.5186 | 0.5151 |
| balanced accuracy | 0.5262 | 0.5220 | 0.5243 |
| precision (up) | 0.5127 | 0.5015 | 0.4969 |
| recall / sensitivity (up) | 0.5378 | 0.6222 | 0.7593 |
| specificity (down) | 0.5147 | 0.4218 | 0.2892 |
| F1 (up) | 0.5249 | 0.5554 | 0.6007 |
| MCC | 0.0525 | 0.0448 | 0.0549 |
| AUC | 0.5391 | 0.5288 | 0.5476 |
| AUC unmasked (every bar that moved, no deadband) | 0.5342 | 0.5254 | 0.5368 |
| Brier | 0.2495 | 0.2497 | 0.2496 |
| ECE (positive class) | 0.0202 | 0.0174 | 0.0228 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0130 | 0.0168 | 0.0196 |
| TP / FP / TN / FN | 2443 / 2322 / 2463 / 2100 | 3127 / 3108 / 2267 / 1899 | 3991 / 4040 / 1644 / 1265 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.6757 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0268 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5146 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0203 |
| Gaussian readout of the raw heads: calls up | 0.6765 | 0.6347 | 0.6757 |
| Gaussian readout of the raw heads: MCC | 0.0439 | 0.0159 | 0.0268 |
| Gaussian readout of the raw heads: AUC | 0.5181 | 0.5087 | 0.5146 |
| Gaussian readout of the raw heads: Brier | 0.2584 | 0.2657 | 0.2695 |
| Gaussian readout of the raw heads: ECE | 0.0713 | 0.1026 | 0.1156 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 85.33 | 106.47 | 124.62 |
| RMSE ($), raw heads | 88.13 | 112.65 | 130.87 |
| RMSE ($), zero prediction | 85.33 | 106.47 | 124.61 |
| MAE ($), served | 57.38 | 71.81 | 84.11 |
| MAE ($), raw heads | 59.25 | 75.98 | 89.59 |
| MAE ($), zero prediction | 57.38 | 71.81 | 84.11 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0667 | -0.1194 | -0.1030 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0000 |
| EV, raw heads | -0.0584 | -0.1067 | -0.0857 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0252 | -0.0521 | -0.0062 |
| corr, Spearman, raw heads | 0.0160 | 0.0001 | 0.0056 |
| mean predicted ($), served | 0.00 | 0.00 | 0.14 |
| mean predicted ($), raw heads | 5.64 | 8.88 | 12.19 |
| mean realised ($) | -2.53 | -3.79 | -5.03 |
| share predicted up, raw heads | 0.6796 | 0.6354 | 0.6735 |
| share realised up | 0.4876 | 0.4843 | 0.4800 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0111 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 42.44 | 52.78 | 61.92 |
| CRPSS vs constant variance | 0.0511 | 0.0532 | 0.0530 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0665 | 0.0626 | 0.0610 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0613 | 0.0574 | 0.0560 |
| NLL | 5.7149 | 5.9344 | 6.0972 |
| PIT KS | 0.0685 | 0.0604 | 0.0549 |
| var / err^2 Spearman | 0.3909 | 0.3894 | 0.3701 |
| coverage of the 90% interval | 0.8932 | 0.8914 | 0.8887 |
| width of the 90% interval ($) | 254.92 | 317.73 | 369.04 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0377 | [-0.0003, 0.0791] | NOISE |
| h1 | 0.0142 | [-0.0276, 0.0557] | NOISE |
| h2 | 0.0466 | [0.0033, 0.0924] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.011) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8190 | n/a (beta = 0: served delta is 0) | 0.6235 |
| abs(d h1) <= abs(d h2) | 0.8132 | n/a (beta = 0: served delta is 0) | 0.5924 |
| full chain h0 <= h1 <= h2 | 0.6641 | n/a (beta = 0: served delta is 0) | 0.3450 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7315 | 0.8631 | 0.8365 | 0.6234 |
| expected if the two signs were independent | 0.5011 | 0.5293 | 0.5864 | 0.3628 |

- P(up) unanimity (all three horizons call the same side): 0.7254

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0525 vs 0.0564 (-0.0039): does not beat, noise (boot z -0.29) | 0.0448 vs 0.0558 (-0.0110): does not beat, noise (boot z -0.59) | 0.0549 vs 0.0801 (-0.0252): does not beat, noise (boot z -1.13) |
| logreg_lags | direction/auc | 0.5391 vs 0.5376 (+0.0015): beats, noise (boot z +0.29) | 0.5288 vs 0.5398 (-0.0109): does not beat, noise (boot z -1.18) | 0.5476 vs 0.5527 (-0.0050): does not beat, noise (boot z -0.51) |
| logreg_lags | direction/brier | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.14) | 0.2497 vs 0.2487 (-0.0009): does not beat, noise (DM z -0.90) | 0.2496 vs 0.2481 (-0.0014): does not beat, noise (DM z -1.21) |
| logreg_lags | direction/ece_pos | 0.0202 vs 0.0189 (-0.0013): does not beat, noise (boot z -0.11) | 0.0174 vs 0.0239 (+0.0066): beats, noise (boot z +0.68) | 0.0228 vs 0.0265 (+0.0037): beats, noise (boot z +0.53) |
| logreg_lags | direction/acc | 0.5259 vs 0.5263 (-0.0003): does not beat, noise (DM z -0.05) | 0.5186 vs 0.5248 (-0.0062): does not beat, noise (DM z -0.63) | 0.5151 vs 0.5374 (-0.0223): does not beat, noise (DM z -1.78) |
| logreg_lags | direction/bal_acc | 0.5262 vs 0.5280 (-0.0017): does not beat, noise (boot z -0.26) | 0.5220 vs 0.5276 (-0.0056): does not beat, noise (boot z -0.61) | 0.5243 vs 0.5398 (-0.0155): does not beat, noise (boot z -1.47) |
| contrarian | direction/mcc | 0.0525 vs 0.0297 (+0.0228): beats, noise (boot z +1.32) | 0.0448 vs 0.0599 (-0.0151): does not beat, noise (boot z -0.79) | 0.0549 vs 0.0871 (-0.0322): does not beat, noise (boot z -1.67) |
| contrarian | direction/auc | 0.5391 vs 0.5216 (+0.0175): beats (boot z +2.01) | 0.5288 vs 0.5457 (-0.0169): does not beat, noise (boot z -1.67) | 0.5476 vs 0.5651 (-0.0175): does not beat, noise (boot z -1.80) |
| contrarian | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.66) | 0.2497 vs 0.2486 (-0.0011): does not beat, noise (DM z -1.14) | 0.2496 vs 0.2473 (-0.0023): does not beat, significantly worse (DM z -2.11) |
| contrarian | direction/ece_pos | 0.0202 vs 0.0182 (-0.0020): does not beat, noise (boot z -0.14) | 0.0174 vs 0.0239 (+0.0065): beats, noise (boot z +0.71) | 0.0228 vs 0.0257 (+0.0030): beats, noise (boot z +0.53) |
| contrarian | direction/acc | 0.5259 vs 0.5121 (+0.0138): beats, noise (DM z +1.54) | 0.5186 vs 0.5251 (-0.0065): does not beat, noise (DM z -0.65) | 0.5151 vs 0.5387 (-0.0236): does not beat, significantly worse (DM z -2.16) |
| contrarian | direction/bal_acc | 0.5262 vs 0.5146 (+0.0117): beats, noise (boot z +1.35) | 0.5220 vs 0.5291 (-0.0072): does not beat, noise (boot z -0.76) | 0.5243 vs 0.5427 (-0.0184): does not beat, significantly worse (boot z -2.02) |
| class_prior | direction/mcc | 0.0525 vs 0.0000 (+0.0525): beats (boot z +1.97) | 0.0448 vs 0.0000 (+0.0448): beats, noise (boot z +1.77) | 0.0549 vs 0.0000 (+0.0549): beats (boot z +2.06) |
| class_prior | direction/auc | 0.5391 vs 0.5000 (+0.0391): beats (boot z +2.34) | 0.5288 vs 0.5000 (+0.0288): beats, noise (boot z +1.66) | 0.5476 vs 0.5000 (+0.0476): beats (boot z +2.65) |
| class_prior | direction/brier | 0.2495 vs 0.2502 (+0.0007): beats (DM z +2.58) | 0.2497 vs 0.2504 (+0.0007): beats (DM z +2.08) | 0.2496 vs 0.2504 (+0.0008): beats (DM z +2.81) |
| class_prior | direction/ece_pos | 0.0202 vs 0.0195 (-0.0007): does not beat, noise (boot z -0.05) | 0.0174 vs 0.0254 (+0.0080): beats, noise (boot z +0.65) | 0.0228 vs 0.0279 (+0.0051): beats, noise (boot z +0.46) |
| class_prior | direction/acc | 0.5259 vs 0.4870 (+0.0389): beats (DM z +2.12) | 0.5186 vs 0.4832 (+0.0354): beats, noise (DM z +1.95) | 0.5151 vs 0.4804 (+0.0346): beats (DM z +2.30) |
| class_prior | direction/bal_acc | 0.5262 vs 0.5000 (+0.0262): beats (boot z +1.97) | 0.5220 vs 0.5000 (+0.0220): beats, noise (boot z +1.77) | 0.5243 vs 0.5000 (+0.0243): beats (boot z +2.05) |
| zero_delta | delta/rmse | 85.33 vs 85.33 (+0.00, +0.00%): does not beat | 106.47 vs 106.47 (+0.00, +0.00%): does not beat | 124.62 vs 124.61 (-0.01, -0.01%): does not beat, noise (DM z -0.48) |
| zero_delta | delta/mae | 57.38 vs 57.38 (+0.00, +0.00%): does not beat | 71.81 vs 71.81 (+0.00, +0.00%): does not beat | 84.11 vs 84.11 (+0.00, +0.00%): beats, noise (DM z +0.03) |
| mean_delta | delta/rmse | 85.33 vs 85.36 (+0.03, +0.03%): beats, noise (DM z +1.36) | 106.47 vs 106.52 (+0.05, +0.04%): beats, noise (DM z +1.30) | 124.62 vs 124.68 (+0.06, +0.05%): beats, noise (DM z +1.14) |
| mean_delta | delta/mae | 57.38 vs 57.40 (+0.02, +0.04%): beats, noise (DM z +1.48) | 71.81 vs 71.86 (+0.04, +0.06%): beats, noise (DM z +1.45) | 84.11 vs 84.18 (+0.07, +0.09%): beats, noise (DM z +1.70) |
| const_var | variance/crps | 42.44 vs 44.73 (+2.29, +5.11%): beats (DM z +12.43) | 52.78 vs 55.74 (+2.97, +5.32%): beats (DM z +11.57) | 61.92 vs 65.38 (+3.47, +5.30%): beats (DM z +10.11) |
| const_var | variance/nll | 5.7149 vs 5.8741 (+0.1592): beats (DM z +10.45) | 5.9344 vs 6.0958 (+0.1614): beats (DM z +8.99) | 6.0972 vs 6.2535 (+0.1564): beats (DM z +7.19) |
| const_var | variance/pit_ks | 0.0685 vs 0.1067 (+0.0383): beats (boot z +7.01) | 0.0604 vs 0.1052 (+0.0449): beats (boot z +8.17) | 0.0549 vs 0.1056 (+0.0508): beats (boot z +8.45) |
| const_var | variance/corr_var_err2_spearman | 0.3909 vs 0.0000 (+0.3909): beats (boot z +14.39) | 0.3894 vs 0.0000 (+0.3894): beats (boot z +13.63) | 0.3701 vs 0.0000 (+0.3701): beats (boot z +11.82) |
| rv_gauss | variance/crps | 42.44 vs 41.98 (-0.46, -1.09%): does not beat, significantly worse (DM z -4.32) | 52.78 vs 52.54 (-0.24, -0.45%): does not beat, noise (DM z -1.60) | 61.92 vs 61.72 (-0.20, -0.32%): does not beat, noise (DM z -0.96) |
| rv_gauss | variance/nll | 5.7149 vs 5.7358 (+0.0209): beats, noise (DM z +0.93) | 5.9344 vs 5.9959 (+0.0615): beats (DM z +2.09) | 6.0972 vs 6.1935 (+0.0963): beats (DM z +2.39) |
| rv_gauss | variance/pit_ks | 0.0685 vs 0.0257 (-0.0428): does not beat, significantly worse (boot z -5.55) | 0.0604 vs 0.0275 (-0.0328): does not beat, significantly worse (boot z -3.48) | 0.0549 vs 0.0299 (-0.0250): does not beat, significantly worse (boot z -2.33) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3909 vs 0.4048 (-0.0139): does not beat, noise (boot z -1.70) | 0.3894 vs 0.3881 (+0.0013): beats, noise (boot z +0.17) | 0.3701 vs 0.3750 (-0.0049): does not beat, noise (boot z -0.51) |
| har | variance/crps | 42.44 vs 41.75 (-0.69, -1.65%): does not beat, significantly worse (DM z -7.46) | 52.78 vs 52.25 (-0.52, -1.00%): does not beat, significantly worse (DM z -4.34) | 61.92 vs 61.40 (-0.52, -0.85%): does not beat, significantly worse (DM z -3.49) |
| har | variance/nll | 5.7149 vs 5.6838 (-0.0311): does not beat, significantly worse (DM z -2.02) | 5.9344 vs 5.9297 (-0.0047): does not beat, noise (DM z -0.28) | 6.0972 vs 6.1107 (+0.0135): beats, noise (DM z +0.65) |
| har | variance/pit_ks | 0.0685 vs 0.0228 (-0.0457): does not beat, significantly worse (boot z -9.13) | 0.0604 vs 0.0234 (-0.0370): does not beat, significantly worse (boot z -5.98) | 0.0549 vs 0.0275 (-0.0274): does not beat, significantly worse (boot z -4.21) |
| har | variance/corr_var_err2_spearman | 0.3909 vs 0.4186 (-0.0277): does not beat, significantly worse (boot z -3.40) | 0.3894 vs 0.4026 (-0.0132): does not beat, noise (boot z -1.82) | 0.3701 vs 0.3871 (-0.0170): does not beat, noise (boot z -1.78) |

## Backtest (costs included)

- n_trades: 410
- total_return: 0.0539
- sharpe_net: 6.9603
- sharpe_gross: 6.9603
- sortino: 9.7353
- max_drawdown: 0.0388
- hit_rate: 0.4585
- hit_rate_gross: 0.4585
- profit_factor: 1.1530
- avg_hold_bars: 11.9537
- exposure: 0.3301
- turnover: 861.3250
- fees_paid: 0.0000
- traded_notional: 8613395.7805
- breakeven_cost_bps: 1.2521
- gross_edge_per_trade_bps: 1.3090
- costs_paid: 0.0000
- gross_pnl: 539.2425
- net_pnl: 539.2425

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 40.6023, indicator 55.1082 (clip 20).
Clipped steps over the run: main 7.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 40.6023 / 12.8330 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3184.0000 / 3559.0000 / 3832.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7419 / 4.1926 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3240.0000 / 3555.0000 / 3807.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 17.7367 / 15.6140 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3184.0000 / 3534.0000 / 3798.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.2988 / 9.9976 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3905.0000 / 4367.0000 / 4602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.6443 / 32.4189 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3240.0000 / 3580.0000 / 3789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.5966 / 55.1082 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3319.0000 / 3637.0000 / 3870.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.9004 / 46.7494 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3367.0000 / 3697.0000 / 3973.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.7010 / 27.0190 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3234.0000 / 3569.0000 / 3840.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 27.1490 / 34.6416 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3285.0000 / 3605.0000 / 3843.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.771 (corr skip/tower=0.242), h1=0.544 (corr skip/tower=0.305), h2=0.640 (corr skip/tower=0.261).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6714, long_above 0.5090, short_below 0.4931, median 0.5019. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.39% | +6.96 | +3.88% | 410 |
| buy and hold | -6.87% | -6.75 | +10.30% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.09% .. +5.88%) | +0.27% | +0.51 | | |

The random null enters at the strategy's rate (0.0412 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 92% of its seeds on net return, 86% on net Sharpe and 92% on gross return.
