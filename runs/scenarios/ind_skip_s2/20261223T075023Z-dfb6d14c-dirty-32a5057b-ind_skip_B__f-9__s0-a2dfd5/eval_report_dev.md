# Evaluation report - dev split - run `20261223T075023Z-dfb6d14c-dirty-32a5057b-ind_skip_B__f-9__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10777 | 11541 | 11943 |
| n_eff of the scored moves (n scored // bars ahead) | 1077 | 769 | 597 |
| true up-rate | 0.4981 | 0.5011 | 0.5020 |
| calls up (predicted up-rate) | 0.5913 | 0.6191 | 0.6279 |
| accuracy | 0.5268 | 0.5295 | 0.5289 |
| balanced accuracy | 0.5271 | 0.5292 | 0.5284 |
| precision (up) | 0.5210 | 0.5247 | 0.5246 |
| recall / sensitivity (up) | 0.6185 | 0.6483 | 0.6562 |
| specificity (down) | 0.4358 | 0.4102 | 0.4006 |
| F1 (up) | 0.5656 | 0.5800 | 0.5831 |
| MCC | 0.0552 | 0.0602 | 0.0588 |
| AUC | 0.5383 | 0.5415 | 0.5406 |
| AUC unmasked (every bar that moved, no deadband) | 0.5351 | 0.5380 | 0.5354 |
| Brier | 0.2490 | 0.2488 | 0.2489 |
| ECE (positive class) | 0.0102 | 0.0127 | 0.0119 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0019 | 0.0011 | 0.0020 |
| TP / FP / TN / FN | 3320 / 3052 / 2357 / 2048 | 3749 / 3396 / 2362 / 2034 | 3934 / 3565 / 2383 / 2061 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6250 | 0.6818 | 0.7239 |
| Gaussian readout of the raw heads: MCC | 0.0509 | 0.0361 | 0.0461 |
| Gaussian readout of the raw heads: AUC | 0.5336 | 0.5294 | 0.5268 |
| Gaussian readout of the raw heads: Brier | 0.2494 | 0.2499 | 0.2516 |
| Gaussian readout of the raw heads: ECE | 0.0164 | 0.0259 | 0.0335 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 145.45 | 177.09 | 203.56 |
| RMSE ($), raw heads | 145.48 | 177.93 | 205.57 |
| RMSE ($), zero prediction | 145.45 | 177.09 | 203.56 |
| MAE ($), served | 98.27 | 119.90 | 137.99 |
| MAE ($), raw heads | 98.11 | 120.00 | 138.58 |
| MAE ($), zero prediction | 98.27 | 119.90 | 137.99 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0005 | -0.0094 | -0.0199 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0012 | -0.0068 | -0.0145 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0503 | 0.0149 | -0.0058 |
| corr, Spearman, raw heads | 0.0533 | 0.0338 | 0.0353 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 4.63 | 7.16 | 12.33 |
| mean realised ($) | -1.38 | -2.11 | -2.81 |
| share predicted up, raw heads | 0.6126 | 0.6730 | 0.7077 |
| share realised up | 0.5010 | 0.5003 | 0.5092 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 72.33 | 88.32 | 101.69 |
| CRPSS vs constant variance | 0.0441 | 0.0408 | 0.0422 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0495 | 0.0460 | 0.0445 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0439 | 0.0401 | 0.0380 |
| NLL | 6.2851 | 6.5124 | 6.6769 |
| PIT KS | 0.0513 | 0.0532 | 0.0481 |
| var / err^2 Spearman | 0.3650 | 0.3466 | 0.3371 |
| coverage of the 90% interval | 0.9098 | 0.9104 | 0.9055 |
| width of the 90% interval ($) | 459.40 | 565.42 | 654.02 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0191 | [-0.0141, 0.0497] | NOISE |
| h1 | 0.0149 | [-0.0198, 0.0486] | NOISE |
| h2 | 0.0249 | [-0.0098, 0.0582] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7532 | n/a (beta = 0: served delta is 0) | 0.5938 |
| abs(d h1) <= abs(d h2) | 0.7011 | n/a (beta = 0: served delta is 0) | 0.5682 |
| full chain h0 <= h1 <= h2 | 0.4981 | n/a (beta = 0: served delta is 0) | 0.3015 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6723 | 0.6956 | 0.7556 | 0.5224 |
| expected if the two signs were independent | 0.5192 | 0.5380 | 0.5514 | 0.3485 |

- P(up) unanimity (all three horizons call the same side): 0.8987

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0552 vs 0.0500 (+0.0051): beats, noise (boot z +0.34) | 0.0602 vs 0.0579 (+0.0023): beats, noise (boot z +0.13) | 0.0588 vs 0.0419 (+0.0169): beats, noise (boot z +0.91) |
| logreg_lags | direction/auc | 0.5383 vs 0.5361 (+0.0022): beats, noise (boot z +0.29) | 0.5415 vs 0.5365 (+0.0050): beats, noise (boot z +0.64) | 0.5406 vs 0.5335 (+0.0071): beats, noise (boot z +0.78) |
| logreg_lags | direction/brier | 0.2490 vs 0.2491 (+0.0001): beats, noise (DM z +0.29) | 0.2488 vs 0.2492 (+0.0003): beats, noise (DM z +0.50) | 0.2489 vs 0.2493 (+0.0004): beats, noise (DM z +0.55) |
| logreg_lags | direction/ece_pos | 0.0102 vs 0.0101 (-0.0001): does not beat, noise (boot z -0.04) | 0.0127 vs 0.0122 (-0.0005): does not beat, noise (boot z -0.08) | 0.0119 vs 0.0123 (+0.0004): beats, noise (boot z +0.06) |
| logreg_lags | direction/acc | 0.5268 vs 0.5234 (+0.0033): beats, noise (DM z +0.46) | 0.5295 vs 0.5270 (+0.0025): beats, noise (DM z +0.29) | 0.5289 vs 0.5201 (+0.0088): beats, noise (DM z +0.93) |
| logreg_lags | direction/bal_acc | 0.5271 vs 0.5240 (+0.0031): beats, noise (boot z +0.43) | 0.5292 vs 0.5266 (+0.0027): beats, noise (boot z +0.32) | 0.5284 vs 0.5194 (+0.0090): beats, noise (boot z +1.02) |
| contrarian | direction/mcc | 0.0552 vs 0.0299 (+0.0252): beats, noise (boot z +1.14) | 0.0602 vs 0.0222 (+0.0380): beats, noise (boot z +1.82) | 0.0588 vs 0.0443 (+0.0145): beats, noise (boot z +0.71) |
| contrarian | direction/auc | 0.5383 vs 0.5276 (+0.0107): beats, noise (boot z +0.94) | 0.5415 vs 0.5331 (+0.0083): beats, noise (boot z +0.82) | 0.5406 vs 0.5318 (+0.0088): beats, noise (boot z +0.88) |
| contrarian | direction/brier | 0.2490 vs 0.2497 (+0.0007): beats, noise (DM z +1.19) | 0.2488 vs 0.2494 (+0.0006): beats, noise (DM z +0.74) | 0.2489 vs 0.2491 (+0.0002): beats, noise (DM z +0.31) |
| contrarian | direction/ece_pos | 0.0102 vs 0.0120 (+0.0018): beats, noise (boot z +0.37) | 0.0127 vs 0.0155 (+0.0028): beats, noise (boot z +0.48) | 0.0119 vs 0.0156 (+0.0037): beats, noise (boot z +0.70) |
| contrarian | direction/acc | 0.5268 vs 0.5121 (+0.0147): beats, noise (DM z +1.32) | 0.5295 vs 0.5098 (+0.0197): beats, noise (DM z +1.79) | 0.5289 vs 0.5206 (+0.0084): beats, noise (DM z +0.80) |
| contrarian | direction/bal_acc | 0.5271 vs 0.5130 (+0.0141): beats, noise (boot z +1.35) | 0.5292 vs 0.5092 (+0.0200): beats (boot z +2.04) | 0.5284 vs 0.5196 (+0.0088): beats, noise (boot z +0.90) |
| class_prior | direction/mcc | 0.0552 vs 0.0000 (+0.0552): beats (boot z +2.51) | 0.0602 vs 0.0000 (+0.0602): beats (boot z +2.44) | 0.0588 vs 0.0000 (+0.0588): beats (boot z +2.24) |
| class_prior | direction/auc | 0.5383 vs 0.5000 (+0.0383): beats (boot z +2.71) | 0.5415 vs 0.5000 (+0.0415): beats (boot z +2.61) | 0.5406 vs 0.5000 (+0.0406): beats (boot z +2.42) |
| class_prior | direction/brier | 0.2490 vs 0.2501 (+0.0011): beats, noise (DM z +1.61) | 0.2488 vs 0.2502 (+0.0013): beats, noise (DM z +1.34) | 0.2489 vs 0.2502 (+0.0013): beats, noise (DM z +1.16) |
| class_prior | direction/ece_pos | 0.0102 vs 0.0107 (+0.0005): beats, noise (boot z +0.12) | 0.0127 vs 0.0127 (+0.0000): beats, noise (boot z +0.00) | 0.0119 vs 0.0126 (+0.0007): beats, noise (boot z +0.12) |
| class_prior | direction/acc | 0.5268 vs 0.4981 (+0.0287): beats (DM z +2.01) | 0.5295 vs 0.5011 (+0.0284): beats, noise (DM z +1.82) | 0.5289 vs 0.5020 (+0.0270): beats, noise (DM z +1.61) |
| class_prior | direction/bal_acc | 0.5271 vs 0.5000 (+0.0271): beats (boot z +2.52) | 0.5292 vs 0.5000 (+0.0292): beats (boot z +2.45) | 0.5284 vs 0.5000 (+0.0284): beats (boot z +2.25) |
| zero_delta | delta/rmse | 145.45 vs 145.45 (+0.00, +0.00%): does not beat | 177.09 vs 177.09 (+0.00, +0.00%): does not beat | 203.56 vs 203.56 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): does not beat | 119.90 vs 119.90 (+0.00, +0.00%): does not beat | 137.99 vs 137.99 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 145.45 vs 145.46 (+0.01, +0.01%): beats, noise (DM z +0.53) | 177.09 vs 177.11 (+0.02, +0.01%): beats, noise (DM z +0.54) | 203.56 vs 203.59 (+0.03, +0.02%): beats, noise (DM z +0.54) |
| mean_delta | delta/mae | 98.27 vs 98.27 (+0.00, +0.00%): beats, noise (DM z +0.11) | 119.90 vs 119.91 (+0.00, +0.00%): beats, noise (DM z +0.12) | 137.99 vs 137.97 (-0.02, -0.02%): does not beat, noise (DM z -0.45) |
| const_var | variance/crps | 72.33 vs 75.66 (+3.34, +4.41%): beats (DM z +11.67) | 88.32 vs 92.07 (+3.75, +4.08%): beats (DM z +9.16) | 101.69 vs 106.16 (+4.48, +4.22%): beats (DM z +8.23) |
| const_var | variance/nll | 6.2851 vs 6.4033 (+0.1183): beats (DM z +4.87) | 6.5124 vs 6.6017 (+0.0893): beats (DM z +2.34) | 6.6769 vs 6.7425 (+0.0656): beats, noise (DM z +1.26) |
| const_var | variance/pit_ks | 0.0513 vs 0.0921 (+0.0408): beats (boot z +6.79) | 0.0532 vs 0.0974 (+0.0442): beats (boot z +6.76) | 0.0481 vs 0.0982 (+0.0502): beats (boot z +7.66) |
| const_var | variance/corr_var_err2_spearman | 0.3650 vs 0.0000 (+0.3650): beats (boot z +15.44) | 0.3466 vs 0.0000 (+0.3466): beats (boot z +14.24) | 0.3371 vs 0.0000 (+0.3371): beats (boot z +13.08) |
| rv_gauss | variance/crps | 72.33 vs 72.34 (+0.01, +0.02%): beats, noise (DM z +0.07) | 88.32 vs 88.38 (+0.07, +0.07%): beats, noise (DM z +0.28) | 101.69 vs 102.13 (+0.44, +0.43%): beats, noise (DM z +1.50) |
| rv_gauss | variance/nll | 6.2851 vs 6.3593 (+0.0743): beats (DM z +2.69) | 6.5124 vs 6.6013 (+0.0889): beats (DM z +2.02) | 6.6769 vs 6.7809 (+0.1040): beats, noise (DM z +1.82) |
| rv_gauss | variance/pit_ks | 0.0513 vs 0.0202 (-0.0311): does not beat, significantly worse (boot z -7.47) | 0.0532 vs 0.0189 (-0.0344): does not beat, significantly worse (boot z -5.80) | 0.0481 vs 0.0205 (-0.0276): does not beat, significantly worse (boot z -3.94) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3650 vs 0.3428 (+0.0222): beats (boot z +2.60) | 0.3466 vs 0.3201 (+0.0265): beats (boot z +2.47) | 0.3371 vs 0.3006 (+0.0365): beats (boot z +3.15) |
| har | variance/crps | 72.33 vs 71.92 (-0.41, -0.57%): does not beat, significantly worse (DM z -2.95) | 88.32 vs 87.84 (-0.48, -0.54%): does not beat, significantly worse (DM z -2.54) | 101.69 vs 101.44 (-0.24, -0.24%): does not beat, noise (DM z -1.01) |
| har | variance/nll | 6.2851 vs 6.2999 (+0.0148): beats, noise (DM z +0.72) | 6.5124 vs 6.5269 (+0.0144): beats, noise (DM z +0.39) | 6.6769 vs 6.6951 (+0.0182): beats, noise (DM z +0.36) |
| har | variance/pit_ks | 0.0513 vs 0.0292 (-0.0221): does not beat, significantly worse (boot z -7.11) | 0.0532 vs 0.0309 (-0.0223): does not beat, significantly worse (boot z -5.32) | 0.0481 vs 0.0320 (-0.0161): does not beat, significantly worse (boot z -4.23) |
| har | variance/corr_var_err2_spearman | 0.3650 vs 0.3593 (+0.0057): beats, noise (boot z +0.73) | 0.3466 vs 0.3402 (+0.0064): beats, noise (boot z +0.63) | 0.3371 vs 0.3245 (+0.0126): beats, noise (boot z +1.12) |

## Backtest (costs included)

- n_trades: 560
- total_return: 0.0218
- sharpe_net: 2.1576
- sharpe_gross: 2.1576
- sortino: 2.9123
- max_drawdown: 0.0963
- hit_rate: 0.5804
- hit_rate_gross: 0.5804
- profit_factor: 1.0390
- avg_hold_bars: 11.7768
- exposure: 0.4441
- turnover: 1143.0483
- fees_paid: 0.0000
- traded_notional: 11429722.0484
- breakeven_cost_bps: 0.3820
- gross_edge_per_trade_bps: 0.4235
- costs_paid: 0.0000
- gross_pnl: 218.2989
- net_pnl: 218.2989

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3725, indicator 110.4347 (clip 20).
Clipped steps over the run: main 1.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3725 / 4.9726 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3113.0000 / 3419.0000 / 3605.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9830 / 2.5837 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3130.0000 / 3413.0000 / 3629.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.6033 / 10.9991 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3072.0000 / 3374.0000 / 3564.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.3265 / 21.5542 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3751.0000 / 4079.0000 / 4273.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.2457 / 65.4707 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3098.0000 / 3449.0000 / 3600.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.3367 / 68.2676 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3057.0000 / 3440.0000 / 3650.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.2117 / 110.4347 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3200.0000 / 3586.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.4508 / 48.7389 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3104.0000 / 3391.0000 / 3608.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.999 (corr skip/tower=-0.027), h1=0.997 (corr skip/tower=-0.074), h2=0.985 (corr skip/tower=0.204).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-17T18:47:00 .. 2026-02-28T02:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.067, long_above 0.5529, short_below 0.4635, median 0.5091. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.18% | +2.16 | +9.63% | 560 |
| buy and hold | -2.97% | -1.73 | +8.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.98% .. +7.57%) | -1.12% | -1.08 | | |

The random null enters at the strategy's rate (0.0678 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 76% on net Sharpe and 77% on gross return.
