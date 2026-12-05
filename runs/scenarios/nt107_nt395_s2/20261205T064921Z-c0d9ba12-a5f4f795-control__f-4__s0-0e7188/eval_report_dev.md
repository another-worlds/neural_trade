# Evaluation report - dev split - run `20261205T064921Z-c0d9ba12-a5f4f795-control__f-4__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5388 | 0.5865 | 0.4836 |
| accuracy | 0.5217 | 0.5228 | 0.5178 |
| balanced accuracy | 0.5222 | 0.5226 | 0.5178 |
| precision (up) | 0.5132 | 0.5202 | 0.5197 |
| recall / sensitivity (up) | 0.5614 | 0.6091 | 0.5014 |
| specificity (down) | 0.4831 | 0.4362 | 0.5343 |
| F1 (up) | 0.5362 | 0.5611 | 0.5104 |
| MCC | 0.0446 | 0.0460 | 0.0357 |
| AUC | 0.5287 | 0.5341 | 0.5272 |
| AUC unmasked (every bar that moved, no deadband) | 0.5227 | 0.5338 | 0.5295 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0115 | 0.0142 | 0.0080 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2452 / 2326 / 2174 / 1916 | 2985 / 2753 / 2130 / 1916 | 2598 / 2401 / 2755 / 2584 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2503 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0084 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5081 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0052 |
| Gaussian readout of the raw heads: calls up | 0.0763 | 0.2103 | 0.2503 |
| Gaussian readout of the raw heads: MCC | 0.0268 | 0.0447 | 0.0084 |
| Gaussian readout of the raw heads: AUC | 0.5278 | 0.5389 | 0.5081 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2497 | 0.2538 |
| Gaussian readout of the raw heads: ECE | 0.0321 | 0.0292 | 0.0496 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.47 | 123.54 |
| RMSE ($), raw heads | 88.19 | 107.63 | 124.70 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.74 |
| MAE ($), raw heads | 60.88 | 74.30 | 86.93 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0001 |
| skill vs zero, raw heads | -0.0059 | -0.0031 | -0.0189 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | 0.0023 | 0.0023 | -0.0121 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0508 | 0.0553 | 0.0158 |
| corr, Spearman, raw heads | 0.0472 | 0.0674 | 0.0130 |
| mean predicted ($), served | 0.00 | 0.00 | -0.97 |
| mean predicted ($), raw heads | -6.83 | -6.25 | -8.08 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0801 | 0.2288 | 0.2652 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1197 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.93 | 55.19 | 63.81 |
| CRPSS vs constant variance | 0.0515 | 0.0466 | 0.0427 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7868 | 5.9965 | 6.1502 |
| PIT KS | 0.0627 | 0.0638 | 0.0691 |
| var / err^2 Spearman | 0.3473 | 0.3215 | 0.3272 |
| coverage of the 90% interval | 0.8930 | 0.8931 | 0.8961 |
| width of the 90% interval ($) | 264.29 | 329.73 | 381.73 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0190 | [-0.0104, 0.0460] | NOISE |
| h1 | 0.0316 | [0.0003, 0.0607] | WORKS |
| h2 | 0.0206 | [-0.0140, 0.0561] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.120) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5075 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.8084 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.3983 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4853 | 0.5396 | 0.6376 | 0.3403 |
| expected if the two signs were independent | 0.4465 | 0.4385 | 0.4960 | 0.2615 |

- P(up) unanimity (all three horizons call the same side): 0.7918

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0446 vs 0.0405 (+0.0041): beats, noise (boot z +0.62) | 0.0460 vs 0.0507 (-0.0047): does not beat, noise (boot z -0.55) | 0.0357 vs 0.0409 (-0.0052): does not beat, noise (boot z -0.53) |
| logreg_lags | direction/auc | 0.5287 vs 0.5252 (+0.0035): beats, noise (boot z +1.67) | 0.5341 vs 0.5308 (+0.0033): beats, noise (boot z +1.15) | 0.5272 vs 0.5261 (+0.0011): beats, noise (boot z +0.23) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.04) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.49) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.27) |
| logreg_lags | direction/ece_pos | 0.0115 vs 0.0108 (-0.0007): does not beat, noise (boot z -0.10) | 0.0142 vs 0.0098 (-0.0045): does not beat, noise (boot z -0.86) | 0.0080 vs 0.0047 (-0.0033): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/acc | 0.5217 vs 0.5201 (+0.0016): beats, noise (DM z +0.44) | 0.5228 vs 0.5253 (-0.0026): does not beat, noise (DM z -0.54) | 0.5178 vs 0.5204 (-0.0026): does not beat, noise (DM z -0.49) |
| logreg_lags | direction/bal_acc | 0.5222 vs 0.5202 (+0.0020): beats, noise (boot z +0.60) | 0.5226 vs 0.5253 (-0.0027): does not beat, noise (boot z -0.64) | 0.5178 vs 0.5204 (-0.0026): does not beat, noise (boot z -0.53) |
| contrarian | direction/mcc | 0.0446 vs 0.0385 (+0.0061): beats, noise (boot z +0.47) | 0.0460 vs 0.0359 (+0.0100): beats, noise (boot z +0.70) | 0.0357 vs 0.0339 (+0.0018): beats, noise (boot z +0.11) |
| contrarian | direction/auc | 0.5287 vs 0.5223 (+0.0065): beats, noise (boot z +1.12) | 0.5341 vs 0.5263 (+0.0078): beats, noise (boot z +1.24) | 0.5272 vs 0.5240 (+0.0032): beats, noise (boot z +0.34) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.85) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.12) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0115 vs 0.0104 (-0.0011): does not beat, noise (boot z -0.15) | 0.0142 vs 0.0039 (-0.0103): does not beat, noise (boot z -1.37) | 0.0080 vs 0.0028 (-0.0052): does not beat, noise (boot z -0.88) |
| contrarian | direction/acc | 0.5217 vs 0.5192 (+0.0025): beats, noise (DM z +0.35) | 0.5228 vs 0.5180 (+0.0048): beats, noise (DM z +0.61) | 0.5178 vs 0.5168 (+0.0010): beats, noise (DM z +0.11) |
| contrarian | direction/bal_acc | 0.5222 vs 0.5193 (+0.0030): beats, noise (boot z +0.46) | 0.5226 vs 0.5180 (+0.0047): beats, noise (boot z +0.66) | 0.5178 vs 0.5169 (+0.0009): beats, noise (boot z +0.11) |
| class_prior | direction/mcc | 0.0446 vs 0.0000 (+0.0446): beats (boot z +2.00) | 0.0460 vs 0.0000 (+0.0460): beats (boot z +2.03) | 0.0357 vs 0.0000 (+0.0357): beats, noise (boot z +1.47) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.10) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.39) | 0.5272 vs 0.5000 (+0.0272): beats, noise (boot z +1.78) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.60) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.80) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.37) |
| class_prior | direction/ece_pos | 0.0115 vs 0.0078 (-0.0036): does not beat, noise (boot z -0.45) | 0.0142 vs 0.0001 (-0.0141): does not beat, noise (boot z -1.51) | 0.0080 vs 0.0019 (-0.0061): does not beat, noise (boot z -0.87) |
| class_prior | direction/acc | 0.5217 vs 0.4926 (+0.0291): beats, noise (DM z +1.74) | 0.5228 vs 0.5009 (+0.0219): beats, noise (DM z +1.28) | 0.5178 vs 0.4987 (+0.0191): beats, noise (DM z +0.90) |
| class_prior | direction/bal_acc | 0.5222 vs 0.5000 (+0.0222): beats (boot z +2.00) | 0.5226 vs 0.5000 (+0.0226): beats (boot z +2.03) | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.47) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.54 vs 123.54 (-0.01, -0.01%): does not beat, noise (DM z -0.11) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.74 vs 85.71 (-0.03, -0.03%): does not beat, noise (DM z -0.48) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.54 vs 123.58 (+0.03, +0.03%): beats, noise (DM z +0.54) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.74 vs 85.74 (-0.00, -0.00%): does not beat, noise (DM z -0.06) |
| const_var | variance/crps | 44.93 vs 47.37 (+2.44, +5.15%): beats (DM z +14.31) | 55.19 vs 57.89 (+2.70, +4.66%): beats (DM z +12.28) | 63.81 vs 66.66 (+2.85, +4.27%): beats (DM z +11.12) |
| const_var | variance/nll | 5.7868 vs 5.9261 (+0.1393): beats (DM z +10.37) | 5.9965 vs 6.1233 (+0.1268): beats (DM z +8.84) | 6.1502 vs 6.2611 (+0.1108): beats (DM z +7.85) |
| const_var | variance/pit_ks | 0.0627 vs 0.1063 (+0.0436): beats (boot z +8.62) | 0.0638 vs 0.1055 (+0.0418): beats (boot z +9.33) | 0.0691 vs 0.1009 (+0.0317): beats (boot z +8.00) |
| const_var | variance/corr_var_err2_spearman | 0.3473 vs 0.0000 (+0.3473): beats (boot z +13.29) | 0.3215 vs 0.0000 (+0.3215): beats (boot z +11.43) | 0.3272 vs 0.0000 (+0.3272): beats (boot z +10.83) |
| rv_gauss | variance/crps | 44.93 vs 44.59 (-0.34, -0.77%): does not beat, significantly worse (DM z -2.98) | 55.19 vs 54.83 (-0.36, -0.65%): does not beat, significantly worse (DM z -2.16) | 63.81 vs 63.32 (-0.50, -0.78%): does not beat, significantly worse (DM z -2.12) |
| rv_gauss | variance/nll | 5.7868 vs 5.8784 (+0.0916): beats (DM z +2.27) | 5.9965 vs 6.0907 (+0.0943): beats (DM z +2.02) | 6.1502 vs 6.2328 (+0.0826): beats, noise (DM z +1.70) |
| rv_gauss | variance/pit_ks | 0.0627 vs 0.0261 (-0.0367): does not beat, significantly worse (boot z -4.41) | 0.0638 vs 0.0267 (-0.0371): does not beat, significantly worse (boot z -4.20) | 0.0691 vs 0.0246 (-0.0445): does not beat, significantly worse (boot z -4.65) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3473 vs 0.3373 (+0.0100): beats, noise (boot z +1.37) | 0.3215 vs 0.3188 (+0.0027): beats, noise (boot z +0.30) | 0.3272 vs 0.3207 (+0.0065): beats, noise (boot z +0.61) |
| har | variance/crps | 44.93 vs 44.28 (-0.65, -1.47%): does not beat, significantly worse (DM z -6.61) | 55.19 vs 54.40 (-0.79, -1.45%): does not beat, significantly worse (DM z -5.90) | 63.81 vs 62.77 (-1.05, -1.67%): does not beat, significantly worse (DM z -5.88) |
| har | variance/nll | 5.7868 vs 5.7795 (-0.0073): does not beat, noise (DM z -0.48) | 5.9965 vs 5.9815 (-0.0150): does not beat, noise (DM z -0.98) | 6.1502 vs 6.1226 (-0.0277): does not beat, noise (DM z -1.63) |
| har | variance/pit_ks | 0.0627 vs 0.0172 (-0.0456): does not beat, significantly worse (boot z -9.09) | 0.0638 vs 0.0166 (-0.0472): does not beat, significantly worse (boot z -9.44) | 0.0691 vs 0.0214 (-0.0477): does not beat, significantly worse (boot z -9.20) |
| har | variance/corr_var_err2_spearman | 0.3473 vs 0.3574 (-0.0100): does not beat, noise (boot z -1.31) | 0.3215 vs 0.3401 (-0.0186): does not beat, significantly worse (boot z -2.00) | 0.3272 vs 0.3431 (-0.0160): does not beat, noise (boot z -1.57) |

## Backtest (costs included)

- n_trades: 435
- total_return: 0.0335
- sharpe_net: 5.4523
- sharpe_gross: 5.4523
- sortino: 7.4754
- max_drawdown: 0.0368
- hit_rate: 0.6460
- hit_rate_gross: 0.6460
- profit_factor: 1.1215
- avg_hold_bars: 9.5402
- exposure: 0.2794
- turnover: 881.9250
- fees_paid: 0.0000
- traded_notional: 8819207.5748
- breakeven_cost_bps: 0.7593
- gross_edge_per_trade_bps: 0.7723
- costs_paid: 0.0000
- gross_pnl: 334.8155
- net_pnl: 334.8155

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 298.6387, indicator 121.1209 (clip 20).
Clipped steps over the run: main 8.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 8.7563 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.9970 / 15.7578 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.6308 / 2.1409 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.6357 / 8.6588 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.8435 / 39.3460 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 298.6387 / 119.0591 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 29.1088 / 65.7401 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 35.1588 / 121.1209 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.161), h1=0.994 (corr skip/tower=0.040), h2=0.965 (corr skip/tower=0.013).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8675, long_above 0.5152, short_below 0.4833, median 0.5002. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.35% | +5.45 | +3.68% | 435 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.35% .. +4.46%) | -0.09% | -0.13 | | |

The random null enters at the strategy's rate (0.0407 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 86% on net Sharpe and 89% on gross return.
