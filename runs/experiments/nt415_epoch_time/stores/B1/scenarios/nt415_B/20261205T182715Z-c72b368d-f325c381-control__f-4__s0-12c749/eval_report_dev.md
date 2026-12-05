# Evaluation report - dev split - run `20261205T182715Z-c72b368d-f325c381-control__f-4__s0-12c749`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5403 | 0.5883 | 0.4800 |
| accuracy | 0.5209 | 0.5236 | 0.5185 |
| balanced accuracy | 0.5215 | 0.5234 | 0.5185 |
| precision (up) | 0.5124 | 0.5208 | 0.5206 |
| recall / sensitivity (up) | 0.5620 | 0.6117 | 0.4985 |
| specificity (down) | 0.4809 | 0.4352 | 0.5386 |
| F1 (up) | 0.5361 | 0.5626 | 0.5093 |
| MCC | 0.0431 | 0.0476 | 0.0371 |
| AUC | 0.5287 | 0.5348 | 0.5272 |
| AUC unmasked (every bar that moved, no deadband) | 0.5226 | 0.5342 | 0.5294 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0106 | 0.0151 | 0.0085 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2455 / 2336 / 2164 / 1913 | 2998 / 2758 / 2125 / 1903 | 2583 / 2379 / 2777 / 2599 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.2383 | 0.2267 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0359 | -0.0138 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5357 | 0.5067 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0138 | 0.0156 |
| Gaussian readout of the raw heads: calls up | 0.0813 | 0.2383 | 0.2267 |
| Gaussian readout of the raw heads: MCC | 0.0197 | 0.0359 | -0.0138 |
| Gaussian readout of the raw heads: AUC | 0.5261 | 0.5357 | 0.5067 |
| Gaussian readout of the raw heads: Brier | 0.2503 | 0.2499 | 0.2545 |
| Gaussian readout of the raw heads: ECE | 0.0334 | 0.0267 | 0.0635 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.94 | 107.46 | 123.54 |
| RMSE ($), raw heads | 88.08 | 107.70 | 124.76 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.29 | 85.76 |
| MAE ($), raw heads | 60.87 | 74.39 | 87.09 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0002 | 0.0000 |
| skill vs zero, raw heads | -0.0032 | -0.0043 | -0.0199 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0002 | 0.0006 |
| EV, raw heads | 0.0053 | 0.0004 | -0.0114 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0727 | 0.0457 | 0.0252 |
| corr, Spearman, raw heads | 0.0451 | 0.0561 | 0.0140 |
| mean predicted ($), served | 0.00 | -0.16 | -1.47 |
| mean predicted ($), raw heads | -6.98 | -5.79 | -9.23 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.0790 | 0.2697 | 0.2320 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0270 | 0.1595 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.03 | 55.25 | 63.87 |
| CRPSS vs constant variance | 0.0494 | 0.0457 | 0.0418 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7912 | 5.9985 | 6.1525 |
| PIT KS | 0.0667 | 0.0664 | 0.0730 |
| var / err^2 Spearman | 0.3478 | 0.3225 | 0.3284 |
| coverage of the 90% interval | 0.8930 | 0.8932 | 0.8970 |
| width of the 90% interval ($) | 264.29 | 329.58 | 382.43 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0195 | [-0.0107, 0.0463] | NOISE |
| h1 | 0.0316 | [0.0007, 0.0604] | WORKS |
| h2 | 0.0212 | [-0.0148, 0.0560] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.027 / h2 0.159) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4825 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.8307 | 0.9729 | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.3903 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4806 | 0.5661 | 0.6295 | 0.3398 |
| expected if the two signs were independent | 0.4451 | 0.4473 | 0.4977 | 0.2576 |

- P(up) unanimity (all three horizons call the same side): 0.7911

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0431 vs 0.0405 (+0.0026): beats, noise (boot z +0.38) | 0.0476 vs 0.0507 (-0.0030): does not beat, noise (boot z -0.35) | 0.0371 vs 0.0409 (-0.0038): does not beat, noise (boot z -0.40) |
| logreg_lags | direction/auc | 0.5287 vs 0.5252 (+0.0035): beats, noise (boot z +1.64) | 0.5348 vs 0.5308 (+0.0040): beats, noise (boot z +1.33) | 0.5272 vs 0.5261 (+0.0011): beats, noise (boot z +0.24) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.05) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.46) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.26) |
| logreg_lags | direction/ece_pos | 0.0106 vs 0.0108 (+0.0002): beats, noise (boot z +0.03) | 0.0151 vs 0.0098 (-0.0053): does not beat, noise (boot z -0.97) | 0.0085 vs 0.0047 (-0.0038): does not beat, noise (boot z -0.91) |
| logreg_lags | direction/acc | 0.5209 vs 0.5201 (+0.0008): beats, noise (DM z +0.22) | 0.5236 vs 0.5253 (-0.0017): does not beat, noise (DM z -0.36) | 0.5185 vs 0.5204 (-0.0019): does not beat, noise (DM z -0.37) |
| logreg_lags | direction/bal_acc | 0.5215 vs 0.5202 (+0.0012): beats, noise (boot z +0.37) | 0.5234 vs 0.5253 (-0.0019): does not beat, noise (boot z -0.43) | 0.5185 vs 0.5204 (-0.0019): does not beat, noise (boot z -0.40) |
| contrarian | direction/mcc | 0.0431 vs 0.0385 (+0.0045): beats, noise (boot z +0.36) | 0.0476 vs 0.0359 (+0.0117): beats, noise (boot z +0.81) | 0.0371 vs 0.0339 (+0.0032): beats, noise (boot z +0.19) |
| contrarian | direction/auc | 0.5287 vs 0.5223 (+0.0064): beats, noise (boot z +1.12) | 0.5348 vs 0.5263 (+0.0085): beats, noise (boot z +1.33) | 0.5272 vs 0.5240 (+0.0032): beats, noise (boot z +0.35) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.86) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.08) | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.00) |
| contrarian | direction/ece_pos | 0.0106 vs 0.0104 (-0.0002): does not beat, noise (boot z -0.02) | 0.0151 vs 0.0039 (-0.0112): does not beat, noise (boot z -1.43) | 0.0085 vs 0.0028 (-0.0058): does not beat, noise (boot z -0.95) |
| contrarian | direction/acc | 0.5209 vs 0.5192 (+0.0017): beats, noise (DM z +0.24) | 0.5236 vs 0.5180 (+0.0056): beats, noise (DM z +0.70) | 0.5185 vs 0.5168 (+0.0016): beats, noise (DM z +0.19) |
| contrarian | direction/bal_acc | 0.5215 vs 0.5193 (+0.0022): beats, noise (boot z +0.35) | 0.5234 vs 0.5180 (+0.0055): beats, noise (boot z +0.76) | 0.5185 vs 0.5169 (+0.0016): beats, noise (boot z +0.19) |
| class_prior | direction/mcc | 0.0431 vs 0.0000 (+0.0431): beats, noise (boot z +1.93) | 0.0476 vs 0.0000 (+0.0476): beats (boot z +2.10) | 0.0371 vs 0.0000 (+0.0371): beats, noise (boot z +1.52) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.09) | 0.5348 vs 0.5000 (+0.0348): beats (boot z +2.43) | 0.5272 vs 0.5000 (+0.0272): beats, noise (boot z +1.78) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.59) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.82) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.36) |
| class_prior | direction/ece_pos | 0.0106 vs 0.0078 (-0.0027): does not beat, noise (boot z -0.35) | 0.0151 vs 0.0001 (-0.0150): does not beat, noise (boot z -1.55) | 0.0085 vs 0.0019 (-0.0066): does not beat, noise (boot z -0.93) |
| class_prior | direction/acc | 0.5209 vs 0.4926 (+0.0283): beats, noise (DM z +1.69) | 0.5236 vs 0.5009 (+0.0227): beats, noise (DM z +1.33) | 0.5185 vs 0.4987 (+0.0197): beats, noise (DM z +0.94) |
| class_prior | direction/bal_acc | 0.5215 vs 0.5000 (+0.0215): beats, noise (boot z +1.93) | 0.5234 vs 0.5000 (+0.0234): beats (boot z +2.10) | 0.5185 vs 0.5000 (+0.0185): beats, noise (boot z +1.52) |
| zero_delta | delta/rmse | 87.94 vs 87.94 (+0.00, +0.00%): does not beat | 107.46 vs 107.47 (+0.01, +0.01%): beats, noise (DM z +0.93) | 123.54 vs 123.54 (+0.00, +0.00%): beats, noise (DM z +0.00) |
| zero_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): does not beat | 74.29 vs 74.31 (+0.01, +0.02%): beats, noise (DM z +1.66) | 85.76 vs 85.71 (-0.05, -0.05%): does not beat, noise (DM z -0.60) |
| mean_delta | delta/rmse | 87.94 vs 87.95 (+0.01, +0.02%): beats, noise (DM z +0.78) | 107.46 vs 107.49 (+0.03, +0.03%): beats, noise (DM z +1.23) | 123.54 vs 123.58 (+0.04, +0.03%): beats, noise (DM z +0.44) |
| mean_delta | delta/mae | 60.64 vs 60.64 (+0.00, +0.00%): beats, noise (DM z +0.18) | 74.29 vs 74.31 (+0.01, +0.02%): beats, noise (DM z +0.57) | 85.76 vs 85.74 (-0.02, -0.03%): does not beat, noise (DM z -0.37) |
| const_var | variance/crps | 45.03 vs 47.37 (+2.34, +4.94%): beats (DM z +13.78) | 55.25 vs 57.89 (+2.65, +4.57%): beats (DM z +12.18) | 63.87 vs 66.66 (+2.79, +4.18%): beats (DM z +10.83) |
| const_var | variance/nll | 5.7912 vs 5.9261 (+0.1349): beats (DM z +10.47) | 5.9985 vs 6.1233 (+0.1248): beats (DM z +8.96) | 6.1525 vs 6.2611 (+0.1086): beats (DM z +7.75) |
| const_var | variance/pit_ks | 0.0667 vs 0.1063 (+0.0396): beats (boot z +7.81) | 0.0664 vs 0.1055 (+0.0391): beats (boot z +8.97) | 0.0730 vs 0.1009 (+0.0279): beats (boot z +6.13) |
| const_var | variance/corr_var_err2_spearman | 0.3478 vs 0.0000 (+0.3478): beats (boot z +13.34) | 0.3225 vs 0.0000 (+0.3225): beats (boot z +11.53) | 0.3284 vs 0.0000 (+0.3284): beats (boot z +10.97) |
| rv_gauss | variance/crps | 45.03 vs 44.59 (-0.44, -0.99%): does not beat, significantly worse (DM z -3.64) | 55.25 vs 54.83 (-0.41, -0.75%): does not beat, significantly worse (DM z -2.41) | 63.87 vs 63.32 (-0.56, -0.88%): does not beat, significantly worse (DM z -2.31) |
| rv_gauss | variance/nll | 5.7912 vs 5.8784 (+0.0873): beats (DM z +2.14) | 5.9985 vs 6.0907 (+0.0923): beats (DM z +1.97) | 6.1525 vs 6.2328 (+0.0803): beats, noise (DM z +1.65) |
| rv_gauss | variance/pit_ks | 0.0667 vs 0.0261 (-0.0406): does not beat, significantly worse (boot z -4.87) | 0.0664 vs 0.0267 (-0.0397): does not beat, significantly worse (boot z -4.48) | 0.0730 vs 0.0246 (-0.0484): does not beat, significantly worse (boot z -4.86) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3478 vs 0.3373 (+0.0105): beats, noise (boot z +1.44) | 0.3225 vs 0.3188 (+0.0037): beats, noise (boot z +0.42) | 0.3284 vs 0.3207 (+0.0077): beats, noise (boot z +0.73) |
| har | variance/crps | 45.03 vs 44.28 (-0.75, -1.69%): does not beat, significantly worse (DM z -7.15) | 55.25 vs 54.40 (-0.84, -1.55%): does not beat, significantly worse (DM z -6.07) | 63.87 vs 62.77 (-1.11, -1.77%): does not beat, significantly worse (DM z -5.96) |
| har | variance/nll | 5.7912 vs 5.7795 (-0.0117): does not beat, noise (DM z -0.75) | 5.9985 vs 5.9815 (-0.0170): does not beat, noise (DM z -1.09) | 6.1525 vs 6.1226 (-0.0299): does not beat, noise (DM z -1.75) |
| har | variance/pit_ks | 0.0667 vs 0.0172 (-0.0495): does not beat, significantly worse (boot z -9.88) | 0.0664 vs 0.0166 (-0.0498): does not beat, significantly worse (boot z -9.77) | 0.0730 vs 0.0214 (-0.0516): does not beat, significantly worse (boot z -8.51) |
| har | variance/corr_var_err2_spearman | 0.3478 vs 0.3574 (-0.0095): does not beat, noise (boot z -1.28) | 0.3225 vs 0.3401 (-0.0176): does not beat, noise (boot z -1.93) | 0.3284 vs 0.3431 (-0.0147): does not beat, noise (boot z -1.48) |

## Backtest (costs included)

- n_trades: 436
- total_return: 0.0348
- sharpe_net: 5.6195
- sharpe_gross: 5.6195
- sortino: 7.7024
- max_drawdown: 0.0344
- hit_rate: 0.6422
- hit_rate_gross: 0.6422
- profit_factor: 1.1256
- avg_hold_bars: 9.5528
- exposure: 0.2805
- turnover: 885.1207
- fees_paid: 0.0000
- traded_notional: 8851154.7163
- breakeven_cost_bps: 0.7857
- gross_edge_per_trade_bps: 0.7991
- costs_paid: 0.0000
- gross_pnl: 347.7141
- net_pnl: 347.7141

## Training health

6 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 112.5378 (clip 20).
Clipped steps over the run: main 3.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 30.7927 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7168 / 1.2731 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.7560 / 13.3106 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.8319 / 47.5543 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.2638 / 42.3186 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 28.6793 / 112.5378 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.
DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.978 (corr skip/tower=0.211), h1=0.991 (corr skip/tower=0.123), h2=0.963 (corr skip/tower=0.047).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8814, long_above 0.5152, short_below 0.4830, median 0.5002. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.48% | +5.62 | +3.44% | 436 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.36% .. +4.68%) | -0.11% | -0.19 | | |

The random null enters at the strategy's rate (0.0408 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 89% of its seeds on net return, 86% on net Sharpe and 89% on gross return.
