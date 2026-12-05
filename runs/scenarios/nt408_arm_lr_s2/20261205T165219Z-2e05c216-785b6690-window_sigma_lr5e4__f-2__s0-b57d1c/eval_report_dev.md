# Evaluation report - dev split - run `20261205T165219Z-2e05c216-785b6690-window_sigma_lr5e4__f-2__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4317 | 0.4585 | 0.4744 |
| accuracy | 0.5225 | 0.5114 | 0.5190 |
| balanced accuracy | 0.5236 | 0.5126 | 0.5197 |
| precision (up) | 0.5357 | 0.5290 | 0.5360 |
| recall / sensitivity (up) | 0.4549 | 0.4707 | 0.4936 |
| specificity (down) | 0.5923 | 0.5546 | 0.5459 |
| F1 (up) | 0.4920 | 0.4982 | 0.5139 |
| MCC | 0.0477 | 0.0254 | 0.0395 |
| AUC | 0.5293 | 0.5144 | 0.5160 |
| AUC unmasked (every bar that moved, no deadband) | 0.5233 | 0.5080 | 0.5093 |
| Brier | 0.2498 | 0.2509 | 0.2510 |
| ECE (positive class) | 0.0143 | 0.0193 | 0.0190 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2065 / 1790 / 2601 / 2474 | 2380 / 2119 / 2638 / 2676 | 2616 / 2265 / 2723 / 2684 |
| Gaussian readout: calls up | 0.6207 | 0.5570 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0026 | 0.0192 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5021 | 0.5208 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0056 | 0.0147 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6207 | 0.5570 | 0.5328 |
| Gaussian readout of the raw heads: MCC | 0.0026 | 0.0192 | 0.0235 |
| Gaussian readout of the raw heads: AUC | 0.5021 | 0.5208 | 0.5193 |
| Gaussian readout of the raw heads: Brier | 0.2512 | 0.2502 | 0.2513 |
| Gaussian readout of the raw heads: ECE | 0.0261 | 0.0284 | 0.0354 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.18 | 156.43 | 181.57 |
| RMSE ($), raw heads | 128.31 | 156.50 | 181.93 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.62 | 98.56 | 114.19 |
| MAE ($), raw heads | 81.76 | 98.55 | 114.47 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0006 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0015 | -0.0003 | -0.0040 |
| EV, served | 0.0001 | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0031 | -0.0018 | -0.0056 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0115 | 0.0424 | 0.0412 |
| corr, Spearman, raw heads | 0.0139 | 0.0321 | 0.0367 |
| mean predicted ($), served | 0.50 | 0.15 | 0.00 |
| mean predicted ($), raw heads | 2.82 | 2.51 | 2.40 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.6262 | 0.5608 | 0.5357 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.1768 | 0.0614 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.08 | 73.19 | 85.05 |
| CRPSS vs constant variance | 0.0380 | 0.0311 | 0.0292 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.0706 | 6.3191 | 6.5181 |
| PIT KS | 0.0273 | 0.0467 | 0.0424 |
| var / err^2 Spearman | 0.4031 | 0.3938 | 0.3865 |
| coverage of the 90% interval | 0.8972 | 0.8996 | 0.8968 |
| width of the 90% interval ($) | 358.66 | 439.26 | 508.52 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0142 | [-0.0250, 0.0484] | NOISE |
| h1 | 0.0124 | [-0.0300, 0.0590] | NOISE |
| h2 | -0.0097 | [-0.0491, 0.0309] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.177 / h1 0.061 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8072 | 0.2805 | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.7526 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5978 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5512 | 0.6033 | 0.6214 | 0.4233 |
| expected if the two signs were independent | 0.4973 | 0.5014 | 0.5012 | 0.3321 |

- P(up) unanimity (all three horizons call the same side): 0.8357

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0477 vs 0.0716 (-0.0238): does not beat, significantly worse (boot z -2.30) | 0.0254 vs 0.0301 (-0.0047): does not beat, noise (boot z -0.52) | 0.0395 vs 0.0353 (+0.0043): beats, noise (boot z +0.43) |
| logreg_lags | direction/auc | 0.5293 vs 0.5394 (-0.0102): does not beat, noise (boot z -1.95) | 0.5144 vs 0.5258 (-0.0114): does not beat, significantly worse (boot z -2.48) | 0.5160 vs 0.5259 (-0.0099): does not beat, noise (boot z -1.53) |
| logreg_lags | direction/brier | 0.2498 vs 0.2496 (-0.0002): does not beat, noise (DM z -0.35) | 0.2509 vs 0.2506 (-0.0003): does not beat, noise (DM z -0.57) | 0.2510 vs 0.2503 (-0.0008): does not beat, noise (DM z -1.10) |
| logreg_lags | direction/ece_pos | 0.0143 vs 0.0195 (+0.0051): beats, noise (boot z +0.50) | 0.0193 vs 0.0182 (-0.0012): does not beat, noise (boot z -0.18) | 0.0190 vs 0.0182 (-0.0008): does not beat, noise (boot z -0.14) |
| logreg_lags | direction/acc | 0.5225 vs 0.5352 (-0.0127): does not beat, significantly worse (DM z -2.56) | 0.5114 vs 0.5161 (-0.0047): does not beat, noise (DM z -0.95) | 0.5190 vs 0.5183 (+0.0007): beats, noise (DM z +0.13) |
| logreg_lags | direction/bal_acc | 0.5236 vs 0.5357 (-0.0121): does not beat, significantly worse (boot z -2.35) | 0.5126 vs 0.5150 (-0.0024): does not beat, noise (boot z -0.53) | 0.5197 vs 0.5176 (+0.0021): beats, noise (boot z +0.43) |
| contrarian | direction/mcc | 0.0477 vs 0.0670 (-0.0193): does not beat, noise (boot z -0.93) | 0.0254 vs 0.0384 (-0.0130): does not beat, noise (boot z -0.59) | 0.0395 vs 0.0385 (+0.0010): beats, noise (boot z +0.04) |
| contrarian | direction/auc | 0.5293 vs 0.5329 (-0.0036): does not beat, noise (boot z -0.31) | 0.5144 vs 0.5211 (-0.0067): does not beat, noise (boot z -0.50) | 0.5160 vs 0.5267 (-0.0106): does not beat, noise (boot z -0.80) |
| contrarian | direction/brier | 0.2498 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.50) | 0.2509 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.25) | 0.2510 vs 0.2497 (-0.0013): does not beat, noise (DM z -1.54) |
| contrarian | direction/ece_pos | 0.0143 vs 0.0171 (+0.0028): beats, noise (boot z +0.28) | 0.0193 vs 0.0158 (-0.0035): does not beat, noise (boot z -0.35) | 0.0190 vs 0.0170 (-0.0020): does not beat, noise (boot z -0.26) |
| contrarian | direction/acc | 0.5225 vs 0.5324 (-0.0099): does not beat, noise (DM z -0.98) | 0.5114 vs 0.5197 (-0.0084): does not beat, noise (DM z -0.81) | 0.5190 vs 0.5191 (-0.0001): does not beat, noise (DM z -0.01) |
| contrarian | direction/bal_acc | 0.5236 vs 0.5333 (-0.0097): does not beat, noise (boot z -0.94) | 0.5126 vs 0.5192 (-0.0065): does not beat, noise (boot z -0.60) | 0.5197 vs 0.5193 (+0.0005): beats, noise (boot z +0.04) |
| class_prior | direction/mcc | 0.0477 vs 0.0000 (+0.0477): beats, noise (boot z +1.87) | 0.0254 vs 0.0000 (+0.0254): beats, noise (boot z +0.90) | 0.0395 vs 0.0000 (+0.0395): beats, noise (boot z +1.29) |
| class_prior | direction/auc | 0.5293 vs 0.5000 (+0.0293): beats, noise (boot z +1.75) | 0.5144 vs 0.5000 (+0.0144): beats, noise (boot z +0.74) | 0.5160 vs 0.5000 (+0.0160): beats, noise (boot z +0.76) |
| class_prior | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.23) | 0.2509 vs 0.2500 (-0.0010): does not beat, noise (DM z -0.84) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -0.79) |
| class_prior | direction/ece_pos | 0.0143 vs 0.0100 (-0.0043): does not beat, noise (boot z -0.78) | 0.0193 vs 0.0146 (-0.0047): does not beat, noise (boot z -0.56) | 0.0190 vs 0.0152 (-0.0038): does not beat, noise (boot z -0.50) |
| class_prior | direction/acc | 0.5225 vs 0.4917 (+0.0308): beats, noise (DM z +1.88) | 0.5114 vs 0.5152 (-0.0039): does not beat, noise (DM z -0.18) | 0.5190 vs 0.4848 (+0.0341): beats, noise (DM z +1.55) |
| class_prior | direction/bal_acc | 0.5236 vs 0.5000 (+0.0236): beats, noise (boot z +1.87) | 0.5126 vs 0.5000 (+0.0126): beats, noise (boot z +0.90) | 0.5197 vs 0.5000 (+0.0197): beats, noise (boot z +1.29) |
| zero_delta | delta/rmse | 128.18 vs 128.21 (+0.03, +0.02%): beats, noise (DM z +0.55) | 156.43 vs 156.48 (+0.05, +0.03%): beats, noise (DM z +1.10) | 181.57 vs 181.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 81.62 vs 81.64 (+0.02, +0.02%): beats, noise (DM z +0.63) | 98.56 vs 98.60 (+0.04, +0.04%): beats, noise (DM z +1.83) | 114.19 vs 114.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 128.18 vs 128.19 (+0.01, +0.01%): beats, noise (DM z +0.14) | 156.43 vs 156.44 (+0.00, +0.00%): beats, noise (DM z +0.10) | 181.57 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 81.62 vs 81.63 (+0.01, +0.02%): beats, noise (DM z +0.49) | 98.56 vs 98.60 (+0.04, +0.04%): beats, noise (DM z +1.43) | 114.19 vs 114.18 (-0.01, -0.00%): does not beat, noise (DM z -0.19) |
| const_var | variance/crps | 60.08 vs 62.45 (+2.37, +3.80%): beats (DM z +7.05) | 73.19 vs 75.54 (+2.35, +3.11%): beats (DM z +5.10) | 85.05 vs 87.60 (+2.55, +2.92%): beats (DM z +4.42) |
| const_var | variance/nll | 6.0706 vs 6.4307 (+0.3601): beats (DM z +4.66) | 6.3191 vs 6.6279 (+0.3088): beats (DM z +4.08) | 6.5181 vs 6.7843 (+0.2662): beats (DM z +3.72) |
| const_var | variance/pit_ks | 0.0273 vs 0.0348 (+0.0075): beats, noise (boot z +1.29) | 0.0467 vs 0.0428 (-0.0038): does not beat, noise (boot z -0.56) | 0.0424 vs 0.0450 (+0.0026): beats, noise (boot z +0.37) |
| const_var | variance/corr_var_err2_spearman | 0.4031 vs 0.0000 (+0.4031): beats (boot z +14.34) | 0.3938 vs 0.0000 (+0.3938): beats (boot z +12.91) | 0.3865 vs 0.0000 (+0.3865): beats (boot z +11.73) |
| rv_gauss | variance/crps | 60.08 vs 60.07 (-0.01, -0.01%): does not beat, noise (DM z -0.09) | 73.19 vs 72.97 (-0.22, -0.30%): does not beat, significantly worse (DM z -2.14) | 85.05 vs 84.88 (-0.17, -0.20%): does not beat, noise (DM z -1.44) |
| rv_gauss | variance/nll | 6.0706 vs 6.1424 (+0.0718): beats (DM z +3.36) | 6.3191 vs 6.4108 (+0.0917): beats (DM z +2.77) | 6.5181 vs 6.6172 (+0.0992): beats (DM z +2.62) |
| rv_gauss | variance/pit_ks | 0.0273 vs 0.0244 (-0.0029): does not beat, noise (boot z -0.40) | 0.0467 vs 0.0235 (-0.0231): does not beat, significantly worse (boot z -2.82) | 0.0424 vs 0.0245 (-0.0179): does not beat, significantly worse (boot z -2.33) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4031 vs 0.4047 (-0.0016): does not beat, noise (boot z -0.89) | 0.3938 vs 0.3970 (-0.0032): does not beat, significantly worse (boot z -2.60) | 0.3865 vs 0.3902 (-0.0037): does not beat, significantly worse (boot z -2.61) |
| har | variance/crps | 60.08 vs 59.77 (-0.31, -0.52%): does not beat, significantly worse (DM z -2.67) | 73.19 vs 72.56 (-0.64, -0.88%): does not beat, significantly worse (DM z -3.43) | 85.05 vs 84.24 (-0.81, -0.96%): does not beat, significantly worse (DM z -3.53) |
| har | variance/nll | 6.0706 vs 6.0691 (-0.0015): does not beat, noise (DM z -0.07) | 6.3191 vs 6.2998 (-0.0193): does not beat, noise (DM z -0.54) | 6.5181 vs 6.4803 (-0.0378): does not beat, noise (DM z -0.82) |
| har | variance/pit_ks | 0.0273 vs 0.0182 (-0.0091): does not beat, noise (boot z -1.76) | 0.0467 vs 0.0266 (-0.0201): does not beat, significantly worse (boot z -5.92) | 0.0424 vs 0.0296 (-0.0128): does not beat, significantly worse (boot z -3.90) |
| har | variance/corr_var_err2_spearman | 0.4031 vs 0.4177 (-0.0147): does not beat, significantly worse (boot z -2.21) | 0.3938 vs 0.4129 (-0.0192): does not beat, significantly worse (boot z -2.41) | 0.3865 vs 0.4135 (-0.0270): does not beat, significantly worse (boot z -3.00) |

## Backtest (costs included)

- n_trades: 541
- total_return: 0.0171
- sharpe_net: 2.3662
- sharpe_gross: 2.3662
- sortino: 3.2833
- max_drawdown: 0.0418
- hit_rate: 0.5638
- hit_rate_gross: 0.5638
- profit_factor: 1.0478
- avg_hold_bars: 11.4621
- exposure: 0.4176
- turnover: 1096.3664
- fees_paid: 0.0000
- traded_notional: 10964031.2131
- breakeven_cost_bps: 0.3114
- gross_edge_per_trade_bps: 0.3298
- costs_paid: 0.0000
- gross_pnl: 170.6845
- net_pnl: 170.6845

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 43.4499, indicator 183.8002 (clip 20).
Clipped steps over the run: main 7.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.6965 / 35.0676 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5136 / 2.4425 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8027 / 4.9393 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.7157 / 13.5813 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 43.4499 / 183.8002 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.3074 / 13.1217 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.4465 / 27.5560 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.8302 / 59.3991 | 4.0000 / 2.0000 | 9.3% / 4.7% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.993 (corr skip/tower=0.194), h1=0.998 (corr skip/tower=0.020), h2=0.994 (corr skip/tower=0.088).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.241, long_above 0.5406, short_below 0.4571, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.71% | +2.37 | +4.18% | 541 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.67% .. +6.37%) | -0.47% | -0.70 | | |

The random null enters at the strategy's rate (0.0626 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 70% of its seeds on net return, 66% on net Sharpe and 70% on gross return.
