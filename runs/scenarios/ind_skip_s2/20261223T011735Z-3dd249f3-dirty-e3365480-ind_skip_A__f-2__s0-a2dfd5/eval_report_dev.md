# Evaluation report - dev split - run `20261223T011735Z-3dd249f3-dirty-e3365480-ind_skip_A__f-2__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4241 | 0.3831 | 0.3599 |
| accuracy | 0.5330 | 0.5108 | 0.5110 |
| balanced accuracy | 0.5343 | 0.5143 | 0.5152 |
| precision (up) | 0.5487 | 0.5339 | 0.5363 |
| recall / sensitivity (up) | 0.4578 | 0.3970 | 0.3747 |
| specificity (down) | 0.6108 | 0.6317 | 0.6558 |
| F1 (up) | 0.4992 | 0.4554 | 0.4412 |
| MCC | 0.0694 | 0.0295 | 0.0317 |
| AUC | 0.5413 | 0.5219 | 0.5204 |
| AUC unmasked (every bar that moved, no deadband) | 0.5336 | 0.5159 | 0.5141 |
| Brier | 0.2491 | 0.2502 | 0.2504 |
| ECE (positive class) | 0.0158 | 0.0242 | 0.0252 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2078 / 1709 / 2682 / 2461 | 2007 / 1752 / 3005 / 3049 | 1986 / 1717 / 3271 / 3314 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2570 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0120 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5086 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0189 |
| Gaussian readout of the raw heads: calls up | 0.4751 | 0.3132 | 0.2570 |
| Gaussian readout of the raw heads: MCC | 0.0392 | 0.0113 | 0.0120 |
| Gaussian readout of the raw heads: AUC | 0.5277 | 0.5038 | 0.5086 |
| Gaussian readout of the raw heads: Brier | 0.2501 | 0.2556 | 0.2558 |
| Gaussian readout of the raw heads: ECE | 0.0218 | 0.0582 | 0.0620 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.64 |
| RMSE ($), raw heads | 128.41 | 157.90 | 183.36 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.17 |
| MAE ($), raw heads | 81.60 | 99.51 | 115.35 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0007 |
| skill vs zero, raw heads | -0.0031 | -0.0182 | -0.0198 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0001 |
| EV, raw heads | -0.0029 | -0.0108 | -0.0087 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0169 | 0.0055 | 0.0093 |
| corr, Spearman, raw heads | 0.0358 | 0.0027 | 0.0095 |
| mean predicted ($), served | 0.00 | 0.00 | -1.09 |
| mean predicted ($), raw heads | -0.30 | -7.27 | -10.69 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4927 | 0.3544 | 0.2961 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1017 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.37 | 73.19 | 84.97 |
| CRPSS vs constant variance | 0.0333 | 0.0311 | 0.0301 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1307 | 6.3423 | 6.5294 |
| PIT KS | 0.0234 | 0.0317 | 0.0384 |
| var / err^2 Spearman | 0.4071 | 0.3920 | 0.3947 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8972 |
| width of the 90% interval ($) | 358.84 | 439.25 | 508.37 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0214 | [-0.0152, 0.0614] | NOISE |
| h1 | -0.0029 | [-0.0405, 0.0366] | NOISE |
| h2 | -0.0046 | [-0.0374, 0.0318] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.102) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7538 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6793 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4948 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6260 | 0.6686 | 0.6927 | 0.4270 |
| expected if the two signs were independent | 0.5006 | 0.5225 | 0.5456 | 0.2934 |

- P(up) unanimity (all three horizons call the same side): 0.8146

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0694 vs 0.0716 (-0.0022): does not beat, noise (boot z -0.12) | 0.0295 vs 0.0301 (-0.0006): does not beat, noise (boot z -0.03) | 0.0317 vs 0.0353 (-0.0035): does not beat, noise (boot z -0.16) |
| logreg_lags | direction/auc | 0.5413 vs 0.5394 (+0.0019): beats, noise (boot z +0.18) | 0.5219 vs 0.5258 (-0.0039): does not beat, noise (boot z -0.32) | 0.5204 vs 0.5259 (-0.0055): does not beat, noise (boot z -0.43) |
| logreg_lags | direction/brier | 0.2491 vs 0.2496 (+0.0006): beats, noise (DM z +0.70) | 0.2502 vs 0.2506 (+0.0004): beats, noise (DM z +0.39) | 0.2504 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.17) |
| logreg_lags | direction/ece_pos | 0.0158 vs 0.0195 (+0.0037): beats, noise (boot z +0.40) | 0.0242 vs 0.0182 (-0.0061): does not beat, noise (boot z -0.82) | 0.0252 vs 0.0182 (-0.0069): does not beat, noise (boot z -0.78) |
| logreg_lags | direction/acc | 0.5330 vs 0.5352 (-0.0021): does not beat, noise (DM z -0.26) | 0.5108 vs 0.5161 (-0.0053): does not beat, noise (DM z -0.50) | 0.5110 vs 0.5183 (-0.0073): does not beat, noise (DM z -0.64) |
| logreg_lags | direction/bal_acc | 0.5343 vs 0.5357 (-0.0014): does not beat, noise (boot z -0.16) | 0.5143 vs 0.5150 (-0.0007): does not beat, noise (boot z -0.07) | 0.5152 vs 0.5176 (-0.0024): does not beat, noise (boot z -0.23) |
| contrarian | direction/mcc | 0.0694 vs 0.0670 (+0.0024): beats, noise (boot z +0.12) | 0.0295 vs 0.0384 (-0.0089): does not beat, noise (boot z -0.38) | 0.0317 vs 0.0385 (-0.0068): does not beat, noise (boot z -0.26) |
| contrarian | direction/auc | 0.5413 vs 0.5329 (+0.0084): beats, noise (boot z +0.74) | 0.5219 vs 0.5211 (+0.0008): beats, noise (boot z +0.05) | 0.5204 vs 0.5267 (-0.0063): does not beat, noise (boot z -0.38) |
| contrarian | direction/brier | 0.2491 vs 0.2495 (+0.0004): beats, noise (DM z +0.50) | 0.2502 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.36) | 0.2504 vs 0.2497 (-0.0007): does not beat, noise (DM z -0.77) |
| contrarian | direction/ece_pos | 0.0158 vs 0.0171 (+0.0014): beats, noise (boot z +0.15) | 0.0242 vs 0.0158 (-0.0084): does not beat, noise (boot z -0.92) | 0.0252 vs 0.0170 (-0.0081): does not beat, noise (boot z -0.94) |
| contrarian | direction/acc | 0.5330 vs 0.5324 (+0.0007): beats, noise (DM z +0.07) | 0.5108 vs 0.5197 (-0.0090): does not beat, noise (DM z -0.77) | 0.5110 vs 0.5191 (-0.0081): does not beat, noise (DM z -0.61) |
| contrarian | direction/bal_acc | 0.5343 vs 0.5333 (+0.0010): beats, noise (boot z +0.11) | 0.5143 vs 0.5192 (-0.0048): does not beat, noise (boot z -0.42) | 0.5152 vs 0.5193 (-0.0040): does not beat, noise (boot z -0.31) |
| class_prior | direction/mcc | 0.0694 vs 0.0000 (+0.0694): beats (boot z +2.88) | 0.0295 vs 0.0000 (+0.0295): beats, noise (boot z +1.12) | 0.0317 vs 0.0000 (+0.0317): beats, noise (boot z +1.15) |
| class_prior | direction/auc | 0.5413 vs 0.5000 (+0.0413): beats (boot z +2.67) | 0.5219 vs 0.5000 (+0.0219): beats, noise (boot z +1.21) | 0.5204 vs 0.5000 (+0.0204): beats, noise (boot z +1.11) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0010): beats, noise (DM z +0.98) | 0.2502 vs 0.2500 (-0.0003): does not beat, noise (DM z -0.28) | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.47) |
| class_prior | direction/ece_pos | 0.0158 vs 0.0100 (-0.0058): does not beat, noise (boot z -1.16) | 0.0242 vs 0.0146 (-0.0096): does not beat, noise (boot z -1.42) | 0.0252 vs 0.0152 (-0.0099): does not beat, noise (boot z -1.43) |
| class_prior | direction/acc | 0.5330 vs 0.4917 (+0.0413): beats (DM z +2.59) | 0.5108 vs 0.5152 (-0.0045): does not beat, noise (DM z -0.20) | 0.5110 vs 0.4848 (+0.0261): beats, noise (DM z +1.45) |
| class_prior | direction/bal_acc | 0.5343 vs 0.5000 (+0.0343): beats (boot z +2.88) | 0.5143 vs 0.5000 (+0.0143): beats, noise (boot z +1.12) | 0.5152 vs 0.5000 (+0.0152): beats, noise (boot z +1.15) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.64 vs 181.57 (-0.07, -0.04%): does not beat, noise (DM z -0.79) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.17 vs 114.19 (+0.02, +0.01%): beats, noise (DM z +0.29) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.64 vs 181.51 (-0.13, -0.07%): does not beat, noise (DM z -1.17) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.17 vs 114.18 (+0.01, +0.01%): beats, noise (DM z +0.14) |
| const_var | variance/crps | 60.37 vs 62.45 (+2.08, +3.33%): beats (DM z +12.39) | 73.19 vs 75.54 (+2.35, +3.11%): beats (DM z +9.92) | 84.97 vs 87.60 (+2.64, +3.01%): beats (DM z +8.33) |
| const_var | variance/nll | 6.1307 vs 6.4307 (+0.3000): beats (DM z +5.30) | 6.3423 vs 6.6279 (+0.2857): beats (DM z +4.55) | 6.5294 vs 6.7843 (+0.2549): beats (DM z +4.16) |
| const_var | variance/pit_ks | 0.0234 vs 0.0348 (+0.0114): beats (boot z +2.19) | 0.0317 vs 0.0428 (+0.0111): beats (boot z +2.16) | 0.0384 vs 0.0450 (+0.0067): beats, noise (boot z +1.21) |
| const_var | variance/corr_var_err2_spearman | 0.4071 vs 0.0000 (+0.4071): beats (boot z +14.61) | 0.3920 vs 0.0000 (+0.3920): beats (boot z +13.03) | 0.3947 vs 0.0000 (+0.3947): beats (boot z +12.65) |
| rv_gauss | variance/crps | 60.37 vs 60.07 (-0.30, -0.50%): does not beat, noise (DM z -1.46) | 73.19 vs 72.97 (-0.22, -0.30%): does not beat, noise (DM z -0.75) | 84.97 vs 84.88 (-0.09, -0.10%): does not beat, noise (DM z -0.25) |
| rv_gauss | variance/nll | 6.1307 vs 6.1424 (+0.0117): beats, noise (DM z +0.43) | 6.3423 vs 6.4108 (+0.0685): beats, noise (DM z +1.38) | 6.5294 vs 6.6172 (+0.0879): beats, noise (DM z +1.81) |
| rv_gauss | variance/pit_ks | 0.0234 vs 0.0244 (+0.0010): beats, noise (boot z +0.24) | 0.0317 vs 0.0235 (-0.0082): does not beat, noise (boot z -1.12) | 0.0384 vs 0.0245 (-0.0139): does not beat, noise (boot z -1.84) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4071 vs 0.4047 (+0.0024): beats, noise (boot z +0.36) | 0.3920 vs 0.3970 (-0.0049): does not beat, noise (boot z -0.49) | 0.3947 vs 0.3902 (+0.0045): beats, noise (boot z +0.48) |
| har | variance/crps | 60.37 vs 59.77 (-0.61, -1.01%): does not beat, significantly worse (DM z -3.79) | 73.19 vs 72.56 (-0.63, -0.87%): does not beat, significantly worse (DM z -2.95) | 84.97 vs 84.24 (-0.73, -0.86%): does not beat, significantly worse (DM z -2.89) |
| har | variance/nll | 6.1307 vs 6.0691 (-0.0616): does not beat, significantly worse (DM z -2.31) | 6.3423 vs 6.2998 (-0.0425): does not beat, noise (DM z -1.43) | 6.5294 vs 6.4803 (-0.0491): does not beat, noise (DM z -0.96) |
| har | variance/pit_ks | 0.0234 vs 0.0182 (-0.0052): does not beat, noise (boot z -1.96) | 0.0317 vs 0.0266 (-0.0052): does not beat, noise (boot z -1.60) | 0.0384 vs 0.0296 (-0.0088): does not beat, significantly worse (boot z -2.57) |
| har | variance/corr_var_err2_spearman | 0.4071 vs 0.4177 (-0.0106): does not beat, noise (boot z -1.63) | 0.3920 vs 0.4129 (-0.0209): does not beat, significantly worse (boot z -2.12) | 0.3947 vs 0.4135 (-0.0189): does not beat, noise (boot z -1.96) |

## Backtest (costs included)

- n_trades: 641
- total_return: 0.0353
- sharpe_net: 4.8569
- sharpe_gross: 4.8569
- sortino: 6.8526
- max_drawdown: 0.0472
- hit_rate: 0.5975
- hit_rate_gross: 0.5975
- profit_factor: 1.0924
- avg_hold_bars: 10.2605
- exposure: 0.4429
- turnover: 1322.7768
- fees_paid: 0.0000
- traded_notional: 13228202.2396
- breakeven_cost_bps: 0.5337
- gross_edge_per_trade_bps: 0.5561
- costs_paid: 0.0000
- gross_pnl: 353.0033
- net_pnl: 353.0033

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8628, indicator 90.9824 (clip 20).
Clipped steps over the run: main 15.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8628 / 3.5015 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5688 / 2.5520 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.0011 / 6.2173 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.4193 / 27.5660 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.3509 / 90.9824 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.4981 / 17.0131 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.1773 / 51.0619 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.9891 / 17.1859 | 9.0000 / 0.0000 | 20.9% / 0.0% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.898 (corr skip/tower=0.093), h1=0.762 (corr skip/tower=0.056), h2=0.875 (corr skip/tower=0.079).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.172, long_above 0.5365, short_below 0.4539, median 0.4943. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.53% | +4.86 | +4.72% | 641 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.43% .. +6.73%) | -0.26% | -0.40 | | |

The random null enters at the strategy's rate (0.0775 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 80% of its seeds on net return, 78% on net Sharpe and 80% on gross return.
