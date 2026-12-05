# Evaluation report - dev split - run `20261205T071814Z-c0d9ba12-9ffd12f0-window_sigma__f-9__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11577 | 12122 | 12471 |
| n_eff of the scored moves (n scored // bars ahead) | 1157 | 808 | 623 |
| true up-rate | 0.5119 | 0.5140 | 0.5101 |
| calls up (predicted up-rate) | 0.5843 | 0.6298 | 0.6682 |
| accuracy | 0.5358 | 0.5251 | 0.5284 |
| balanced accuracy | 0.5338 | 0.5215 | 0.5250 |
| precision (up) | 0.5408 | 0.5310 | 0.5289 |
| recall / sensitivity (up) | 0.6173 | 0.6506 | 0.6927 |
| specificity (down) | 0.4504 | 0.3923 | 0.3573 |
| F1 (up) | 0.5765 | 0.5848 | 0.5998 |
| MCC | 0.0686 | 0.0444 | 0.0531 |
| AUC | 0.5560 | 0.5514 | 0.5516 |
| AUC unmasked (every bar that moved, no deadband) | 0.5490 | 0.5455 | 0.5461 |
| Brier | 0.2483 | 0.2481 | 0.2482 |
| ECE (positive class) | 0.0182 | 0.0060 | 0.0069 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0119 | 0.0140 | 0.0101 |
| TP / FP / TN / FN | 3658 / 3106 / 2545 / 2268 | 4054 / 3580 / 2311 / 2177 | 4407 / 3926 / 2183 / 1955 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8144 | 0.9125 | 0.9024 |
| Gaussian readout of the raw heads: MCC | -0.0084 | 0.0020 | -0.0104 |
| Gaussian readout of the raw heads: AUC | 0.4980 | 0.4981 | 0.4826 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2519 | 0.2556 |
| Gaussian readout of the raw heads: ECE | 0.0277 | 0.0400 | 0.0637 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 175.61 | 213.39 | 246.28 |
| RMSE ($), raw heads | 176.30 | 215.22 | 250.09 |
| RMSE ($), zero prediction | 175.61 | 213.39 | 246.28 |
| MAE ($), served | 122.85 | 148.95 | 171.67 |
| MAE ($), raw heads | 123.06 | 149.83 | 174.37 |
| MAE ($), zero prediction | 122.85 | 148.95 | 171.67 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0078 | -0.0173 | -0.0312 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0058 | -0.0073 | -0.0136 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0146 | -0.0012 | 0.0011 |
| corr, Spearman, raw heads | 0.0058 | 0.0022 | -0.0053 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 7.92 | 21.33 | 32.75 |
| mean realised ($) | 0.00 | 0.04 | 0.06 |
| share predicted up, raw heads | 0.8222 | 0.9152 | 0.9027 |
| share realised up | 0.5091 | 0.5105 | 0.5099 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 89.66 | 109.58 | 126.41 |
| CRPSS vs constant variance | 0.0293 | 0.0257 | 0.0255 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0305 | 0.0304 | 0.0299 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0296 | 0.0292 | 0.0278 |
| NLL | 6.5225 | 6.7141 | 6.8586 |
| PIT KS | 0.0222 | 0.0442 | 0.0418 |
| var / err^2 Spearman | 0.2987 | 0.2814 | 0.2755 |
| coverage of the 90% interval | 0.9129 | 0.9086 | 0.9119 |
| width of the 90% interval ($) | 563.89 | 688.18 | 799.80 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0619 | [0.0375, 0.0880] | WORKS |
| h1 | 0.0688 | [0.0391, 0.1005] | WORKS |
| h2 | 0.0696 | [0.0383, 0.1039] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.9224 | n/a (beta = 0: served delta is 0) | 0.5825 |
| abs(d h1) <= abs(d h2) | 0.9014 | n/a (beta = 0: served delta is 0) | 0.5635 |
| full chain h0 <= h1 <= h2 | 0.8403 | n/a (beta = 0: served delta is 0) | 0.2860 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6134 | 0.6792 | 0.7261 | 0.5332 |
| expected if the two signs were independent | 0.5502 | 0.6059 | 0.6314 | 0.4652 |

- P(up) unanimity (all three horizons call the same side): 0.8689

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0686 vs 0.0691 (-0.0005): does not beat, noise (boot z -0.07) | 0.0444 vs 0.0496 (-0.0051): does not beat, noise (boot z -0.44) | 0.0531 vs 0.0527 (+0.0004): beats, noise (boot z +0.04) |
| logreg_lags | direction/auc | 0.5560 vs 0.5537 (+0.0024): beats, noise (boot z +0.66) | 0.5514 vs 0.5520 (-0.0006): does not beat, noise (boot z -0.16) | 0.5516 vs 0.5501 (+0.0015): beats, noise (boot z +0.29) |
| logreg_lags | direction/brier | 0.2483 vs 0.2483 (-0.0000): does not beat, noise (DM z -0.08) | 0.2481 vs 0.2481 (-0.0001): does not beat, noise (DM z -0.17) | 0.2482 vs 0.2480 (-0.0002): does not beat, noise (DM z -0.46) |
| logreg_lags | direction/ece_pos | 0.0182 vs 0.0180 (-0.0002): does not beat, noise (boot z -0.06) | 0.0060 vs 0.0061 (+0.0001): beats, noise (boot z +0.01) | 0.0069 vs 0.0084 (+0.0015): beats, noise (boot z +0.23) |
| logreg_lags | direction/acc | 0.5358 vs 0.5365 (-0.0007): does not beat, noise (DM z -0.17) | 0.5251 vs 0.5285 (-0.0034): does not beat, noise (DM z -0.52) | 0.5284 vs 0.5279 (+0.0005): beats, noise (DM z +0.08) |
| logreg_lags | direction/bal_acc | 0.5338 vs 0.5332 (+0.0006): beats, noise (boot z +0.16) | 0.5215 vs 0.5214 (+0.0000): beats, noise (boot z +0.01) | 0.5250 vs 0.5230 (+0.0020): beats, noise (boot z +0.36) |
| contrarian | direction/mcc | 0.0686 vs 0.0672 (+0.0014): beats, noise (boot z +0.08) | 0.0444 vs 0.0331 (+0.0114): beats, noise (boot z +0.51) | 0.0531 vs 0.0265 (+0.0266): beats, noise (boot z +1.11) |
| contrarian | direction/auc | 0.5560 vs 0.5432 (+0.0128): beats, noise (boot z +1.29) | 0.5514 vs 0.5351 (+0.0163): beats, noise (boot z +1.58) | 0.5516 vs 0.5352 (+0.0164): beats, noise (boot z +1.56) |
| contrarian | direction/brier | 0.2483 vs 0.2491 (+0.0008): beats (DM z +2.50) | 0.2481 vs 0.2490 (+0.0009): beats, noise (DM z +1.93) | 0.2482 vs 0.2489 (+0.0007): beats, noise (DM z +1.50) |
| contrarian | direction/ece_pos | 0.0182 vs 0.0221 (+0.0039): beats, noise (boot z +0.48) | 0.0060 vs 0.0030 (-0.0030): does not beat, noise (boot z -0.54) | 0.0069 vs 0.0035 (-0.0035): does not beat, noise (boot z -0.50) |
| contrarian | direction/acc | 0.5358 vs 0.5356 (+0.0002): beats, noise (DM z +0.02) | 0.5251 vs 0.5213 (+0.0038): beats, noise (DM z +0.38) | 0.5284 vs 0.5166 (+0.0119): beats, noise (DM z +1.08) |
| contrarian | direction/bal_acc | 0.5338 vs 0.5321 (+0.0018): beats, noise (boot z +0.20) | 0.5215 vs 0.5144 (+0.0070): beats, noise (boot z +0.69) | 0.5250 vs 0.5114 (+0.0136): beats, noise (boot z +1.25) |
| class_prior | direction/mcc | 0.0686 vs 0.0000 (+0.0686): beats (boot z +3.84) | 0.0444 vs 0.0000 (+0.0444): beats (boot z +1.99) | 0.0531 vs 0.0000 (+0.0531): beats (boot z +2.10) |
| class_prior | direction/auc | 0.5560 vs 0.5000 (+0.0560): beats (boot z +4.96) | 0.5514 vs 0.5000 (+0.0514): beats (boot z +3.78) | 0.5516 vs 0.5000 (+0.0516): beats (boot z +3.29) |
| class_prior | direction/brier | 0.2483 vs 0.2499 (+0.0016): beats (DM z +3.69) | 0.2481 vs 0.2498 (+0.0017): beats (DM z +2.69) | 0.2482 vs 0.2499 (+0.0017): beats (DM z +2.70) |
| class_prior | direction/ece_pos | 0.0182 vs 0.0064 (-0.0118): does not beat, noise (boot z -1.36) | 0.0060 vs 0.0027 (-0.0033): does not beat, noise (boot z -0.61) | 0.0069 vs 0.0020 (-0.0050): does not beat, noise (boot z -0.69) |
| class_prior | direction/acc | 0.5358 vs 0.5119 (+0.0239): beats, noise (DM z +1.84) | 0.5251 vs 0.5140 (+0.0111): beats, noise (DM z +0.75) | 0.5284 vs 0.5101 (+0.0183): beats, noise (DM z +1.19) |
| class_prior | direction/bal_acc | 0.5338 vs 0.5000 (+0.0338): beats (boot z +3.85) | 0.5215 vs 0.5000 (+0.0215): beats (boot z +2.00) | 0.5250 vs 0.5000 (+0.0250): beats (boot z +2.11) |
| zero_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): does not beat | 213.39 vs 213.39 (+0.00, +0.00%): does not beat | 246.28 vs 246.28 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 122.85 vs 122.85 (+0.00, +0.00%): does not beat | 148.95 vs 148.95 (+0.00, +0.00%): does not beat | 171.67 vs 171.67 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 175.61 vs 175.61 (+0.00, +0.00%): beats, noise (DM z +0.09) | 213.39 vs 213.39 (+0.00, +0.00%): beats, noise (DM z +0.10) | 246.28 vs 246.28 (+0.01, +0.00%): beats, noise (DM z +0.11) |
| mean_delta | delta/mae | 122.85 vs 122.87 (+0.02, +0.01%): beats, noise (DM z +1.08) | 148.95 vs 148.97 (+0.03, +0.02%): beats, noise (DM z +1.03) | 171.67 vs 171.71 (+0.04, +0.02%): beats, noise (DM z +0.88) |
| const_var | variance/crps | 89.66 vs 92.37 (+2.71, +2.93%): beats (DM z +7.62) | 109.58 vs 112.47 (+2.89, +2.57%): beats (DM z +5.15) | 126.41 vs 129.71 (+3.30, +2.55%): beats (DM z +4.52) |
| const_var | variance/nll | 6.5225 vs 6.5876 (+0.0651): beats (DM z +2.73) | 6.7141 vs 6.7821 (+0.0680): beats (DM z +2.50) | 6.8586 vs 6.9254 (+0.0668): beats (DM z +2.07) |
| const_var | variance/pit_ks | 0.0222 vs 0.0644 (+0.0422): beats (boot z +7.08) | 0.0442 vs 0.0740 (+0.0298): beats (boot z +4.59) | 0.0418 vs 0.0767 (+0.0350): beats (boot z +5.11) |
| const_var | variance/corr_var_err2_spearman | 0.2987 vs 0.0000 (+0.2987): beats (boot z +10.91) | 0.2814 vs 0.0000 (+0.2814): beats (boot z +9.44) | 0.2755 vs 0.0000 (+0.2755): beats (boot z +8.65) |
| rv_gauss | variance/crps | 89.66 vs 89.63 (-0.03, -0.03%): does not beat, noise (DM z -0.57) | 109.58 vs 109.19 (-0.40, -0.36%): does not beat, significantly worse (DM z -3.26) | 126.41 vs 126.11 (-0.30, -0.24%): does not beat, significantly worse (DM z -1.96) |
| rv_gauss | variance/nll | 6.5225 vs 6.5484 (+0.0259): beats (DM z +3.25) | 6.7141 vs 6.7479 (+0.0339): beats (DM z +2.94) | 6.8586 vs 6.8982 (+0.0396): beats (DM z +3.01) |
| rv_gauss | variance/pit_ks | 0.0222 vs 0.0166 (-0.0056): does not beat, noise (boot z -1.65) | 0.0442 vs 0.0223 (-0.0218): does not beat, significantly worse (boot z -4.86) | 0.0418 vs 0.0214 (-0.0203): does not beat, significantly worse (boot z -3.30) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2987 vs 0.2978 (+0.0008): beats, noise (boot z +0.32) | 0.2814 vs 0.2798 (+0.0017): beats, noise (boot z +1.06) | 0.2755 vs 0.2753 (+0.0002): beats, noise (boot z +0.21) |
| har | variance/crps | 89.66 vs 89.55 (-0.10, -0.12%): does not beat, noise (DM z -0.94) | 109.58 vs 109.05 (-0.53, -0.49%): does not beat, significantly worse (DM z -2.74) | 126.41 vs 125.84 (-0.57, -0.45%): does not beat, significantly worse (DM z -2.20) |
| har | variance/nll | 6.5225 vs 6.5174 (-0.0051): does not beat, noise (DM z -0.55) | 6.7141 vs 6.7066 (-0.0074): does not beat, noise (DM z -0.73) | 6.8586 vs 6.8489 (-0.0097): does not beat, noise (DM z -0.83) |
| har | variance/pit_ks | 0.0222 vs 0.0192 (-0.0031): does not beat, noise (boot z -1.33) | 0.0442 vs 0.0285 (-0.0156): does not beat, significantly worse (boot z -5.51) | 0.0418 vs 0.0273 (-0.0145): does not beat, significantly worse (boot z -4.24) |
| har | variance/corr_var_err2_spearman | 0.2987 vs 0.3046 (-0.0059): does not beat, noise (boot z -1.13) | 0.2814 vs 0.2852 (-0.0037): does not beat, noise (boot z -0.52) | 0.2755 vs 0.2776 (-0.0020): does not beat, noise (boot z -0.26) |

## Backtest (costs included)

- n_trades: 553
- total_return: 0.0357
- sharpe_net: 3.1585
- sharpe_gross: 3.1585
- sortino: 4.2361
- max_drawdown: 0.0542
- hit_rate: 0.6184
- hit_rate_gross: 0.6184
- profit_factor: 1.0583
- avg_hold_bars: 10.5660
- exposure: 0.3935
- turnover: 1151.1772
- fees_paid: 0.0000
- traded_notional: 11511689.3634
- breakeven_cost_bps: 0.6198
- gross_edge_per_trade_bps: 0.6743
- costs_paid: 0.0000
- gross_pnl: 356.7385
- net_pnl: 356.7385

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 28.8552, indicator 52.1457 (clip 20).
Clipped steps over the run: main 2.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.8552 / 41.4828 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3359.0000 / 3600.0000 / 3855.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.6835 / 2.0395 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3303.0000 / 3631.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.9787 / 24.3990 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3303.0000 / 3532.0000 / 3799.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.8581 / 11.1663 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3968.0000 / 4332.0000 / 4601.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.1125 / 32.3589 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3342.0000 / 3597.0000 / 3772.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.0824 / 52.1457 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3329.0000 / 3601.0000 / 3809.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.9319 / 35.5944 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3487.0000 / 3740.0000 / 3951.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.004 (corr skip/tower=-0.259), h1=0.992 (corr skip/tower=0.284), h2=0.988 (corr skip/tower=0.481).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-07T11:16:00 .. 2026-02-17T18:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.6915, long_above 0.5371, short_below 0.4751, median 0.5049. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.57% | +3.16 | +5.42% | 553 |
| buy and hold | +0.02% | +0.31 | +9.74% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.19% .. +10.51%) | +0.55% | +0.54 | | |

The random null enters at the strategy's rate (0.0614 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 66% on net Sharpe and 66% on gross return.
