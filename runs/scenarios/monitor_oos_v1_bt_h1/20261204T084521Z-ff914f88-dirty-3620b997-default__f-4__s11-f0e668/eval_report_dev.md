# Evaluation report - dev split - run `20261204T084521Z-ff914f88-dirty-3620b997-default__f-4__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9500 | 10367 | 10976 |
| n_eff of the scored moves (n scored // bars ahead) | 950 | 691 | 548 |
| true up-rate | 0.4887 | 0.4889 | 0.4905 |
| calls up (predicted up-rate) | 0.6457 | 0.6384 | 0.6671 |
| accuracy | 0.5195 | 0.5148 | 0.5200 |
| balanced accuracy | 0.5228 | 0.5179 | 0.5232 |
| precision (up) | 0.5064 | 0.5029 | 0.5079 |
| recall / sensitivity (up) | 0.6690 | 0.6567 | 0.6908 |
| specificity (down) | 0.3766 | 0.3791 | 0.3557 |
| F1 (up) | 0.5764 | 0.5696 | 0.5854 |
| MCC | 0.0476 | 0.0372 | 0.0493 |
| AUC | 0.5345 | 0.5334 | 0.5354 |
| AUC unmasked (every bar that moved, no deadband) | 0.5239 | 0.5307 | 0.5312 |
| Brier | 0.2496 | 0.2496 | 0.2498 |
| ECE (positive class) | 0.0138 | 0.0130 | 0.0171 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0113 | 0.0111 | 0.0095 |
| TP / FP / TN / FN | 3106 / 3028 / 1829 / 1537 | 3328 / 3290 / 2009 / 1740 | 3719 / 3603 / 1989 / 1665 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2586 | 0.2374 | 0.2604 |
| Gaussian readout of the raw heads: MCC | 0.0477 | 0.0648 | 0.0308 |
| Gaussian readout of the raw heads: AUC | 0.5279 | 0.5263 | 0.5147 |
| Gaussian readout of the raw heads: Brier | 0.2491 | 0.2488 | 0.2504 |
| Gaussian readout of the raw heads: ECE | 0.0028 | 0.0074 | 0.0252 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 95.05 | 115.11 | 131.76 |
| RMSE ($), raw heads | 94.89 | 114.87 | 131.81 |
| RMSE ($), zero prediction | 95.05 | 115.11 | 131.76 |
| MAE ($), served | 67.33 | 82.08 | 94.51 |
| MAE ($), raw heads | 67.25 | 81.79 | 94.73 |
| MAE ($), zero prediction | 67.33 | 82.08 | 94.51 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | 0.0035 | 0.0042 | -0.0009 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0036 | 0.0044 | 0.0004 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0617 | 0.0679 | 0.0573 |
| corr, Spearman, raw heads | 0.0323 | 0.0410 | 0.0263 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.23 | -3.09 | -6.78 |
| mean realised ($) | -0.82 | -1.30 | -1.77 |
| share predicted up, raw heads | 0.2526 | 0.2522 | 0.2598 |
| share realised up | 0.4908 | 0.4876 | 0.4911 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 49.57 | 60.54 | 69.46 |
| CRPSS vs constant variance | 0.0316 | 0.0266 | 0.0270 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0437 | 0.0398 | 0.0387 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0377 | 0.0332 | 0.0319 |
| NLL | 5.8989 | 6.1075 | 6.2443 |
| PIT KS | 0.0594 | 0.0638 | 0.0598 |
| var / err^2 Spearman | 0.3281 | 0.3163 | 0.3026 |
| coverage of the 90% interval | 0.8967 | 0.8941 | 0.9009 |
| width of the 90% interval ($) | 293.56 | 365.00 | 426.09 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0164 | [-0.0123, 0.0450] | NOISE |
| h1 | 0.0399 | [0.0078, 0.0721] | WORKS |
| h2 | 0.0291 | [-0.0102, 0.0668] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6183 | n/a (beta = 0: served delta is 0) | 0.5967 |
| abs(d h1) <= abs(d h2) | 0.7302 | n/a (beta = 0: served delta is 0) | 0.5764 |
| full chain h0 <= h1 <= h2 | 0.4224 | n/a (beta = 0: served delta is 0) | 0.3085 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4669 | 0.5106 | 0.4703 | 0.2506 |
| expected if the two signs were independent | 0.4178 | 0.4221 | 0.4107 | 0.1999 |

- P(up) unanimity (all three horizons call the same side): 0.8467

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0476 vs 0.0474 (+0.0001): beats, noise (boot z +0.02) | 0.0372 vs 0.0446 (-0.0073): does not beat, noise (boot z -0.84) | 0.0493 vs 0.0453 (+0.0039): beats, noise (boot z +0.28) |
| logreg_lags | direction/auc | 0.5345 vs 0.5320 (+0.0025): beats, noise (boot z +1.18) | 0.5334 vs 0.5312 (+0.0022): beats, noise (boot z +0.89) | 0.5354 vs 0.5317 (+0.0037): beats, noise (boot z +1.00) |
| logreg_lags | direction/brier | 0.2496 vs 0.2493 (-0.0004): does not beat, noise (DM z -0.58) | 0.2496 vs 0.2493 (-0.0003): does not beat, noise (DM z -0.50) | 0.2498 vs 0.2491 (-0.0007): does not beat, noise (DM z -0.81) |
| logreg_lags | direction/ece_pos | 0.0138 vs 0.0171 (+0.0033): beats, noise (boot z +0.36) | 0.0130 vs 0.0182 (+0.0053): beats, noise (boot z +0.62) | 0.0171 vs 0.0148 (-0.0023): does not beat, noise (boot z -0.19) |
| logreg_lags | direction/acc | 0.5195 vs 0.5219 (-0.0024): does not beat, noise (DM z -0.51) | 0.5148 vs 0.5200 (-0.0052): does not beat, noise (DM z -1.16) | 0.5200 vs 0.5214 (-0.0014): does not beat, noise (DM z -0.18) |
| logreg_lags | direction/bal_acc | 0.5228 vs 0.5235 (-0.0007): does not beat, noise (boot z -0.17) | 0.5179 vs 0.5220 (-0.0041): does not beat, noise (boot z -0.96) | 0.5232 vs 0.5225 (+0.0007): beats, noise (boot z +0.10) |
| contrarian | direction/mcc | 0.0476 vs 0.0541 (-0.0065): does not beat, noise (boot z -0.39) | 0.0372 vs 0.0434 (-0.0062): does not beat, noise (boot z -0.39) | 0.0493 vs 0.0465 (+0.0028): beats, noise (boot z +0.19) |
| contrarian | direction/auc | 0.5345 vs 0.5303 (+0.0043): beats, noise (boot z +0.46) | 0.5334 vs 0.5311 (+0.0023): beats, noise (boot z +0.31) | 0.5354 vs 0.5324 (+0.0030): beats, noise (boot z +0.63) |
| contrarian | direction/brier | 0.2496 vs 0.2494 (-0.0002): does not beat, noise (DM z -0.40) | 0.2496 vs 0.2494 (-0.0003): does not beat, noise (DM z -0.52) | 0.2498 vs 0.2492 (-0.0006): does not beat, noise (DM z -0.69) |
| contrarian | direction/ece_pos | 0.0138 vs 0.0169 (+0.0031): beats, noise (boot z +0.43) | 0.0130 vs 0.0179 (+0.0049): beats, noise (boot z +0.66) | 0.0171 vs 0.0145 (-0.0026): does not beat, noise (boot z -0.23) |
| contrarian | direction/acc | 0.5195 vs 0.5246 (-0.0052): does not beat, noise (DM z -0.63) | 0.5148 vs 0.5187 (-0.0039): does not beat, noise (DM z -0.49) | 0.5200 vs 0.5220 (-0.0019): does not beat, noise (DM z -0.24) |
| contrarian | direction/bal_acc | 0.5228 vs 0.5266 (-0.0039): does not beat, noise (boot z -0.47) | 0.5179 vs 0.5212 (-0.0033): does not beat, noise (boot z -0.42) | 0.5232 vs 0.5231 (+0.0001): beats, noise (boot z +0.02) |
| class_prior | direction/mcc | 0.0476 vs 0.0000 (+0.0476): beats (boot z +2.35) | 0.0372 vs 0.0000 (+0.0372): beats, noise (boot z +1.55) | 0.0493 vs 0.0000 (+0.0493): beats, noise (boot z +1.73) |
| class_prior | direction/auc | 0.5345 vs 0.5000 (+0.0345): beats (boot z +2.89) | 0.5334 vs 0.5000 (+0.0334): beats (boot z +2.32) | 0.5354 vs 0.5000 (+0.0354): beats (boot z +2.03) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats (DM z +2.74) | 0.2496 vs 0.2502 (+0.0005): beats (DM z +2.39) | 0.2498 vs 0.2501 (+0.0003): beats (DM z +2.15) |
| class_prior | direction/ece_pos | 0.0138 vs 0.0158 (+0.0020): beats, noise (boot z +0.23) | 0.0130 vs 0.0170 (+0.0040): beats, noise (boot z +0.48) | 0.0171 vs 0.0130 (-0.0040): does not beat, noise (boot z -0.35) |
| class_prior | direction/acc | 0.5195 vs 0.4887 (+0.0307): beats (DM z +2.23) | 0.5148 vs 0.4889 (+0.0259): beats, noise (DM z +1.65) | 0.5200 vs 0.4905 (+0.0295): beats, noise (DM z +1.77) |
| class_prior | direction/bal_acc | 0.5228 vs 0.5000 (+0.0228): beats (boot z +2.36) | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.56) | 0.5232 vs 0.5000 (+0.0232): beats, noise (boot z +1.74) |
| zero_delta | delta/rmse | 95.05 vs 95.05 (+0.00, +0.00%): does not beat | 115.11 vs 115.11 (+0.00, +0.00%): does not beat | 131.76 vs 131.76 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 67.33 vs 67.33 (+0.00, +0.00%): does not beat | 82.08 vs 82.08 (+0.00, +0.00%): does not beat | 94.51 vs 94.51 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 95.05 vs 95.05 (-0.00, -0.00%): does not beat, noise (DM z -0.33) | 115.11 vs 115.11 (-0.00, -0.00%): does not beat, noise (DM z -0.36) | 131.76 vs 131.75 (-0.00, -0.00%): does not beat, noise (DM z -0.37) |
| mean_delta | delta/mae | 67.33 vs 67.32 (-0.00, -0.00%): does not beat, noise (DM z -0.69) | 82.08 vs 82.07 (-0.01, -0.01%): does not beat, noise (DM z -0.89) | 94.51 vs 94.51 (-0.00, -0.01%): does not beat, noise (DM z -0.52) |
| const_var | variance/crps | 49.57 vs 51.18 (+1.62, +3.16%): beats (DM z +10.09) | 60.54 vs 62.20 (+1.65, +2.66%): beats (DM z +10.33) | 69.46 vs 71.38 (+1.93, +2.70%): beats (DM z +7.29) |
| const_var | variance/nll | 5.8989 vs 5.9846 (+0.0857): beats (DM z +6.82) | 6.1075 vs 6.1759 (+0.0684): beats (DM z +6.64) | 6.2443 vs 6.3113 (+0.0669): beats (DM z +4.39) |
| const_var | variance/pit_ks | 0.0594 vs 0.0852 (+0.0257): beats (boot z +5.66) | 0.0638 vs 0.0820 (+0.0182): beats (boot z +5.93) | 0.0598 vs 0.0816 (+0.0218): beats (boot z +4.79) |
| const_var | variance/corr_var_err2_spearman | 0.3281 vs 0.0000 (+0.3281): beats (boot z +14.11) | 0.3163 vs 0.0000 (+0.3163): beats (boot z +12.60) | 0.3026 vs 0.0000 (+0.3026): beats (boot z +10.64) |
| rv_gauss | variance/crps | 49.57 vs 49.26 (-0.31, -0.63%): does not beat, significantly worse (DM z -2.60) | 60.54 vs 60.13 (-0.41, -0.69%): does not beat, significantly worse (DM z -2.18) | 69.46 vs 69.11 (-0.35, -0.50%): does not beat, noise (DM z -1.54) |
| rv_gauss | variance/nll | 5.8989 vs 5.9670 (+0.0681): beats (DM z +2.90) | 6.1075 vs 6.1635 (+0.0560): beats, noise (DM z +1.95) | 6.2443 vs 6.3059 (+0.0615): beats (DM z +1.97) |
| rv_gauss | variance/pit_ks | 0.0594 vs 0.0253 (-0.0341): does not beat, significantly worse (boot z -4.35) | 0.0638 vs 0.0250 (-0.0388): does not beat, significantly worse (boot z -4.63) | 0.0598 vs 0.0218 (-0.0380): does not beat, significantly worse (boot z -4.26) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3281 vs 0.3245 (+0.0035): beats, noise (boot z +0.43) | 0.3163 vs 0.3114 (+0.0049): beats, noise (boot z +0.55) | 0.3026 vs 0.3074 (-0.0048): does not beat, noise (boot z -0.44) |
| har | variance/crps | 49.57 vs 48.95 (-0.62, -1.27%): does not beat, significantly worse (DM z -5.99) | 60.54 vs 59.72 (-0.82, -1.38%): does not beat, significantly worse (DM z -5.50) | 69.46 vs 68.62 (-0.84, -1.22%): does not beat, significantly worse (DM z -4.68) |
| har | variance/nll | 5.8989 vs 5.8982 (-0.0007): does not beat, noise (DM z -0.06) | 6.1075 vs 6.0951 (-0.0125): does not beat, noise (DM z -0.83) | 6.2443 vs 6.2359 (-0.0085): does not beat, noise (DM z -0.58) |
| har | variance/pit_ks | 0.0594 vs 0.0196 (-0.0399): does not beat, significantly worse (boot z -8.75) | 0.0638 vs 0.0190 (-0.0448): does not beat, significantly worse (boot z -8.40) | 0.0598 vs 0.0216 (-0.0382): does not beat, significantly worse (boot z -8.57) |
| har | variance/corr_var_err2_spearman | 0.3281 vs 0.3466 (-0.0185): does not beat, significantly worse (boot z -2.16) | 0.3163 vs 0.3301 (-0.0138): does not beat, noise (boot z -1.52) | 0.3026 vs 0.3283 (-0.0257): does not beat, significantly worse (boot z -2.22) |

## Backtest (costs included)

- n_trades: 456
- total_return: 0.0604
- sharpe_net: 8.6927
- sharpe_gross: 8.6927
- sortino: 12.2056
- max_drawdown: 0.0235
- hit_rate: 0.6184
- hit_rate_gross: 0.6184
- profit_factor: 1.1936
- avg_hold_bars: 9.8991
- exposure: 0.3040
- turnover: 951.3221
- fees_paid: 0.0000
- traded_notional: 9512683.7251
- breakeven_cost_bps: 1.2709
- gross_edge_per_trade_bps: 1.3044
- costs_paid: 0.0000
- gross_pnl: 604.4751
- net_pnl: 604.4751

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 90.1362, indicator 246.7513 (clip 20).
Clipped steps over the run: main 7.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 33.2746 / 124.1950 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2961.0000 / 3313.0000 / 3590.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1741 / 11.6768 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3323.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.2401 / 2.0032 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3015.0000 / 3339.0000 / 3545.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.4747 / 5.5713 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3600.0000 / 3985.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.4775 / 19.3915 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2958.0000 / 3316.0000 / 3579.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 54.7674 / 246.7513 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2949.0000 / 3351.0000 / 3589.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 90.1362 / 189.2164 | 4.0000 / 1.0000 | 9.3% / 2.3% | 0.0000 | 3089.0000 / 3459.0000 / 3705.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.0913 / 37.1795 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3002.0000 / 3359.0000 / 3529.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.983 (corr skip/tower=0.202), h1=0.991 (corr skip/tower=0.132), h2=0.988 (corr skip/tower=0.230).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-07T00:16:00 .. 2026-07-17T07:46:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9351, long_above 0.5093, short_below 0.4936, median 0.5018. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +6.04% | +8.69 | +2.35% | 456 |
| buy and hold | -1.83% | -1.64 | +4.33% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.39% .. +4.50%) | -0.21% | -0.35 | | |

The random null enters at the strategy's rate (0.0441 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 99% of its seeds on net return, 97% on net Sharpe and 99% on gross return.
