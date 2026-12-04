# Evaluation report - dev split - run `20261204T080102Z-ff914f88-9e9f7da6-default__f-2__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8775 | 9739 | 10267 |
| n_eff of the scored moves (n scored // bars ahead) | 877 | 649 | 513 |
| true up-rate | 0.4858 | 0.4914 | 0.4888 |
| calls up (predicted up-rate) | 0.5854 | 0.6129 | 0.5163 |
| accuracy | 0.5189 | 0.5142 | 0.5119 |
| balanced accuracy | 0.5213 | 0.5162 | 0.5123 |
| precision (up) | 0.5040 | 0.5046 | 0.5007 |
| recall / sensitivity (up) | 0.6073 | 0.6293 | 0.5289 |
| specificity (down) | 0.4353 | 0.4030 | 0.4957 |
| F1 (up) | 0.5509 | 0.5601 | 0.5144 |
| MCC | 0.0432 | 0.0332 | 0.0246 |
| AUC | 0.5300 | 0.5279 | 0.5194 |
| AUC unmasked (every bar that moved, no deadband) | 0.5179 | 0.5228 | 0.5151 |
| Brier | 0.2491 | 0.2491 | 0.2493 |
| ECE (positive class) | 0.0178 | 0.0128 | 0.0124 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0142 | 0.0086 | 0.0112 |
| TP / FP / TN / FN | 2589 / 2548 / 1964 / 1674 | 3012 / 2957 / 1996 / 1774 | 2654 / 2647 / 2602 / 2364 |
| Gaussian readout: calls up | 0.4932 | n/a (beta = 0: readout is the constant 0.5) | 0.4359 |
| Gaussian readout: MCC | 0.0175 | n/a (beta = 0: readout is the constant 0.5) | 0.0306 |
| Gaussian readout: AUC | 0.5167 | n/a (beta = 0: readout is the constant 0.5) | 0.5101 |
| Gaussian readout: Brier | 0.2508 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0221 | n/a (beta = 0: readout is the constant 0.5) | 0.0123 |
| Gaussian readout of the raw heads: calls up | 0.4932 | 0.3552 | 0.4359 |
| Gaussian readout of the raw heads: MCC | 0.0175 | -0.0162 | 0.0306 |
| Gaussian readout of the raw heads: AUC | 0.5167 | 0.4960 | 0.5101 |
| Gaussian readout of the raw heads: Brier | 0.2520 | 0.2538 | 0.2553 |
| Gaussian readout of the raw heads: ECE | 0.0281 | 0.0528 | 0.0416 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 119.79 | 144.95 | 165.37 |
| RMSE ($), raw heads | 119.96 | 145.95 | 166.05 |
| RMSE ($), zero prediction | 119.62 | 144.95 | 165.39 |
| MAE ($), served | 77.38 | 93.84 | 107.96 |
| MAE ($), raw heads | 77.52 | 94.59 | 108.66 |
| MAE ($), zero prediction | 77.27 | 93.84 | 107.99 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0028 | n/a (beta = 0: served delta is 0) | 0.0003 |
| skill vs zero, raw heads | -0.0056 | -0.0139 | -0.0079 |
| EV, served | -0.0023 | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | -0.0049 | -0.0142 | -0.0082 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0057 | 0.0002 | 0.0219 |
| corr, Spearman, raw heads | 0.0266 | -0.0085 | 0.0237 |
| mean predicted ($), served | 1.23 | 0.00 | -0.08 |
| mean predicted ($), raw heads | 1.72 | -1.15 | -1.10 |
| mean realised ($) | -2.30 | -3.44 | -4.59 |
| share predicted up, raw heads | 0.5051 | 0.3746 | 0.4463 |
| share realised up | 0.4870 | 0.4868 | 0.4845 |
| shrink beta (served = beta x raw, fit on cal) | 0.7135 | 0.0000 | 0.0731 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.08 | 69.41 | 79.65 |
| CRPSS vs constant variance | 0.0338 | 0.0306 | 0.0319 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0428 | 0.0390 | 0.0356 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0383 | 0.0336 | 0.0290 |
| NLL | 6.0411 | 6.2664 | 6.3921 |
| PIT KS | 0.0241 | 0.0248 | 0.0240 |
| var / err^2 Spearman | 0.3817 | 0.3890 | 0.3813 |
| coverage of the 90% interval | 0.9003 | 0.8958 | 0.8926 |
| width of the 90% interval ($) | 341.20 | 413.53 | 479.68 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0165 | [-0.0132, 0.0498] | NOISE |
| h1 | 0.0167 | [-0.0207, 0.0522] | NOISE |
| h2 | 0.0143 | [-0.0260, 0.0485] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.714 / h1 0.000 / h2 0.073) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6938 | n/a (beta = 0: served delta is 0) | 0.5986 |
| abs(d h1) <= abs(d h2) | 0.6688 | n/a (beta = 0: served delta is 0) | 0.5829 |
| full chain h0 <= h1 <= h2 | 0.4110 | n/a (beta = 0: served delta is 0) | 0.3183 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6435 | 0.5934 | 0.6764 | 0.3942 |
| expected if the two signs were independent | 0.5013 | 0.4638 | 0.4956 | 0.2478 |

- P(up) unanimity (all three horizons call the same side): 0.8373

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0432 vs 0.0354 (+0.0078): beats, noise (boot z +0.56) | 0.0332 vs 0.0358 (-0.0026): does not beat, noise (boot z -0.17) | 0.0246 vs 0.0320 (-0.0074): does not beat, noise (boot z -0.36) |
| logreg_lags | direction/auc | 0.5300 vs 0.5314 (-0.0015): does not beat, noise (boot z -0.27) | 0.5279 vs 0.5308 (-0.0029): does not beat, noise (boot z -0.47) | 0.5194 vs 0.5261 (-0.0068): does not beat, noise (boot z -0.81) |
| logreg_lags | direction/brier | 0.2491 vs 0.2488 (-0.0004): does not beat, noise (DM z -1.22) | 0.2491 vs 0.2487 (-0.0004): does not beat, noise (DM z -1.45) | 0.2493 vs 0.2491 (-0.0002): does not beat, noise (DM z -0.69) |
| logreg_lags | direction/ece_pos | 0.0178 vs 0.0167 (-0.0011): does not beat, noise (boot z -0.20) | 0.0128 vs 0.0149 (+0.0022): beats, noise (boot z +0.41) | 0.0124 vs 0.0174 (+0.0050): beats, noise (boot z +0.84) |
| logreg_lags | direction/acc | 0.5189 vs 0.5181 (+0.0008): beats, noise (DM z +0.10) | 0.5142 vs 0.5172 (-0.0030): does not beat, noise (DM z -0.37) | 0.5119 vs 0.5155 (-0.0036): does not beat, noise (DM z -0.35) |
| logreg_lags | direction/bal_acc | 0.5213 vs 0.5177 (+0.0036): beats, noise (boot z +0.53) | 0.5162 vs 0.5178 (-0.0017): does not beat, noise (boot z -0.22) | 0.5123 vs 0.5160 (-0.0037): does not beat, noise (boot z -0.36) |
| contrarian | direction/mcc | 0.0432 vs 0.0418 (+0.0014): beats, noise (boot z +0.07) | 0.0332 vs 0.0319 (+0.0012): beats, noise (boot z +0.06) | 0.0246 vs 0.0196 (+0.0050): beats, noise (boot z +0.25) |
| contrarian | direction/auc | 0.5300 vs 0.5244 (+0.0055): beats, noise (boot z +0.45) | 0.5279 vs 0.5251 (+0.0028): beats, noise (boot z +0.25) | 0.5194 vs 0.5217 (-0.0023): does not beat, noise (boot z -0.20) |
| contrarian | direction/brier | 0.2491 vs 0.2493 (+0.0002): beats, noise (DM z +0.57) | 0.2491 vs 0.2494 (+0.0003): beats, noise (DM z +0.83) | 0.2493 vs 0.2494 (+0.0001): beats, noise (DM z +0.16) |
| contrarian | direction/ece_pos | 0.0178 vs 0.0164 (-0.0014): does not beat, noise (boot z -0.27) | 0.0128 vs 0.0139 (+0.0011): beats, noise (boot z +0.21) | 0.0124 vs 0.0149 (+0.0025): beats, noise (boot z +0.46) |
| contrarian | direction/acc | 0.5189 vs 0.5205 (-0.0016): does not beat, noise (DM z -0.15) | 0.5142 vs 0.5142 (+0.0000): does not beat, noise (DM z +0.00) | 0.5119 vs 0.5078 (+0.0041): beats, noise (DM z +0.38) |
| contrarian | direction/bal_acc | 0.5213 vs 0.5209 (+0.0004): beats, noise (boot z +0.04) | 0.5162 vs 0.5157 (+0.0004): beats, noise (boot z +0.05) | 0.5123 vs 0.5097 (+0.0026): beats, noise (boot z +0.26) |
| class_prior | direction/mcc | 0.0432 vs 0.0000 (+0.0432): beats, noise (boot z +1.92) | 0.0332 vs 0.0000 (+0.0332): beats, noise (boot z +1.32) | 0.0246 vs 0.0000 (+0.0246): beats, noise (boot z +0.98) |
| class_prior | direction/auc | 0.5300 vs 0.5000 (+0.0300): beats (boot z +2.21) | 0.5279 vs 0.5000 (+0.0279): beats, noise (boot z +1.80) | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.20) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0008): beats (DM z +1.97) | 0.2491 vs 0.2500 (+0.0009): beats (DM z +2.01) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +1.29) |
| class_prior | direction/ece_pos | 0.0178 vs 0.0139 (-0.0039): does not beat, noise (boot z -0.82) | 0.0128 vs 0.0104 (-0.0024): does not beat, noise (boot z -0.43) | 0.0124 vs 0.0129 (+0.0005): beats, noise (boot z +0.09) |
| class_prior | direction/acc | 0.5189 vs 0.5142 (+0.0047): beats, noise (DM z +0.24) | 0.5142 vs 0.4914 (+0.0228): beats, noise (DM z +1.29) | 0.5119 vs 0.4888 (+0.0232): beats, noise (DM z +1.05) |
| class_prior | direction/bal_acc | 0.5213 vs 0.5000 (+0.0213): beats, noise (boot z +1.92) | 0.5162 vs 0.5000 (+0.0162): beats, noise (boot z +1.32) | 0.5123 vs 0.5000 (+0.0123): beats, noise (boot z +0.98) |
| zero_delta | delta/rmse | 119.79 vs 119.62 (-0.17, -0.14%): does not beat, noise (DM z -0.76) | 144.95 vs 144.95 (+0.00, +0.00%): does not beat | 165.37 vs 165.39 (+0.03, +0.02%): beats, noise (DM z +0.69) |
| zero_delta | delta/mae | 77.38 vs 77.27 (-0.11, -0.15%): does not beat, noise (DM z -0.91) | 93.84 vs 93.84 (+0.00, +0.00%): does not beat | 107.96 vs 107.99 (+0.03, +0.03%): beats, noise (DM z +1.00) |
| mean_delta | delta/rmse | 119.79 vs 119.65 (-0.14, -0.12%): does not beat, noise (DM z -0.67) | 144.95 vs 145.00 (+0.05, +0.04%): beats, noise (DM z +1.07) | 165.37 vs 165.48 (+0.11, +0.07%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 77.38 vs 77.31 (-0.07, -0.09%): does not beat, noise (DM z -0.60) | 93.84 vs 93.91 (+0.06, +0.07%): beats, noise (DM z +1.49) | 107.96 vs 108.08 (+0.12, +0.12%): beats, noise (DM z +1.62) |
| const_var | variance/crps | 57.08 vs 59.08 (+2.00, +3.38%): beats (DM z +10.08) | 69.41 vs 71.61 (+2.19, +3.06%): beats (DM z +10.34) | 79.65 vs 82.27 (+2.62, +3.19%): beats (DM z +8.72) |
| const_var | variance/nll | 6.0411 vs 6.2722 (+0.2311): beats (DM z +5.05) | 6.2664 vs 6.4583 (+0.1920): beats (DM z +4.67) | 6.3921 vs 6.5861 (+0.1940): beats (DM z +3.90) |
| const_var | variance/pit_ks | 0.0241 vs 0.0612 (+0.0370): beats (boot z +4.67) | 0.0248 vs 0.0604 (+0.0356): beats (boot z +4.58) | 0.0240 vs 0.0624 (+0.0384): beats (boot z +4.30) |
| const_var | variance/corr_var_err2_spearman | 0.3817 vs 0.0000 (+0.3817): beats (boot z +13.22) | 0.3890 vs 0.0000 (+0.3890): beats (boot z +12.81) | 0.3813 vs 0.0000 (+0.3813): beats (boot z +12.05) |
| rv_gauss | variance/crps | 57.08 vs 56.81 (-0.27, -0.47%): does not beat, noise (DM z -1.17) | 69.41 vs 69.20 (-0.21, -0.31%): does not beat, noise (DM z -0.77) | 79.65 vs 79.89 (+0.24, +0.30%): beats, noise (DM z +0.72) |
| rv_gauss | variance/nll | 6.0411 vs 6.0387 (-0.0024): does not beat, noise (DM z -0.09) | 6.2664 vs 6.2582 (-0.0082): does not beat, noise (DM z -0.19) | 6.3921 vs 6.4133 (+0.0212): beats, noise (DM z +0.51) |
| rv_gauss | variance/pit_ks | 0.0241 vs 0.0265 (+0.0024): beats, noise (boot z +0.47) | 0.0248 vs 0.0323 (+0.0075): beats, noise (boot z +1.16) | 0.0240 vs 0.0343 (+0.0103): beats, noise (boot z +1.54) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3817 vs 0.3810 (+0.0008): beats, noise (boot z +0.10) | 0.3890 vs 0.3821 (+0.0068): beats, noise (boot z +0.76) | 0.3813 vs 0.3742 (+0.0071): beats, noise (boot z +0.75) |
| har | variance/crps | 57.08 vs 56.55 (-0.53, -0.94%): does not beat, significantly worse (DM z -2.41) | 69.41 vs 68.81 (-0.60, -0.87%): does not beat, significantly worse (DM z -2.37) | 79.65 vs 79.34 (-0.31, -0.39%): does not beat, noise (DM z -1.07) |
| har | variance/nll | 6.0411 vs 5.9927 (-0.0483): does not beat, significantly worse (DM z -1.99) | 6.2664 vs 6.2010 (-0.0654): does not beat, noise (DM z -1.77) | 6.3921 vs 6.3494 (-0.0427): does not beat, noise (DM z -1.25) |
| har | variance/pit_ks | 0.0241 vs 0.0215 (-0.0026): does not beat, noise (boot z -0.95) | 0.0248 vs 0.0228 (-0.0019): does not beat, noise (boot z -0.61) | 0.0240 vs 0.0249 (+0.0009): beats, noise (boot z +0.34) |
| har | variance/corr_var_err2_spearman | 0.3817 vs 0.3869 (-0.0051): does not beat, noise (boot z -0.71) | 0.3890 vs 0.3877 (+0.0013): beats, noise (boot z +0.16) | 0.3813 vs 0.3817 (-0.0004): does not beat, noise (boot z -0.04) |

## Backtest (costs included)

- n_trades: 487
- total_return: 0.0561
- sharpe_net: 7.4337
- sharpe_gross: 7.4337
- sortino: 10.6999
- max_drawdown: 0.0331
- hit_rate: 0.5893
- hit_rate_gross: 0.5893
- profit_factor: 1.1524
- avg_hold_bars: 9.5483
- exposure: 0.3132
- turnover: 987.1926
- fees_paid: 0.0000
- traded_notional: 9871918.1224
- breakeven_cost_bps: 1.1368
- gross_edge_per_trade_bps: 1.1435
- costs_paid: 0.0000
- gross_pnl: 561.1251
- net_pnl: 561.1251

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 99.4802, indicator 102.2323 (clip 20).
Clipped steps over the run: main 5.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.4570 / 22.4026 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3136.0000 / 3449.0000 / 3614.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0129 / 5.0934 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3148.0000 / 3456.0000 / 3630.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.6330 / 2.2500 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3106.0000 / 3506.0000 / 3687.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.4446 / 3.0101 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3740.0000 / 4153.0000 / 4357.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.1097 / 10.7475 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3174.0000 / 3533.0000 / 3727.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.7709 / 29.7531 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3093.0000 / 3411.0000 / 3596.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 99.4802 / 102.0960 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3269.0000 / 3581.0000 / 3805.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 43.1119 / 102.2323 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3131.0000 / 3453.0000 / 3694.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.909 (corr skip/tower=0.249), h1=0.929 (corr skip/tower=0.383), h2=0.876 (corr skip/tower=0.307).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-06T21:22:00 .. 2026-09-17T04:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.063, long_above 0.5194, short_below 0.4786, median 0.5018. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.61% | +7.43 | +3.31% | 487 |
| buy and hold | -4.30% | -4.23 | +6.79% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.29% .. +4.90%) | -0.00% | +0.01 | | |

The random null enters at the strategy's rate (0.0477 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 92% on net Sharpe and 98% on gross return.
