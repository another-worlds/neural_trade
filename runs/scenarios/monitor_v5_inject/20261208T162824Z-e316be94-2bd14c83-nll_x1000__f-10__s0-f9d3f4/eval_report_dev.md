# Evaluation report - dev split - run `20261208T162824Z-e316be94-2bd14c83-nll_x1000__f-10__s0-f9d3f4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5294 | 0.6955 | 0.7358 |
| accuracy | 0.5208 | 0.5325 | 0.5311 |
| balanced accuracy | 0.5203 | 0.5279 | 0.5252 |
| precision (up) | 0.5284 | 0.5318 | 0.5296 |
| recall / sensitivity (up) | 0.5493 | 0.7228 | 0.7604 |
| specificity (down) | 0.4913 | 0.3331 | 0.2900 |
| F1 (up) | 0.5386 | 0.6127 | 0.6244 |
| MCC | 0.0407 | 0.0607 | 0.0571 |
| AUC | 0.5236 | 0.5299 | 0.5403 |
| AUC unmasked (every bar that moved, no deadband) | 0.5218 | 0.5206 | 0.5289 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0124 | 0.0229 | 0.0203 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2422 / 2162 / 2088 / 1987 | 3590 / 3161 / 1579 / 1377 | 4011 / 3562 / 1455 / 1264 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.1666 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0440 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5349 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0139 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4084 | 0.1666 | 0.7948 |
| Gaussian readout of the raw heads: MCC | 0.0487 | 0.0440 | 0.0493 |
| Gaussian readout of the raw heads: AUC | 0.5358 | 0.5349 | 0.5336 |
| Gaussian readout of the raw heads: Brier | 0.2502 | 0.2536 | 0.2513 |
| Gaussian readout of the raw heads: ECE | 0.0241 | 0.0672 | 0.0358 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.42 | 178.57 |
| RMSE ($), raw heads | 125.62 | 156.61 | 178.81 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.66 | 118.17 |
| MAE ($), raw heads | 82.71 | 103.33 | 119.30 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0001 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0052 | -0.0284 | -0.0027 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0004 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0050 | -0.0089 | -0.0016 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0380 | 0.0377 | 0.0415 |
| corr, Spearman, raw heads | 0.0514 | 0.0515 | 0.0380 |
| mean predicted ($), served | 0.00 | -0.75 | 0.00 |
| mean predicted ($), raw heads | -0.40 | -17.61 | 14.25 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.4489 | 0.2005 | 0.8138 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0423 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 61.68 | 76.11 | 88.23 |
| CRPSS vs constant variance | 0.1553 | 0.1480 | 0.1465 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1113 | 6.3205 | 6.4638 |
| PIT KS | 0.0864 | 0.0866 | 0.0804 |
| var / err^2 Spearman | 0.3561 | 0.3419 | 0.3318 |
| coverage of the 90% interval | 0.8914 | 0.8851 | 0.8774 |
| width of the 90% interval ($) | 345.92 | 419.67 | 477.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0109 | [-0.0251, 0.0453] | NOISE |
| h1 | -0.0110 | [-0.0496, 0.0232] | NOISE |
| h2 | 0.0194 | [-0.0270, 0.0618] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.042 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7365 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.4957 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.2534 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5879 | 0.4248 | 0.7501 | 0.2188 |
| expected if the two signs were independent | 0.4930 | 0.3641 | 0.6622 | 0.1507 |

- P(up) unanimity (all three horizons call the same side): 0.7645

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0407 vs 0.0008 (+0.0399): beats (boot z +2.73) | 0.0607 vs 0.0176 (+0.0431): beats, noise (boot z +1.79) | 0.0571 vs 0.0411 (+0.0160): beats, noise (boot z +0.58) |
| logreg_lags | direction/auc | 0.5236 vs 0.5127 (+0.0109): beats (boot z +2.05) | 0.5299 vs 0.5147 (+0.0152): beats (boot z +2.04) | 0.5403 vs 0.5271 (+0.0132): beats, noise (boot z +1.42) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +0.88) | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +1.03) | 0.2492 vs 0.2495 (+0.0002): beats, noise (DM z +0.70) |
| logreg_lags | direction/ece_pos | 0.0124 vs 0.0173 (+0.0050): beats, noise (boot z +0.41) | 0.0229 vs 0.0174 (-0.0056): does not beat, noise (boot z -0.48) | 0.0203 vs 0.0170 (-0.0033): does not beat, noise (boot z -0.34) |
| logreg_lags | direction/acc | 0.5208 vs 0.4986 (+0.0223): beats (DM z +2.73) | 0.5325 vs 0.5060 (+0.0265): beats, noise (DM z +1.79) | 0.5311 vs 0.5179 (+0.0132): beats, noise (DM z +0.77) |
| logreg_lags | direction/bal_acc | 0.5203 vs 0.5004 (+0.0199): beats (boot z +2.76) | 0.5279 vs 0.5086 (+0.0193): beats, noise (boot z +1.71) | 0.5252 vs 0.5202 (+0.0050): beats, noise (boot z +0.39) |
| contrarian | direction/mcc | 0.0407 vs 0.0009 (+0.0398): beats, noise (boot z +1.91) | 0.0607 vs 0.0099 (+0.0508): beats, noise (boot z +1.87) | 0.0571 vs 0.0239 (+0.0333): beats, noise (boot z +1.05) |
| contrarian | direction/auc | 0.5236 vs 0.5048 (+0.0188): beats (boot z +2.04) | 0.5299 vs 0.5139 (+0.0160): beats, noise (boot z +1.59) | 0.5403 vs 0.5316 (+0.0087): beats, noise (boot z +0.73) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.47) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.25) | 0.2492 vs 0.2494 (+0.0001): beats, noise (DM z +0.36) |
| contrarian | direction/ece_pos | 0.0124 vs 0.0150 (+0.0026): beats, noise (boot z +0.23) | 0.0229 vs 0.0169 (-0.0061): does not beat, noise (boot z -0.52) | 0.0203 vs 0.0167 (-0.0036): does not beat, noise (boot z -0.35) |
| contrarian | direction/acc | 0.5208 vs 0.4976 (+0.0232): beats (DM z +2.05) | 0.5325 vs 0.5015 (+0.0310): beats, noise (DM z +1.87) | 0.5311 vs 0.5075 (+0.0236): beats, noise (DM z +1.17) |
| contrarian | direction/bal_acc | 0.5203 vs 0.5004 (+0.0199): beats, noise (boot z +1.96) | 0.5279 vs 0.5048 (+0.0232): beats, noise (boot z +1.82) | 0.5252 vs 0.5114 (+0.0138): beats, noise (boot z +0.96) |
| class_prior | direction/mcc | 0.0407 vs 0.0000 (+0.0407): beats, noise (boot z +1.72) | 0.0607 vs 0.0000 (+0.0607): beats (boot z +2.49) | 0.0571 vs 0.0000 (+0.0571): beats (boot z +2.05) |
| class_prior | direction/auc | 0.5236 vs 0.5000 (+0.0236): beats, noise (boot z +1.65) | 0.5299 vs 0.5000 (+0.0299): beats, noise (boot z +1.93) | 0.5403 vs 0.5000 (+0.0403): beats (boot z +2.36) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.61) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.60) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.80) |
| class_prior | direction/ece_pos | 0.0124 vs 0.0131 (+0.0007): beats, noise (boot z +0.08) | 0.0229 vs 0.0150 (-0.0080): does not beat, noise (boot z -0.74) | 0.0203 vs 0.0157 (-0.0046): does not beat, noise (boot z -0.44) |
| class_prior | direction/acc | 0.5208 vs 0.4908 (+0.0300): beats, noise (DM z +1.58) | 0.5325 vs 0.4883 (+0.0442): beats, noise (DM z +1.72) | 0.5311 vs 0.4875 (+0.0436): beats, noise (DM z +1.50) |
| class_prior | direction/bal_acc | 0.5203 vs 0.5000 (+0.0203): beats, noise (boot z +1.72) | 0.5279 vs 0.5000 (+0.0279): beats (boot z +2.51) | 0.5252 vs 0.5000 (+0.0252): beats (boot z +2.06) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.42 vs 154.43 (+0.01, +0.01%): beats, noise (DM z +0.25) | 178.57 vs 178.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.66 vs 101.69 (+0.03, +0.03%): beats, noise (DM z +1.02) | 118.17 vs 118.17 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.42 vs 154.55 (+0.13, +0.08%): beats (DM z +2.06) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.66 vs 101.77 (+0.11, +0.11%): beats, noise (DM z +1.79) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 61.68 vs 73.01 (+11.34, +15.53%): beats (DM z +29.54) | 76.11 vs 89.33 (+13.22, +14.80%): beats (DM z +23.66) | 88.23 vs 103.37 (+15.14, +14.65%): beats (DM z +19.85) |
| const_var | variance/nll | 6.1113 vs 6.4391 (+0.3278): beats (DM z +15.94) | 6.3205 vs 6.6337 (+0.3132): beats (DM z +13.36) | 6.4638 vs 6.7746 (+0.3107): beats (DM z +11.54) |
| const_var | variance/pit_ks | 0.0864 vs 0.1872 (+0.1008): beats (boot z +19.55) | 0.0866 vs 0.1888 (+0.1022): beats (boot z +19.12) | 0.0804 vs 0.1889 (+0.1085): beats (boot z +18.06) |
| const_var | variance/corr_var_err2_spearman | 0.3561 vs 0.0000 (+0.3561): beats (boot z +13.73) | 0.3419 vs 0.0000 (+0.3419): beats (boot z +12.68) | 0.3318 vs 0.0000 (+0.3318): beats (boot z +11.69) |
| rv_gauss | variance/crps | 61.68 vs 60.31 (-1.36, -2.26%): does not beat, significantly worse (DM z -6.25) | 76.11 vs 74.73 (-1.38, -1.85%): does not beat, significantly worse (DM z -4.44) | 88.23 vs 87.11 (-1.12, -1.28%): does not beat, significantly worse (DM z -2.94) |
| rv_gauss | variance/nll | 6.1113 vs 6.1853 (+0.0741): beats, noise (DM z +1.87) | 6.3205 vs 6.4271 (+0.1066): beats (DM z +2.28) | 6.4638 vs 6.5912 (+0.1274): beats (DM z +2.55) |
| rv_gauss | variance/pit_ks | 0.0864 vs 0.0285 (-0.0579): does not beat, significantly worse (boot z -7.33) | 0.0866 vs 0.0362 (-0.0504): does not beat, significantly worse (boot z -5.34) | 0.0804 vs 0.0405 (-0.0399): does not beat, significantly worse (boot z -3.71) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3561 vs 0.3612 (-0.0051): does not beat, noise (boot z -0.58) | 0.3419 vs 0.3506 (-0.0086): does not beat, noise (boot z -0.85) | 0.3318 vs 0.3413 (-0.0095): does not beat, noise (boot z -0.92) |
| har | variance/crps | 61.68 vs 60.06 (-1.62, -2.69%): does not beat, significantly worse (DM z -7.45) | 76.11 vs 74.29 (-1.81, -2.44%): does not beat, significantly worse (DM z -6.05) | 88.23 vs 86.52 (-1.71, -1.97%): does not beat, significantly worse (DM z -4.71) |
| har | variance/nll | 6.1113 vs 6.1874 (+0.0761): beats, noise (DM z +1.50) | 6.3205 vs 6.3925 (+0.0720): beats, noise (DM z +1.41) | 6.4638 vs 6.5343 (+0.0705): beats, noise (DM z +1.45) |
| har | variance/pit_ks | 0.0864 vs 0.0277 (-0.0587): does not beat, significantly worse (boot z -7.44) | 0.0866 vs 0.0310 (-0.0556): does not beat, significantly worse (boot z -5.99) | 0.0804 vs 0.0331 (-0.0473): does not beat, significantly worse (boot z -4.56) |
| har | variance/corr_var_err2_spearman | 0.3561 vs 0.3674 (-0.0113): does not beat, noise (boot z -1.28) | 0.3419 vs 0.3568 (-0.0149): does not beat, noise (boot z -1.45) | 0.3318 vs 0.3464 (-0.0146): does not beat, noise (boot z -1.35) |

## Backtest (costs included)

- n_trades: 420
- total_return: -0.0101
- sharpe_net: -1.4638
- sharpe_gross: -1.4638
- sortino: -1.9984
- max_drawdown: 0.0334
- hit_rate: 0.5952
- hit_rate_gross: 0.5952
- profit_factor: 0.9650
- avg_hold_bars: 10.6429
- exposure: 0.3010
- turnover: 843.3779
- fees_paid: 0.0000
- traded_notional: 8433838.5093
- breakeven_cost_bps: -0.2401
- gross_edge_per_trade_bps: -0.2246
- costs_paid: 0.0000
- gross_pnl: -101.2442
- net_pnl: -101.2442

## Training health

3 epoch(s). Pre-clip gradient norm maximum over the run: main 10380.9561, indicator 11309.4238 (clip 20).
Clipped steps over the run: main 129.0000, indicator 129.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 10380.9561 / 11309.4238 | 43.0000 / 43.0000 | 100.0% / 100.0% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2470.0303 / 2333.4331 | 43.0000 / 43.0000 | 100.0% / 100.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 1620.4595 / 2449.4133 | 43.0000 / 43.0000 | 100.0% / 100.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 1 | value_share_low | soft | 0.0010 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 1 | value_share_high | soft | 0.9963 | > 0.8000 | one loss term dominates the weighted loss | contrib_* in metrics.jsonl; the loss weights |
| 2 | grad_share_low | soft | 0.0000 | < 0.0001 | a loss term carries almost none of the gradient: a dead path or a tiny weight | probe_grad_share_* per group; the term's weight; whether its output is constant |
| 2 | grad_share_high | soft | 0.9978 | > 0.9500 | one loss term dominates the gradient | probe_grad_share_* per group; the loss weights against the calibration reference |
| 2 | value_share_low | soft | 0.0010 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 2 | value_share_high | soft | 0.9961 | > 0.8000 | one loss term dominates the weighted loss | contrib_* in metrics.jsonl; the loss weights |
| 3 | grad_share_low | soft | 0.0001 | < 0.0001 | a loss term carries almost none of the gradient: a dead path or a tiny weight | probe_grad_share_* per group; the term's weight; whether its output is constant |
| 3 | grad_share_high | soft | 0.9964 | > 0.9500 | one loss term dominates the gradient | probe_grad_share_* per group; the loss weights against the calibration reference |
| 3 | value_share_low | soft | 0.0010 | < 0.0100 | a core loss term contributes almost nothing to the weighted loss | contrib_* in metrics.jsonl; the term's weight; its raw value |
| 3 | value_share_high | soft | 0.9960 | > 0.8000 | one loss term dominates the weighted loss | contrib_* in metrics.jsonl; the loss weights |

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.001 (corr skip/tower=-0.075), h1=0.983 (corr skip/tower=-0.073), h2=0.982 (corr skip/tower=-0.051).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4453, long_above 0.5137, short_below 0.4840, median 0.5030. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.01% | -1.46 | +3.34% | 420 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.22% .. +4.53%) | -0.21% | -0.43 | | |

The random null enters at the strategy's rate (0.0405 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 40% of its seeds on net return, 41% on net Sharpe and 40% on gross return.
