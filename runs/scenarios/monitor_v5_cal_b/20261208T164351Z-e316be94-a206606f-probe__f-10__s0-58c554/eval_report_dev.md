# Evaluation report - dev split - run `20261208T164351Z-e316be94-a206606f-probe__f-10__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.5896 | 0.6963 | 0.6568 |
| accuracy | 0.5210 | 0.5292 | 0.5380 |
| balanced accuracy | 0.5193 | 0.5246 | 0.5341 |
| precision (up) | 0.5256 | 0.5294 | 0.5385 |
| recall / sensitivity (up) | 0.6085 | 0.7204 | 0.6900 |
| specificity (down) | 0.4301 | 0.3289 | 0.3781 |
| F1 (up) | 0.5640 | 0.6103 | 0.6049 |
| MCC | 0.0393 | 0.0535 | 0.0718 |
| AUC | 0.5211 | 0.5288 | 0.5403 |
| AUC unmasked (every bar that moved, no deadband) | 0.5195 | 0.5202 | 0.5290 |
| Brier | 0.2496 | 0.2495 | 0.2492 |
| ECE (positive class) | 0.0114 | 0.0187 | 0.0267 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 2683 / 2422 / 1828 / 1726 | 3578 / 3181 / 1559 / 1389 | 3640 / 3120 / 1897 / 1635 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.7843 | 0.7555 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0453 | 0.0518 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5329 | 0.5210 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2495 | 0.2499 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0175 | 0.0259 |
| Gaussian readout of the raw heads: calls up | 0.8166 | 0.7843 | 0.7555 |
| Gaussian readout of the raw heads: MCC | 0.0338 | 0.0453 | 0.0518 |
| Gaussian readout of the raw heads: AUC | 0.5286 | 0.5329 | 0.5209 |
| Gaussian readout of the raw heads: Brier | 0.2541 | 0.2534 | 0.2570 |
| Gaussian readout of the raw heads: ECE | 0.0585 | 0.0525 | 0.0611 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.30 | 154.35 | 178.55 |
| RMSE ($), raw heads | 126.68 | 156.00 | 182.82 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.32 | 101.65 | 118.15 |
| MAE ($), raw heads | 84.59 | 104.29 | 123.82 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0009 | 0.0002 |
| skill vs zero, raw heads | -0.0221 | -0.0205 | -0.0481 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0004 | -0.0000 |
| EV, raw heads | -0.0112 | -0.0145 | -0.0360 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0236 | 0.0222 | -0.0000 |
| corr, Spearman, raw heads | 0.0289 | 0.0306 | 0.0165 |
| mean predicted ($), served | 0.00 | 1.68 | 0.79 |
| mean predicted ($), raw heads | 16.32 | 17.18 | 26.42 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.8552 | 0.8150 | 0.7825 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0976 | 0.0301 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 62.33 | 76.55 | 89.91 |
| CRPSS vs constant variance | 0.1463 | 0.1430 | 0.1302 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.1493 | 6.3441 | 6.5200 |
| PIT KS | 0.0999 | 0.0879 | 0.1069 |
| var / err^2 Spearman | 0.3483 | 0.3337 | 0.3359 |
| coverage of the 90% interval | 0.8914 | 0.8844 | 0.8779 |
| width of the 90% interval ($) | 345.92 | 418.70 | 477.45 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0049 | [-0.0303, 0.0384] | NOISE |
| h1 | -0.0098 | [-0.0504, 0.0223] | NOISE |
| h2 | 0.0051 | [-0.0399, 0.0442] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.098 / h2 0.030) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7016 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.7738 | 0.0791 | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.5441 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6629 | 0.7601 | 0.7595 | 0.5874 |
| expected if the two signs were independent | 0.5897 | 0.6422 | 0.6018 | 0.4697 |

- P(up) unanimity (all three horizons call the same side): 0.8142

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0393 vs 0.0008 (+0.0385): beats (boot z +2.45) | 0.0535 vs 0.0176 (+0.0359): beats, noise (boot z +1.53) | 0.0718 vs 0.0411 (+0.0307): beats, noise (boot z +1.18) |
| logreg_lags | direction/auc | 0.5211 vs 0.5127 (+0.0084): beats, noise (boot z +1.89) | 0.5288 vs 0.5147 (+0.0141): beats (boot z +2.07) | 0.5403 vs 0.5271 (+0.0133): beats, noise (boot z +1.44) |
| logreg_lags | direction/brier | 0.2496 vs 0.2498 (+0.0002): beats, noise (DM z +1.00) | 0.2495 vs 0.2498 (+0.0004): beats, noise (DM z +1.11) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +1.01) |
| logreg_lags | direction/ece_pos | 0.0114 vs 0.0173 (+0.0060): beats, noise (boot z +0.52) | 0.0187 vs 0.0174 (-0.0013): does not beat, noise (boot z -0.13) | 0.0267 vs 0.0170 (-0.0097): does not beat, noise (boot z -0.85) |
| logreg_lags | direction/acc | 0.5210 vs 0.4986 (+0.0224): beats (DM z +2.37) | 0.5292 vs 0.5060 (+0.0232): beats, noise (DM z +1.57) | 0.5380 vs 0.5179 (+0.0201): beats, noise (DM z +1.35) |
| logreg_lags | direction/bal_acc | 0.5193 vs 0.5004 (+0.0189): beats (boot z +2.47) | 0.5246 vs 0.5086 (+0.0160): beats, noise (boot z +1.45) | 0.5341 vs 0.5202 (+0.0139): beats, noise (boot z +1.12) |
| contrarian | direction/mcc | 0.0393 vs 0.0009 (+0.0384): beats, noise (boot z +1.85) | 0.0535 vs 0.0099 (+0.0436): beats, noise (boot z +1.65) | 0.0718 vs 0.0239 (+0.0479): beats, noise (boot z +1.66) |
| contrarian | direction/auc | 0.5211 vs 0.5048 (+0.0163): beats, noise (boot z +1.90) | 0.5288 vs 0.5139 (+0.0149): beats, noise (boot z +1.67) | 0.5403 vs 0.5316 (+0.0088): beats, noise (boot z +0.83) |
| contrarian | direction/brier | 0.2496 vs 0.2502 (+0.0006): beats (DM z +2.45) | 0.2495 vs 0.2499 (+0.0004): beats, noise (DM z +1.31) | 0.2492 vs 0.2494 (+0.0002): beats, noise (DM z +0.56) |
| contrarian | direction/ece_pos | 0.0114 vs 0.0150 (+0.0036): beats, noise (boot z +0.34) | 0.0187 vs 0.0169 (-0.0018): does not beat, noise (boot z -0.17) | 0.0267 vs 0.0167 (-0.0100): does not beat, noise (boot z -0.79) |
| contrarian | direction/acc | 0.5210 vs 0.4976 (+0.0233): beats, noise (DM z +1.90) | 0.5292 vs 0.5015 (+0.0277): beats, noise (DM z +1.69) | 0.5380 vs 0.5075 (+0.0305): beats, noise (DM z +1.71) |
| contrarian | direction/bal_acc | 0.5193 vs 0.5004 (+0.0189): beats, noise (boot z +1.89) | 0.5246 vs 0.5048 (+0.0199): beats, noise (boot z +1.61) | 0.5341 vs 0.5114 (+0.0227): beats, noise (boot z +1.66) |
| class_prior | direction/mcc | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.71) | 0.0535 vs 0.0000 (+0.0535): beats (boot z +2.25) | 0.0718 vs 0.0000 (+0.0718): beats (boot z +2.57) |
| class_prior | direction/auc | 0.5211 vs 0.5000 (+0.0211): beats, noise (boot z +1.48) | 0.5288 vs 0.5000 (+0.0288): beats, noise (boot z +1.90) | 0.5403 vs 0.5000 (+0.0403): beats (boot z +2.39) |
| class_prior | direction/brier | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.43) | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.51) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.88) |
| class_prior | direction/ece_pos | 0.0114 vs 0.0131 (+0.0017): beats, noise (boot z +0.22) | 0.0187 vs 0.0150 (-0.0037): does not beat, noise (boot z -0.38) | 0.0267 vs 0.0157 (-0.0110): does not beat, noise (boot z -0.86) |
| class_prior | direction/acc | 0.5210 vs 0.4908 (+0.0301): beats, noise (DM z +1.48) | 0.5292 vs 0.4883 (+0.0409): beats, noise (DM z +1.59) | 0.5380 vs 0.4875 (+0.0505): beats, noise (DM z +1.86) |
| class_prior | direction/bal_acc | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.71) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.26) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.58) |
| zero_delta | delta/rmse | 125.30 vs 125.30 (+0.00, +0.00%): does not beat | 154.35 vs 154.43 (+0.07, +0.05%): beats, noise (DM z +1.05) | 178.55 vs 178.57 (+0.02, +0.01%): beats, noise (DM z +0.61) |
| zero_delta | delta/mae | 82.32 vs 82.32 (+0.00, +0.00%): does not beat | 101.65 vs 101.69 (+0.04, +0.04%): beats, noise (DM z +0.68) | 118.15 vs 118.17 (+0.02, +0.02%): beats, noise (DM z +0.56) |
| mean_delta | delta/rmse | 125.30 vs 125.37 (+0.07, +0.05%): beats, noise (DM z +1.33) | 154.35 vs 154.55 (+0.19, +0.13%): beats, noise (DM z +1.45) | 178.55 vs 178.76 (+0.21, +0.12%): beats, noise (DM z +1.36) |
| mean_delta | delta/mae | 82.32 vs 82.39 (+0.07, +0.08%): beats, noise (DM z +1.62) | 101.65 vs 101.77 (+0.13, +0.12%): beats, noise (DM z +0.98) | 118.15 vs 118.30 (+0.15, +0.13%): beats, noise (DM z +1.05) |
| const_var | variance/crps | 62.33 vs 73.01 (+10.68, +14.63%): beats (DM z +32.19) | 76.55 vs 89.33 (+12.78, +14.30%): beats (DM z +23.34) | 89.91 vs 103.37 (+13.46, +13.02%): beats (DM z +21.85) |
| const_var | variance/nll | 6.1493 vs 6.4391 (+0.2898): beats (DM z +15.67) | 6.3441 vs 6.6337 (+0.2897): beats (DM z +12.36) | 6.5200 vs 6.7746 (+0.2545): beats (DM z +12.54) |
| const_var | variance/pit_ks | 0.0999 vs 0.1872 (+0.0874): beats (boot z +23.71) | 0.0879 vs 0.1888 (+0.1008): beats (boot z +15.53) | 0.1069 vs 0.1889 (+0.0820): beats (boot z +19.71) |
| const_var | variance/corr_var_err2_spearman | 0.3483 vs 0.0000 (+0.3483): beats (boot z +12.92) | 0.3337 vs 0.0000 (+0.3337): beats (boot z +11.38) | 0.3359 vs 0.0000 (+0.3359): beats (boot z +11.11) |
| rv_gauss | variance/crps | 62.33 vs 60.31 (-2.02, -3.35%): does not beat, significantly worse (DM z -9.20) | 76.55 vs 74.73 (-1.82, -2.44%): does not beat, significantly worse (DM z -5.72) | 89.91 vs 87.11 (-2.80, -3.21%): does not beat, significantly worse (DM z -6.21) |
| rv_gauss | variance/nll | 6.1493 vs 6.1853 (+0.0360): beats, noise (DM z +0.91) | 6.3441 vs 6.4271 (+0.0831): beats, noise (DM z +1.83) | 6.5200 vs 6.5912 (+0.0712): beats, noise (DM z +1.35) |
| rv_gauss | variance/pit_ks | 0.0999 vs 0.0285 (-0.0714): does not beat, significantly worse (boot z -8.82) | 0.0879 vs 0.0362 (-0.0518): does not beat, significantly worse (boot z -5.02) | 0.1069 vs 0.0405 (-0.0664): does not beat, significantly worse (boot z -5.91) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3483 vs 0.3612 (-0.0128): does not beat, noise (boot z -1.62) | 0.3337 vs 0.3506 (-0.0168): does not beat, noise (boot z -1.84) | 0.3359 vs 0.3413 (-0.0053): does not beat, noise (boot z -0.61) |
| har | variance/crps | 62.33 vs 60.06 (-2.27, -3.78%): does not beat, significantly worse (DM z -10.42) | 76.55 vs 74.29 (-2.26, -3.04%): does not beat, significantly worse (DM z -7.20) | 89.91 vs 86.52 (-3.39, -3.91%): does not beat, significantly worse (DM z -8.02) |
| har | variance/nll | 6.1493 vs 6.1874 (+0.0381): beats, noise (DM z +0.73) | 6.3441 vs 6.3925 (+0.0485): beats, noise (DM z +0.96) | 6.5200 vs 6.5343 (+0.0143): beats, noise (DM z +0.27) |
| har | variance/pit_ks | 0.0999 vs 0.0277 (-0.0721): does not beat, significantly worse (boot z -8.85) | 0.0879 vs 0.0310 (-0.0569): does not beat, significantly worse (boot z -5.58) | 0.1069 vs 0.0331 (-0.0738): does not beat, significantly worse (boot z -6.69) |
| har | variance/corr_var_err2_spearman | 0.3483 vs 0.3674 (-0.0191): does not beat, significantly worse (boot z -2.78) | 0.3337 vs 0.3568 (-0.0231): does not beat, significantly worse (boot z -2.57) | 0.3359 vs 0.3464 (-0.0105): does not beat, noise (boot z -1.15) |

## Backtest (costs included)

- n_trades: 403
- total_return: -0.0000
- sharpe_net: 0.1090
- sharpe_gross: 0.1090
- sortino: 0.1500
- max_drawdown: 0.0341
- hit_rate: 0.5980
- hit_rate_gross: 0.5980
- profit_factor: 0.9999
- avg_hold_bars: 10.3325
- exposure: 0.2804
- turnover: 814.2416
- fees_paid: 0.0000
- traded_notional: 8142402.4496
- breakeven_cost_bps: -0.0006
- gross_edge_per_trade_bps: 0.0177
- costs_paid: 0.0000
- gross_pnl: -0.2635
- net_pnl: -0.2635

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 40.7198, indicator 88.7831 (clip 20).
Clipped steps over the run: main 6.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9597 / 55.5695 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3593.0000 / 3889.0000 / 4053.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5006 / 2.6937 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3874.0000 / 4068.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.1622 / 1.6973 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3641.0000 / 3917.0000 / 4091.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.1102 / 17.3874 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4233.0000 / 4598.0000 / 4789.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.7527 / 19.3990 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3556.0000 / 3857.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.9108 / 21.7699 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3642.0000 / 3841.0000 / 4029.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 40.7198 / 88.7831 | 5.0000 / 5.0000 | 11.6% / 11.6% | 0.0000 | 3744.0000 / 4002.0000 / 4223.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 17.8283 / 32.7090 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3617.0000 / 3836.0000 / 4024.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.980 (corr skip/tower=0.401), h1=0.957 (corr skip/tower=0.271), h2=0.945 (corr skip/tower=0.377).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4795, long_above 0.5158, short_below 0.4828, median 0.5033. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -0.00% | +0.11 | +3.41% | 403 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.48% .. +3.95%) | +0.03% | +0.04 | | |

The random null enters at the strategy's rate (0.0377 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 44% of its seeds on net return, 45% on net Sharpe and 44% on gross return.
