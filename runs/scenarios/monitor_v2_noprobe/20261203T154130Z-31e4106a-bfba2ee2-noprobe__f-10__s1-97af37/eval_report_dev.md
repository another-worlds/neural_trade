# Evaluation report - dev split - run `20261203T154130Z-31e4106a-bfba2ee2-noprobe__f-10__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8659 | 9707 | 10292 |
| n_eff of the scored moves (n scored // bars ahead) | 865 | 647 | 514 |
| true up-rate | 0.5092 | 0.5117 | 0.5125 |
| calls up (predicted up-rate) | 0.6742 | 0.6316 | 0.5805 |
| accuracy | 0.5234 | 0.5333 | 0.5398 |
| balanced accuracy | 0.5202 | 0.5303 | 0.5378 |
| precision (up) | 0.5242 | 0.5356 | 0.5451 |
| recall / sensitivity (up) | 0.6940 | 0.6612 | 0.6174 |
| specificity (down) | 0.3464 | 0.3994 | 0.4582 |
| F1 (up) | 0.5972 | 0.5918 | 0.5790 |
| MCC | 0.0431 | 0.0627 | 0.0767 |
| AUC | 0.5266 | 0.5341 | 0.5437 |
| AUC unmasked (every bar that moved, no deadband) | 0.5243 | 0.5236 | 0.5314 |
| Brier | 0.2495 | 0.2494 | 0.2491 |
| ECE (positive class) | 0.0134 | 0.0229 | 0.0293 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0092 | 0.0117 | 0.0125 |
| TP / FP / TN / FN | 3060 / 2778 / 1472 / 1349 | 3284 / 2847 / 1893 / 1683 | 3257 / 2718 / 2299 / 2018 |
| Gaussian readout: calls up | 0.1594 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0463 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5421 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0108 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1594 | 0.2398 | 0.2970 |
| Gaussian readout of the raw heads: MCC | 0.0463 | 0.0187 | 0.0239 |
| Gaussian readout of the raw heads: AUC | 0.5421 | 0.5270 | 0.5192 |
| Gaussian readout of the raw heads: Brier | 0.2506 | 0.2518 | 0.2536 |
| Gaussian readout of the raw heads: ECE | 0.0435 | 0.0489 | 0.0513 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 125.28 | 154.43 | 178.57 |
| RMSE ($), raw heads | 126.17 | 155.12 | 180.16 |
| RMSE ($), zero prediction | 125.30 | 154.43 | 178.57 |
| MAE ($), served | 82.30 | 101.69 | 118.17 |
| MAE ($), raw heads | 83.39 | 102.42 | 119.85 |
| MAE ($), zero prediction | 82.32 | 101.69 | 118.17 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0003 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0139 | -0.0090 | -0.0178 |
| EV, served | 0.0006 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0014 | 0.0012 | -0.0089 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0590 | 0.0709 | 0.0461 |
| corr, Spearman, raw heads | 0.0684 | 0.0551 | 0.0431 |
| mean predicted ($), served | -0.61 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -12.86 | -11.80 | -11.97 |
| mean realised ($) | 2.93 | 4.40 | 5.88 |
| share predicted up, raw heads | 0.1494 | 0.2271 | 0.2761 |
| share realised up | 0.5092 | 0.5056 | 0.5070 |
| shrink beta (served = beta x raw, fit on cal) | 0.0478 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 67.53 | 77.92 | 89.51 |
| CRPSS vs constant variance | 0.0750 | 0.1277 | 0.1341 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1774 | 0.1683 | 0.1630 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1739 | 0.1634 | 0.1573 |
| NLL | 6.3063 | 6.3788 | 6.4944 |
| PIT KS | 0.1572 | 0.1126 | 0.0996 |
| var / err^2 Spearman | 0.3249 | 0.3189 | 0.3083 |
| coverage of the 90% interval | 0.8915 | 0.8849 | 0.8774 |
| width of the 90% interval ($) | 346.42 | 419.80 | 477.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0132 | [-0.0211, 0.0472] | NOISE |
| h1 | -0.0012 | [-0.0413, 0.0342] | NOISE |
| h2 | 0.0140 | [-0.0279, 0.0543] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.048 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5631 | n/a (beta = 0: served delta is 0) | 0.6088 |
| abs(d h1) <= abs(d h2) | 0.6390 | n/a (beta = 0: served delta is 0) | 0.5882 |
| full chain h0 <= h1 <= h2 | 0.2949 | n/a (beta = 0: served delta is 0) | 0.3277 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3663 | 0.4629 | 0.5260 | 0.2667 |
| expected if the two signs were independent | 0.3489 | 0.4110 | 0.4532 | 0.2293 |

- P(up) unanimity (all three horizons call the same side): 0.8245

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0431 vs 0.0008 (+0.0423): beats (boot z +2.07) | 0.0627 vs 0.0176 (+0.0451): beats (boot z +2.00) | 0.0767 vs 0.0411 (+0.0356): beats, noise (boot z +1.53) |
| logreg_lags | direction/auc | 0.5266 vs 0.5127 (+0.0138): beats (boot z +2.01) | 0.5341 vs 0.5147 (+0.0194): beats (boot z +2.37) | 0.5437 vs 0.5271 (+0.0167): beats, noise (boot z +1.78) |
| logreg_lags | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +1.21) | 0.2494 vs 0.2498 (+0.0005): beats, noise (DM z +1.65) | 0.2491 vs 0.2495 (+0.0003): beats, noise (DM z +1.39) |
| logreg_lags | direction/ece_pos | 0.0134 vs 0.0173 (+0.0039): beats, noise (boot z +0.34) | 0.0229 vs 0.0174 (-0.0055): does not beat, noise (boot z -0.45) | 0.0293 vs 0.0170 (-0.0123): does not beat, noise (boot z -1.03) |
| logreg_lags | direction/acc | 0.5234 vs 0.4986 (+0.0248): beats (DM z +2.00) | 0.5333 vs 0.5060 (+0.0273): beats (DM z +2.06) | 0.5398 vs 0.5179 (+0.0220): beats, noise (DM z +1.73) |
| logreg_lags | direction/bal_acc | 0.5202 vs 0.5004 (+0.0198): beats (boot z +2.04) | 0.5303 vs 0.5086 (+0.0217): beats (boot z +1.99) | 0.5378 vs 0.5202 (+0.0176): beats, noise (boot z +1.55) |
| contrarian | direction/mcc | 0.0431 vs 0.0009 (+0.0422): beats, noise (boot z +1.78) | 0.0627 vs 0.0099 (+0.0528): beats (boot z +2.07) | 0.0767 vs 0.0239 (+0.0528): beats, noise (boot z +1.95) |
| contrarian | direction/auc | 0.5266 vs 0.5048 (+0.0218): beats (boot z +2.14) | 0.5341 vs 0.5139 (+0.0201): beats (boot z +2.00) | 0.5437 vs 0.5316 (+0.0122): beats, noise (boot z +1.10) |
| contrarian | direction/brier | 0.2495 vs 0.2502 (+0.0008): beats (DM z +2.40) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +1.87) | 0.2491 vs 0.2494 (+0.0002): beats, noise (DM z +0.78) |
| contrarian | direction/ece_pos | 0.0134 vs 0.0150 (+0.0015): beats, noise (boot z +0.14) | 0.0229 vs 0.0169 (-0.0060): does not beat, noise (boot z -0.48) | 0.0293 vs 0.0167 (-0.0126): does not beat, noise (boot z -0.94) |
| contrarian | direction/acc | 0.5234 vs 0.4976 (+0.0258): beats, noise (DM z +1.76) | 0.5333 vs 0.5015 (+0.0318): beats (DM z +2.12) | 0.5398 vs 0.5075 (+0.0324): beats (DM z +2.06) |
| contrarian | direction/bal_acc | 0.5202 vs 0.5004 (+0.0198): beats, noise (boot z +1.78) | 0.5303 vs 0.5048 (+0.0255): beats (boot z +2.09) | 0.5378 vs 0.5114 (+0.0265): beats (boot z +2.01) |
| class_prior | direction/mcc | 0.0431 vs 0.0000 (+0.0431): beats, noise (boot z +1.87) | 0.0627 vs 0.0000 (+0.0627): beats (boot z +2.47) | 0.0767 vs 0.0000 (+0.0767): beats (boot z +2.76) |
| class_prior | direction/auc | 0.5266 vs 0.5000 (+0.0266): beats, noise (boot z +1.84) | 0.5341 vs 0.5000 (+0.0341): beats (boot z +2.20) | 0.5437 vs 0.5000 (+0.0437): beats (boot z +2.57) |
| class_prior | direction/brier | 0.2495 vs 0.2501 (+0.0006): beats, noise (DM z +1.69) | 0.2494 vs 0.2501 (+0.0007): beats, noise (DM z +1.84) | 0.2491 vs 0.2501 (+0.0009): beats (DM z +2.15) |
| class_prior | direction/ece_pos | 0.0134 vs 0.0131 (-0.0004): does not beat, noise (boot z -0.04) | 0.0229 vs 0.0150 (-0.0079): does not beat, noise (boot z -0.68) | 0.0293 vs 0.0157 (-0.0136): does not beat, noise (boot z -0.98) |
| class_prior | direction/acc | 0.5234 vs 0.4908 (+0.0326): beats, noise (DM z +1.46) | 0.5333 vs 0.4883 (+0.0450): beats, noise (DM z +1.85) | 0.5398 vs 0.4875 (+0.0524): beats (DM z +2.09) |
| class_prior | direction/bal_acc | 0.5202 vs 0.5000 (+0.0202): beats, noise (boot z +1.87) | 0.5303 vs 0.5000 (+0.0303): beats (boot z +2.49) | 0.5378 vs 0.5000 (+0.0378): beats (boot z +2.76) |
| zero_delta | delta/rmse | 125.28 vs 125.30 (+0.02, +0.02%): beats, noise (DM z +1.09) | 154.43 vs 154.43 (+0.00, +0.00%): does not beat | 178.57 vs 178.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 82.30 vs 82.32 (+0.02, +0.02%): beats, noise (DM z +1.20) | 101.69 vs 101.69 (+0.00, +0.00%): does not beat | 118.17 vs 118.17 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 125.28 vs 125.37 (+0.09, +0.07%): beats (DM z +2.07) | 154.43 vs 154.55 (+0.12, +0.08%): beats, noise (DM z +1.36) | 178.57 vs 178.76 (+0.19, +0.11%): beats, noise (DM z +1.38) |
| mean_delta | delta/mae | 82.30 vs 82.39 (+0.09, +0.11%): beats (DM z +2.74) | 101.69 vs 101.77 (+0.08, +0.08%): beats, noise (DM z +1.07) | 118.17 vs 118.30 (+0.13, +0.11%): beats, noise (DM z +1.11) |
| const_var | variance/crps | 67.53 vs 73.01 (+5.48, +7.50%): beats (DM z +32.45) | 77.92 vs 89.33 (+11.41, +12.77%): beats (DM z +24.10) | 89.51 vs 103.37 (+13.86, +13.41%): beats (DM z +19.45) |
| const_var | variance/nll | 6.3063 vs 6.4391 (+0.1328): beats (DM z +22.96) | 6.3788 vs 6.6337 (+0.2550): beats (DM z +14.28) | 6.4944 vs 6.7746 (+0.2801): beats (DM z +12.36) |
| const_var | variance/pit_ks | 0.1572 vs 0.1872 (+0.0300): beats (boot z +16.66) | 0.1126 vs 0.1888 (+0.0762): beats (boot z +18.40) | 0.0996 vs 0.1889 (+0.0892): beats (boot z +17.29) |
| const_var | variance/corr_var_err2_spearman | 0.3249 vs 0.0000 (+0.3249): beats (boot z +11.60) | 0.3189 vs 0.0000 (+0.3189): beats (boot z +10.83) | 0.3083 vs 0.0000 (+0.3083): beats (boot z +10.16) |
| rv_gauss | variance/crps | 67.53 vs 60.31 (-7.22, -11.97%): does not beat, significantly worse (DM z -19.53) | 77.92 vs 74.73 (-3.19, -4.27%): does not beat, significantly worse (DM z -8.62) | 89.51 vs 87.11 (-2.40, -2.76%): does not beat, significantly worse (DM z -5.47) |
| rv_gauss | variance/nll | 6.3063 vs 6.1853 (-0.1209): does not beat, significantly worse (DM z -2.36) | 6.3788 vs 6.4271 (+0.0484): beats, noise (DM z +0.97) | 6.4944 vs 6.5912 (+0.0967): beats, noise (DM z +1.85) |
| rv_gauss | variance/pit_ks | 0.1572 vs 0.0285 (-0.1288): does not beat, significantly worse (boot z -14.66) | 0.1126 vs 0.0362 (-0.0764): does not beat, significantly worse (boot z -7.93) | 0.0996 vs 0.0405 (-0.0591): does not beat, significantly worse (boot z -5.42) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3249 vs 0.3612 (-0.0362): does not beat, significantly worse (boot z -3.41) | 0.3189 vs 0.3506 (-0.0317): does not beat, significantly worse (boot z -3.05) | 0.3083 vs 0.3413 (-0.0330): does not beat, significantly worse (boot z -3.00) |
| har | variance/crps | 67.53 vs 60.06 (-7.47, -12.45%): does not beat, significantly worse (DM z -20.77) | 77.92 vs 74.29 (-3.63, -4.89%): does not beat, significantly worse (DM z -10.27) | 89.51 vs 86.52 (-2.99, -3.46%): does not beat, significantly worse (DM z -7.24) |
| har | variance/nll | 6.3063 vs 6.1874 (-0.1189): does not beat, noise (DM z -1.87) | 6.3788 vs 6.3925 (+0.0138): beats, noise (DM z +0.25) | 6.4944 vs 6.5343 (+0.0399): beats, noise (DM z +0.77) |
| har | variance/pit_ks | 0.1572 vs 0.0277 (-0.1295): does not beat, significantly worse (boot z -14.53) | 0.1126 vs 0.0310 (-0.0816): does not beat, significantly worse (boot z -8.57) | 0.0996 vs 0.0331 (-0.0666): does not beat, significantly worse (boot z -6.28) |
| har | variance/corr_var_err2_spearman | 0.3249 vs 0.3674 (-0.0425): does not beat, significantly worse (boot z -4.93) | 0.3189 vs 0.3568 (-0.0379): does not beat, significantly worse (boot z -3.76) | 0.3083 vs 0.3464 (-0.0381): does not beat, significantly worse (boot z -3.40) |

## Backtest (costs included)

- n_trades: 387
- total_return: 0.0018
- sharpe_net: 0.4038
- sharpe_gross: 0.4038
- sortino: 0.5570
- max_drawdown: 0.0275
- hit_rate: 0.5840
- hit_rate_gross: 0.5840
- profit_factor: 1.0071
- avg_hold_bars: 10.9664
- exposure: 0.2858
- turnover: 780.3399
- fees_paid: 0.0000
- traded_notional: 7803543.8446
- breakeven_cost_bps: 0.0471
- gross_edge_per_trade_bps: 0.0653
- costs_paid: 0.0000
- gross_pnl: 18.3737
- net_pnl: 18.3737

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 22.7845, indicator 70.3165 (clip 20).
Clipped steps over the run: main 1.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 17.5301 / 3.4395 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3619.0000 / 3879.0000 / 4083.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.0794 / 28.6283 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3578.0000 / 3867.0000 / 4013.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.3648 / 8.2202 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3608.0000 / 3855.0000 / 4049.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.0059 / 10.6323 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4347.0000 / 4633.0000 / 4790.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.8690 / 70.3165 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3648.0000 / 3891.0000 / 4028.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.1304 / 17.1550 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3602.0000 / 3853.0000 / 4026.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.7845 / 47.9951 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3685.0000 / 3947.0000 / 4207.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.6937 / 38.6623 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3596.0000 / 3863.0000 / 3979.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.955 (corr skip/tower=0.486), h1=0.933 (corr skip/tower=0.336), h2=0.921 (corr skip/tower=0.449).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-12-28T05:12:00 .. 2026-01-07T12:42:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5714, long_above 0.5156, short_below 0.4824, median 0.5027. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.18% | +0.40 | +2.75% | 387 |
| buy and hold | +4.90% | +5.50 | +3.88% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.92% .. +4.56%) | -0.10% | -0.24 | | |

The random null enters at the strategy's rate (0.0365 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 50% of its seeds on net return, 50% on net Sharpe and 50% on gross return.
