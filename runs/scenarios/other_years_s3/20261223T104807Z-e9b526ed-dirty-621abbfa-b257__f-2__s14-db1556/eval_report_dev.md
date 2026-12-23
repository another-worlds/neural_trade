# Evaluation report - dev split - run `20261223T104807Z-e9b526ed-dirty-621abbfa-b257__f-2__s14-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8959 | 10074 | 10661 |
| n_eff of the scored moves (n scored // bars ahead) | 895 | 671 | 533 |
| true up-rate | 0.5094 | 0.5120 | 0.5144 |
| calls up (predicted up-rate) | 0.3764 | 0.4524 | 0.4697 |
| accuracy | 0.5026 | 0.5103 | 0.5144 |
| balanced accuracy | 0.5050 | 0.5115 | 0.5153 |
| precision (up) | 0.5160 | 0.5247 | 0.5307 |
| recall / sensitivity (up) | 0.3812 | 0.4636 | 0.4845 |
| specificity (down) | 0.6287 | 0.5594 | 0.5461 |
| F1 (up) | 0.4385 | 0.4922 | 0.5065 |
| MCC | 0.0102 | 0.0230 | 0.0306 |
| AUC | 0.5073 | 0.5109 | 0.5134 |
| AUC unmasked (every bar that moved, no deadband) | 0.5063 | 0.5055 | 0.5121 |
| Brier | 0.2500 | 0.2501 | 0.2500 |
| ECE (positive class) | 0.0124 | 0.0105 | 0.0121 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0094 | 0.0120 | 0.0144 |
| TP / FP / TN / FN | 1740 / 1632 / 2763 / 2824 | 2391 / 2166 / 2750 / 2767 | 2657 / 2350 / 2827 / 2827 |
| Gaussian readout: calls up | 0.5011 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0103 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4999 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2501 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0098 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5011 | 0.5778 | 0.5506 |
| Gaussian readout of the raw heads: MCC | 0.0103 | 0.0006 | 0.0100 |
| Gaussian readout of the raw heads: AUC | 0.4999 | 0.5011 | 0.5076 |
| Gaussian readout of the raw heads: Brier | 0.2627 | 0.2662 | 0.2693 |
| Gaussian readout of the raw heads: ECE | 0.0821 | 0.1013 | 0.1103 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 138.75 | 168.07 | 193.00 |
| RMSE ($), raw heads | 142.19 | 175.42 | 204.88 |
| RMSE ($), zero prediction | 138.67 | 168.07 | 193.00 |
| MAE ($), served | 98.07 | 120.25 | 138.70 |
| MAE ($), raw heads | 100.33 | 124.81 | 145.67 |
| MAE ($), zero prediction | 98.04 | 120.25 | 138.70 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0012 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0514 | -0.0894 | -0.1268 |
| EV, served | -0.0012 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0514 | -0.0892 | -0.1262 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0279 | -0.0351 | -0.0316 |
| corr, Spearman, raw heads | -0.0090 | -0.0068 | 0.0046 |
| mean predicted ($), served | -0.01 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -0.17 | 8.31 | 12.17 |
| mean realised ($) | 2.45 | 3.71 | 4.97 |
| share predicted up, raw heads | 0.4867 | 0.5850 | 0.5480 |
| share realised up | 0.5012 | 0.5043 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0833 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.17 | 86.83 | 100.22 |
| CRPSS vs constant variance | 0.0738 | 0.0712 | 0.0690 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0771 | 0.0741 | 0.0736 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0714 | 0.0668 | 0.0664 |
| NLL | 6.2572 | 6.4489 | 6.5950 |
| PIT KS | 0.0148 | 0.0140 | 0.0184 |
| var / err^2 Spearman | 0.3403 | 0.3291 | 0.3266 |
| coverage of the 90% interval | 0.8929 | 0.8944 | 0.8937 |
| width of the 90% interval ($) | 420.06 | 512.04 | 589.61 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0107 | [-0.0285, 0.0462] | NOISE |
| h1 | 0.0015 | [-0.0432, 0.0435] | NOISE |
| h2 | 0.0020 | [-0.0423, 0.0424] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.083 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7274 | n/a (beta = 0: served delta is 0) | 0.6127 |
| abs(d h1) <= abs(d h2) | 0.7535 | n/a (beta = 0: served delta is 0) | 0.5879 |
| full chain h0 <= h1 <= h2 | 0.5235 | n/a (beta = 0: served delta is 0) | 0.3316 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6796 | 0.7258 | 0.7474 | 0.5223 |
| expected if the two signs were independent | 0.5044 | 0.4882 | 0.4947 | 0.3123 |

- P(up) unanimity (all three horizons call the same side): 0.7883

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0102 vs 0.0130 (-0.0028): does not beat, noise (boot z -0.16) | 0.0230 vs 0.0198 (+0.0033): beats, noise (boot z +0.17) | 0.0306 vs 0.0200 (+0.0106): beats, noise (boot z +0.45) |
| logreg_lags | direction/auc | 0.5073 vs 0.5135 (-0.0062): does not beat, noise (boot z -0.59) | 0.5109 vs 0.5194 (-0.0085): does not beat, noise (boot z -0.71) | 0.5134 vs 0.5224 (-0.0090): does not beat, noise (boot z -0.59) |
| logreg_lags | direction/brier | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.44) | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.38) | 0.2500 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.19) |
| logreg_lags | direction/ece_pos | 0.0124 vs 0.0138 (+0.0014): beats, noise (boot z +0.24) | 0.0105 vs 0.0154 (+0.0049): beats, noise (boot z +0.84) | 0.0121 vs 0.0175 (+0.0054): beats, noise (boot z +0.71) |
| logreg_lags | direction/acc | 0.5026 vs 0.5014 (+0.0012): beats, noise (DM z +0.15) | 0.5103 vs 0.5041 (+0.0063): beats, noise (DM z +0.58) | 0.5144 vs 0.5034 (+0.0110): beats, noise (DM z +0.86) |
| logreg_lags | direction/bal_acc | 0.5050 vs 0.5058 (-0.0008): does not beat, noise (boot z -0.10) | 0.5115 vs 0.5090 (+0.0025): beats, noise (boot z +0.26) | 0.5153 vs 0.5092 (+0.0061): beats, noise (boot z +0.54) |
| contrarian | direction/mcc | 0.0102 vs -0.0018 (+0.0120): beats, noise (boot z +0.49) | 0.0230 vs 0.0125 (+0.0105): beats, noise (boot z +0.47) | 0.0306 vs 0.0107 (+0.0199): beats, noise (boot z +0.73) |
| contrarian | direction/auc | 0.5073 vs 0.5063 (+0.0010): beats, noise (boot z +0.06) | 0.5109 vs 0.5116 (-0.0007): does not beat, noise (boot z -0.05) | 0.5134 vs 0.5116 (+0.0018): beats, noise (boot z +0.11) |
| contrarian | direction/brier | 0.2500 vs 0.2499 (-0.0002): does not beat, noise (DM z -0.39) | 0.2501 vs 0.2499 (-0.0002): does not beat, noise (DM z -0.60) | 0.2500 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.37) |
| contrarian | direction/ece_pos | 0.0124 vs 0.0119 (-0.0005): does not beat, noise (boot z -0.07) | 0.0105 vs 0.0132 (+0.0027): beats, noise (boot z +0.45) | 0.0121 vs 0.0143 (+0.0023): beats, noise (boot z +0.29) |
| contrarian | direction/acc | 0.5026 vs 0.4958 (+0.0068): beats, noise (DM z +0.60) | 0.5103 vs 0.5035 (+0.0068): beats, noise (DM z +0.61) | 0.5144 vs 0.5057 (+0.0087): beats, noise (DM z +0.68) |
| contrarian | direction/bal_acc | 0.5050 vs 0.4992 (+0.0058): beats, noise (boot z +0.49) | 0.5115 vs 0.5061 (+0.0054): beats, noise (boot z +0.48) | 0.5153 vs 0.5054 (+0.0099): beats, noise (boot z +0.72) |
| class_prior | direction/mcc | 0.0102 vs 0.0000 (+0.0102): beats, noise (boot z +0.39) | 0.0230 vs 0.0000 (+0.0230): beats, noise (boot z +0.84) | 0.0306 vs 0.0000 (+0.0306): beats, noise (boot z +1.02) |
| class_prior | direction/auc | 0.5073 vs 0.5000 (+0.0073): beats, noise (boot z +0.45) | 0.5109 vs 0.5000 (+0.0109): beats, noise (boot z +0.61) | 0.5134 vs 0.5000 (+0.0134): beats, noise (boot z +0.69) |
| class_prior | direction/brier | 0.2500 vs 0.2501 (+0.0000): beats, noise (DM z +0.03) | 0.2501 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.09) | 0.2500 vs 0.2500 (-0.0000): does not beat, noise (DM z -0.06) |
| class_prior | direction/ece_pos | 0.0124 vs 0.0120 (-0.0005): does not beat, noise (boot z -0.06) | 0.0105 vs 0.0131 (+0.0026): beats, noise (boot z +0.37) | 0.0121 vs 0.0143 (+0.0022): beats, noise (boot z +0.27) |
| class_prior | direction/acc | 0.5026 vs 0.4906 (+0.0121): beats, noise (DM z +0.76) | 0.5103 vs 0.4880 (+0.0223): beats, noise (DM z +1.14) | 0.5144 vs 0.5144 (+0.0000): does not beat, noise (DM z +0.00) |
| class_prior | direction/bal_acc | 0.5050 vs 0.5000 (+0.0050): beats, noise (boot z +0.40) | 0.5115 vs 0.5000 (+0.0115): beats, noise (boot z +0.85) | 0.5153 vs 0.5000 (+0.0153): beats, noise (boot z +1.02) |
| zero_delta | delta/rmse | 138.75 vs 138.67 (-0.08, -0.06%): does not beat, noise (DM z -1.26) | 168.07 vs 168.07 (+0.00, +0.00%): does not beat | 193.00 vs 193.00 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 98.07 vs 98.04 (-0.03, -0.03%): does not beat, noise (DM z -0.64) | 120.25 vs 120.25 (+0.00, +0.00%): does not beat | 138.70 vs 138.70 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 138.75 vs 138.65 (-0.10, -0.07%): does not beat, noise (DM z -1.44) | 168.07 vs 168.04 (-0.02, -0.01%): does not beat, noise (DM z -0.63) | 193.00 vs 192.97 (-0.04, -0.02%): does not beat, noise (DM z -0.63) |
| mean_delta | delta/mae | 98.07 vs 98.04 (-0.03, -0.03%): does not beat, noise (DM z -0.64) | 120.25 vs 120.24 (-0.01, -0.01%): does not beat, noise (DM z -0.25) | 138.70 vs 138.68 (-0.02, -0.02%): does not beat, noise (DM z -0.40) |
| const_var | variance/crps | 71.17 vs 76.83 (+5.67, +7.38%): beats (DM z +15.40) | 86.83 vs 93.49 (+6.66, +7.12%): beats (DM z +13.04) | 100.22 vs 107.65 (+7.43, +6.90%): beats (DM z +11.21) |
| const_var | variance/nll | 6.2572 vs 6.4151 (+0.1579): beats (DM z +6.67) | 6.4489 vs 6.6095 (+0.1606): beats (DM z +6.33) | 6.5950 vs 6.7484 (+0.1535): beats (DM z +5.41) |
| const_var | variance/pit_ks | 0.0148 vs 0.1219 (+0.1071): beats (boot z +13.48) | 0.0140 vs 0.1186 (+0.1046): beats (boot z +12.02) | 0.0184 vs 0.1187 (+0.1003): beats (boot z +11.80) |
| const_var | variance/corr_var_err2_spearman | 0.3403 vs 0.0000 (+0.3403): beats (boot z +14.67) | 0.3291 vs 0.0000 (+0.3291): beats (boot z +12.97) | 0.3266 vs 0.0000 (+0.3266): beats (boot z +11.72) |
| rv_gauss | variance/crps | 71.17 vs 71.35 (+0.18, +0.26%): beats, noise (DM z +1.70) | 86.83 vs 87.25 (+0.42, +0.48%): beats (DM z +2.48) | 100.22 vs 100.50 (+0.29, +0.28%): beats, noise (DM z +1.20) |
| rv_gauss | variance/nll | 6.2572 vs 6.2883 (+0.0311): beats (DM z +3.19) | 6.4489 vs 6.4955 (+0.0466): beats (DM z +3.73) | 6.5950 vs 6.6476 (+0.0526): beats (DM z +3.13) |
| rv_gauss | variance/pit_ks | 0.0148 vs 0.0210 (+0.0061): beats, noise (boot z +1.28) | 0.0140 vs 0.0239 (+0.0099): beats, noise (boot z +1.51) | 0.0184 vs 0.0268 (+0.0084): beats, noise (boot z +0.93) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3403 vs 0.3280 (+0.0123): beats (boot z +2.09) | 0.3291 vs 0.3188 (+0.0102): beats, noise (boot z +1.33) | 0.3266 vs 0.3229 (+0.0037): beats, noise (boot z +0.41) |
| har | variance/crps | 71.17 vs 70.91 (-0.26, -0.36%): does not beat, significantly worse (DM z -2.32) | 86.83 vs 86.57 (-0.27, -0.31%): does not beat, noise (DM z -1.68) | 100.22 vs 99.72 (-0.50, -0.50%): does not beat, significantly worse (DM z -2.36) |
| har | variance/nll | 6.2572 vs 6.2452 (-0.0120): does not beat, noise (DM z -1.12) | 6.4489 vs 6.4434 (-0.0055): does not beat, noise (DM z -0.51) | 6.5950 vs 6.5855 (-0.0094): does not beat, noise (DM z -0.91) |
| har | variance/pit_ks | 0.0148 vs 0.0137 (-0.0012): does not beat, noise (boot z -0.61) | 0.0140 vs 0.0134 (-0.0006): does not beat, noise (boot z -0.24) | 0.0184 vs 0.0124 (-0.0060): does not beat, noise (boot z -1.27) |
| har | variance/corr_var_err2_spearman | 0.3403 vs 0.3519 (-0.0116): does not beat, noise (boot z -1.79) | 0.3291 vs 0.3478 (-0.0188): does not beat, significantly worse (boot z -2.23) | 0.3266 vs 0.3494 (-0.0228): does not beat, significantly worse (boot z -2.46) |

## Backtest (costs included)

- n_trades: 353
- total_return: 0.0039
- sharpe_net: 0.7901
- sharpe_gross: 0.7901
- sortino: 1.0959
- max_drawdown: 0.0434
- hit_rate: 0.5524
- hit_rate_gross: 0.5524
- profit_factor: 1.0170
- avg_hold_bars: 11.9887
- exposure: 0.2850
- turnover: 694.0597
- fees_paid: 0.0000
- traded_notional: 6940978.8190
- breakeven_cost_bps: 0.1131
- gross_edge_per_trade_bps: 0.1275
- costs_paid: 0.0000
- gross_pnl: 39.2441
- net_pnl: 39.2441

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 50.9092, indicator 76.1358 (clip 20).
Clipped steps over the run: main 3.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 50.9092 / 54.3310 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3664.0000 / 3892.0000 / 4030.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9433 / 1.0803 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3639.0000 / 3906.0000 / 4084.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.6658 / 5.8772 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3662.0000 / 3907.0000 / 4004.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.0857 / 5.4013 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4290.0000 / 4660.0000 / 4831.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.7379 / 34.7250 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3636.0000 / 3871.0000 / 3999.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.5149 / 15.7362 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3616.0000 / 3936.0000 / 4060.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.3697 / 23.8064 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3796.0000 / 4012.0000 / 4175.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.7880 / 76.1358 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3646.0000 / 3972.0000 / 4098.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.1265 / 70.4731 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3658.0000 / 3911.0000 / 4071.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.464 (corr skip/tower=0.399), h1=0.224 (corr skip/tower=0.151), h2=0.117 (corr skip/tower=0.192).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2025-06-02T11:47:00 .. 2025-06-12T19:17:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5051, long_above 0.5231, short_below 0.4853, median 0.4984. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.39% | +0.79 | +4.34% | 353 |
| buy and hold | +3.62% | +4.33 | +5.95% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.68% .. +3.40%) | -0.00% | +0.01 | | |

The random null enters at the strategy's rate (0.0332 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 56% of its seeds on net return, 56% on net Sharpe and 56% on gross return.
