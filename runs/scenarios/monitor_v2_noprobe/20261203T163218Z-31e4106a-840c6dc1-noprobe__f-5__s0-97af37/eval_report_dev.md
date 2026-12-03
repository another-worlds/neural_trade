# Evaluation report - dev split - run `20261203T163218Z-31e4106a-840c6dc1-noprobe__f-5__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.6249 | 0.6257 | 0.6611 |
| accuracy | 0.5093 | 0.5024 | 0.4985 |
| balanced accuracy | 0.5191 | 0.5125 | 0.5126 |
| precision (up) | 0.4766 | 0.4699 | 0.4662 |
| recall / sensitivity (up) | 0.6455 | 0.6392 | 0.6747 |
| specificity (down) | 0.3927 | 0.3858 | 0.3504 |
| F1 (up) | 0.5483 | 0.5416 | 0.5514 |
| MCC | 0.0393 | 0.0258 | 0.0265 |
| AUC | 0.5280 | 0.5276 | 0.5296 |
| AUC unmasked (every bar that moved, no deadband) | 0.5261 | 0.5280 | 0.5298 |
| Brier | 0.2505 | 0.2504 | 0.2505 |
| ECE (positive class) | 0.0522 | 0.0530 | 0.0565 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 3585 / 3937 / 2546 / 1969 | 3645 / 4112 / 2583 / 2057 | 3927 / 4497 / 2426 / 1893 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.5816 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0206 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5172 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0421 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6554 | 0.5816 | 0.6440 |
| Gaussian readout of the raw heads: MCC | 0.0154 | 0.0206 | 0.0117 |
| Gaussian readout of the raw heads: AUC | 0.5149 | 0.5172 | 0.5110 |
| Gaussian readout of the raw heads: Brier | 0.2537 | 0.2518 | 0.2565 |
| Gaussian readout of the raw heads: ECE | 0.0634 | 0.0509 | 0.0756 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.99 | 215.14 | 247.49 |
| RMSE ($), raw heads | 177.55 | 215.75 | 249.71 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.96 | 154.61 | 178.61 |
| MAE ($), raw heads | 127.57 | 155.09 | 180.62 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0002 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0064 | -0.0055 | -0.0180 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0023 | -0.0037 | -0.0113 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0303 | 0.0229 | 0.0096 |
| corr, Spearman, raw heads | 0.0318 | 0.0300 | 0.0212 |
| mean predicted ($), served | 0.00 | 0.60 | 0.00 |
| mean predicted ($), raw heads | 6.04 | 3.20 | 10.26 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.6705 | 0.5849 | 0.6452 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.1885 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.42 | 113.24 | 131.10 |
| CRPSS vs constant variance | 0.0172 | 0.0150 | 0.0122 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0174 | 0.0162 | 0.0140 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0197 | 0.0208 | 0.0196 |
| NLL | 6.5979 | 6.7996 | 6.9547 |
| PIT KS | 0.0366 | 0.0384 | 0.0446 |
| var / err^2 Spearman | 0.2733 | 0.2674 | 0.2567 |
| coverage of the 90% interval | 0.9086 | 0.9088 | 0.9057 |
| width of the 90% interval ($) | 567.09 | 698.78 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0110 | [-0.0212, 0.0373] | NOISE |
| h1 | 0.0291 | [-0.0057, 0.0573] | NOISE |
| h2 | 0.0165 | [-0.0162, 0.0466] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.188 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6114 | n/a (beta = 0: served delta is 0) | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.7984 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.4526 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6328 | 0.6618 | 0.6929 | 0.5111 |
| expected if the two signs were independent | 0.5409 | 0.5206 | 0.5462 | 0.3882 |

- P(up) unanimity (all three horizons call the same side): 0.8894

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0393 vs 0.0446 (-0.0053): does not beat, noise (boot z -0.78) | 0.0258 vs 0.0304 (-0.0046): does not beat, noise (boot z -0.55) | 0.0265 vs 0.0389 (-0.0124): does not beat, noise (boot z -1.32) |
| logreg_lags | direction/auc | 0.5280 vs 0.5280 (+0.0000): beats, noise (boot z +0.02) | 0.5276 vs 0.5316 (-0.0039): does not beat, noise (boot z -1.29) | 0.5296 vs 0.5353 (-0.0057): does not beat, noise (boot z -1.40) |
| logreg_lags | direction/brier | 0.2505 vs 0.2513 (+0.0008): beats (DM z +2.00) | 0.2504 vs 0.2511 (+0.0007): beats, noise (DM z +1.35) | 0.2505 vs 0.2514 (+0.0009): beats, noise (DM z +1.33) |
| logreg_lags | direction/ece_pos | 0.0522 vs 0.0572 (+0.0050): beats, noise (boot z +1.34) | 0.0530 vs 0.0621 (+0.0091): beats (boot z +2.34) | 0.0565 vs 0.0659 (+0.0094): beats (boot z +3.04) |
| logreg_lags | direction/acc | 0.5093 vs 0.5172 (-0.0078): does not beat, significantly worse (DM z -1.97) | 0.5024 vs 0.5084 (-0.0060): does not beat, noise (DM z -1.36) | 0.4985 vs 0.5084 (-0.0099): does not beat, significantly worse (DM z -2.01) |
| logreg_lags | direction/bal_acc | 0.5191 vs 0.5222 (-0.0031): does not beat, noise (boot z -0.93) | 0.5125 vs 0.5150 (-0.0025): does not beat, noise (boot z -0.62) | 0.5126 vs 0.5190 (-0.0064): does not beat, noise (boot z -1.40) |
| contrarian | direction/mcc | 0.0393 vs 0.0334 (+0.0059): beats, noise (boot z +0.34) | 0.0258 vs 0.0359 (-0.0101): does not beat, noise (boot z -0.67) | 0.0265 vs 0.0452 (-0.0187): does not beat, noise (boot z -1.29) |
| contrarian | direction/auc | 0.5280 vs 0.5248 (+0.0032): beats, noise (boot z +0.33) | 0.5276 vs 0.5247 (+0.0029): beats, noise (boot z +0.38) | 0.5296 vs 0.5283 (+0.0013): beats, noise (boot z +0.18) |
| contrarian | direction/brier | 0.2505 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.35) | 0.2504 vs 0.2509 (+0.0005): beats, noise (DM z +0.86) | 0.2505 vs 0.2513 (+0.0008): beats, noise (DM z +1.24) |
| contrarian | direction/ece_pos | 0.0522 vs 0.0465 (-0.0057): does not beat, significantly worse (boot z -2.40) | 0.0530 vs 0.0534 (+0.0003): beats, noise (boot z +0.10) | 0.0565 vs 0.0583 (+0.0018): beats, noise (boot z +0.49) |
| contrarian | direction/acc | 0.5093 vs 0.5123 (-0.0029): does not beat, noise (DM z -0.34) | 0.5024 vs 0.5140 (-0.0116): does not beat, noise (DM z -1.41) | 0.4985 vs 0.5162 (-0.0177): does not beat, significantly worse (DM z -2.21) |
| contrarian | direction/bal_acc | 0.5191 vs 0.5166 (+0.0025): beats, noise (boot z +0.29) | 0.5125 vs 0.5179 (-0.0054): does not beat, noise (boot z -0.73) | 0.5126 vs 0.5225 (-0.0099): does not beat, noise (boot z -1.40) |
| class_prior | direction/mcc | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.91) | 0.0258 vs 0.0000 (+0.0258): beats, noise (boot z +1.12) | 0.0265 vs 0.0000 (+0.0265): beats, noise (boot z +1.06) |
| class_prior | direction/auc | 0.5280 vs 0.5000 (+0.0280): beats (boot z +2.27) | 0.5276 vs 0.5000 (+0.0276): beats, noise (boot z +1.88) | 0.5296 vs 0.5000 (+0.0296): beats, noise (boot z +1.85) |
| class_prior | direction/brier | 0.2505 vs 0.2501 (-0.0004): does not beat, noise (DM z -0.49) | 0.2504 vs 0.2501 (-0.0003): does not beat, noise (DM z -0.34) | 0.2505 vs 0.2503 (-0.0002): does not beat, noise (DM z -0.25) |
| class_prior | direction/ece_pos | 0.0522 vs 0.0397 (-0.0126): does not beat, significantly worse (boot z -4.30) | 0.0530 vs 0.0407 (-0.0123): does not beat, significantly worse (boot z -3.71) | 0.0565 vs 0.0461 (-0.0104): does not beat, significantly worse (boot z -3.53) |
| class_prior | direction/acc | 0.5093 vs 0.4614 (+0.0479): beats (DM z +3.81) | 0.5024 vs 0.4599 (+0.0424): beats (DM z +2.93) | 0.4985 vs 0.4567 (+0.0418): beats (DM z +2.84) |
| class_prior | direction/bal_acc | 0.5191 vs 0.5000 (+0.0191): beats, noise (boot z +1.91) | 0.5125 vs 0.5000 (+0.0125): beats, noise (boot z +1.12) | 0.5126 vs 0.5000 (+0.0126): beats, noise (boot z +1.06) |
| zero_delta | delta/rmse | 176.99 vs 176.99 (+0.00, +0.00%): does not beat | 215.14 vs 215.16 (+0.02, +0.01%): beats, noise (DM z +0.20) | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.96 vs 126.96 (+0.00, +0.00%): does not beat | 154.61 vs 154.67 (+0.05, +0.03%): beats, noise (DM z +0.70) | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.99 vs 177.03 (+0.04, +0.02%): beats, noise (DM z +1.94) | 215.14 vs 215.24 (+0.10, +0.05%): beats, noise (DM z +0.93) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.96 vs 127.03 (+0.07, +0.05%): beats (DM z +3.76) | 154.61 vs 154.77 (+0.15, +0.10%): beats (DM z +1.96) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.42 vs 94.03 (+1.61, +1.72%): beats (DM z +9.01) | 113.24 vs 114.96 (+1.72, +1.50%): beats (DM z +7.73) | 131.10 vs 132.73 (+1.62, +1.22%): beats (DM z +7.48) |
| const_var | variance/nll | 6.5979 vs 6.6982 (+0.1003): beats (DM z +3.97) | 6.7996 vs 6.8900 (+0.0904): beats (DM z +3.95) | 6.9547 vs 7.0321 (+0.0774): beats (DM z +3.94) |
| const_var | variance/pit_ks | 0.0366 vs 0.0413 (+0.0047): beats, noise (boot z +1.20) | 0.0384 vs 0.0453 (+0.0069): beats, noise (boot z +1.65) | 0.0446 vs 0.0478 (+0.0032): beats, noise (boot z +1.26) |
| const_var | variance/corr_var_err2_spearman | 0.2733 vs 0.0000 (+0.2733): beats (boot z +12.06) | 0.2674 vs 0.0000 (+0.2674): beats (boot z +10.38) | 0.2567 vs 0.0000 (+0.2567): beats (boot z +9.19) |
| rv_gauss | variance/crps | 92.42 vs 92.18 (-0.24, -0.26%): does not beat, noise (DM z -1.24) | 113.24 vs 112.57 (-0.67, -0.60%): does not beat, significantly worse (DM z -2.09) | 131.10 vs 130.13 (-0.98, -0.75%): does not beat, significantly worse (DM z -2.09) |
| rv_gauss | variance/nll | 6.5979 vs 6.5920 (-0.0059): does not beat, noise (DM z -0.40) | 6.7996 vs 6.7902 (-0.0095): does not beat, noise (DM z -0.47) | 6.9547 vs 6.9394 (-0.0153): does not beat, noise (DM z -0.55) |
| rv_gauss | variance/pit_ks | 0.0366 vs 0.0370 (+0.0004): beats, noise (boot z +0.16) | 0.0384 vs 0.0371 (-0.0014): does not beat, noise (boot z -0.50) | 0.0446 vs 0.0414 (-0.0032): does not beat, noise (boot z -0.64) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2733 vs 0.2781 (-0.0048): does not beat, noise (boot z -0.59) | 0.2674 vs 0.2749 (-0.0076): does not beat, noise (boot z -0.75) | 0.2567 vs 0.2564 (+0.0004): beats, noise (boot z +0.03) |
| har | variance/crps | 92.42 vs 92.39 (-0.03, -0.03%): does not beat, noise (DM z -0.19) | 113.24 vs 113.10 (-0.14, -0.13%): does not beat, noise (DM z -0.62) | 131.10 vs 130.87 (-0.23, -0.18%): does not beat, noise (DM z -0.75) |
| har | variance/nll | 6.5979 vs 6.6347 (+0.0368): beats (DM z +2.38) | 6.7996 vs 6.8439 (+0.0442): beats, noise (DM z +1.93) | 6.9547 vs 6.9945 (+0.0398): beats, noise (DM z +1.46) |
| har | variance/pit_ks | 0.0366 vs 0.0510 (+0.0144): beats (boot z +3.35) | 0.0384 vs 0.0561 (+0.0177): beats (boot z +3.28) | 0.0446 vs 0.0615 (+0.0169): beats (boot z +3.92) |
| har | variance/corr_var_err2_spearman | 0.2733 vs 0.2776 (-0.0043): does not beat, noise (boot z -0.41) | 0.2674 vs 0.2713 (-0.0039): does not beat, noise (boot z -0.31) | 0.2567 vs 0.2530 (+0.0037): beats, noise (boot z +0.27) |

## Backtest (costs included)

- n_trades: 767
- total_return: 0.0060
- sharpe_net: 0.6582
- sharpe_gross: 0.6582
- sortino: 0.9286
- max_drawdown: 0.0810
- hit_rate: 0.5711
- hit_rate_gross: 0.5711
- profit_factor: 1.0065
- avg_hold_bars: 11.3312
- exposure: 0.5852
- turnover: 1499.2977
- fees_paid: 0.0000
- traded_notional: 14991538.2733
- breakeven_cost_bps: 0.0796
- gross_edge_per_trade_bps: 0.1272
- costs_paid: 0.0000
- gross_pnl: 59.6462
- net_pnl: 59.6462

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 53.8530, indicator 77.7781 (clip 20).
Clipped steps over the run: main 15.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.5761 / 9.0587 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3455.0000 / 3751.0000 / 3904.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.9988 / 7.0460 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3442.0000 / 3729.0000 / 3868.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.7068 / 34.5639 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3432.0000 / 3742.0000 / 3893.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.2674 / 25.2014 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4118.0000 / 4456.0000 / 4710.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 43.3049 / 60.1930 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3464.0000 / 3746.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.7395 / 40.5841 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3493.0000 / 3745.0000 / 3960.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 53.8530 / 77.7781 | 4.0000 / 4.0000 | 9.3% / 9.3% | 0.0000 | 3548.0000 / 3804.0000 / 3977.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 26.0095 / 45.8518 | 6.0000 / 5.0000 | 14.0% / 11.6% | 0.0000 | 3419.0000 / 3711.0000 / 3886.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.938 (corr skip/tower=0.196), h1=0.934 (corr skip/tower=0.014), h2=0.929 (corr skip/tower=0.013).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5519, long_above 0.5308, short_below 0.4834, median 0.5044. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.60% | +0.66 | +8.10% | 767 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -11.40% .. +14.23%) | +0.13% | +0.12 | | |

The random null enters at the strategy's rate (0.1245 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 54% of its seeds on net return, 54% on net Sharpe and 54% on gross return.
