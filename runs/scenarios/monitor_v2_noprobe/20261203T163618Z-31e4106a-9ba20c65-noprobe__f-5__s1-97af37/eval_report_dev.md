# Evaluation report - dev split - run `20261203T163618Z-31e4106a-9ba20c65-noprobe__f-5__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 12037 | 12397 | 12743 |
| n_eff of the scored moves (n scored // bars ahead) | 1203 | 826 | 637 |
| true up-rate | 0.4614 | 0.4599 | 0.4567 |
| calls up (predicted up-rate) | 0.6753 | 0.7735 | 0.8390 |
| accuracy | 0.5000 | 0.4979 | 0.4838 |
| balanced accuracy | 0.5136 | 0.5199 | 0.5132 |
| precision (up) | 0.4715 | 0.4727 | 0.4646 |
| recall / sensitivity (up) | 0.6900 | 0.7950 | 0.8534 |
| specificity (down) | 0.3373 | 0.2448 | 0.1730 |
| F1 (up) | 0.5602 | 0.5929 | 0.6016 |
| MCC | 0.0291 | 0.0474 | 0.0359 |
| AUC | 0.5280 | 0.5368 | 0.5409 |
| AUC unmasked (every bar that moved, no deadband) | 0.5267 | 0.5362 | 0.5380 |
| Brier | 0.2506 | 0.2507 | 0.2509 |
| ECE (positive class) | 0.0542 | 0.0610 | 0.0624 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0386 | 0.0401 | 0.0433 |
| TP / FP / TN / FN | 3832 / 4296 / 2187 / 1722 | 4533 / 5056 / 1639 / 1169 | 4967 / 5725 / 1198 / 853 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5862 | 0.5980 | 0.6414 |
| Gaussian readout of the raw heads: MCC | 0.0251 | 0.0394 | 0.0375 |
| Gaussian readout of the raw heads: AUC | 0.5217 | 0.5320 | 0.5359 |
| Gaussian readout of the raw heads: Brier | 0.2531 | 0.2545 | 0.2556 |
| Gaussian readout of the raw heads: ECE | 0.0583 | 0.0687 | 0.0814 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 176.99 | 215.16 | 247.49 |
| RMSE ($), raw heads | 177.56 | 216.31 | 249.95 |
| RMSE ($), zero prediction | 176.99 | 215.16 | 247.49 |
| MAE ($), served | 126.96 | 154.67 | 178.61 |
| MAE ($), raw heads | 127.74 | 156.01 | 181.32 |
| MAE ($), zero prediction | 126.96 | 154.67 | 178.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0065 | -0.0107 | -0.0200 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0022 | -0.0023 | -0.0077 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0426 | 0.0650 | 0.0586 |
| corr, Spearman, raw heads | 0.0359 | 0.0494 | 0.0555 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 6.25 | 11.45 | 16.28 |
| mean realised ($) | -7.53 | -11.29 | -15.06 |
| share predicted up, raw heads | 0.5866 | 0.5971 | 0.6354 |
| share realised up | 0.4647 | 0.4664 | 0.4646 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 92.33 | 113.08 | 130.78 |
| CRPSS vs constant variance | 0.0181 | 0.0164 | 0.0147 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0174 | 0.0162 | 0.0140 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0197 | 0.0208 | 0.0196 |
| NLL | 6.5669 | 6.7955 | 6.9579 |
| PIT KS | 0.0372 | 0.0388 | 0.0451 |
| var / err^2 Spearman | 0.2808 | 0.2568 | 0.2286 |
| coverage of the 90% interval | 0.9086 | 0.9088 | 0.9057 |
| width of the 90% interval ($) | 567.09 | 698.88 | 798.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0125 | [-0.0196, 0.0416] | NOISE |
| h1 | -0.0073 | [-0.0403, 0.0273] | NOISE |
| h2 | 0.0015 | [-0.0351, 0.0356] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7507 | n/a (beta = 0: served delta is 0) | 0.5932 |
| abs(d h1) <= abs(d h2) | 0.7763 | n/a (beta = 0: served delta is 0) | 0.5813 |
| full chain h0 <= h1 <= h2 | 0.5654 | n/a (beta = 0: served delta is 0) | 0.3141 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5210 | 0.6181 | 0.6590 | 0.4037 |
| expected if the two signs were independent | 0.5301 | 0.5521 | 0.5917 | 0.3768 |

- P(up) unanimity (all three horizons call the same side): 0.8016

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0291 vs 0.0446 (-0.0155): does not beat, noise (boot z -1.60) | 0.0474 vs 0.0304 (+0.0170): beats, noise (boot z +0.92) | 0.0359 vs 0.0389 (-0.0030): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/auc | 0.5280 vs 0.5280 (+0.0001): beats, noise (boot z +0.03) | 0.5368 vs 0.5316 (+0.0052): beats, noise (boot z +0.78) | 0.5409 vs 0.5353 (+0.0056): beats, noise (boot z +0.61) |
| logreg_lags | direction/brier | 0.2506 vs 0.2513 (+0.0007): beats, noise (DM z +1.45) | 0.2507 vs 0.2511 (+0.0004): beats, noise (DM z +0.62) | 0.2509 vs 0.2514 (+0.0005): beats, noise (DM z +0.54) |
| logreg_lags | direction/ece_pos | 0.0542 vs 0.0572 (+0.0030): beats, noise (boot z +0.73) | 0.0610 vs 0.0621 (+0.0011): beats, noise (boot z +0.21) | 0.0624 vs 0.0659 (+0.0036): beats, noise (boot z +0.82) |
| logreg_lags | direction/acc | 0.5000 vs 0.5172 (-0.0171): does not beat, significantly worse (DM z -3.12) | 0.4979 vs 0.5084 (-0.0106): does not beat, noise (DM z -1.09) | 0.4838 vs 0.5084 (-0.0246): does not beat, significantly worse (DM z -2.22) |
| logreg_lags | direction/bal_acc | 0.5136 vs 0.5222 (-0.0085): does not beat, noise (boot z -1.82) | 0.5199 vs 0.5150 (+0.0048): beats, noise (boot z +0.58) | 0.5132 vs 0.5190 (-0.0057): does not beat, noise (boot z -0.64) |
| contrarian | direction/mcc | 0.0291 vs 0.0334 (-0.0043): does not beat, noise (boot z -0.25) | 0.0474 vs 0.0359 (+0.0115): beats, noise (boot z +0.58) | 0.0359 vs 0.0452 (-0.0093): does not beat, noise (boot z -0.44) |
| contrarian | direction/auc | 0.5280 vs 0.5248 (+0.0032): beats, noise (boot z +0.35) | 0.5368 vs 0.5247 (+0.0121): beats, noise (boot z +1.34) | 0.5409 vs 0.5283 (+0.0126): beats, noise (boot z +1.15) |
| contrarian | direction/brier | 0.2506 vs 0.2503 (-0.0003): does not beat, noise (DM z -0.59) | 0.2507 vs 0.2509 (+0.0002): beats, noise (DM z +0.26) | 0.2509 vs 0.2513 (+0.0004): beats, noise (DM z +0.45) |
| contrarian | direction/ece_pos | 0.0542 vs 0.0465 (-0.0077): does not beat, significantly worse (boot z -3.17) | 0.0610 vs 0.0534 (-0.0077): does not beat, significantly worse (boot z -1.96) | 0.0624 vs 0.0583 (-0.0041): does not beat, noise (boot z -0.90) |
| contrarian | direction/acc | 0.5000 vs 0.5123 (-0.0122): does not beat, noise (DM z -1.39) | 0.4979 vs 0.5140 (-0.0161): does not beat, noise (DM z -1.47) | 0.4838 vs 0.5162 (-0.0324): does not beat, significantly worse (DM z -2.55) |
| contrarian | direction/bal_acc | 0.5136 vs 0.5166 (-0.0030): does not beat, noise (boot z -0.36) | 0.5199 vs 0.5179 (+0.0020): beats, noise (boot z +0.22) | 0.5132 vs 0.5225 (-0.0092): does not beat, noise (boot z -0.97) |
| class_prior | direction/mcc | 0.0291 vs 0.0000 (+0.0291): beats, noise (boot z +1.44) | 0.0474 vs 0.0000 (+0.0474): beats, noise (boot z +1.91) | 0.0359 vs 0.0000 (+0.0359): beats, noise (boot z +1.41) |
| class_prior | direction/auc | 0.5280 vs 0.5000 (+0.0280): beats (boot z +2.36) | 0.5368 vs 0.5000 (+0.0368): beats (boot z +2.55) | 0.5409 vs 0.5000 (+0.0409): beats (boot z +2.60) |
| class_prior | direction/brier | 0.2506 vs 0.2501 (-0.0006): does not beat, noise (DM z -0.69) | 0.2507 vs 0.2501 (-0.0006): does not beat, noise (DM z -0.64) | 0.2509 vs 0.2503 (-0.0006): does not beat, noise (DM z -0.76) |
| class_prior | direction/ece_pos | 0.0542 vs 0.0397 (-0.0146): does not beat, significantly worse (boot z -5.20) | 0.0610 vs 0.0407 (-0.0203): does not beat, significantly worse (boot z -8.57) | 0.0624 vs 0.0461 (-0.0163): does not beat, significantly worse (boot z -9.71) |
| class_prior | direction/acc | 0.5000 vs 0.4614 (+0.0386): beats (DM z +3.41) | 0.4979 vs 0.4599 (+0.0379): beats (DM z +3.46) | 0.4838 vs 0.4567 (+0.0271): beats (DM z +2.89) |
| class_prior | direction/bal_acc | 0.5136 vs 0.5000 (+0.0136): beats, noise (boot z +1.44) | 0.5199 vs 0.5000 (+0.0199): beats, noise (boot z +1.92) | 0.5132 vs 0.5000 (+0.0132): beats, noise (boot z +1.42) |
| zero_delta | delta/rmse | 176.99 vs 176.99 (+0.00, +0.00%): does not beat | 215.16 vs 215.16 (+0.00, +0.00%): does not beat | 247.49 vs 247.49 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 126.96 vs 126.96 (+0.00, +0.00%): does not beat | 154.67 vs 154.67 (+0.00, +0.00%): does not beat | 178.61 vs 178.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 176.99 vs 177.03 (+0.04, +0.02%): beats, noise (DM z +1.94) | 215.16 vs 215.24 (+0.08, +0.04%): beats, noise (DM z +1.95) | 247.49 vs 247.61 (+0.12, +0.05%): beats, noise (DM z +1.96) |
| mean_delta | delta/mae | 126.96 vs 127.03 (+0.07, +0.05%): beats (DM z +3.76) | 154.67 vs 154.77 (+0.10, +0.06%): beats (DM z +2.98) | 178.61 vs 178.75 (+0.14, +0.08%): beats (DM z +2.74) |
| const_var | variance/crps | 92.33 vs 94.03 (+1.70, +1.81%): beats (DM z +9.71) | 113.08 vs 114.96 (+1.88, +1.64%): beats (DM z +6.53) | 130.78 vs 132.73 (+1.95, +1.47%): beats (DM z +4.55) |
| const_var | variance/nll | 6.5669 vs 6.6982 (+0.1313): beats (DM z +6.93) | 6.7955 vs 6.8900 (+0.0945): beats (DM z +3.32) | 6.9579 vs 7.0321 (+0.0742): beats (DM z +2.01) |
| const_var | variance/pit_ks | 0.0372 vs 0.0413 (+0.0041): beats, noise (boot z +0.65) | 0.0388 vs 0.0453 (+0.0065): beats, noise (boot z +1.05) | 0.0451 vs 0.0478 (+0.0026): beats, noise (boot z +0.35) |
| const_var | variance/corr_var_err2_spearman | 0.2808 vs 0.0000 (+0.2808): beats (boot z +12.42) | 0.2568 vs 0.0000 (+0.2568): beats (boot z +10.29) | 0.2286 vs 0.0000 (+0.2286): beats (boot z +8.22) |
| rv_gauss | variance/crps | 92.33 vs 92.18 (-0.15, -0.16%): does not beat, noise (DM z -0.76) | 113.08 vs 112.57 (-0.51, -0.45%): does not beat, noise (DM z -1.91) | 130.78 vs 130.13 (-0.65, -0.50%): does not beat, significantly worse (DM z -2.02) |
| rv_gauss | variance/nll | 6.5669 vs 6.5920 (+0.0251): beats, noise (DM z +1.40) | 6.7955 vs 6.7902 (-0.0053): does not beat, noise (DM z -0.36) | 6.9579 vs 6.9394 (-0.0185): does not beat, noise (DM z -1.25) |
| rv_gauss | variance/pit_ks | 0.0372 vs 0.0370 (-0.0003): does not beat, noise (boot z -0.12) | 0.0388 vs 0.0371 (-0.0017): does not beat, noise (boot z -0.69) | 0.0451 vs 0.0414 (-0.0037): does not beat, noise (boot z -0.90) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2808 vs 0.2781 (+0.0028): beats, noise (boot z +0.32) | 0.2568 vs 0.2749 (-0.0182): does not beat, noise (boot z -1.96) | 0.2286 vs 0.2564 (-0.0278): does not beat, significantly worse (boot z -2.48) |
| har | variance/crps | 92.33 vs 92.39 (+0.06, +0.06%): beats, noise (DM z +0.42) | 113.08 vs 113.10 (+0.02, +0.02%): beats, noise (DM z +0.08) | 130.78 vs 130.87 (+0.09, +0.07%): beats, noise (DM z +0.31) |
| har | variance/nll | 6.5669 vs 6.6347 (+0.0678): beats (DM z +2.68) | 6.7955 vs 6.8439 (+0.0484): beats (DM z +2.52) | 6.9579 vs 6.9945 (+0.0366): beats (DM z +2.07) |
| har | variance/pit_ks | 0.0372 vs 0.0510 (+0.0138): beats (boot z +2.14) | 0.0388 vs 0.0561 (+0.0173): beats (boot z +2.48) | 0.0451 vs 0.0615 (+0.0163): beats, noise (boot z +1.85) |
| har | variance/corr_var_err2_spearman | 0.2808 vs 0.2776 (+0.0032): beats, noise (boot z +0.36) | 0.2568 vs 0.2713 (-0.0145): does not beat, noise (boot z -1.29) | 0.2286 vs 0.2530 (-0.0244): does not beat, noise (boot z -1.81) |

## Backtest (costs included)

- n_trades: 773
- total_return: 0.0176
- sharpe_net: 1.4010
- sharpe_gross: 1.4010
- sortino: 1.9868
- max_drawdown: 0.0928
- hit_rate: 0.5783
- hit_rate_gross: 0.5783
- profit_factor: 1.0187
- avg_hold_bars: 10.9017
- exposure: 0.5674
- turnover: 1497.9949
- fees_paid: 0.0000
- traded_notional: 14978884.5832
- breakeven_cost_bps: 0.2353
- gross_edge_per_trade_bps: 0.2801
- costs_paid: 0.0000
- gross_pnl: 176.2060
- net_pnl: 176.2060

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 36.4629, indicator 1223.7697 (clip 20).
Clipped steps over the run: main 1.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 36.4629 / 55.5515 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3475.0000 / 3797.0000 / 3931.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.8499 / 2.1228 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3482.0000 / 3779.0000 / 3922.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.4647 / 3.9708 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3449.0000 / 3746.0000 / 3905.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5801 / 7.8631 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4138.0000 / 4428.0000 / 4676.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 12.9615 / 19.2783 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3531.0000 / 3785.0000 / 3987.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.8265 / 1223.7697 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3414.0000 / 3718.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.9909 / 50.3953 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3597.0000 / 3845.0000 / 4035.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.0790 / 59.5961 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3456.0000 / 3743.0000 / 3930.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 16.9760 / 18.5015 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3696.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.996 (corr skip/tower=-0.136), h1=0.814 (corr skip/tower=0.022), h2=0.766 (corr skip/tower=-0.062).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-31T21:57:00 .. 2026-06-11T05:27:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4175, long_above 0.5277, short_below 0.4867, median 0.5037. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.76% | +1.40 | +9.28% | 773 |
| buy and hold | -15.27% | -8.60 | +20.26% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -11.01% .. +13.15%) | +0.22% | +0.18 | | |

The random null enters at the strategy's rate (0.1203 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 60% of its seeds on net return, 57% on net Sharpe and 60% on gross return.
