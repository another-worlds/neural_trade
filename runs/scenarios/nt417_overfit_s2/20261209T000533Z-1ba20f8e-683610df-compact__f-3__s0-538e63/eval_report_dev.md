# Evaluation report - dev split - run `20261209T000533Z-1ba20f8e-683610df-compact__f-3__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 7706 | 8684 | 9418 |
| n_eff of the scored moves (n scored // bars ahead) | 770 | 578 | 470 |
| true up-rate | 0.5234 | 0.5281 | 0.5307 |
| calls up (predicted up-rate) | 0.2634 | 0.2623 | 0.3746 |
| accuracy | 0.5062 | 0.5055 | 0.4999 |
| balanced accuracy | 0.5173 | 0.5189 | 0.5076 |
| precision (up) | 0.5562 | 0.5641 | 0.5408 |
| recall / sensitivity (up) | 0.2799 | 0.2802 | 0.3818 |
| specificity (down) | 0.7547 | 0.7577 | 0.6335 |
| F1 (up) | 0.3724 | 0.3744 | 0.4476 |
| MCC | 0.0393 | 0.0430 | 0.0157 |
| AUC | 0.5094 | 0.5105 | 0.5048 |
| AUC unmasked (every bar that moved, no deadband) | 0.5161 | 0.5141 | 0.5072 |
| Brier | 0.2516 | 0.2521 | 0.2506 |
| ECE (positive class) | 0.0361 | 0.0411 | 0.0302 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0234 | 0.0281 | 0.0307 |
| TP / FP / TN / FN | 1129 / 901 / 2772 / 2904 | 1285 / 993 / 3105 / 3301 | 1908 / 1620 / 2800 / 3090 |
| Gaussian readout: calls up | 0.4262 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0227 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5060 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0236 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4262 | 0.5712 | 0.4748 |
| Gaussian readout of the raw heads: MCC | 0.0227 | 0.0026 | 0.0165 |
| Gaussian readout of the raw heads: AUC | 0.5060 | 0.5017 | 0.5010 |
| Gaussian readout of the raw heads: Brier | 0.2597 | 0.2614 | 0.2673 |
| Gaussian readout of the raw heads: ECE | 0.0698 | 0.0760 | 0.0950 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.62 | 160.32 | 185.74 |
| RMSE ($), raw heads | 136.66 | 167.15 | 197.60 |
| RMSE ($), zero prediction | 132.62 | 160.32 | 185.74 |
| MAE ($), served | 70.43 | 86.07 | 100.08 |
| MAE ($), raw heads | 73.11 | 90.43 | 107.20 |
| MAE ($), zero prediction | 70.44 | 86.07 | 100.08 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0618 | -0.0871 | -0.1318 |
| EV, served | -0.0001 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0623 | -0.0929 | -0.1390 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0024 | -0.0117 | -0.0152 |
| corr, Spearman, raw heads | -0.0026 | -0.0078 | -0.0054 |
| mean predicted ($), served | 0.01 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 0.20 | 6.78 | 7.49 |
| mean realised ($) | 8.76 | 13.14 | 17.48 |
| share predicted up, raw heads | 0.3598 | 0.5493 | 0.4547 |
| share realised up | 0.5057 | 0.5048 | 0.5097 |
| shrink beta (served = beta x raw, fit on cal) | 0.0252 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 53.01 | 64.92 | 75.14 |
| CRPSS vs constant variance | 0.1527 | 0.1493 | 0.1509 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1610 | 0.1609 | 0.1598 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1570 | 0.1533 | 0.1501 |
| NLL | 5.8293 | 6.0500 | 6.1894 |
| PIT KS | 0.0879 | 0.0980 | 0.0930 |
| var / err^2 Spearman | 0.5892 | 0.5788 | 0.5898 |
| coverage of the 90% interval | 0.8968 | 0.9028 | 0.9015 |
| width of the 90% interval ($) | 331.87 | 415.75 | 484.77 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0060 | [-0.0319, 0.0460] | NOISE |
| h1 | 0.0056 | [-0.0409, 0.0502] | NOISE |
| h2 | 0.0311 | [-0.0153, 0.0801] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.025 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6282 | n/a (beta = 0: served delta is 0) | 0.6122 |
| abs(d h1) <= abs(d h2) | 0.7731 | n/a (beta = 0: served delta is 0) | 0.5976 |
| full chain h0 <= h1 <= h2 | 0.4538 | n/a (beta = 0: served delta is 0) | 0.3343 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7376 | 0.6571 | 0.7246 | 0.5018 |
| expected if the two signs were independent | 0.5601 | 0.4747 | 0.5077 | 0.3111 |

- P(up) unanimity (all three horizons call the same side): 0.7575

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0393 vs 0.0415 (-0.0022): does not beat, noise (boot z -0.09) | 0.0430 vs 0.0396 (+0.0034): beats, noise (boot z +0.13) | 0.0157 vs 0.0503 (-0.0345): does not beat, noise (boot z -0.93) |
| logreg_lags | direction/auc | 0.5094 vs 0.5137 (-0.0043): does not beat, noise (boot z -0.37) | 0.5105 vs 0.5180 (-0.0074): does not beat, noise (boot z -0.50) | 0.5048 vs 0.5112 (-0.0064): does not beat, noise (boot z -0.30) |
| logreg_lags | direction/brier | 0.2516 vs 0.2521 (+0.0006): beats, noise (DM z +0.74) | 0.2521 vs 0.2524 (+0.0004): beats, noise (DM z +0.34) | 0.2506 vs 0.2532 (+0.0027): beats, noise (DM z +1.70) |
| logreg_lags | direction/ece_pos | 0.0361 vs 0.0499 (+0.0137): beats (boot z +3.42) | 0.0411 vs 0.0571 (+0.0161): beats (boot z +3.42) | 0.0302 vs 0.0621 (+0.0318): beats (boot z +3.48) |
| logreg_lags | direction/acc | 0.5062 vs 0.4922 (+0.0140): beats, noise (DM z +1.26) | 0.5055 vs 0.4870 (+0.0185): beats, noise (DM z +1.54) | 0.4999 vs 0.4868 (+0.0131): beats, noise (DM z +0.70) |
| logreg_lags | direction/bal_acc | 0.5173 vs 0.5116 (+0.0057): beats, noise (boot z +0.58) | 0.5189 vs 0.5107 (+0.0083): beats, noise (boot z +0.77) | 0.5076 vs 0.5131 (-0.0055): does not beat, noise (boot z -0.35) |
| contrarian | direction/mcc | 0.0393 vs 0.0547 (-0.0154): does not beat, noise (boot z -0.57) | 0.0430 vs 0.0285 (+0.0145): beats, noise (boot z +0.48) | 0.0157 vs 0.0694 (-0.0537): does not beat, noise (boot z -1.44) |
| contrarian | direction/auc | 0.5094 vs 0.5238 (-0.0144): does not beat, noise (boot z -0.85) | 0.5105 vs 0.5226 (-0.0121): does not beat, noise (boot z -0.55) | 0.5048 vs 0.5171 (-0.0123): does not beat, noise (boot z -0.46) |
| contrarian | direction/brier | 0.2516 vs 0.2510 (-0.0006): does not beat, noise (DM z -0.61) | 0.2521 vs 0.2514 (-0.0006): does not beat, noise (DM z -0.52) | 0.2506 vs 0.2517 (+0.0012): beats, noise (DM z +0.90) |
| contrarian | direction/ece_pos | 0.0361 vs 0.0445 (+0.0084): beats (boot z +2.16) | 0.0411 vs 0.0503 (+0.0092): beats (boot z +2.14) | 0.0302 vs 0.0543 (+0.0240): beats (boot z +2.86) |
| contrarian | direction/acc | 0.5062 vs 0.4874 (+0.0188): beats, noise (DM z +1.47) | 0.5055 vs 0.4781 (+0.0274): beats (DM z +1.98) | 0.4999 vs 0.4804 (+0.0195): beats, noise (DM z +0.99) |
| contrarian | direction/bal_acc | 0.5173 vs 0.5094 (+0.0079): beats, noise (boot z +0.76) | 0.5189 vs 0.5047 (+0.0143): beats, noise (boot z +1.24) | 0.5076 vs 0.5098 (-0.0022): does not beat, noise (boot z -0.14) |
| class_prior | direction/mcc | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.69) | 0.0430 vs 0.0000 (+0.0430): beats, noise (boot z +1.64) | 0.0157 vs 0.0000 (+0.0157): beats, noise (boot z +0.49) |
| class_prior | direction/auc | 0.5094 vs 0.5000 (+0.0094): beats, noise (boot z +0.59) | 0.5105 vs 0.5000 (+0.0105): beats, noise (boot z +0.60) | 0.5048 vs 0.5000 (+0.0048): beats, noise (boot z +0.24) |
| class_prior | direction/brier | 0.2516 vs 0.2513 (-0.0003): does not beat, noise (DM z -0.29) | 0.2521 vs 0.2515 (-0.0005): does not beat, noise (DM z -0.46) | 0.2506 vs 0.2518 (+0.0012): beats, noise (DM z +1.07) |
| class_prior | direction/ece_pos | 0.0361 vs 0.0427 (+0.0066): beats, noise (boot z +1.54) | 0.0411 vs 0.0482 (+0.0071): beats, noise (boot z +1.57) | 0.0302 vs 0.0523 (+0.0220): beats (boot z +2.51) |
| class_prior | direction/acc | 0.5062 vs 0.4766 (+0.0296): beats (DM z +2.31) | 0.5055 vs 0.4719 (+0.0336): beats (DM z +2.38) | 0.4999 vs 0.4693 (+0.0306): beats, noise (DM z +1.54) |
| class_prior | direction/bal_acc | 0.5173 vs 0.5000 (+0.0173): beats, noise (boot z +1.70) | 0.5189 vs 0.5000 (+0.0189): beats, noise (boot z +1.65) | 0.5076 vs 0.5000 (+0.0076): beats, noise (boot z +0.49) |
| zero_delta | delta/rmse | 132.62 vs 132.62 (-0.00, -0.00%): does not beat, noise (DM z -0.14) | 160.32 vs 160.32 (+0.00, +0.00%): does not beat | 185.74 vs 185.74 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 70.43 vs 70.44 (+0.00, +0.00%): beats, noise (DM z +0.17) | 86.07 vs 86.07 (+0.00, +0.00%): does not beat | 100.08 vs 100.08 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 132.62 vs 132.88 (+0.26, +0.19%): beats (DM z +2.96) | 160.32 vs 160.80 (+0.49, +0.30%): beats (DM z +3.29) | 185.74 vs 186.49 (+0.75, +0.40%): beats (DM z +3.23) |
| mean_delta | delta/mae | 70.43 vs 70.68 (+0.25, +0.35%): beats (DM z +3.57) | 86.07 vs 86.42 (+0.35, +0.41%): beats (DM z +2.89) | 100.08 vs 100.60 (+0.52, +0.52%): beats (DM z +2.76) |
| const_var | variance/crps | 53.01 vs 62.57 (+9.56, +15.27%): beats (DM z +28.07) | 64.92 vs 76.32 (+11.40, +14.93%): beats (DM z +23.30) | 75.14 vs 88.50 (+13.36, +15.09%): beats (DM z +20.99) |
| const_var | variance/nll | 5.8293 vs 6.3116 (+0.4822): beats (DM z +13.07) | 6.0500 vs 6.5037 (+0.4536): beats (DM z +11.83) | 6.1894 vs 6.6512 (+0.4618): beats (DM z +11.01) |
| const_var | variance/pit_ks | 0.0879 vs 0.1940 (+0.1061): beats (boot z +15.59) | 0.0980 vs 0.1981 (+0.1001): beats (boot z +14.83) | 0.0930 vs 0.2031 (+0.1101): beats (boot z +16.00) |
| const_var | variance/corr_var_err2_spearman | 0.5892 vs 0.0000 (+0.5892): beats (boot z +24.50) | 0.5788 vs 0.0000 (+0.5788): beats (boot z +23.43) | 0.5898 vs 0.0000 (+0.5898): beats (boot z +24.46) |
| rv_gauss | variance/crps | 53.01 vs 52.75 (-0.26, -0.50%): does not beat, noise (DM z -1.22) | 64.92 vs 64.62 (-0.30, -0.47%): does not beat, noise (DM z -0.80) | 75.14 vs 75.21 (+0.07, +0.10%): beats, noise (DM z +0.14) |
| rv_gauss | variance/nll | 5.8293 vs 562.1159 (+556.2866): beats, noise (DM z +1.02) | 6.0500 vs 1417.4171 (+1411.3671): beats, noise (DM z +1.02) | 6.1894 vs 563.1772 (+556.9878): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.0879 vs 0.0341 (-0.0538): does not beat, significantly worse (boot z -7.79) | 0.0980 vs 0.0351 (-0.0629): does not beat, significantly worse (boot z -7.49) | 0.0930 vs 0.0392 (-0.0538): does not beat, significantly worse (boot z -5.35) |
| rv_gauss | variance/corr_var_err2_spearman | 0.5892 vs 0.5974 (-0.0082): does not beat, noise (boot z -1.75) | 0.5788 vs 0.5836 (-0.0048): does not beat, noise (boot z -0.93) | 0.5898 vs 0.5916 (-0.0018): does not beat, noise (boot z -0.34) |
| har | variance/crps | 53.01 vs 52.50 (-0.51, -0.98%): does not beat, significantly worse (DM z -2.98) | 64.92 vs 64.04 (-0.89, -1.38%): does not beat, significantly worse (DM z -3.76) | 75.14 vs 74.36 (-0.78, -1.05%): does not beat, significantly worse (DM z -2.77) |
| har | variance/nll | 5.8293 vs 6.7119 (+0.8825): beats, noise (DM z +1.26) | 6.0500 vs 6.8866 (+0.8366): beats, noise (DM z +1.12) | 6.1894 vs 6.5496 (+0.3602): beats, noise (DM z +1.27) |
| har | variance/pit_ks | 0.0879 vs 0.0336 (-0.0543): does not beat, significantly worse (boot z -8.04) | 0.0980 vs 0.0334 (-0.0646): does not beat, significantly worse (boot z -8.10) | 0.0930 vs 0.0365 (-0.0565): does not beat, significantly worse (boot z -6.18) |
| har | variance/corr_var_err2_spearman | 0.5892 vs 0.6033 (-0.0141): does not beat, significantly worse (boot z -3.40) | 0.5788 vs 0.5876 (-0.0088): does not beat, significantly worse (boot z -2.00) | 0.5898 vs 0.5966 (-0.0068): does not beat, noise (boot z -1.41) |

## Backtest (costs included)

- n_trades: 686
- total_return: -0.0356
- sharpe_net: -3.4443
- sharpe_gross: -3.4443
- sortino: -4.7203
- max_drawdown: 0.0751
- hit_rate: 0.5569
- hit_rate_gross: 0.5569
- profit_factor: 0.9309
- avg_hold_bars: 9.5364
- exposure: 0.4406
- turnover: 1344.9073
- fees_paid: 0.0000
- traded_notional: 13450447.4339
- breakeven_cost_bps: -0.5290
- gross_edge_per_trade_bps: -0.5038
- costs_paid: 0.0000
- gross_pnl: -355.7564
- net_pnl: -355.7564

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 17.4391, indicator 42.8062 (clip 20).
Clipped steps over the run: main 0.0000, indicator 8.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.3311 / 1.3527 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3754.0000 / 3966.0000 / 4150.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7854 / 0.5655 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3704.0000 / 3953.0000 / 4090.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.9818 / 6.1713 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3730.0000 / 3961.0000 / 4105.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.4122 / 7.8907 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4493.0000 / 4780.0000 / 4958.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.1427 / 4.6406 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3671.0000 / 3942.0000 / 4112.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 6.9758 / 24.6479 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3718.0000 / 3945.0000 / 4099.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 6.9734 / 35.6645 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3847.0000 / 4129.0000 / 4248.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 15.2068 / 25.2907 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3651.0000 / 3964.0000 / 4080.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 12.3519 / 26.8991 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3725.0000 / 4010.0000 / 4119.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 12.1782 / 42.8062 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3715.0000 / 3986.0000 / 4147.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 17.4391 / 38.4309 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3671.0000 / 3927.0000 / 4063.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.507 (corr skip/tower=-0.164), h1=0.378 (corr skip/tower=-0.063), h2=0.174 (corr skip/tower=-0.359).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-12T02:34:00 .. 2026-08-22T10:04:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2483, long_above 0.5071, short_below 0.4756, median 0.4916. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.56% | -3.44 | +7.51% | 686 |
| buy and hold | +20.53% | +15.42 | +3.80% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.30% .. +8.62%) | +0.34% | +0.33 | | |

The random null enters at the strategy's rate (0.0826 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 19% of its seeds on net return, 22% on net Sharpe and 19% on gross return.
