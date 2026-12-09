# Evaluation report - dev split - run `20261209T024335Z-433c60eb-2b90a58f-probe__f-6__s12-dd1ef4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8359 | 9446 | 10156 |
| n_eff of the scored moves (n scored // bars ahead) | 835 | 629 | 507 |
| true up-rate | 0.5020 | 0.5047 | 0.5019 |
| calls up (predicted up-rate) | 0.5734 | 0.5365 | 0.3622 |
| accuracy | 0.5173 | 0.5167 | 0.5248 |
| balanced accuracy | 0.5170 | 0.5164 | 0.5253 |
| precision (up) | 0.5168 | 0.5199 | 0.5368 |
| recall / sensitivity (up) | 0.5903 | 0.5528 | 0.3875 |
| specificity (down) | 0.4437 | 0.4800 | 0.6632 |
| F1 (up) | 0.5511 | 0.5358 | 0.4501 |
| MCC | 0.0344 | 0.0329 | 0.0527 |
| AUC | 0.5317 | 0.5302 | 0.5350 |
| AUC unmasked (every bar that moved, no deadband) | 0.5277 | 0.5257 | 0.5240 |
| Brier | 0.2491 | 0.2492 | 0.2493 |
| ECE (positive class) | 0.0050 | 0.0038 | 0.0122 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0020 | 0.0047 | 0.0019 |
| TP / FP / TN / FN | 2477 / 2316 / 1847 / 1719 | 2635 / 2433 / 2246 / 2132 | 1975 / 1704 / 3355 / 3122 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.7850 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0505 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5304 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0216 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8203 | 0.7850 | 0.7238 |
| Gaussian readout of the raw heads: MCC | 0.0573 | 0.0505 | 0.0210 |
| Gaussian readout of the raw heads: AUC | 0.5438 | 0.5304 | 0.5069 |
| Gaussian readout of the raw heads: Brier | 0.2559 | 0.2519 | 0.2551 |
| Gaussian readout of the raw heads: ECE | 0.0721 | 0.0391 | 0.0581 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.72 | 122.50 | 139.07 |
| RMSE ($), raw heads | 103.21 | 123.54 | 140.60 |
| RMSE ($), zero prediction | 101.72 | 122.53 | 139.07 |
| MAE ($), served | 67.51 | 82.28 | 94.78 |
| MAE ($), raw heads | 68.91 | 83.18 | 96.63 |
| MAE ($), zero prediction | 67.51 | 82.31 | 94.78 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0005 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0294 | -0.0166 | -0.0222 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0005 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0082 | -0.0067 | -0.0141 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0610 | 0.0583 | 0.0603 |
| corr, Spearman, raw heads | 0.0590 | 0.0455 | 0.0135 |
| mean predicted ($), served | 0.00 | 0.32 | 0.00 |
| mean predicted ($), raw heads | 13.62 | 10.47 | 10.37 |
| mean realised ($) | -1.24 | -1.81 | -2.45 |
| share predicted up, raw heads | 0.8287 | 0.7785 | 0.7215 |
| share realised up | 0.5000 | 0.5000 | 0.5035 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0304 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.08 | 62.27 | 71.01 |
| CRPSS vs constant variance | 0.0965 | 0.0914 | 0.0949 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1122 | 0.1094 | 0.1058 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1052 | 0.1009 | 0.0954 |
| NLL | 5.9550 | 6.1661 | 6.2898 |
| PIT KS | 0.0754 | 0.0861 | 0.0696 |
| var / err^2 Spearman | 0.2451 | 0.2609 | 0.2393 |
| coverage of the 90% interval | 0.9050 | 0.9077 | 0.9084 |
| width of the 90% interval ($) | 322.27 | 396.17 | 456.06 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0366 | [-0.0052, 0.0787] | NOISE |
| h1 | 0.0481 | [0.0048, 0.0905] | WORKS |
| h2 | 0.0188 | [-0.0328, 0.0695] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.030 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3784 | n/a (beta = 0: served delta is 0) | 0.5950 |
| abs(d h1) <= abs(d h2) | 0.6721 | n/a (beta = 0: served delta is 0) | 0.5757 |
| full chain h0 <= h1 <= h2 | 0.2326 | n/a (beta = 0: served delta is 0) | 0.3045 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7110 | 0.7008 | 0.6020 | 0.4450 |
| expected if the two signs were independent | 0.5456 | 0.5116 | 0.4336 | 0.2825 |

- P(up) unanimity (all three horizons call the same side): 0.7583

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0344 vs 0.0484 (-0.0141): does not beat, noise (boot z -0.88) | 0.0329 vs 0.0425 (-0.0096): does not beat, noise (boot z -0.54) | 0.0527 vs 0.0441 (+0.0086): beats, noise (boot z +1.02) |
| logreg_lags | direction/auc | 0.5317 vs 0.5310 (+0.0007): beats, noise (boot z +0.70) | 0.5302 vs 0.5295 (+0.0006): beats, noise (boot z +0.42) | 0.5350 vs 0.5350 (-0.0000): does not beat, noise (boot z -0.03) |
| logreg_lags | direction/brier | 0.2491 vs 0.2490 (-0.0001): does not beat, noise (DM z -0.13) | 0.2492 vs 0.2495 (+0.0003): beats, noise (DM z +0.52) | 0.2493 vs 0.2495 (+0.0002): beats, noise (DM z +0.34) |
| logreg_lags | direction/ece_pos | 0.0050 vs 0.0060 (+0.0010): beats, noise (boot z +0.13) | 0.0038 vs 0.0136 (+0.0097): beats, noise (boot z +1.08) | 0.0122 vs 0.0125 (+0.0003): beats, noise (boot z +0.03) |
| logreg_lags | direction/acc | 0.5173 vs 0.5236 (-0.0063): does not beat, noise (DM z -0.74) | 0.5167 vs 0.5187 (-0.0020): does not beat, noise (DM z -0.19) | 0.5248 vs 0.5197 (+0.0051): beats, noise (DM z +1.19) |
| logreg_lags | direction/bal_acc | 0.5170 vs 0.5239 (-0.0069): does not beat, noise (boot z -0.87) | 0.5164 vs 0.5202 (-0.0038): does not beat, noise (boot z -0.44) | 0.5253 vs 0.5204 (+0.0049): beats, noise (boot z +1.24) |
| contrarian | direction/mcc | 0.0344 vs 0.0657 (-0.0313): does not beat, noise (boot z -1.18) | 0.0329 vs 0.0470 (-0.0141): does not beat, noise (boot z -0.53) | 0.0527 vs 0.0389 (+0.0138): beats, noise (boot z +0.61) |
| contrarian | direction/auc | 0.5317 vs 0.5476 (-0.0159): does not beat, noise (boot z -1.06) | 0.5302 vs 0.5366 (-0.0065): does not beat, noise (boot z -0.44) | 0.5350 vs 0.5322 (+0.0027): beats, noise (boot z +0.21) |
| contrarian | direction/brier | 0.2491 vs 0.2487 (-0.0004): does not beat, noise (DM z -0.81) | 0.2492 vs 0.2490 (-0.0002): does not beat, noise (DM z -0.30) | 0.2493 vs 0.2493 (-0.0000): does not beat, noise (DM z -0.07) |
| contrarian | direction/ece_pos | 0.0050 vs 0.0177 (+0.0127): beats, noise (boot z +1.39) | 0.0038 vs 0.0110 (+0.0072): beats, noise (boot z +0.90) | 0.0122 vs 0.0086 (-0.0037): does not beat, noise (boot z -0.42) |
| contrarian | direction/acc | 0.5173 vs 0.5306 (-0.0133): does not beat, noise (DM z -0.94) | 0.5167 vs 0.5202 (-0.0035): does not beat, noise (DM z -0.24) | 0.5248 vs 0.5176 (+0.0072): beats, noise (DM z +0.64) |
| contrarian | direction/bal_acc | 0.5170 vs 0.5312 (-0.0142): does not beat, noise (boot z -1.10) | 0.5164 vs 0.5219 (-0.0055): does not beat, noise (boot z -0.42) | 0.5253 vs 0.5183 (+0.0071): beats, noise (boot z +0.66) |
| class_prior | direction/mcc | 0.0344 vs 0.0000 (+0.0344): beats, noise (boot z +1.28) | 0.0329 vs 0.0000 (+0.0329): beats, noise (boot z +1.17) | 0.0527 vs 0.0000 (+0.0527): beats, noise (boot z +1.65) |
| class_prior | direction/auc | 0.5317 vs 0.5000 (+0.0317): beats (boot z +2.06) | 0.5302 vs 0.5000 (+0.0302): beats, noise (boot z +1.73) | 0.5350 vs 0.5000 (+0.0350): beats, noise (boot z +1.77) |
| class_prior | direction/brier | 0.2491 vs 0.2500 (+0.0009): beats (DM z +2.02) | 0.2492 vs 0.2501 (+0.0009): beats, noise (DM z +1.48) | 0.2493 vs 0.2501 (+0.0008): beats, noise (DM z +1.45) |
| class_prior | direction/ece_pos | 0.0050 vs 0.0068 (+0.0018): beats, noise (boot z +0.21) | 0.0038 vs 0.0114 (+0.0075): beats, noise (boot z +0.82) | 0.0122 vs 0.0086 (-0.0036): does not beat, noise (boot z -0.32) |
| class_prior | direction/acc | 0.5173 vs 0.4980 (+0.0193): beats, noise (DM z +0.96) | 0.5167 vs 0.4953 (+0.0214): beats, noise (DM z +1.00) | 0.5248 vs 0.4981 (+0.0267): beats, noise (DM z +1.41) |
| class_prior | direction/bal_acc | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.28) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +1.17) | 0.5253 vs 0.5000 (+0.0253): beats, noise (boot z +1.65) |
| zero_delta | delta/rmse | 101.72 vs 101.72 (+0.00, +0.00%): does not beat | 122.50 vs 122.53 (+0.03, +0.02%): beats, noise (DM z +1.04) | 139.07 vs 139.07 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 67.51 vs 67.51 (+0.00, +0.00%): does not beat | 82.28 vs 82.31 (+0.02, +0.03%): beats, noise (DM z +1.80) | 94.78 vs 94.78 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.72 vs 101.72 (-0.01, -0.01%): does not beat, noise (DM z -0.28) | 122.50 vs 122.51 (+0.01, +0.01%): beats, noise (DM z +0.23) | 139.07 vs 139.04 (-0.02, -0.02%): does not beat, noise (DM z -0.27) |
| mean_delta | delta/mae | 67.51 vs 67.52 (+0.01, +0.02%): beats, noise (DM z +0.45) | 82.28 vs 82.33 (+0.04, +0.05%): beats, noise (DM z +0.87) | 94.78 vs 94.83 (+0.05, +0.05%): beats, noise (DM z +0.75) |
| const_var | variance/crps | 51.08 vs 56.54 (+5.45, +9.65%): beats (DM z +23.04) | 62.27 vs 68.54 (+6.27, +9.14%): beats (DM z +20.61) | 71.01 vs 78.46 (+7.44, +9.49%): beats (DM z +15.43) |
| const_var | variance/nll | 5.9550 vs 6.1513 (+0.1963): beats (DM z +10.60) | 6.1661 vs 6.3423 (+0.1763): beats (DM z +9.25) | 6.2898 vs 6.4735 (+0.1838): beats (DM z +7.17) |
| const_var | variance/pit_ks | 0.0754 vs 0.1516 (+0.0762): beats (boot z +15.92) | 0.0861 vs 0.1520 (+0.0660): beats (boot z +14.76) | 0.0696 vs 0.1531 (+0.0835): beats (boot z +13.42) |
| const_var | variance/corr_var_err2_spearman | 0.2451 vs 0.0000 (+0.2451): beats (boot z +9.00) | 0.2609 vs 0.0000 (+0.2609): beats (boot z +9.28) | 0.2393 vs 0.0000 (+0.2393): beats (boot z +8.29) |
| rv_gauss | variance/crps | 51.08 vs 50.59 (-0.50, -0.98%): does not beat, significantly worse (DM z -3.43) | 62.27 vs 61.62 (-0.65, -1.05%): does not beat, significantly worse (DM z -2.72) | 71.01 vs 70.97 (-0.04, -0.06%): does not beat, noise (DM z -0.17) |
| rv_gauss | variance/nll | 5.9550 vs 6.0184 (+0.0634): beats (DM z +2.48) | 6.1661 vs 6.2261 (+0.0601): beats, noise (DM z +1.89) | 6.2898 vs 6.3732 (+0.0835): beats (DM z +2.51) |
| rv_gauss | variance/pit_ks | 0.0754 vs 0.0258 (-0.0496): does not beat, significantly worse (boot z -10.56) | 0.0861 vs 0.0234 (-0.0627): does not beat, significantly worse (boot z -9.96) | 0.0696 vs 0.0229 (-0.0467): does not beat, significantly worse (boot z -6.45) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2451 vs 0.2521 (-0.0070): does not beat, noise (boot z -0.77) | 0.2609 vs 0.2473 (+0.0136): beats, noise (boot z +1.30) | 0.2393 vs 0.2265 (+0.0128): beats, noise (boot z +1.00) |
| har | variance/crps | 51.08 vs 50.19 (-0.89, -1.77%): does not beat, significantly worse (DM z -7.98) | 62.27 vs 61.04 (-1.23, -2.02%): does not beat, significantly worse (DM z -7.07) | 71.01 vs 70.15 (-0.86, -1.23%): does not beat, significantly worse (DM z -4.51) |
| har | variance/nll | 5.9550 vs 5.9681 (+0.0131): beats, noise (DM z +0.67) | 6.1661 vs 6.1717 (+0.0057): beats, noise (DM z +0.22) | 6.2898 vs 6.3139 (+0.0241): beats, noise (DM z +0.86) |
| har | variance/pit_ks | 0.0754 vs 0.0310 (-0.0444): does not beat, significantly worse (boot z -12.04) | 0.0861 vs 0.0313 (-0.0548): does not beat, significantly worse (boot z -11.36) | 0.0696 vs 0.0287 (-0.0409): does not beat, significantly worse (boot z -6.85) |
| har | variance/corr_var_err2_spearman | 0.2451 vs 0.2757 (-0.0306): does not beat, significantly worse (boot z -3.05) | 0.2609 vs 0.2733 (-0.0124): does not beat, noise (boot z -1.23) | 0.2393 vs 0.2560 (-0.0168): does not beat, noise (boot z -1.26) |

## Backtest (costs included)

- n_trades: 293
- total_return: 0.0215
- sharpe_net: 3.4733
- sharpe_gross: 3.4733
- sortino: 4.8533
- max_drawdown: 0.0316
- hit_rate: 0.5563
- hit_rate_gross: 0.5563
- profit_factor: 1.0928
- avg_hold_bars: 13.2457
- exposure: 0.2614
- turnover: 597.3196
- fees_paid: 0.0000
- traded_notional: 5973019.1020
- breakeven_cost_bps: 0.7206
- gross_edge_per_trade_bps: 0.7516
- costs_paid: 0.0000
- gross_pnl: 215.2129
- net_pnl: 215.2129

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 73.8248, indicator 61.2118 (clip 20).
Clipped steps over the run: main 17.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 73.8248 / 10.8806 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3644.0000 / 3947.0000 / 4108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.3098 / 6.8692 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3612.0000 / 3855.0000 / 4073.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0305 / 10.3462 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3613.0000 / 3865.0000 / 4122.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 11.7293 / 31.8057 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 4425.0000 / 4647.0000 / 4900.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 30.8956 / 56.7093 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3651.0000 / 3928.0000 / 4065.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 40.4130 / 40.7731 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 3647.0000 / 3902.0000 / 4086.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.3238 / 33.3705 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3751.0000 / 4059.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 27.2019 / 61.2118 | 11.0000 / 6.0000 | 25.6% / 14.0% | 0.0000 | 3639.0000 / 3893.0000 / 4085.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.899 (corr skip/tower=0.653), h1=0.902 (corr skip/tower=0.528), h2=0.925 (corr skip/tower=0.545).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -6 (TimeSeriesSplit fold 5, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-05-16T10:41:00 .. 2026-05-26T18:11:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4463, long_above 0.5195, short_below 0.4816, median 0.4993. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.15% | +3.47 | +3.16% | 293 |
| buy and hold | -2.45% | -2.59 | +5.39% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.97% .. +5.18%) | +0.16% | +0.28 | | |

The random null enters at the strategy's rate (0.0267 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 76% of its seeds on net return, 70% on net Sharpe and 76% on gross return.
