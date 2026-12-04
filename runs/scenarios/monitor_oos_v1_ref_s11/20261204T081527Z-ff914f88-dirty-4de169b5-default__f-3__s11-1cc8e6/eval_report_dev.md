# Evaluation report - dev split - run `20261204T081527Z-ff914f88-dirty-4de169b5-default__f-3__s11-1cc8e6`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4878 | 5272 | 5577 |
| n_eff of the scored moves (n scored // bars ahead) | 487 | 351 | 278 |
| true up-rate | 0.5049 | 0.5038 | 0.4944 |
| calls up (predicted up-rate) | 0.2241 | 0.1925 | 0.2856 |
| accuracy | 0.5166 | 0.5222 | 0.5202 |
| balanced accuracy | 0.5193 | 0.5245 | 0.5178 |
| precision (up) | 0.5480 | 0.5675 | 0.5254 |
| recall / sensitivity (up) | 0.2432 | 0.2169 | 0.3036 |
| specificity (down) | 0.7954 | 0.8322 | 0.7319 |
| F1 (up) | 0.3369 | 0.3138 | 0.3848 |
| MCC | 0.0463 | 0.0622 | 0.0393 |
| AUC | 0.5307 | 0.5375 | 0.5194 |
| AUC unmasked (every bar that moved, no deadband) | 0.5175 | 0.5228 | 0.5135 |
| Brier | 0.2499 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0155 | 0.0222 | 0.0202 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0049 | 0.0038 | 0.0056 |
| TP / FP / TN / FN | 599 / 494 / 1921 / 1864 | 576 / 439 / 2177 / 2080 | 837 / 756 / 2064 / 1920 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1628 | 0.2274 | 0.0515 |
| Gaussian readout of the raw heads: MCC | 0.0034 | -0.0743 | -0.0290 |
| Gaussian readout of the raw heads: AUC | 0.4975 | 0.4678 | 0.4875 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2559 | 0.2611 |
| Gaussian readout of the raw heads: ECE | 0.0313 | 0.0741 | 0.0825 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 211.40 | 250.20 | 285.89 |
| RMSE ($), raw heads | 211.36 | 252.35 | 291.75 |
| RMSE ($), zero prediction | 211.40 | 250.20 | 285.89 |
| MAE ($), served | 137.51 | 168.19 | 195.53 |
| MAE ($), raw heads | 138.14 | 171.12 | 203.33 |
| MAE ($), zero prediction | 137.51 | 168.19 | 195.53 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | 0.0004 | -0.0173 | -0.0414 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | 0.0016 | -0.0145 | -0.0192 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0410 | -0.0582 | -0.0475 |
| corr, Spearman, raw heads | 0.0058 | -0.0529 | -0.0308 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -10.02 | -17.37 | -47.91 |
| mean realised ($) | -2.28 | -3.60 | -4.94 |
| share predicted up, raw heads | 0.1538 | 0.2055 | 0.0467 |
| share realised up | 0.4974 | 0.5057 | 0.4977 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 103.97 | 126.62 | 146.78 |
| CRPSS vs constant variance | 0.0348 | 0.0307 | 0.0298 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0457 | 0.0385 | 0.0340 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0463 | 0.0409 | 0.0371 |
| NLL | 6.6837 | 6.8726 | 7.0155 |
| PIT KS | 0.0825 | 0.0853 | 0.0843 |
| var / err^2 Spearman | 0.3026 | 0.3005 | 0.3019 |
| coverage of the 90% interval | 0.8802 | 0.8702 | 0.8523 |
| width of the 90% interval ($) | 584.96 | 687.16 | 767.06 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0053 | [-0.0571, 0.0660] | NOISE |
| h1 | 0.0016 | [-0.0567, 0.0777] | NOISE |
| h2 | 0.0093 | [-0.0496, 0.0796] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7284 | n/a (beta = 0: served delta is 0) | 0.5949 |
| abs(d h1) <= abs(d h2) | 0.9327 | n/a (beta = 0: served delta is 0) | 0.5760 |
| full chain h0 <= h1 <= h2 | 0.6750 | n/a (beta = 0: served delta is 0) | 0.3062 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7326 | 0.7644 | 0.7482 | 0.5138 |
| expected if the two signs were independent | 0.7111 | 0.6918 | 0.7097 | 0.4669 |

- P(up) unanimity (all three horizons call the same side): 0.7980

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0463 vs 0.0474 (-0.0011): does not beat, noise (boot z -0.09) | 0.0622 vs 0.0487 (+0.0135): beats, noise (boot z +1.14) | 0.0393 vs 0.0397 (-0.0004): does not beat, noise (boot z -0.02) |
| logreg_lags | direction/auc | 0.5307 vs 0.5348 (-0.0041): does not beat, noise (boot z -1.04) | 0.5375 vs 0.5440 (-0.0065): does not beat, noise (boot z -1.22) | 0.5194 vs 0.5205 (-0.0011): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/brier | 0.2499 vs 0.2494 (-0.0005): does not beat, noise (DM z -0.39) | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -0.54) | 0.2500 vs 0.2494 (-0.0006): does not beat, noise (DM z -0.36) |
| logreg_lags | direction/ece_pos | 0.0155 vs 0.0274 (+0.0119): beats, noise (boot z +0.60) | 0.0222 vs 0.0284 (+0.0062): beats, noise (boot z +0.26) | 0.0202 vs 0.0161 (-0.0041): does not beat, noise (boot z -0.19) |
| logreg_lags | direction/acc | 0.5166 vs 0.5150 (+0.0016): beats, noise (DM z +0.32) | 0.5222 vs 0.5152 (+0.0070): beats, noise (DM z +1.41) | 0.5202 vs 0.5184 (+0.0018): beats, noise (DM z +0.15) |
| logreg_lags | direction/bal_acc | 0.5193 vs 0.5181 (+0.0012): beats, noise (boot z +0.24) | 0.5245 vs 0.5178 (+0.0068): beats, noise (boot z +1.48) | 0.5178 vs 0.5145 (+0.0032): beats, noise (boot z +0.32) |
| contrarian | direction/mcc | 0.0463 vs 0.0300 (+0.0163): beats, noise (boot z +0.68) | 0.0622 vs 0.0049 (+0.0573): beats, noise (boot z +1.49) | 0.0393 vs 0.0525 (-0.0132): does not beat, noise (boot z -0.29) |
| contrarian | direction/auc | 0.5307 vs 0.5185 (+0.0122): beats, noise (boot z +0.74) | 0.5375 vs 0.5053 (+0.0323): beats, noise (boot z +1.19) | 0.5194 vs 0.4832 (+0.0363): beats, noise (boot z +1.01) |
| contrarian | direction/brier | 0.2499 vs 0.2498 (-0.0001): does not beat, noise (DM z -0.08) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.02) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.03) |
| contrarian | direction/ece_pos | 0.0155 vs 0.0216 (+0.0062): beats, noise (boot z +0.35) | 0.0222 vs 0.0193 (-0.0028): does not beat, noise (boot z -0.13) | 0.0202 vs 0.0079 (-0.0122): does not beat, noise (boot z -0.75) |
| contrarian | direction/acc | 0.5166 vs 0.5088 (+0.0078): beats, noise (DM z +0.80) | 0.5222 vs 0.4983 (+0.0239): beats, noise (DM z +1.68) | 0.5202 vs 0.5083 (+0.0118): beats, noise (DM z +0.53) |
| contrarian | direction/bal_acc | 0.5193 vs 0.5118 (+0.0075): beats, noise (boot z +0.76) | 0.5245 vs 0.5014 (+0.0231): beats, noise (boot z +1.71) | 0.5178 vs 0.5027 (+0.0150): beats, noise (boot z +0.86) |
| class_prior | direction/mcc | 0.0463 vs 0.0000 (+0.0463): beats, noise (boot z +1.53) | 0.0622 vs 0.0000 (+0.0622): beats, noise (boot z +1.83) | 0.0393 vs 0.0000 (+0.0393): beats, noise (boot z +1.02) |
| class_prior | direction/auc | 0.5307 vs 0.5000 (+0.0307): beats, noise (boot z +1.53) | 0.5375 vs 0.5000 (+0.0375): beats, noise (boot z +1.60) | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +0.78) |
| class_prior | direction/brier | 0.2499 vs 0.2504 (+0.0005): beats, noise (DM z +0.89) | 0.2500 vs 0.2504 (+0.0004): beats, noise (DM z +0.52) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.05) |
| class_prior | direction/ece_pos | 0.0155 vs 0.0217 (+0.0063): beats, noise (boot z +0.34) | 0.0222 vs 0.0193 (-0.0029): does not beat, noise (boot z -0.13) | 0.0202 vs 0.0080 (-0.0122): does not beat, noise (boot z -0.71) |
| class_prior | direction/acc | 0.5166 vs 0.4951 (+0.0215): beats, noise (DM z +1.51) | 0.5222 vs 0.4962 (+0.0260): beats, noise (DM z +1.64) | 0.5202 vs 0.5056 (+0.0145): beats, noise (DM z +0.65) |
| class_prior | direction/bal_acc | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.54) | 0.5245 vs 0.5000 (+0.0245): beats, noise (boot z +1.84) | 0.5178 vs 0.5000 (+0.0178): beats, noise (boot z +1.03) |
| zero_delta | delta/rmse | 211.40 vs 211.40 (+0.00, +0.00%): does not beat | 250.20 vs 250.20 (+0.00, +0.00%): does not beat | 285.89 vs 285.89 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 137.51 vs 137.51 (+0.00, +0.00%): does not beat | 168.19 vs 168.19 (+0.00, +0.00%): does not beat | 195.53 vs 195.53 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 211.40 vs 211.39 (-0.01, -0.01%): does not beat, noise (DM z -0.16) | 250.20 vs 250.18 (-0.03, -0.01%): does not beat, noise (DM z -0.19) | 285.89 vs 285.84 (-0.04, -0.01%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/mae | 137.51 vs 137.52 (+0.01, +0.01%): beats, noise (DM z +0.15) | 168.19 vs 168.27 (+0.07, +0.04%): beats, noise (DM z +0.60) | 195.53 vs 195.56 (+0.03, +0.02%): beats, noise (DM z +0.17) |
| const_var | variance/crps | 103.97 vs 107.72 (+3.75, +3.48%): beats (DM z +8.11) | 126.62 vs 130.63 (+4.00, +3.07%): beats (DM z +7.52) | 146.78 vs 151.29 (+4.51, +2.98%): beats (DM z +6.19) |
| const_var | variance/nll | 6.6837 vs 6.7814 (+0.0977): beats (DM z +3.62) | 6.8726 vs 6.9539 (+0.0814): beats (DM z +3.84) | 7.0155 vs 7.0883 (+0.0729): beats (DM z +3.31) |
| const_var | variance/pit_ks | 0.0825 vs 0.1058 (+0.0232): beats (boot z +4.02) | 0.0853 vs 0.1039 (+0.0186): beats (boot z +2.77) | 0.0843 vs 0.1039 (+0.0196): beats (boot z +3.14) |
| const_var | variance/corr_var_err2_spearman | 0.3026 vs 0.0000 (+0.3026): beats (boot z +8.83) | 0.3005 vs 0.0000 (+0.3005): beats (boot z +7.69) | 0.3019 vs 0.0000 (+0.3019): beats (boot z +7.57) |
| rv_gauss | variance/crps | 103.97 vs 102.73 (-1.24, -1.20%): does not beat, significantly worse (DM z -2.20) | 126.62 vs 125.29 (-1.34, -1.07%): does not beat, noise (DM z -1.54) | 146.78 vs 145.67 (-1.11, -0.76%): does not beat, noise (DM z -0.95) |
| rv_gauss | variance/nll | 6.6837 vs 6.8683 (+0.1847): beats, noise (DM z +1.52) | 6.8726 vs 7.1051 (+0.2325): beats, noise (DM z +1.52) | 7.0155 vs 7.2845 (+0.2691): beats, noise (DM z +1.65) |
| rv_gauss | variance/pit_ks | 0.0825 vs 0.0284 (-0.0541): does not beat, significantly worse (boot z -5.13) | 0.0853 vs 0.0354 (-0.0499): does not beat, significantly worse (boot z -3.37) | 0.0843 vs 0.0404 (-0.0440): does not beat, significantly worse (boot z -2.55) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3026 vs 0.2842 (+0.0183): beats, noise (boot z +1.18) | 0.3005 vs 0.2770 (+0.0235): beats, noise (boot z +1.35) | 0.3019 vs 0.2747 (+0.0272): beats, noise (boot z +1.35) |
| har | variance/crps | 103.97 vs 102.80 (-1.17, -1.14%): does not beat, significantly worse (DM z -2.28) | 126.62 vs 125.59 (-1.03, -0.82%): does not beat, noise (DM z -1.23) | 146.78 vs 146.14 (-0.64, -0.44%): does not beat, noise (DM z -0.52) |
| har | variance/nll | 6.6837 vs 6.8742 (+0.1905): beats (DM z +2.11) | 6.8726 vs 7.0982 (+0.2256): beats (DM z +2.13) | 7.0155 vs 7.2725 (+0.2570): beats (DM z +2.21) |
| har | variance/pit_ks | 0.0825 vs 0.0282 (-0.0543): does not beat, significantly worse (boot z -5.18) | 0.0853 vs 0.0339 (-0.0514): does not beat, significantly worse (boot z -3.46) | 0.0843 vs 0.0396 (-0.0447): does not beat, significantly worse (boot z -2.48) |
| har | variance/corr_var_err2_spearman | 0.3026 vs 0.2562 (+0.0464): beats (boot z +2.55) | 0.3005 vs 0.2480 (+0.0526): beats (boot z +2.43) | 0.3019 vs 0.2547 (+0.0471): beats, noise (boot z +1.72) |

## Backtest (costs included)

- n_trades: 317
- total_return: 0.0443
- sharpe_net: 9.4415
- sharpe_gross: 9.4415
- sortino: 13.3280
- max_drawdown: 0.0346
- hit_rate: 0.6120
- hit_rate_gross: 0.6120
- profit_factor: 1.1819
- avg_hold_bars: 11.7634
- exposure: 0.5153
- turnover: 649.0624
- fees_paid: 0.0000
- traded_notional: 6490791.5749
- breakeven_cost_bps: 1.3641
- gross_edge_per_trade_bps: 1.3929
- costs_paid: 0.0000
- gross_pnl: 442.7085
- net_pnl: 442.7085

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 112.3710, indicator 590.5480 (clip 20).
Clipped steps over the run: main 3.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 20.4953 / 15.9020 | 1.0000 / 0.0000 | 1.6% / 0.0% | 0.0000 | 1346.0000 / 1419.0000 / 1463.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4715 / 3.0812 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1311.0000 / 1374.0000 / 1456.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0823 / 13.5720 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1298.0000 / 1377.0000 / 1442.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5440 / 10.8621 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1325.0000 / 1404.0000 / 1473.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 112.3710 / 590.5480 | 1.0000 / 2.0000 | 1.6% / 3.2% | 0.0000 | 1358.0000 / 1425.0000 / 1453.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.6639 / 7.5546 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1303.0000 / 1349.0000 / 1449.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 10.9470 / 14.2338 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1302.0000 / 1360.0000 / 1446.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 36.4821 / 48.0064 | 1.0000 / 2.0000 | 1.6% / 3.2% | 0.0000 | 1336.0000 / 1370.0000 / 1416.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.007 (corr skip/tower=-0.300), h1=1.016 (corr skip/tower=-0.278), h2=1.022 (corr skip/tower=-0.301).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 3, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-26T05:22:00+00:00 .. 2025-10-31T05:57:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4565, long_above 0.4998, short_below 0.4977, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.43% | +9.44 | +3.46% | 317 |
| buy and hold | -1.43% | -2.19 | +8.45% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.04% .. +4.94%) | -0.65% | -1.47 | | |

The random null enters at the strategy's rate (0.0904 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 94% of its seeds on net return, 92% on net Sharpe and 94% on gross return.
