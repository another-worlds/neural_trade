# Evaluation report - dev split - run `20261204T092902Z-717fb7bb-dirty-d6aabd29-default__f-3__s12-7fde53`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4878 | 5272 | 5577 |
| n_eff of the scored moves (n scored // bars ahead) | 487 | 351 | 278 |
| true up-rate | 0.5049 | 0.5038 | 0.4944 |
| calls up (predicted up-rate) | 0.2005 | 0.1897 | 0.1870 |
| accuracy | 0.5164 | 0.5258 | 0.5195 |
| balanced accuracy | 0.5193 | 0.5282 | 0.5159 |
| precision (up) | 0.5532 | 0.5780 | 0.5369 |
| recall / sensitivity (up) | 0.2197 | 0.2176 | 0.2031 |
| specificity (down) | 0.8190 | 0.8387 | 0.8287 |
| F1 (up) | 0.3144 | 0.3162 | 0.2947 |
| MCC | 0.0483 | 0.0718 | 0.0408 |
| AUC | 0.5297 | 0.5336 | 0.5143 |
| AUC unmasked (every bar that moved, no deadband) | 0.5171 | 0.5196 | 0.5092 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0125 | 0.0258 | 0.0194 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0049 | 0.0038 | 0.0056 |
| TP / FP / TN / FN | 541 / 437 / 1978 / 1922 | 578 / 422 / 2194 / 2078 | 560 / 483 / 2337 / 2197 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2394 | 0.1847 | 0.0726 |
| Gaussian readout of the raw heads: MCC | -0.0122 | 0.0629 | -0.0528 |
| Gaussian readout of the raw heads: AUC | 0.4894 | 0.5453 | 0.4913 |
| Gaussian readout of the raw heads: Brier | 0.2531 | 0.2498 | 0.2538 |
| Gaussian readout of the raw heads: ECE | 0.0434 | 0.0297 | 0.0542 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 211.40 | 250.20 | 285.89 |
| RMSE ($), raw heads | 212.55 | 250.10 | 288.32 |
| RMSE ($), zero prediction | 211.40 | 250.20 | 285.89 |
| MAE ($), served | 137.51 | 168.19 | 195.53 |
| MAE ($), raw heads | 138.62 | 168.53 | 199.26 |
| MAE ($), zero prediction | 137.51 | 168.19 | 195.53 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0109 | 0.0009 | -0.0171 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0107 | 0.0026 | -0.0088 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0156 | 0.0546 | -0.0100 |
| corr, Spearman, raw heads | 0.0030 | 0.0720 | -0.0072 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -6.21 | -14.65 | -31.46 |
| mean realised ($) | -2.28 | -3.60 | -4.94 |
| share predicted up, raw heads | 0.2029 | 0.1772 | 0.0724 |
| share realised up | 0.4974 | 0.5057 | 0.4977 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 104.18 | 127.42 | 150.53 |
| CRPSS vs constant variance | 0.0329 | 0.0246 | 0.0050 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0457 | 0.0385 | 0.0340 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0463 | 0.0409 | 0.0371 |
| NLL | 6.7007 | 6.8877 | 7.0574 |
| PIT KS | 0.0853 | 0.0936 | 0.1103 |
| var / err^2 Spearman | 0.3049 | 0.2923 | 0.2736 |
| coverage of the 90% interval | 0.8802 | 0.8702 | 0.8523 |
| width of the 90% interval ($) | 584.96 | 687.16 | 767.06 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0092 | [-0.0594, 0.0617] | NOISE |
| h1 | -0.0239 | [-0.0790, 0.0465] | NOISE |
| h2 | -0.0147 | [-0.0793, 0.0682] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5358 | n/a (beta = 0: served delta is 0) | 0.5949 |
| abs(d h1) <= abs(d h2) | 0.8051 | n/a (beta = 0: served delta is 0) | 0.5760 |
| full chain h0 <= h1 <= h2 | 0.4027 | n/a (beta = 0: served delta is 0) | 0.3062 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7414 | 0.8226 | 0.8440 | 0.5833 |
| expected if the two signs were independent | 0.6937 | 0.7124 | 0.7807 | 0.4802 |

- P(up) unanimity (all three horizons call the same side): 0.8369

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0483 vs 0.0474 (+0.0009): beats, noise (boot z +0.10) | 0.0718 vs 0.0487 (+0.0231): beats, noise (boot z +1.26) | 0.0408 vs 0.0397 (+0.0011): beats, noise (boot z +0.07) |
| logreg_lags | direction/auc | 0.5297 vs 0.5348 (-0.0051): does not beat, noise (boot z -1.40) | 0.5336 vs 0.5440 (-0.0104): does not beat, noise (boot z -1.44) | 0.5143 vs 0.5205 (-0.0063): does not beat, noise (boot z -0.91) |
| logreg_lags | direction/brier | 0.2498 vs 0.2494 (-0.0004): does not beat, noise (DM z -0.30) | 0.2500 vs 0.2491 (-0.0009): does not beat, noise (DM z -0.54) | 0.2500 vs 0.2494 (-0.0006): does not beat, noise (DM z -0.36) |
| logreg_lags | direction/ece_pos | 0.0125 vs 0.0274 (+0.0149): beats, noise (boot z +0.80) | 0.0258 vs 0.0284 (+0.0026): beats, noise (boot z +0.10) | 0.0194 vs 0.0161 (-0.0034): does not beat, noise (boot z -0.15) |
| logreg_lags | direction/acc | 0.5164 vs 0.5150 (+0.0014): beats, noise (DM z +0.35) | 0.5258 vs 0.5152 (+0.0106): beats, noise (DM z +1.56) | 0.5195 vs 0.5184 (+0.0011): beats, noise (DM z +0.18) |
| logreg_lags | direction/bal_acc | 0.5193 vs 0.5181 (+0.0012): beats, noise (boot z +0.32) | 0.5282 vs 0.5178 (+0.0104): beats, noise (boot z +1.53) | 0.5159 vs 0.5145 (+0.0014): beats, noise (boot z +0.24) |
| contrarian | direction/mcc | 0.0483 vs 0.0300 (+0.0183): beats, noise (boot z +0.79) | 0.0718 vs 0.0049 (+0.0669): beats, noise (boot z +1.78) | 0.0408 vs 0.0525 (-0.0117): does not beat, noise (boot z -0.27) |
| contrarian | direction/auc | 0.5297 vs 0.5185 (+0.0112): beats, noise (boot z +0.71) | 0.5336 vs 0.5053 (+0.0284): beats, noise (boot z +1.09) | 0.5143 vs 0.4832 (+0.0311): beats, noise (boot z +0.90) |
| contrarian | direction/brier | 0.2498 vs 0.2498 (+0.0001): beats, noise (DM z +0.10) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.02) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.03) |
| contrarian | direction/ece_pos | 0.0125 vs 0.0216 (+0.0091): beats, noise (boot z +0.56) | 0.0258 vs 0.0193 (-0.0064): does not beat, noise (boot z -0.28) | 0.0194 vs 0.0079 (-0.0115): does not beat, noise (boot z -0.71) |
| contrarian | direction/acc | 0.5164 vs 0.5088 (+0.0076): beats, noise (DM z +0.83) | 0.5258 vs 0.4983 (+0.0275): beats (DM z +2.00) | 0.5195 vs 0.5083 (+0.0111): beats, noise (DM z +0.65) |
| contrarian | direction/bal_acc | 0.5193 vs 0.5118 (+0.0075): beats, noise (boot z +0.81) | 0.5282 vs 0.5014 (+0.0268): beats (boot z +2.09) | 0.5159 vs 0.5027 (+0.0132): beats, noise (boot z +0.93) |
| class_prior | direction/mcc | 0.0483 vs 0.0000 (+0.0483): beats, noise (boot z +1.65) | 0.0718 vs 0.0000 (+0.0718): beats (boot z +2.27) | 0.0408 vs 0.0000 (+0.0408): beats, noise (boot z +1.12) |
| class_prior | direction/auc | 0.5297 vs 0.5000 (+0.0297): beats, noise (boot z +1.48) | 0.5336 vs 0.5000 (+0.0336): beats, noise (boot z +1.48) | 0.5143 vs 0.5000 (+0.0143): beats, noise (boot z +0.57) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0007): beats, noise (DM z +1.28) | 0.2500 vs 0.2504 (+0.0004): beats, noise (DM z +0.52) | 0.2500 vs 0.2500 (+0.0000): beats, noise (DM z +0.05) |
| class_prior | direction/ece_pos | 0.0125 vs 0.0217 (+0.0092): beats, noise (boot z +0.54) | 0.0258 vs 0.0193 (-0.0065): does not beat, noise (boot z -0.28) | 0.0194 vs 0.0080 (-0.0114): does not beat, noise (boot z -0.67) |
| class_prior | direction/acc | 0.5164 vs 0.4951 (+0.0213): beats, noise (DM z +1.60) | 0.5258 vs 0.4962 (+0.0296): beats, noise (DM z +1.96) | 0.5195 vs 0.5056 (+0.0138): beats, noise (DM z +0.82) |
| class_prior | direction/bal_acc | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.66) | 0.5282 vs 0.5000 (+0.0282): beats (boot z +2.30) | 0.5159 vs 0.5000 (+0.0159): beats, noise (boot z +1.13) |
| zero_delta | delta/rmse | 211.40 vs 211.40 (+0.00, +0.00%): does not beat | 250.20 vs 250.20 (+0.00, +0.00%): does not beat | 285.89 vs 285.89 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 137.51 vs 137.51 (+0.00, +0.00%): does not beat | 168.19 vs 168.19 (+0.00, +0.00%): does not beat | 195.53 vs 195.53 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 211.40 vs 211.39 (-0.01, -0.01%): does not beat, noise (DM z -0.16) | 250.20 vs 250.18 (-0.03, -0.01%): does not beat, noise (DM z -0.19) | 285.89 vs 285.84 (-0.04, -0.01%): does not beat, noise (DM z -0.19) |
| mean_delta | delta/mae | 137.51 vs 137.52 (+0.01, +0.01%): beats, noise (DM z +0.15) | 168.19 vs 168.27 (+0.07, +0.04%): beats, noise (DM z +0.60) | 195.53 vs 195.56 (+0.03, +0.02%): beats, noise (DM z +0.17) |
| const_var | variance/crps | 104.18 vs 107.72 (+3.54, +3.29%): beats (DM z +10.66) | 127.42 vs 130.63 (+3.21, +2.46%): beats (DM z +6.62) | 150.53 vs 151.29 (+0.76, +0.50%): beats, noise (DM z +0.92) |
| const_var | variance/nll | 6.7007 vs 6.7814 (+0.0807): beats (DM z +4.11) | 6.8877 vs 6.9539 (+0.0662): beats (DM z +3.72) | 7.0574 vs 7.0883 (+0.0309): beats, noise (DM z +1.61) |
| const_var | variance/pit_ks | 0.0853 vs 0.1058 (+0.0205): beats (boot z +4.76) | 0.0936 vs 0.1039 (+0.0103): beats, noise (boot z +1.55) | 0.1103 vs 0.1039 (-0.0064): does not beat, noise (boot z -0.91) |
| const_var | variance/corr_var_err2_spearman | 0.3049 vs 0.0000 (+0.3049): beats (boot z +8.78) | 0.2923 vs 0.0000 (+0.2923): beats (boot z +7.55) | 0.2736 vs 0.0000 (+0.2736): beats (boot z +6.73) |
| rv_gauss | variance/crps | 104.18 vs 102.73 (-1.45, -1.41%): does not beat, significantly worse (DM z -2.49) | 127.42 vs 125.29 (-2.13, -1.70%): does not beat, significantly worse (DM z -2.38) | 150.53 vs 145.67 (-4.86, -3.34%): does not beat, significantly worse (DM z -3.40) |
| rv_gauss | variance/nll | 6.7007 vs 6.8683 (+0.1676): beats, noise (DM z +1.35) | 6.8877 vs 7.1051 (+0.2174): beats, noise (DM z +1.40) | 7.0574 vs 7.2845 (+0.2272): beats, noise (DM z +1.34) |
| rv_gauss | variance/pit_ks | 0.0853 vs 0.0284 (-0.0569): does not beat, significantly worse (boot z -4.99) | 0.0936 vs 0.0354 (-0.0582): does not beat, significantly worse (boot z -3.87) | 0.1103 vs 0.0404 (-0.0699): does not beat, significantly worse (boot z -4.13) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3049 vs 0.2842 (+0.0207): beats, noise (boot z +1.59) | 0.2923 vs 0.2770 (+0.0152): beats, noise (boot z +0.93) | 0.2736 vs 0.2747 (-0.0011): does not beat, noise (boot z -0.06) |
| har | variance/crps | 104.18 vs 102.80 (-1.38, -1.34%): does not beat, significantly worse (DM z -2.82) | 127.42 vs 125.59 (-1.83, -1.45%): does not beat, significantly worse (DM z -2.10) | 150.53 vs 146.14 (-4.39, -3.00%): does not beat, significantly worse (DM z -2.87) |
| har | variance/nll | 6.7007 vs 6.8742 (+0.1735): beats, noise (DM z +1.91) | 6.8877 vs 7.0982 (+0.2105): beats, noise (DM z +1.93) | 7.0574 vs 7.2725 (+0.2151): beats, noise (DM z +1.70) |
| har | variance/pit_ks | 0.0853 vs 0.0282 (-0.0570): does not beat, significantly worse (boot z -5.01) | 0.0936 vs 0.0339 (-0.0597): does not beat, significantly worse (boot z -3.96) | 0.1103 vs 0.0396 (-0.0707): does not beat, significantly worse (boot z -3.99) |
| har | variance/corr_var_err2_spearman | 0.3049 vs 0.2562 (+0.0487): beats (boot z +3.05) | 0.2923 vs 0.2480 (+0.0443): beats (boot z +2.02) | 0.2736 vs 0.2547 (+0.0188): beats, noise (boot z +0.64) |

## Backtest (costs included)

- n_trades: 328
- total_return: 0.0295
- sharpe_net: 6.2903
- sharpe_gross: 6.2903
- sortino: 8.8116
- max_drawdown: 0.0463
- hit_rate: 0.6037
- hit_rate_gross: 0.6037
- profit_factor: 1.1154
- avg_hold_bars: 11.6829
- exposure: 0.5296
- turnover: 668.4452
- fees_paid: 0.0000
- traded_notional: 6684615.8904
- breakeven_cost_bps: 0.8826
- gross_edge_per_trade_bps: 0.9124
- costs_paid: 0.0000
- gross_pnl: 294.9984
- net_pnl: 294.9984

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 84.3971, indicator 354.6171 (clip 20).
Clipped steps over the run: main 2.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 84.3971 / 56.4259 | 2.0000 / 3.0000 | 3.2% / 4.8% | 0.0000 | 1335.0000 / 1391.0000 / 1432.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.4030 / 2.1817 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1299.0000 / 1413.0000 / 1468.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5218 / 7.9665 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1306.0000 / 1372.0000 / 1415.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.9543 / 17.3664 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1328.0000 / 1427.0000 / 1498.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.3368 / 23.6835 | 0.0000 / 1.0000 | 0.0% / 1.6% | 0.0000 | 1332.0000 / 1425.0000 / 1466.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 9.9993 / 13.7712 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1323.0000 / 1373.0000 / 1455.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.9797 / 13.0651 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1315.0000 / 1367.0000 / 1462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.7603 / 354.6171 | 0.0000 / 2.0000 | 0.0% / 3.2% | 0.0000 | 1319.0000 / 1379.0000 / 1445.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.006 (corr skip/tower=-0.164), h1=1.001 (corr skip/tower=-0.208), h2=1.018 (corr skip/tower=-0.279).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 3, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-26T05:22:00+00:00 .. 2025-10-31T05:57:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5736, long_above 0.4990, short_below 0.4925, median 0.4948. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.95% | +6.29 | +4.63% | 328 |
| buy and hold | -1.43% | -2.19 | +8.45% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.29% .. +4.84%) | -0.71% | -1.59 | | |

The random null enters at the strategy's rate (0.0964 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 85% of its seeds on net return, 84% on net Sharpe and 85% on gross return.
