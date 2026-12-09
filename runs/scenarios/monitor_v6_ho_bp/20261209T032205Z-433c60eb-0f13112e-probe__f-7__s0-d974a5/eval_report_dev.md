# Evaluation report - dev split - run `20261209T032205Z-433c60eb-0f13112e-probe__f-7__s0-d974a5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9069 | 10113 | 10763 |
| n_eff of the scored moves (n scored // bars ahead) | 906 | 674 | 538 |
| true up-rate | 0.5144 | 0.5153 | 0.5136 |
| calls up (predicted up-rate) | 0.2956 | 0.2994 | 0.2670 |
| accuracy | 0.5206 | 0.5203 | 0.5183 |
| balanced accuracy | 0.5265 | 0.5265 | 0.5247 |
| precision (up) | 0.5591 | 0.5594 | 0.5598 |
| recall / sensitivity (up) | 0.3213 | 0.3251 | 0.2911 |
| specificity (down) | 0.7316 | 0.7279 | 0.7584 |
| F1 (up) | 0.4081 | 0.4112 | 0.3830 |
| MCC | 0.0580 | 0.0578 | 0.0558 |
| AUC | 0.5431 | 0.5398 | 0.5427 |
| AUC unmasked (every bar that moved, no deadband) | 0.5363 | 0.5347 | 0.5345 |
| Brier | 0.2492 | 0.2492 | 0.2492 |
| ECE (positive class) | 0.0203 | 0.0213 | 0.0208 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0144 | 0.0153 | 0.0136 |
| TP / FP / TN / FN | 1499 / 1182 / 3222 / 3166 | 1694 / 1334 / 3568 / 3517 | 1609 / 1265 / 3970 / 3919 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7692 | 0.8221 | 0.7807 |
| Gaussian readout of the raw heads: MCC | 0.0291 | 0.0248 | 0.0679 |
| Gaussian readout of the raw heads: AUC | 0.5178 | 0.5310 | 0.5406 |
| Gaussian readout of the raw heads: Brier | 0.2515 | 0.2512 | 0.2501 |
| Gaussian readout of the raw heads: ECE | 0.0346 | 0.0434 | 0.0365 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 115.76 | 142.07 | 162.99 |
| RMSE ($), raw heads | 116.18 | 142.74 | 164.11 |
| RMSE ($), zero prediction | 115.76 | 142.07 | 162.99 |
| MAE ($), served | 77.81 | 96.49 | 111.55 |
| MAE ($), raw heads | 78.58 | 97.78 | 113.29 |
| MAE ($), zero prediction | 77.81 | 96.49 | 111.55 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0072 | -0.0094 | -0.0138 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0017 | 0.0019 | -0.0026 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0477 | 0.0711 | 0.0734 |
| corr, Spearman, raw heads | 0.0348 | 0.0537 | 0.0666 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 9.08 | 15.86 | 18.36 |
| mean realised ($) | 0.47 | 0.73 | 1.03 |
| share predicted up, raw heads | 0.7916 | 0.8370 | 0.7922 |
| share realised up | 0.5131 | 0.5086 | 0.5132 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 58.77 | 72.83 | 84.98 |
| CRPSS vs constant variance | 0.0932 | 0.0871 | 0.0742 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1118 | 0.1063 | 0.1026 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1048 | 0.0985 | 0.0944 |
| NLL | 6.0995 | 6.3066 | 6.4731 |
| PIT KS | 0.0806 | 0.0856 | 0.0973 |
| var / err^2 Spearman | 0.3028 | 0.2920 | 0.2795 |
| coverage of the 90% interval | 0.8929 | 0.8898 | 0.8882 |
| width of the 90% interval ($) | 345.90 | 428.21 | 494.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0509 | [0.0060, 0.0907] | WORKS |
| h1 | 0.0481 | [-0.0034, 0.0931] | NOISE |
| h2 | 0.0556 | [0.0079, 0.1010] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8416 | n/a (beta = 0: served delta is 0) | 0.6004 |
| abs(d h1) <= abs(d h2) | 0.6515 | n/a (beta = 0: served delta is 0) | 0.5755 |
| full chain h0 <= h1 <= h2 | 0.5342 | n/a (beta = 0: served delta is 0) | 0.3114 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3444 | 0.3469 | 0.3912 | 0.2648 |
| expected if the two signs were independent | 0.3591 | 0.3450 | 0.3492 | 0.2532 |

- P(up) unanimity (all three horizons call the same side): 0.9282

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0580 vs 0.0594 (-0.0014): does not beat, noise (boot z -0.28) | 0.0578 vs 0.0448 (+0.0130): beats, noise (boot z +1.67) | 0.0558 vs 0.0618 (-0.0060): does not beat, noise (boot z -0.54) |
| logreg_lags | direction/auc | 0.5431 vs 0.5461 (-0.0030): does not beat, noise (boot z -0.85) | 0.5398 vs 0.5450 (-0.0052): does not beat, noise (boot z -1.31) | 0.5427 vs 0.5451 (-0.0023): does not beat, noise (boot z -0.53) |
| logreg_lags | direction/brier | 0.2492 vs 0.2491 (-0.0001): does not beat, noise (DM z -0.81) | 0.2492 vs 0.2492 (-0.0000): does not beat, noise (DM z -0.17) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.23) |
| logreg_lags | direction/ece_pos | 0.0203 vs 0.0228 (+0.0024): beats, noise (boot z +1.00) | 0.0213 vs 0.0262 (+0.0050): beats, noise (boot z +0.87) | 0.0208 vs 0.0289 (+0.0081): beats, noise (boot z +1.35) |
| logreg_lags | direction/acc | 0.5206 vs 0.5197 (+0.0009): beats, noise (DM z +0.36) | 0.5203 vs 0.5114 (+0.0089): beats (DM z +2.12) | 0.5183 vs 0.5163 (+0.0020): beats, noise (DM z +0.39) |
| logreg_lags | direction/bal_acc | 0.5265 vs 0.5264 (+0.0001): beats, noise (boot z +0.05) | 0.5265 vs 0.5193 (+0.0072): beats, noise (boot z +1.93) | 0.5247 vs 0.5246 (+0.0001): beats, noise (boot z +0.03) |
| contrarian | direction/mcc | 0.0580 vs 0.0375 (+0.0205): beats, noise (boot z +0.77) | 0.0578 vs 0.0684 (-0.0106): does not beat, noise (boot z -0.36) | 0.0558 vs 0.0936 (-0.0377): does not beat, noise (boot z -1.25) |
| contrarian | direction/auc | 0.5431 vs 0.5291 (+0.0140): beats, noise (boot z +1.03) | 0.5398 vs 0.5498 (-0.0100): does not beat, noise (boot z -0.65) | 0.5427 vs 0.5602 (-0.0175): does not beat, noise (boot z -1.08) |
| contrarian | direction/brier | 0.2492 vs 0.2495 (+0.0004): beats, noise (DM z +0.79) | 0.2492 vs 0.2490 (-0.0002): does not beat, noise (DM z -0.37) | 0.2492 vs 0.2488 (-0.0004): does not beat, noise (DM z -0.90) |
| contrarian | direction/ece_pos | 0.0203 vs 0.0117 (-0.0086): does not beat, noise (boot z -1.37) | 0.0213 vs 0.0238 (+0.0025): beats, noise (boot z +0.24) | 0.0208 vs 0.0359 (+0.0151): beats, noise (boot z +1.05) |
| contrarian | direction/acc | 0.5206 vs 0.5212 (-0.0007): does not beat, noise (DM z -0.04) | 0.5203 vs 0.5360 (-0.0157): does not beat, noise (DM z -0.99) | 0.5183 vs 0.5468 (-0.0284): does not beat, noise (DM z -1.83) |
| contrarian | direction/bal_acc | 0.5265 vs 0.5184 (+0.0081): beats, noise (boot z +0.65) | 0.5265 vs 0.5338 (-0.0074): does not beat, noise (boot z -0.53) | 0.5247 vs 0.5468 (-0.0221): does not beat, noise (boot z -1.57) |
| class_prior | direction/mcc | 0.0580 vs 0.0000 (+0.0580): beats (boot z +2.27) | 0.0578 vs 0.0000 (+0.0578): beats (boot z +2.10) | 0.0558 vs 0.0000 (+0.0558): beats (boot z +2.02) |
| class_prior | direction/auc | 0.5431 vs 0.5000 (+0.0431): beats (boot z +2.77) | 0.5398 vs 0.5000 (+0.0398): beats (boot z +2.36) | 0.5427 vs 0.5000 (+0.0427): beats (boot z +2.42) |
| class_prior | direction/brier | 0.2492 vs 0.2499 (+0.0008): beats, noise (DM z +1.41) | 0.2492 vs 0.2499 (+0.0007): beats, noise (DM z +1.21) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +1.38) |
| class_prior | direction/ece_pos | 0.0203 vs 0.0117 (-0.0087): does not beat, noise (boot z -1.81) | 0.0213 vs 0.0127 (-0.0086): does not beat, noise (boot z -1.53) | 0.0208 vs 0.0133 (-0.0075): does not beat, noise (boot z -1.30) |
| class_prior | direction/acc | 0.5206 vs 0.5144 (+0.0062): beats, noise (DM z +0.28) | 0.5203 vs 0.5153 (+0.0050): beats, noise (DM z +0.20) | 0.5183 vs 0.5136 (+0.0047): beats, noise (DM z +0.17) |
| class_prior | direction/bal_acc | 0.5265 vs 0.5000 (+0.0265): beats (boot z +2.29) | 0.5265 vs 0.5000 (+0.0265): beats (boot z +2.11) | 0.5247 vs 0.5000 (+0.0247): beats (boot z +2.03) |
| zero_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): does not beat | 142.07 vs 142.07 (+0.00, +0.00%): does not beat | 162.99 vs 162.99 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): does not beat | 96.49 vs 96.49 (+0.00, +0.00%): does not beat | 111.55 vs 111.55 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 115.76 vs 115.76 (+0.00, +0.00%): beats, noise (DM z +0.18) | 142.07 vs 142.07 (+0.00, +0.00%): beats, noise (DM z +0.20) | 162.99 vs 162.99 (+0.00, +0.00%): beats, noise (DM z +0.21) |
| mean_delta | delta/mae | 77.81 vs 77.81 (+0.00, +0.00%): beats, noise (DM z +1.42) | 96.49 vs 96.49 (+0.00, +0.00%): beats, noise (DM z +0.81) | 111.55 vs 111.56 (+0.00, +0.00%): beats, noise (DM z +1.07) |
| const_var | variance/crps | 58.77 vs 64.81 (+6.04, +9.32%): beats (DM z +23.66) | 72.83 vs 79.77 (+6.95, +8.71%): beats (DM z +18.48) | 84.98 vs 91.79 (+6.81, +7.42%): beats (DM z +16.53) |
| const_var | variance/nll | 6.0995 vs 6.2818 (+0.1823): beats (DM z +11.57) | 6.3066 vs 6.4835 (+0.1768): beats (DM z +10.58) | 6.4731 vs 6.6214 (+0.1482): beats (DM z +10.49) |
| const_var | variance/pit_ks | 0.0806 vs 0.1504 (+0.0698): beats (boot z +20.91) | 0.0856 vs 0.1487 (+0.0631): beats (boot z +18.88) | 0.0973 vs 0.1489 (+0.0515): beats (boot z +18.16) |
| const_var | variance/corr_var_err2_spearman | 0.3028 vs 0.0000 (+0.3028): beats (boot z +12.28) | 0.2920 vs 0.0000 (+0.2920): beats (boot z +10.47) | 0.2795 vs 0.0000 (+0.2795): beats (boot z +9.34) |
| rv_gauss | variance/crps | 58.77 vs 58.02 (-0.75, -1.29%): does not beat, significantly worse (DM z -4.50) | 72.83 vs 71.92 (-0.91, -1.26%): does not beat, significantly worse (DM z -3.58) | 84.98 vs 83.12 (-1.85, -2.23%): does not beat, significantly worse (DM z -4.62) |
| rv_gauss | variance/nll | 6.0995 vs 6.1997 (+0.1003): beats (DM z +2.34) | 6.3066 vs 6.4177 (+0.1111): beats (DM z +2.10) | 6.4731 vs 6.5705 (+0.0973): beats, noise (DM z +1.57) |
| rv_gauss | variance/pit_ks | 0.0806 vs 0.0245 (-0.0561): does not beat, significantly worse (boot z -9.17) | 0.0856 vs 0.0262 (-0.0594): does not beat, significantly worse (boot z -7.89) | 0.0973 vs 0.0264 (-0.0709): does not beat, significantly worse (boot z -7.89) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3028 vs 0.2990 (+0.0038): beats, noise (boot z +0.47) | 0.2920 vs 0.2875 (+0.0046): beats, noise (boot z +0.49) | 0.2795 vs 0.2808 (-0.0013): does not beat, noise (boot z -0.12) |
| har | variance/crps | 58.77 vs 57.57 (-1.21, -2.10%): does not beat, significantly worse (DM z -8.26) | 72.83 vs 71.29 (-1.53, -2.15%): does not beat, significantly worse (DM z -6.87) | 84.98 vs 82.37 (-2.61, -3.16%): does not beat, significantly worse (DM z -7.42) |
| har | variance/nll | 6.0995 vs 6.1226 (+0.0231): beats, noise (DM z +0.89) | 6.3066 vs 6.3306 (+0.0240): beats, noise (DM z +0.79) | 6.4731 vs 6.4808 (+0.0077): beats, noise (DM z +0.20) |
| har | variance/pit_ks | 0.0806 vs 0.0268 (-0.0538): does not beat, significantly worse (boot z -10.97) | 0.0856 vs 0.0256 (-0.0600): does not beat, significantly worse (boot z -12.27) | 0.0973 vs 0.0265 (-0.0708): does not beat, significantly worse (boot z -11.54) |
| har | variance/corr_var_err2_spearman | 0.3028 vs 0.3225 (-0.0197): does not beat, significantly worse (boot z -2.60) | 0.2920 vs 0.3146 (-0.0225): does not beat, significantly worse (boot z -2.32) | 0.2795 vs 0.3076 (-0.0281): does not beat, significantly worse (boot z -2.58) |

## Backtest (costs included)

- n_trades: 386
- total_return: 0.0523
- sharpe_net: 7.5866
- sharpe_gross: 7.5866
- sortino: 10.6249
- max_drawdown: 0.0228
- hit_rate: 0.5674
- hit_rate_gross: 0.5674
- profit_factor: 1.2047
- avg_hold_bars: 13.0984
- exposure: 0.3404
- turnover: 792.0725
- fees_paid: 0.0000
- traded_notional: 7920438.4905
- breakeven_cost_bps: 1.3210
- gross_edge_per_trade_bps: 1.3409
- costs_paid: 0.0000
- gross_pnl: 523.1521
- net_pnl: 523.1521

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.5109, indicator 90.9947 (clip 20).
Clipped steps over the run: main 9.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.5109 / 10.7232 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3871.0000 / 4122.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.1664 / 5.6324 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3865.0000 / 4174.0000 / 4283.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 4.9334 / 14.9632 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3881.0000 / 4114.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 16.2454 / 19.7897 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4680.0000 / 4993.0000 / 5108.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.8618 / 54.4338 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3880.0000 / 4130.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 22.1513 / 23.9457 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3898.0000 / 4108.0000 / 4254.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 21.1119 / 90.9947 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 3997.0000 / 4275.0000 / 4417.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.3172 / 89.2781 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3888.0000 / 4166.0000 / 4259.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.965 (corr skip/tower=0.497), h1=0.931 (corr skip/tower=0.642), h2=0.885 (corr skip/tower=0.507).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-20T15:53:00 .. 2026-04-30T23:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.544, long_above 0.5154, short_below 0.4742, median 0.4905. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.23% | +7.59 | +2.28% | 386 |
| buy and hold | +0.99% | +1.18 | +5.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.14% .. +5.24%) | -0.60% | -1.02 | | |

The random null enters at the strategy's rate (0.0394 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 95% of its seeds on net return, 92% on net Sharpe and 95% on gross return.
