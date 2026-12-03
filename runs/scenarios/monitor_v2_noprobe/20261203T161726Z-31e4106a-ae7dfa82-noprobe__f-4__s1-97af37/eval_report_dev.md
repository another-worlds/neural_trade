# Evaluation report - dev split - run `20261203T161726Z-31e4106a-ae7dfa82-noprobe__f-4__s1-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9661 | 10585 | 11185 |
| n_eff of the scored moves (n scored // bars ahead) | 966 | 705 | 559 |
| true up-rate | 0.5153 | 0.5130 | 0.5123 |
| calls up (predicted up-rate) | 0.6823 | 0.7027 | 0.6713 |
| accuracy | 0.5263 | 0.5246 | 0.5288 |
| balanced accuracy | 0.5208 | 0.5194 | 0.5246 |
| precision (up) | 0.5305 | 0.5268 | 0.5306 |
| recall / sensitivity (up) | 0.7025 | 0.7215 | 0.6953 |
| specificity (down) | 0.3391 | 0.3172 | 0.3540 |
| F1 (up) | 0.6045 | 0.6090 | 0.6019 |
| MCC | 0.0446 | 0.0423 | 0.0524 |
| AUC | 0.5432 | 0.5365 | 0.5400 |
| AUC unmasked (every bar that moved, no deadband) | 0.5289 | 0.5315 | 0.5323 |
| Brier | 0.2494 | 0.2494 | 0.2493 |
| ECE (positive class) | 0.0189 | 0.0141 | 0.0181 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0153 | 0.0130 | 0.0123 |
| TP / FP / TN / FN | 3497 / 3095 / 1588 / 1481 | 3918 / 3520 / 1635 / 1512 | 3984 / 3524 / 1931 / 1746 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5511 | 0.5687 | 0.5936 |
| Gaussian readout of the raw heads: MCC | 0.0324 | 0.0362 | 0.0214 |
| Gaussian readout of the raw heads: AUC | 0.5327 | 0.5262 | 0.5256 |
| Gaussian readout of the raw heads: Brier | 0.2495 | 0.2530 | 0.2542 |
| Gaussian readout of the raw heads: ECE | 0.0286 | 0.0404 | 0.0607 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 99.89 | 121.41 | 139.61 |
| RMSE ($), raw heads | 100.43 | 123.57 | 143.09 |
| RMSE ($), zero prediction | 99.89 | 121.41 | 139.61 |
| MAE ($), served | 69.09 | 84.32 | 97.56 |
| MAE ($), raw heads | 69.59 | 85.80 | 99.97 |
| MAE ($), zero prediction | 69.09 | 84.32 | 97.56 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0108 | -0.0359 | -0.0504 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0115 | -0.0368 | -0.0520 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0307 | -0.0080 | -0.0030 |
| corr, Spearman, raw heads | 0.0308 | 0.0280 | 0.0243 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 1.83 | 1.92 | 4.37 |
| mean realised ($) | 2.81 | 4.21 | 5.58 |
| share predicted up, raw heads | 0.5565 | 0.5818 | 0.6167 |
| share realised up | 0.5072 | 0.5078 | 0.5115 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.02 | 61.82 | 71.63 |
| CRPSS vs constant variance | 0.0338 | 0.0359 | 0.0310 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0457 | 0.0432 | 0.0418 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0408 | 0.0384 | 0.0373 |
| NLL | 5.9436 | 6.1360 | 6.2821 |
| PIT KS | 0.0651 | 0.0601 | 0.0685 |
| var / err^2 Spearman | 0.3256 | 0.3313 | 0.3325 |
| coverage of the 90% interval | 0.9106 | 0.9110 | 0.9135 |
| width of the 90% interval ($) | 312.56 | 389.87 | 453.39 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0439 | [0.0100, 0.0801] | WORKS |
| h1 | 0.0322 | [-0.0059, 0.0725] | NOISE |
| h2 | 0.0302 | [-0.0113, 0.0685] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7323 | n/a (beta = 0: served delta is 0) | 0.5939 |
| abs(d h1) <= abs(d h2) | 0.7913 | n/a (beta = 0: served delta is 0) | 0.5769 |
| full chain h0 <= h1 <= h2 | 0.5767 | n/a (beta = 0: served delta is 0) | 0.3065 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6371 | 0.6814 | 0.7373 | 0.5303 |
| expected if the two signs were independent | 0.5241 | 0.5376 | 0.5455 | 0.3816 |

- P(up) unanimity (all three horizons call the same side): 0.8989

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0446 vs 0.0700 (-0.0254): does not beat, significantly worse (boot z -2.07) | 0.0423 vs 0.0515 (-0.0092): does not beat, noise (boot z -0.84) | 0.0524 vs 0.0546 (-0.0021): does not beat, noise (boot z -0.17) |
| logreg_lags | direction/auc | 0.5432 vs 0.5389 (+0.0043): beats, noise (boot z +0.93) | 0.5365 vs 0.5280 (+0.0085): beats, noise (boot z +1.95) | 0.5400 vs 0.5276 (+0.0123): beats, noise (boot z +1.91) |
| logreg_lags | direction/brier | 0.2494 vs 0.2489 (-0.0005): does not beat, noise (DM z -0.80) | 0.2494 vs 0.2497 (+0.0004): beats, noise (DM z +0.55) | 0.2493 vs 0.2497 (+0.0004): beats, noise (DM z +0.56) |
| logreg_lags | direction/ece_pos | 0.0189 vs 0.0138 (-0.0051): does not beat, noise (boot z -0.88) | 0.0141 vs 0.0075 (-0.0066): does not beat, noise (boot z -0.84) | 0.0181 vs 0.0078 (-0.0103): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/acc | 0.5263 vs 0.5375 (-0.0112): does not beat, noise (DM z -1.90) | 0.5246 vs 0.5282 (-0.0036): does not beat, noise (DM z -0.64) | 0.5288 vs 0.5294 (-0.0005): does not beat, noise (DM z -0.09) |
| logreg_lags | direction/bal_acc | 0.5208 vs 0.5342 (-0.0134): does not beat, significantly worse (boot z -2.26) | 0.5194 vs 0.5249 (-0.0056): does not beat, noise (boot z -1.07) | 0.5246 vs 0.5266 (-0.0019): does not beat, noise (boot z -0.31) |
| contrarian | direction/mcc | 0.0446 vs 0.0568 (-0.0122): does not beat, noise (boot z -0.62) | 0.0423 vs 0.0464 (-0.0041): does not beat, noise (boot z -0.21) | 0.0524 vs 0.0526 (-0.0002): does not beat, noise (boot z -0.01) |
| contrarian | direction/auc | 0.5432 vs 0.5367 (+0.0065): beats, noise (boot z +0.65) | 0.5365 vs 0.5220 (+0.0144): beats, noise (boot z +1.49) | 0.5400 vs 0.5292 (+0.0108): beats, noise (boot z +1.14) |
| contrarian | direction/brier | 0.2494 vs 0.2490 (-0.0003): does not beat, noise (DM z -0.71) | 0.2494 vs 0.2500 (+0.0007): beats, noise (DM z +1.23) | 0.2493 vs 0.2495 (+0.0003): beats, noise (DM z +0.40) |
| contrarian | direction/ece_pos | 0.0189 vs 0.0128 (-0.0061): does not beat, noise (boot z -0.80) | 0.0141 vs 0.0077 (-0.0065): does not beat, noise (boot z -0.87) | 0.0181 vs 0.0071 (-0.0110): does not beat, noise (boot z -1.20) |
| contrarian | direction/acc | 0.5263 vs 0.5315 (-0.0052): does not beat, noise (DM z -0.60) | 0.5246 vs 0.5261 (-0.0015): does not beat, noise (DM z -0.17) | 0.5288 vs 0.5286 (+0.0003): beats, noise (DM z +0.03) |
| contrarian | direction/bal_acc | 0.5208 vs 0.5273 (-0.0065): does not beat, noise (boot z -0.71) | 0.5194 vs 0.5220 (-0.0026): does not beat, noise (boot z -0.30) | 0.5246 vs 0.5255 (-0.0008): does not beat, noise (boot z -0.11) |
| class_prior | direction/mcc | 0.0446 vs 0.0000 (+0.0446): beats, noise (boot z +1.86) | 0.0423 vs 0.0000 (+0.0423): beats, noise (boot z +1.53) | 0.0524 vs 0.0000 (+0.0524): beats, noise (boot z +1.72) |
| class_prior | direction/auc | 0.5432 vs 0.5000 (+0.0432): beats (boot z +2.86) | 0.5365 vs 0.5000 (+0.0365): beats (boot z +2.10) | 0.5400 vs 0.5000 (+0.0400): beats (boot z +2.15) |
| class_prior | direction/brier | 0.2494 vs 0.2498 (+0.0005): beats, noise (DM z +1.78) | 0.2494 vs 0.2498 (+0.0005): beats, noise (DM z +1.31) | 0.2493 vs 0.2499 (+0.0006): beats, noise (DM z +1.44) |
| class_prior | direction/ece_pos | 0.0189 vs 0.0072 (-0.0117): does not beat, noise (boot z -1.23) | 0.0141 vs 0.0033 (-0.0108): does not beat, noise (boot z -1.11) | 0.0181 vs 0.0033 (-0.0148): does not beat, noise (boot z -1.25) |
| class_prior | direction/acc | 0.5263 vs 0.5153 (+0.0111): beats, noise (DM z +0.83) | 0.5246 vs 0.5130 (+0.0116): beats, noise (DM z +0.77) | 0.5288 vs 0.5123 (+0.0165): beats, noise (DM z +0.94) |
| class_prior | direction/bal_acc | 0.5208 vs 0.5000 (+0.0208): beats, noise (boot z +1.88) | 0.5194 vs 0.5000 (+0.0194): beats, noise (boot z +1.55) | 0.5246 vs 0.5000 (+0.0246): beats, noise (boot z +1.73) |
| zero_delta | delta/rmse | 99.89 vs 99.89 (+0.00, +0.00%): does not beat | 121.41 vs 121.41 (+0.00, +0.00%): does not beat | 139.61 vs 139.61 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.09 vs 69.09 (+0.00, +0.00%): does not beat | 84.32 vs 84.32 (+0.00, +0.00%): does not beat | 97.56 vs 97.56 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 99.89 vs 99.88 (-0.01, -0.01%): does not beat, noise (DM z -1.12) | 121.41 vs 121.39 (-0.02, -0.02%): does not beat, noise (DM z -1.12) | 139.61 vs 139.58 (-0.03, -0.02%): does not beat, noise (DM z -1.11) |
| mean_delta | delta/mae | 69.09 vs 69.09 (-0.00, -0.01%): does not beat, noise (DM z -0.60) | 84.32 vs 84.31 (-0.01, -0.01%): does not beat, noise (DM z -0.47) | 97.56 vs 97.55 (-0.02, -0.02%): does not beat, noise (DM z -0.72) |
| const_var | variance/crps | 51.02 vs 52.80 (+1.79, +3.38%): beats (DM z +11.66) | 61.82 vs 64.13 (+2.30, +3.59%): beats (DM z +10.34) | 71.63 vs 73.92 (+2.29, +3.10%): beats (DM z +8.14) |
| const_var | variance/nll | 5.9436 vs 6.0313 (+0.0877): beats (DM z +5.71) | 6.1360 vs 6.2260 (+0.0900): beats (DM z +4.40) | 6.2821 vs 6.3652 (+0.0831): beats (DM z +3.80) |
| const_var | variance/pit_ks | 0.0651 vs 0.0900 (+0.0249): beats (boot z +5.40) | 0.0601 vs 0.0892 (+0.0291): beats (boot z +5.03) | 0.0685 vs 0.0876 (+0.0191): beats (boot z +4.05) |
| const_var | variance/corr_var_err2_spearman | 0.3256 vs 0.0000 (+0.3256): beats (boot z +12.81) | 0.3313 vs 0.0000 (+0.3313): beats (boot z +12.43) | 0.3325 vs 0.0000 (+0.3325): beats (boot z +11.42) |
| rv_gauss | variance/crps | 51.02 vs 50.65 (-0.37, -0.73%): does not beat, significantly worse (DM z -3.08) | 61.82 vs 61.67 (-0.16, -0.25%): does not beat, noise (DM z -1.06) | 71.63 vs 71.17 (-0.47, -0.65%): does not beat, significantly worse (DM z -2.24) |
| rv_gauss | variance/nll | 5.9436 vs 6.0224 (+0.0788): beats (DM z +2.02) | 6.1360 vs 6.2138 (+0.0778): beats (DM z +1.96) | 6.2821 vs 6.3456 (+0.0635): beats, noise (DM z +1.58) |
| rv_gauss | variance/pit_ks | 0.0651 vs 0.0259 (-0.0391): does not beat, significantly worse (boot z -5.21) | 0.0601 vs 0.0255 (-0.0347): does not beat, significantly worse (boot z -4.83) | 0.0685 vs 0.0255 (-0.0430): does not beat, significantly worse (boot z -5.38) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3256 vs 0.3223 (+0.0033): beats, noise (boot z +0.38) | 0.3313 vs 0.3282 (+0.0031): beats, noise (boot z +0.37) | 0.3325 vs 0.3329 (-0.0004): does not beat, noise (boot z -0.04) |
| har | variance/crps | 51.02 vs 50.39 (-0.63, -1.24%): does not beat, significantly worse (DM z -5.94) | 61.82 vs 61.36 (-0.46, -0.76%): does not beat, significantly worse (DM z -3.77) | 71.63 vs 70.84 (-0.79, -1.12%): does not beat, significantly worse (DM z -4.53) |
| har | variance/nll | 5.9436 vs 5.9605 (+0.0169): beats, noise (DM z +0.78) | 6.1360 vs 6.1575 (+0.0215): beats, noise (DM z +1.08) | 6.2821 vs 6.2965 (+0.0144): beats, noise (DM z +0.69) |
| har | variance/pit_ks | 0.0651 vs 0.0255 (-0.0395): does not beat, significantly worse (boot z -10.09) | 0.0601 vs 0.0283 (-0.0318): does not beat, significantly worse (boot z -11.57) | 0.0685 vs 0.0302 (-0.0383): does not beat, significantly worse (boot z -11.54) |
| har | variance/corr_var_err2_spearman | 0.3256 vs 0.3348 (-0.0092): does not beat, noise (boot z -1.34) | 0.3313 vs 0.3364 (-0.0051): does not beat, noise (boot z -0.61) | 0.3325 vs 0.3385 (-0.0060): does not beat, noise (boot z -0.55) |

## Backtest (costs included)

- n_trades: 384
- total_return: 0.0239
- sharpe_net: 3.2305
- sharpe_gross: 3.2305
- sortino: 4.4265
- max_drawdown: 0.0315
- hit_rate: 0.5807
- hit_rate_gross: 0.5807
- profit_factor: 1.0794
- avg_hold_bars: 12.2109
- exposure: 0.3157
- turnover: 764.5022
- fees_paid: 0.0000
- traded_notional: 7644996.5738
- breakeven_cost_bps: 0.6263
- gross_edge_per_trade_bps: 0.6383
- costs_paid: 0.0000
- gross_pnl: 239.4156
- net_pnl: 239.4156

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 16.6397, indicator 287.5009 (clip 20).
Clipped steps over the run: main 0.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.3970 / 3.3543 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3039.0000 / 3409.0000 / 3631.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.0922 / 17.6306 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3052.0000 / 3409.0000 / 3655.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.2790 / 5.0269 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3062.0000 / 3432.0000 / 3628.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.3309 / 4.9294 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3608.0000 / 4086.0000 / 4380.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.9248 / 8.5249 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3096.0000 / 3395.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 11.5661 / 6.1827 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3007.0000 / 3377.0000 / 3633.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 11.6863 / 287.5009 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3186.0000 / 3545.0000 / 3811.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.6397 / 22.9014 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2986.0000 / 3310.0000 / 3592.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 14.4857 / 33.8144 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3056.0000 / 3388.0000 / 3627.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.730 (corr skip/tower=0.216), h1=0.914 (corr skip/tower=0.071), h2=0.822 (corr skip/tower=-0.131).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-01T20:30:00 .. 2026-07-12T04:00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7856, long_above 0.5167, short_below 0.4914, median 0.5046. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.39% | +3.23 | +3.15% | 384 |
| buy and hold | +7.06% | +6.46 | +4.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.51% .. +4.29%) | -0.45% | -0.73 | | |

The random null enters at the strategy's rate (0.0378 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 76% of its seeds on net return, 74% on net Sharpe and 76% on gross return.
