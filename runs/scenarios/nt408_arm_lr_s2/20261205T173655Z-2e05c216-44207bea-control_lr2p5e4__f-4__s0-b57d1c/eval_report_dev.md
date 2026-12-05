# Evaluation report - dev split - run `20261205T173655Z-2e05c216-44207bea-control_lr2p5e4__f-4__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5450 | 0.5408 | 0.4571 |
| accuracy | 0.5182 | 0.5270 | 0.5210 |
| balanced accuracy | 0.5188 | 0.5269 | 0.5211 |
| precision (up) | 0.5098 | 0.5258 | 0.5243 |
| recall / sensitivity (up) | 0.5641 | 0.5676 | 0.4782 |
| specificity (down) | 0.4736 | 0.4862 | 0.5640 |
| F1 (up) | 0.5356 | 0.5459 | 0.5002 |
| MCC | 0.0378 | 0.0540 | 0.0424 |
| AUC | 0.5276 | 0.5359 | 0.5281 |
| AUC unmasked (every bar that moved, no deadband) | 0.5220 | 0.5353 | 0.5306 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0081 | 0.0187 | 0.0104 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2464 / 2369 / 2131 / 1904 | 2782 / 2509 / 2374 / 2119 | 2478 / 2248 / 2908 / 2704 |
| Gaussian readout: calls up | 0.4078 | n/a (beta = 0: readout is the constant 0.5) | 0.4716 |
| Gaussian readout: MCC | 0.0229 | n/a (beta = 0: readout is the constant 0.5) | 0.0063 |
| Gaussian readout: AUC | 0.5100 | n/a (beta = 0: readout is the constant 0.5) | 0.5096 |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0081 | n/a (beta = 0: readout is the constant 0.5) | 0.0113 |
| Gaussian readout of the raw heads: calls up | 0.4078 | 0.3972 | 0.4716 |
| Gaussian readout of the raw heads: MCC | 0.0229 | 0.0035 | 0.0063 |
| Gaussian readout of the raw heads: AUC | 0.5100 | 0.5032 | 0.5096 |
| Gaussian readout of the raw heads: Brier | 0.2525 | 0.2530 | 0.2543 |
| Gaussian readout of the raw heads: ECE | 0.0346 | 0.0463 | 0.0565 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.93 | 107.47 | 123.57 |
| RMSE ($), raw heads | 88.66 | 108.20 | 124.93 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.79 |
| MAE ($), raw heads | 61.32 | 75.10 | 87.34 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | n/a (beta = 0: served delta is 0) | -0.0005 |
| skill vs zero, raw heads | -0.0164 | -0.0136 | -0.0227 |
| EV, served | 0.0001 | n/a (beta = 0: served delta is 0) | -0.0005 |
| EV, raw heads | -0.0157 | -0.0122 | -0.0228 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0095 | 0.0134 | 0.0127 |
| corr, Spearman, raw heads | 0.0200 | 0.0124 | 0.0113 |
| mean predicted ($), served | -0.14 | 0.00 | -0.00 |
| mean predicted ($), raw heads | -1.46 | -2.54 | -0.00 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.4263 | 0.4269 | 0.4907 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.0956 | 0.0000 | 0.2380 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 44.88 | 55.14 | 63.95 |
| CRPSS vs constant variance | 0.0526 | 0.0475 | 0.0407 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.7905 | 5.9988 | 6.1587 |
| PIT KS | 0.0568 | 0.0599 | 0.0658 |
| var / err^2 Spearman | 0.3455 | 0.3200 | 0.3288 |
| coverage of the 90% interval | 0.8925 | 0.8931 | 0.8950 |
| width of the 90% interval ($) | 263.95 | 329.73 | 381.35 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0275 | [-0.0038, 0.0546] | NOISE |
| h1 | 0.0218 | [-0.0094, 0.0525] | NOISE |
| h2 | 0.0185 | [-0.0172, 0.0535] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.096 / h1 0.000 / h2 0.238) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6509 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7052 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4338 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5237 | 0.5710 | 0.6111 | 0.3407 |
| expected if the two signs were independent | 0.4898 | 0.4897 | 0.5004 | 0.2697 |

- P(up) unanimity (all three horizons call the same side): 0.7931

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0378 vs 0.0405 (-0.0027): does not beat, noise (boot z -0.39) | 0.0540 vs 0.0507 (+0.0033): beats, noise (boot z +0.38) | 0.0424 vs 0.0409 (+0.0015): beats, noise (boot z +0.14) |
| logreg_lags | direction/auc | 0.5276 vs 0.5252 (+0.0024): beats, noise (boot z +1.11) | 0.5359 vs 0.5308 (+0.0051): beats, noise (boot z +1.38) | 0.5281 vs 0.5261 (+0.0020): beats, noise (boot z +0.40) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.07) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.50) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.30) |
| logreg_lags | direction/ece_pos | 0.0081 vs 0.0108 (+0.0027): beats, noise (boot z +0.49) | 0.0187 vs 0.0098 (-0.0089): does not beat, noise (boot z -1.28) | 0.0104 vs 0.0047 (-0.0057): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/acc | 0.5182 vs 0.5201 (-0.0019): does not beat, noise (DM z -0.49) | 0.5270 vs 0.5253 (+0.0016): beats, noise (DM z +0.36) | 0.5210 vs 0.5204 (+0.0006): beats, noise (DM z +0.10) |
| logreg_lags | direction/bal_acc | 0.5188 vs 0.5202 (-0.0014): does not beat, noise (boot z -0.41) | 0.5269 vs 0.5253 (+0.0016): beats, noise (boot z +0.36) | 0.5211 vs 0.5204 (+0.0007): beats, noise (boot z +0.13) |
| contrarian | direction/mcc | 0.0378 vs 0.0385 (-0.0007): does not beat, noise (boot z -0.05) | 0.0540 vs 0.0359 (+0.0181): beats, noise (boot z +1.25) | 0.0424 vs 0.0339 (+0.0085): beats, noise (boot z +0.52) |
| contrarian | direction/auc | 0.5276 vs 0.5223 (+0.0054): beats, noise (boot z +0.90) | 0.5359 vs 0.5263 (+0.0096): beats, noise (boot z +1.42) | 0.5281 vs 0.5240 (+0.0041): beats, noise (boot z +0.45) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0002): beats, noise (DM z +0.71) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.13) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.01) |
| contrarian | direction/ece_pos | 0.0081 vs 0.0104 (+0.0023): beats, noise (boot z +0.39) | 0.0187 vs 0.0039 (-0.0148): does not beat, noise (boot z -1.61) | 0.0104 vs 0.0028 (-0.0076): does not beat, noise (boot z -1.16) |
| contrarian | direction/acc | 0.5182 vs 0.5192 (-0.0010): does not beat, noise (DM z -0.14) | 0.5270 vs 0.5180 (+0.0090): beats, noise (DM z +1.16) | 0.5210 vs 0.5168 (+0.0042): beats, noise (DM z +0.48) |
| contrarian | direction/bal_acc | 0.5188 vs 0.5193 (-0.0004): does not beat, noise (boot z -0.07) | 0.5269 vs 0.5180 (+0.0089): beats, noise (boot z +1.24) | 0.5211 vs 0.5169 (+0.0042): beats, noise (boot z +0.51) |
| class_prior | direction/mcc | 0.0378 vs 0.0000 (+0.0378): beats, noise (boot z +1.66) | 0.0540 vs 0.0000 (+0.0540): beats (boot z +2.30) | 0.0424 vs 0.0000 (+0.0424): beats, noise (boot z +1.71) |
| class_prior | direction/auc | 0.5276 vs 0.5000 (+0.0276): beats (boot z +2.02) | 0.5359 vs 0.5000 (+0.0359): beats (boot z +2.49) | 0.5281 vs 0.5000 (+0.0281): beats, noise (boot z +1.79) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.49) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.78) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.24) |
| class_prior | direction/ece_pos | 0.0081 vs 0.0078 (-0.0003): does not beat, noise (boot z -0.04) | 0.0187 vs 0.0001 (-0.0186): does not beat, noise (boot z -1.70) | 0.0104 vs 0.0019 (-0.0085): does not beat, noise (boot z -1.09) |
| class_prior | direction/acc | 0.5182 vs 0.4926 (+0.0256): beats, noise (DM z +1.54) | 0.5270 vs 0.5009 (+0.0261): beats, noise (DM z +1.41) | 0.5210 vs 0.4987 (+0.0222): beats, noise (DM z +1.09) |
| class_prior | direction/bal_acc | 0.5188 vs 0.5000 (+0.0188): beats, noise (boot z +1.66) | 0.5269 vs 0.5000 (+0.0269): beats (boot z +2.30) | 0.5211 vs 0.5000 (+0.0211): beats, noise (boot z +1.71) |
| zero_delta | delta/rmse | 87.93 vs 87.94 (+0.00, +0.00%): beats, noise (DM z +0.05) | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.57 vs 123.54 (-0.03, -0.03%): does not beat, noise (DM z -0.22) |
| zero_delta | delta/mae | 60.64 vs 60.64 (-0.00, -0.01%): does not beat, noise (DM z -0.18) | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.79 vs 85.71 (-0.08, -0.10%): does not beat, noise (DM z -0.73) |
| mean_delta | delta/rmse | 87.93 vs 87.95 (+0.02, +0.02%): beats, noise (DM z +0.50) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.57 vs 123.58 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 60.64 vs 60.64 (-0.00, -0.00%): does not beat, noise (DM z -0.05) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.79 vs 85.74 (-0.06, -0.07%): does not beat, noise (DM z -0.49) |
| const_var | variance/crps | 44.88 vs 47.37 (+2.49, +5.26%): beats (DM z +14.20) | 55.14 vs 57.89 (+2.75, +4.75%): beats (DM z +13.27) | 63.95 vs 66.66 (+2.71, +4.07%): beats (DM z +10.82) |
| const_var | variance/nll | 5.7905 vs 5.9261 (+0.1356): beats (DM z +8.80) | 5.9988 vs 6.1233 (+0.1245): beats (DM z +8.49) | 6.1587 vs 6.2611 (+0.1024): beats (DM z +7.26) |
| const_var | variance/pit_ks | 0.0568 vs 0.1063 (+0.0495): beats (boot z +9.87) | 0.0599 vs 0.1055 (+0.0457): beats (boot z +9.91) | 0.0658 vs 0.1009 (+0.0351): beats (boot z +8.51) |
| const_var | variance/corr_var_err2_spearman | 0.3455 vs 0.0000 (+0.3455): beats (boot z +13.50) | 0.3200 vs 0.0000 (+0.3200): beats (boot z +11.55) | 0.3288 vs 0.0000 (+0.3288): beats (boot z +10.84) |
| rv_gauss | variance/crps | 44.88 vs 44.59 (-0.29, -0.65%): does not beat, significantly worse (DM z -2.54) | 55.14 vs 54.83 (-0.31, -0.56%): does not beat, noise (DM z -1.81) | 63.95 vs 63.32 (-0.63, -0.99%): does not beat, significantly worse (DM z -2.50) |
| rv_gauss | variance/nll | 5.7905 vs 5.8784 (+0.0880): beats (DM z +2.22) | 5.9988 vs 6.0907 (+0.0919): beats (DM z +2.00) | 6.1587 vs 6.2328 (+0.0741): beats, noise (DM z +1.53) |
| rv_gauss | variance/pit_ks | 0.0568 vs 0.0261 (-0.0307): does not beat, significantly worse (boot z -3.66) | 0.0599 vs 0.0267 (-0.0332): does not beat, significantly worse (boot z -3.66) | 0.0658 vs 0.0246 (-0.0412): does not beat, significantly worse (boot z -4.34) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3455 vs 0.3373 (+0.0082): beats, noise (boot z +0.98) | 0.3200 vs 0.3188 (+0.0012): beats, noise (boot z +0.12) | 0.3288 vs 0.3207 (+0.0081): beats, noise (boot z +0.74) |
| har | variance/crps | 44.88 vs 44.28 (-0.60, -1.36%): does not beat, significantly worse (DM z -5.85) | 55.14 vs 54.40 (-0.74, -1.35%): does not beat, significantly worse (DM z -5.27) | 63.95 vs 62.77 (-1.18, -1.88%): does not beat, significantly worse (DM z -5.86) |
| har | variance/nll | 5.7905 vs 5.7795 (-0.0110): does not beat, noise (DM z -0.74) | 5.9988 vs 5.9815 (-0.0174): does not beat, noise (DM z -1.13) | 6.1587 vs 6.1226 (-0.0361): does not beat, significantly worse (DM z -2.04) |
| har | variance/pit_ks | 0.0568 vs 0.0172 (-0.0396): does not beat, significantly worse (boot z -7.97) | 0.0599 vs 0.0166 (-0.0433): does not beat, significantly worse (boot z -8.57) | 0.0658 vs 0.0214 (-0.0444): does not beat, significantly worse (boot z -9.05) |
| har | variance/corr_var_err2_spearman | 0.3455 vs 0.3574 (-0.0119): does not beat, noise (boot z -1.35) | 0.3200 vs 0.3401 (-0.0201): does not beat, noise (boot z -1.89) | 0.3288 vs 0.3431 (-0.0144): does not beat, noise (boot z -1.28) |

## Backtest (costs included)

- n_trades: 420
- total_return: 0.0235
- sharpe_net: 3.8982
- sharpe_gross: 3.8982
- sortino: 5.3298
- max_drawdown: 0.0335
- hit_rate: 0.6333
- hit_rate_gross: 0.6333
- profit_factor: 1.0863
- avg_hold_bars: 9.8786
- exposure: 0.2794
- turnover: 848.7226
- fees_paid: 0.0000
- traded_notional: 8487071.9649
- breakeven_cost_bps: 0.5536
- gross_edge_per_trade_bps: 0.5679
- costs_paid: 0.0000
- gross_pnl: 234.9294
- net_pnl: 234.9294

## Training health

11 epoch(s). Pre-clip gradient norm maximum over the run: main 85.2906, indicator 499.3348 (clip 20).
Clipped steps over the run: main 4.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 19.5578 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6537 / 6.3857 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 1.6635 / 1.4070 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.9683 / 2.7149 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 2.8467 / 3.0616 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 5.4180 / 11.5811 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 28.5749 / 48.7514 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 14.8489 / 41.5126 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 17.9798 / 17.8669 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2967.0000 / 3353.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 85.2906 / 499.3348 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 2972.0000 / 3304.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 10 | 17.1313 / 32.8749 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 2960.0000 / 3343.0000 / 3539.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.973 (corr skip/tower=0.238), h1=0.987 (corr skip/tower=0.222), h2=0.963 (corr skip/tower=-0.024).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8178, long_above 0.5143, short_below 0.4823, median 0.4995. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.35% | +3.90 | +3.35% | 420 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.03% .. +4.69%) | -0.13% | -0.22 | | |

The random null enters at the strategy's rate (0.0392 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 84% of its seeds on net return, 80% on net Sharpe and 84% on gross return.
