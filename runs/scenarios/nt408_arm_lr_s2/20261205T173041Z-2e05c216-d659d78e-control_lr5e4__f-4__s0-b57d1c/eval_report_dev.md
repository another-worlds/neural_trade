# Evaluation report - dev split - run `20261205T173041Z-2e05c216-d659d78e-control_lr5e4__f-4__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8868 | 9784 | 10338 |
| n_eff of the scored moves (n scored // bars ahead) | 886 | 652 | 516 |
| true up-rate | 0.4926 | 0.5009 | 0.5013 |
| calls up (predicted up-rate) | 0.5255 | 0.5183 | 0.4048 |
| accuracy | 0.5230 | 0.5215 | 0.5205 |
| balanced accuracy | 0.5234 | 0.5214 | 0.5207 |
| precision (up) | 0.5148 | 0.5216 | 0.5269 |
| recall / sensitivity (up) | 0.5492 | 0.5397 | 0.4255 |
| specificity (down) | 0.4976 | 0.5032 | 0.6160 |
| F1 (up) | 0.5315 | 0.5305 | 0.4708 |
| MCC | 0.0468 | 0.0429 | 0.0423 |
| AUC | 0.5287 | 0.5335 | 0.5244 |
| AUC unmasked (every bar that moved, no deadband) | 0.5226 | 0.5328 | 0.5269 |
| Brier | 0.2495 | 0.2495 | 0.2495 |
| ECE (positive class) | 0.0128 | 0.0126 | 0.0103 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0074 | 0.0009 | 0.0013 |
| TP / FP / TN / FN | 2399 / 2261 / 2239 / 1969 | 2645 / 2426 / 2457 / 2256 | 2205 / 1980 / 3176 / 2977 |
| Gaussian readout: calls up | 0.4161 | n/a (beta = 0: readout is the constant 0.5) | 0.3618 |
| Gaussian readout: MCC | 0.0185 | n/a (beta = 0: readout is the constant 0.5) | -0.0043 |
| Gaussian readout: AUC | 0.5099 | n/a (beta = 0: readout is the constant 0.5) | 0.5056 |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0066 | n/a (beta = 0: readout is the constant 0.5) | 0.0089 |
| Gaussian readout of the raw heads: calls up | 0.4161 | 0.3723 | 0.3618 |
| Gaussian readout of the raw heads: MCC | 0.0185 | 0.0068 | -0.0043 |
| Gaussian readout of the raw heads: AUC | 0.5099 | 0.5113 | 0.5056 |
| Gaussian readout of the raw heads: Brier | 0.2514 | 0.2517 | 0.2547 |
| Gaussian readout of the raw heads: ECE | 0.0237 | 0.0367 | 0.0614 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 87.93 | 107.47 | 123.49 |
| RMSE ($), raw heads | 88.33 | 108.18 | 124.88 |
| RMSE ($), zero prediction | 87.94 | 107.47 | 123.54 |
| MAE ($), served | 60.64 | 74.31 | 85.74 |
| MAE ($), raw heads | 61.01 | 74.99 | 87.36 |
| MAE ($), zero prediction | 60.64 | 74.31 | 85.71 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0002 | n/a (beta = 0: served delta is 0) | 0.0007 |
| skill vs zero, raw heads | -0.0090 | -0.0133 | -0.0218 |
| EV, served | 0.0002 | n/a (beta = 0: served delta is 0) | 0.0009 |
| EV, raw heads | -0.0085 | -0.0114 | -0.0191 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0154 | 0.0124 | 0.0329 |
| corr, Spearman, raw heads | 0.0220 | 0.0155 | 0.0149 |
| mean predicted ($), served | -0.18 | 0.00 | -0.48 |
| mean predicted ($), raw heads | -1.03 | -3.19 | -4.42 |
| mean realised ($) | 1.23 | 1.82 | 2.46 |
| share predicted up, raw heads | 0.4457 | 0.3975 | 0.3656 |
| share realised up | 0.4973 | 0.4961 | 0.5019 |
| shrink beta (served = beta x raw, fit on cal) | 0.1737 | 0.0000 | 0.1094 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 45.21 | 55.49 | 64.06 |
| CRPSS vs constant variance | 0.0457 | 0.0415 | 0.0390 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0652 | 0.0603 | 0.0584 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0587 | 0.0528 | 0.0501 |
| NLL | 5.8004 | 6.0071 | 6.1592 |
| PIT KS | 0.0734 | 0.0738 | 0.0742 |
| var / err^2 Spearman | 0.3492 | 0.3223 | 0.3267 |
| coverage of the 90% interval | 0.8925 | 0.8931 | 0.8958 |
| width of the 90% interval ($) | 263.99 | 329.73 | 381.44 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0180 | [-0.0139, 0.0463] | NOISE |
| h1 | 0.0250 | [-0.0060, 0.0562] | NOISE |
| h2 | 0.0045 | [-0.0300, 0.0376] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.174 / h1 0.000 / h2 0.109) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6700 | n/a (beta = 0: served delta is 0) | 0.6008 |
| abs(d h1) <= abs(d h2) | 0.7432 | n/a (beta = 0: served delta is 0) | 0.5738 |
| full chain h0 <= h1 <= h2 | 0.4652 | n/a (beta = 0: served delta is 0) | 0.3090 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5769 | 0.5943 | 0.6537 | 0.3569 |
| expected if the two signs were independent | 0.4946 | 0.4902 | 0.5214 | 0.2566 |

- P(up) unanimity (all three horizons call the same side): 0.7669

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0468 vs 0.0405 (+0.0064): beats, noise (boot z +0.91) | 0.0429 vs 0.0507 (-0.0078): does not beat, noise (boot z -0.86) | 0.0423 vs 0.0409 (+0.0014): beats, noise (boot z +0.12) |
| logreg_lags | direction/auc | 0.5287 vs 0.5252 (+0.0035): beats, noise (boot z +1.46) | 0.5335 vs 0.5308 (+0.0027): beats, noise (boot z +0.63) | 0.5244 vs 0.5261 (-0.0018): does not beat, noise (boot z -0.35) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.04) | 0.2495 vs 0.2493 (-0.0002): does not beat, noise (DM z -0.52) | 0.2495 vs 0.2494 (-0.0001): does not beat, noise (DM z -0.37) |
| logreg_lags | direction/ece_pos | 0.0128 vs 0.0108 (-0.0020): does not beat, noise (boot z -0.28) | 0.0126 vs 0.0098 (-0.0028): does not beat, noise (boot z -0.61) | 0.0103 vs 0.0047 (-0.0056): does not beat, noise (boot z -1.04) |
| logreg_lags | direction/acc | 0.5230 vs 0.5201 (+0.0029): beats, noise (DM z +0.76) | 0.5215 vs 0.5253 (-0.0039): does not beat, noise (DM z -0.81) | 0.5205 vs 0.5204 (+0.0001): beats, noise (DM z +0.01) |
| logreg_lags | direction/bal_acc | 0.5234 vs 0.5202 (+0.0032): beats, noise (boot z +0.90) | 0.5214 vs 0.5253 (-0.0039): does not beat, noise (boot z -0.86) | 0.5207 vs 0.5204 (+0.0003): beats, noise (boot z +0.05) |
| contrarian | direction/mcc | 0.0468 vs 0.0385 (+0.0083): beats, noise (boot z +0.61) | 0.0429 vs 0.0359 (+0.0069): beats, noise (boot z +0.49) | 0.0423 vs 0.0339 (+0.0084): beats, noise (boot z +0.48) |
| contrarian | direction/auc | 0.5287 vs 0.5223 (+0.0064): beats, noise (boot z +1.04) | 0.5335 vs 0.5263 (+0.0073): beats, noise (boot z +1.06) | 0.5244 vs 0.5240 (+0.0004): beats, noise (boot z +0.04) |
| contrarian | direction/brier | 0.2495 vs 0.2498 (+0.0003): beats, noise (DM z +0.84) | 0.2495 vs 0.2494 (-0.0000): does not beat, noise (DM z -0.14) | 0.2495 vs 0.2495 (-0.0000): does not beat, noise (DM z -0.10) |
| contrarian | direction/ece_pos | 0.0128 vs 0.0104 (-0.0024): does not beat, noise (boot z -0.32) | 0.0126 vs 0.0039 (-0.0087): does not beat, noise (boot z -1.27) | 0.0103 vs 0.0028 (-0.0075): does not beat, noise (boot z -1.11) |
| contrarian | direction/acc | 0.5230 vs 0.5192 (+0.0038): beats, noise (DM z +0.51) | 0.5215 vs 0.5180 (+0.0035): beats, noise (DM z +0.46) | 0.5205 vs 0.5168 (+0.0037): beats, noise (DM z +0.40) |
| contrarian | direction/bal_acc | 0.5234 vs 0.5193 (+0.0041): beats, noise (boot z +0.61) | 0.5214 vs 0.5180 (+0.0035): beats, noise (boot z +0.49) | 0.5207 vs 0.5169 (+0.0038): beats, noise (boot z +0.44) |
| class_prior | direction/mcc | 0.0468 vs 0.0000 (+0.0468): beats (boot z +2.09) | 0.0429 vs 0.0000 (+0.0429): beats, noise (boot z +1.85) | 0.0423 vs 0.0000 (+0.0423): beats, noise (boot z +1.72) |
| class_prior | direction/auc | 0.5287 vs 0.5000 (+0.0287): beats (boot z +2.09) | 0.5335 vs 0.5000 (+0.0335): beats (boot z +2.34) | 0.5244 vs 0.5000 (+0.0244): beats, noise (boot z +1.59) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.56) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.66) | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.23) |
| class_prior | direction/ece_pos | 0.0128 vs 0.0078 (-0.0050): does not beat, noise (boot z -0.58) | 0.0126 vs 0.0001 (-0.0125): does not beat, noise (boot z -1.43) | 0.0103 vs 0.0019 (-0.0083): does not beat, noise (boot z -1.11) |
| class_prior | direction/acc | 0.5230 vs 0.4926 (+0.0304): beats, noise (DM z +1.78) | 0.5215 vs 0.5009 (+0.0205): beats, noise (DM z +1.07) | 0.5205 vs 0.4987 (+0.0218): beats, noise (DM z +1.15) |
| class_prior | direction/bal_acc | 0.5234 vs 0.5000 (+0.0234): beats (boot z +2.09) | 0.5214 vs 0.5000 (+0.0214): beats, noise (boot z +1.85) | 0.5207 vs 0.5000 (+0.0207): beats, noise (boot z +1.72) |
| zero_delta | delta/rmse | 87.93 vs 87.94 (+0.01, +0.01%): beats, noise (DM z +0.13) | 107.47 vs 107.47 (+0.00, +0.00%): does not beat | 123.49 vs 123.54 (+0.04, +0.04%): beats, noise (DM z +0.50) |
| zero_delta | delta/mae | 60.64 vs 60.64 (-0.01, -0.01%): does not beat, noise (DM z -0.21) | 74.31 vs 74.31 (+0.00, +0.00%): does not beat | 85.74 vs 85.71 (-0.03, -0.04%): does not beat, noise (DM z -0.52) |
| mean_delta | delta/rmse | 87.93 vs 87.95 (+0.02, +0.02%): beats, noise (DM z +0.37) | 107.47 vs 107.49 (+0.03, +0.02%): beats, noise (DM z +0.78) | 123.49 vs 123.58 (+0.08, +0.07%): beats, noise (DM z +0.86) |
| mean_delta | delta/mae | 60.64 vs 60.64 (-0.00, -0.01%): does not beat, noise (DM z -0.12) | 74.31 vs 74.31 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.74 vs 85.74 (-0.01, -0.01%): does not beat, noise (DM z -0.12) |
| const_var | variance/crps | 45.21 vs 47.37 (+2.16, +4.57%): beats (DM z +12.89) | 55.49 vs 57.89 (+2.40, +4.15%): beats (DM z +11.53) | 64.06 vs 66.66 (+2.60, +3.90%): beats (DM z +10.41) |
| const_var | variance/nll | 5.8004 vs 5.9261 (+0.1257): beats (DM z +10.20) | 6.0071 vs 6.1233 (+0.1161): beats (DM z +9.05) | 6.1592 vs 6.2611 (+0.1019): beats (DM z +7.55) |
| const_var | variance/pit_ks | 0.0734 vs 0.1063 (+0.0329): beats (boot z +6.64) | 0.0738 vs 0.1055 (+0.0318): beats (boot z +7.25) | 0.0742 vs 0.1009 (+0.0267): beats (boot z +7.09) |
| const_var | variance/corr_var_err2_spearman | 0.3492 vs 0.0000 (+0.3492): beats (boot z +13.71) | 0.3223 vs 0.0000 (+0.3223): beats (boot z +11.70) | 0.3267 vs 0.0000 (+0.3267): beats (boot z +10.95) |
| rv_gauss | variance/crps | 45.21 vs 44.59 (-0.62, -1.38%): does not beat, significantly worse (DM z -4.54) | 55.49 vs 54.83 (-0.66, -1.19%): does not beat, significantly worse (DM z -3.38) | 64.06 vs 63.32 (-0.74, -1.18%): does not beat, significantly worse (DM z -2.89) |
| rv_gauss | variance/nll | 5.8004 vs 5.8784 (+0.0781): beats, noise (DM z +1.88) | 6.0071 vs 6.0907 (+0.0836): beats, noise (DM z +1.74) | 6.1592 vs 6.2328 (+0.0736): beats, noise (DM z +1.49) |
| rv_gauss | variance/pit_ks | 0.0734 vs 0.0261 (-0.0474): does not beat, significantly worse (boot z -5.64) | 0.0738 vs 0.0267 (-0.0471): does not beat, significantly worse (boot z -5.29) | 0.0742 vs 0.0246 (-0.0496): does not beat, significantly worse (boot z -5.27) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3492 vs 0.3373 (+0.0119): beats, noise (boot z +1.41) | 0.3223 vs 0.3188 (+0.0036): beats, noise (boot z +0.38) | 0.3267 vs 0.3207 (+0.0061): beats, noise (boot z +0.55) |
| har | variance/crps | 45.21 vs 44.28 (-0.93, -2.09%): does not beat, significantly worse (DM z -7.73) | 55.49 vs 54.40 (-1.09, -2.00%): does not beat, significantly worse (DM z -6.68) | 64.06 vs 62.77 (-1.30, -2.07%): does not beat, significantly worse (DM z -6.33) |
| har | variance/nll | 5.8004 vs 5.7795 (-0.0209): does not beat, noise (DM z -1.26) | 6.0071 vs 5.9815 (-0.0257): does not beat, noise (DM z -1.49) | 6.1592 vs 6.1226 (-0.0366): does not beat, significantly worse (DM z -1.99) |
| har | variance/pit_ks | 0.0734 vs 0.0172 (-0.0563): does not beat, significantly worse (boot z -10.81) | 0.0738 vs 0.0166 (-0.0572): does not beat, significantly worse (boot z -10.89) | 0.0742 vs 0.0214 (-0.0528): does not beat, significantly worse (boot z -10.51) |
| har | variance/corr_var_err2_spearman | 0.3492 vs 0.3574 (-0.0082): does not beat, noise (boot z -0.97) | 0.3223 vs 0.3401 (-0.0177): does not beat, noise (boot z -1.78) | 0.3267 vs 0.3431 (-0.0164): does not beat, noise (boot z -1.48) |

## Backtest (costs included)

- n_trades: 435
- total_return: 0.0415
- sharpe_net: 6.6979
- sharpe_gross: 6.6979
- sortino: 9.1907
- max_drawdown: 0.0336
- hit_rate: 0.6483
- hit_rate_gross: 0.6483
- profit_factor: 1.1486
- avg_hold_bars: 9.8299
- exposure: 0.2879
- turnover: 882.7153
- fees_paid: 0.0000
- traded_notional: 8827156.8074
- breakeven_cost_bps: 0.9413
- gross_edge_per_trade_bps: 0.9513
- costs_paid: 0.0000
- gross_pnl: 415.4473
- net_pnl: 415.4473

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 31.3229, indicator 125.2159 (clip 20).
Clipped steps over the run: main 9.0000, indicator 9.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.3229 / 7.9542 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2983.0000 / 3364.0000 / 3643.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6702 / 8.9070 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2991.0000 / 3301.0000 / 3496.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.5564 / 3.4291 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2980.0000 / 3346.0000 / 3585.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.6862 / 8.2210 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3618.0000 / 4029.0000 / 4281.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.2246 / 25.4792 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2959.0000 / 3304.0000 / 3560.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 15.5356 / 82.0270 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3022.0000 / 3352.0000 / 3594.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.7012 / 20.4049 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3090.0000 / 3444.0000 / 3707.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.7603 / 27.3364 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3016.0000 / 3341.0000 / 3595.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 29.5831 / 125.2159 | 7.0000 / 4.0000 | 16.3% / 9.3% | 0.0000 | 2967.0000 / 3353.0000 / 3591.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.982 (corr skip/tower=0.188), h1=1.012 (corr skip/tower=-0.222), h2=0.962 (corr skip/tower=-0.060).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -4 (TimeSeriesSplit fold 7, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-07-12T04:01:00 .. 2026-07-22T11:31:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9172, long_above 0.5140, short_below 0.4813, median 0.4989. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.15% | +6.70 | +3.36% | 435 |
| buy and hold | +2.87% | +3.27 | +4.55% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.54% .. +4.81%) | -0.12% | -0.19 | | |

The random null enters at the strategy's rate (0.0411 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 91% of its seeds on net return, 89% on net Sharpe and 91% on gross return.
