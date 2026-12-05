# Evaluation report - dev split - run `20261205T163800Z-2e05c216-bb0e303a-control_lr5e4__f-2__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4735 | 0.4190 | 0.4254 |
| accuracy | 0.5139 | 0.5009 | 0.4968 |
| balanced accuracy | 0.5143 | 0.5033 | 0.4991 |
| precision (up) | 0.5234 | 0.5192 | 0.5141 |
| recall / sensitivity (up) | 0.4876 | 0.4223 | 0.4245 |
| specificity (down) | 0.5411 | 0.5844 | 0.5736 |
| F1 (up) | 0.5048 | 0.4658 | 0.4650 |
| MCC | 0.0287 | 0.0068 | -0.0019 |
| AUC | 0.5221 | 0.5070 | 0.5062 |
| AUC unmasked (every bar that moved, no deadband) | 0.5157 | 0.4976 | 0.4989 |
| Brier | 0.2501 | 0.2512 | 0.2509 |
| ECE (positive class) | 0.0149 | 0.0252 | 0.0238 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2213 / 2015 / 2376 / 2326 | 2135 / 1977 / 2780 / 2921 | 2250 / 2127 / 2861 / 3050 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4372 | 0.4397 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | -0.0026 | 0.0315 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5017 | 0.5141 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2500 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0153 | 0.0154 |
| Gaussian readout of the raw heads: calls up | 0.5574 | 0.4372 | 0.4397 |
| Gaussian readout of the raw heads: MCC | 0.0071 | -0.0026 | 0.0315 |
| Gaussian readout of the raw heads: AUC | 0.5016 | 0.5017 | 0.5141 |
| Gaussian readout of the raw heads: Brier | 0.2583 | 0.2647 | 0.2620 |
| Gaussian readout of the raw heads: ECE | 0.0651 | 0.1014 | 0.0862 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.58 |
| RMSE ($), raw heads | 129.24 | 160.59 | 184.68 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.18 |
| MAE ($), raw heads | 82.46 | 101.07 | 116.48 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0001 |
| skill vs zero, raw heads | -0.0161 | -0.0532 | -0.0345 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0000 |
| EV, raw heads | -0.0177 | -0.0469 | -0.0300 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0238 | -0.0309 | -0.0003 |
| corr, Spearman, raw heads | -0.0037 | -0.0002 | 0.0258 |
| mean predicted ($), served | 0.00 | -0.01 | -0.08 |
| mean predicted ($), raw heads | 2.80 | -6.54 | -5.31 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.6000 | 0.4810 | 0.4693 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0019 | 0.0152 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.78 | 73.51 | 85.69 |
| CRPSS vs constant variance | 0.0267 | 0.0270 | 0.0218 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1857 | 6.3853 | 6.6221 |
| PIT KS | 0.0275 | 0.0292 | 0.0373 |
| var / err^2 Spearman | 0.3792 | 0.3708 | 0.3810 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8969 |
| width of the 90% interval ($) | 358.84 | 439.17 | 508.42 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0174 | [-0.0202, 0.0541] | NOISE |
| h1 | 0.0113 | [-0.0291, 0.0543] | NOISE |
| h2 | 0.0151 | [-0.0260, 0.0581] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.002 / h2 0.015) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7509 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6692 | 0.9808 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4837 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6781 | 0.7255 | 0.7480 | 0.5346 |
| expected if the two signs were independent | 0.5094 | 0.5005 | 0.5008 | 0.3317 |

- P(up) unanimity (all three horizons call the same side): 0.8200

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0287 vs 0.0716 (-0.0429): does not beat, significantly worse (boot z -2.88) | 0.0068 vs 0.0301 (-0.0233): does not beat, noise (boot z -1.48) | -0.0019 vs 0.0353 (-0.0372): does not beat, significantly worse (boot z -2.18) |
| logreg_lags | direction/auc | 0.5221 vs 0.5394 (-0.0173): does not beat, significantly worse (boot z -2.51) | 0.5070 vs 0.5258 (-0.0188): does not beat, significantly worse (boot z -2.23) | 0.5062 vs 0.5259 (-0.0197): does not beat, noise (boot z -1.94) |
| logreg_lags | direction/brier | 0.2501 vs 0.2496 (-0.0005): does not beat, noise (DM z -1.60) | 0.2512 vs 0.2506 (-0.0006): does not beat, noise (DM z -1.36) | 0.2509 vs 0.2503 (-0.0006): does not beat, noise (DM z -1.21) |
| logreg_lags | direction/ece_pos | 0.0149 vs 0.0195 (+0.0045): beats, noise (boot z +0.43) | 0.0252 vs 0.0182 (-0.0071): does not beat, noise (boot z -0.93) | 0.0238 vs 0.0182 (-0.0056): does not beat, noise (boot z -0.57) |
| logreg_lags | direction/acc | 0.5139 vs 0.5352 (-0.0213): does not beat, significantly worse (DM z -2.94) | 0.5009 vs 0.5161 (-0.0152): does not beat, noise (DM z -1.87) | 0.4968 vs 0.5183 (-0.0215): does not beat, significantly worse (DM z -2.38) |
| logreg_lags | direction/bal_acc | 0.5143 vs 0.5357 (-0.0214): does not beat, significantly worse (boot z -2.87) | 0.5033 vs 0.5150 (-0.0117): does not beat, noise (boot z -1.50) | 0.4991 vs 0.5176 (-0.0186): does not beat, significantly worse (boot z -2.19) |
| contrarian | direction/mcc | 0.0287 vs 0.0670 (-0.0383): does not beat, noise (boot z -1.65) | 0.0068 vs 0.0384 (-0.0316): does not beat, noise (boot z -1.14) | -0.0019 vs 0.0385 (-0.0405): does not beat, noise (boot z -1.45) |
| contrarian | direction/auc | 0.5221 vs 0.5329 (-0.0108): does not beat, noise (boot z -0.83) | 0.5070 vs 0.5211 (-0.0142): does not beat, noise (boot z -0.88) | 0.5062 vs 0.5267 (-0.0204): does not beat, noise (boot z -1.30) |
| contrarian | direction/brier | 0.2501 vs 0.2495 (-0.0006): does not beat, noise (DM z -1.09) | 0.2512 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.68) | 0.2509 vs 0.2497 (-0.0011): does not beat, noise (DM z -1.76) |
| contrarian | direction/ece_pos | 0.0149 vs 0.0171 (+0.0022): beats, noise (boot z +0.22) | 0.0252 vs 0.0158 (-0.0094): does not beat, noise (boot z -0.90) | 0.0238 vs 0.0170 (-0.0068): does not beat, noise (boot z -0.65) |
| contrarian | direction/acc | 0.5139 vs 0.5324 (-0.0185): does not beat, noise (DM z -1.58) | 0.5009 vs 0.5197 (-0.0189): does not beat, noise (DM z -1.44) | 0.4968 vs 0.5191 (-0.0223): does not beat, noise (DM z -1.63) |
| contrarian | direction/bal_acc | 0.5143 vs 0.5333 (-0.0190): does not beat, noise (boot z -1.64) | 0.5033 vs 0.5192 (-0.0158): does not beat, noise (boot z -1.16) | 0.4991 vs 0.5193 (-0.0202): does not beat, noise (boot z -1.46) |
| class_prior | direction/mcc | 0.0287 vs 0.0000 (+0.0287): beats, noise (boot z +1.18) | 0.0068 vs 0.0000 (+0.0068): beats, noise (boot z +0.23) | -0.0019 vs 0.0000 (-0.0019): does not beat, noise (boot z -0.06) |
| class_prior | direction/auc | 0.5221 vs 0.5000 (+0.0221): beats, noise (boot z +1.38) | 0.5070 vs 0.5000 (+0.0070): beats, noise (boot z +0.36) | 0.5062 vs 0.5000 (+0.0062): beats, noise (boot z +0.30) |
| class_prior | direction/brier | 0.2501 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.09) | 0.2512 vs 0.2500 (-0.0012): does not beat, noise (DM z -1.17) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -0.87) |
| class_prior | direction/ece_pos | 0.0149 vs 0.0100 (-0.0049): does not beat, noise (boot z -0.88) | 0.0252 vs 0.0146 (-0.0106): does not beat, noise (boot z -1.23) | 0.0238 vs 0.0152 (-0.0086): does not beat, noise (boot z -0.89) |
| class_prior | direction/acc | 0.5139 vs 0.4917 (+0.0222): beats, noise (DM z +1.29) | 0.5009 vs 0.5152 (-0.0144): does not beat, noise (DM z -0.64) | 0.4968 vs 0.4848 (+0.0120): beats, noise (DM z +0.58) |
| class_prior | direction/bal_acc | 0.5143 vs 0.5000 (+0.0143): beats, noise (boot z +1.18) | 0.5033 vs 0.5000 (+0.0033): beats, noise (boot z +0.23) | 0.4991 vs 0.5000 (-0.0009): does not beat, noise (boot z -0.06) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (-0.00, -0.00%): does not beat, noise (DM z -1.19) | 181.58 vs 181.57 (-0.01, -0.00%): does not beat, noise (DM z -0.37) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): beats, noise (DM z +0.33) | 114.18 vs 114.19 (+0.01, +0.01%): beats, noise (DM z +1.05) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.85) | 181.58 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.53) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.10) | 114.18 vs 114.18 (+0.01, +0.01%): beats, noise (DM z +0.20) |
| const_var | variance/crps | 60.78 vs 62.45 (+1.67, +2.67%): beats (DM z +11.66) | 73.51 vs 75.54 (+2.04, +2.70%): beats (DM z +9.32) | 85.69 vs 87.60 (+1.91, +2.18%): beats (DM z +8.77) |
| const_var | variance/nll | 6.1857 vs 6.4307 (+0.2450): beats (DM z +4.74) | 6.3853 vs 6.6279 (+0.2427): beats (DM z +4.17) | 6.6221 vs 6.7843 (+0.1622): beats (DM z +3.69) |
| const_var | variance/pit_ks | 0.0275 vs 0.0348 (+0.0074): beats, noise (boot z +1.30) | 0.0292 vs 0.0428 (+0.0137): beats (boot z +2.09) | 0.0373 vs 0.0450 (+0.0077): beats, noise (boot z +1.07) |
| const_var | variance/corr_var_err2_spearman | 0.3792 vs 0.0000 (+0.3792): beats (boot z +13.34) | 0.3708 vs 0.0000 (+0.3708): beats (boot z +12.01) | 0.3810 vs 0.0000 (+0.3810): beats (boot z +11.95) |
| rv_gauss | variance/crps | 60.78 vs 60.07 (-0.71, -1.18%): does not beat, significantly worse (DM z -3.02) | 73.51 vs 72.97 (-0.53, -0.73%): does not beat, noise (DM z -1.77) | 85.69 vs 84.88 (-0.81, -0.95%): does not beat, significantly worse (DM z -1.97) |
| rv_gauss | variance/nll | 6.1857 vs 6.1424 (-0.0433): does not beat, noise (DM z -1.31) | 6.3853 vs 6.4108 (+0.0255): beats, noise (DM z +0.52) | 6.6221 vs 6.6172 (-0.0049): does not beat, noise (DM z -0.10) |
| rv_gauss | variance/pit_ks | 0.0275 vs 0.0244 (-0.0031): does not beat, noise (boot z -0.75) | 0.0292 vs 0.0235 (-0.0056): does not beat, noise (boot z -1.16) | 0.0373 vs 0.0245 (-0.0128): does not beat, significantly worse (boot z -2.43) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3792 vs 0.4047 (-0.0255): does not beat, significantly worse (boot z -2.87) | 0.3708 vs 0.3970 (-0.0262): does not beat, significantly worse (boot z -2.65) | 0.3810 vs 0.3902 (-0.0092): does not beat, noise (boot z -0.86) |
| har | variance/crps | 60.78 vs 59.77 (-1.01, -1.69%): does not beat, significantly worse (DM z -5.27) | 73.51 vs 72.56 (-0.95, -1.30%): does not beat, significantly worse (DM z -3.97) | 85.69 vs 84.24 (-1.45, -1.73%): does not beat, significantly worse (DM z -4.24) |
| har | variance/nll | 6.1857 vs 6.0691 (-0.1166): does not beat, significantly worse (DM z -3.59) | 6.3853 vs 6.2998 (-0.0855): does not beat, significantly worse (DM z -2.45) | 6.6221 vs 6.4803 (-0.1419): does not beat, significantly worse (DM z -2.22) |
| har | variance/pit_ks | 0.0275 vs 0.0182 (-0.0092): does not beat, significantly worse (boot z -2.63) | 0.0292 vs 0.0266 (-0.0026): does not beat, noise (boot z -0.47) | 0.0373 vs 0.0296 (-0.0077): does not beat, noise (boot z -1.03) |
| har | variance/corr_var_err2_spearman | 0.3792 vs 0.4177 (-0.0385): does not beat, significantly worse (boot z -4.36) | 0.3708 vs 0.4129 (-0.0421): does not beat, significantly worse (boot z -4.07) | 0.3810 vs 0.4135 (-0.0325): does not beat, significantly worse (boot z -2.89) |

## Backtest (costs included)

- n_trades: 573
- total_return: -0.0500
- sharpe_net: -6.4034
- sharpe_gross: -6.4034
- sortino: -8.6692
- max_drawdown: 0.0734
- hit_rate: 0.5288
- hit_rate_gross: 0.5288
- profit_factor: 0.8845
- avg_hold_bars: 10.8115
- exposure: 0.4172
- turnover: 1116.2971
- fees_paid: 0.0000
- traded_notional: 11163228.0812
- breakeven_cost_bps: -0.8961
- gross_edge_per_trade_bps: -0.8764
- costs_paid: 0.0000
- gross_pnl: -500.1731
- net_pnl: -500.1731

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 122.0257, indicator 212.7544 (clip 20).
Clipped steps over the run: main 16.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8694 / 21.3557 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.1508 / 24.3332 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 11.8940 / 61.9311 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2099 / 11.6405 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.6951 / 10.2560 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.1833 / 51.3363 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.5935 / 19.9961 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 122.0257 / 212.7544 | 10.0000 / 4.0000 | 23.3% / 9.3% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 35.4186 / 129.7097 | 5.0000 / 2.0000 | 11.6% / 4.7% | 0.0000 | 3087.0000 / 3358.0000 / 3613.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.895 (corr skip/tower=0.533), h1=0.836 (corr skip/tower=0.619), h2=0.861 (corr skip/tower=0.440).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.032, long_above 0.5195, short_below 0.4650, median 0.4985. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.00% | -6.40 | +7.34% | 573 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.71% .. +7.13%) | -0.31% | -0.47 | | |

The random null enters at the strategy's rate (0.0662 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 15% on net Sharpe and 15% on gross return.
