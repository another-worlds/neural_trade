# Evaluation report - dev split - run `20261209T011807Z-433c60eb-6c20ea56-lr5e4__f-10__s0-2d1d71`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1626 | 0.0505 | 0.0291 |
| accuracy | 0.5056 | 0.4935 | 0.4893 |
| balanced accuracy | 0.5097 | 0.5028 | 0.5000 |
| precision (up) | 0.5357 | 0.5378 | 0.5116 |
| recall / sensitivity (up) | 0.1722 | 0.0532 | 0.0291 |
| specificity (down) | 0.8472 | 0.9523 | 0.9709 |
| F1 (up) | 0.2606 | 0.0969 | 0.0551 |
| MCC | 0.0262 | 0.0127 | 0.0001 |
| AUC | 0.5302 | 0.5134 | 0.5316 |
| AUC unmasked (every bar that moved, no deadband) | 0.5244 | 0.5245 | 0.5335 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0127 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 758 / 657 / 3642 / 3645 | 263 / 226 / 4514 / 4677 | 155 / 148 / 4942 / 5172 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2986 | 0.2630 | 0.3441 |
| Gaussian readout of the raw heads: MCC | 0.0329 | 0.0407 | -0.0092 |
| Gaussian readout of the raw heads: AUC | 0.5183 | 0.5042 | 0.4954 |
| Gaussian readout of the raw heads: Brier | 0.2531 | 0.2576 | 0.2643 |
| Gaussian readout of the raw heads: ECE | 0.0460 | 0.0608 | 0.1017 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 145.58 | 178.71 | 208.72 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.81 | 131.31 |
| MAE ($), raw heads | 94.77 | 117.79 | 139.14 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0418 | -0.0731 | -0.1187 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0376 | -0.0644 | -0.1096 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0040 | -0.0323 | -0.0422 |
| corr, Spearman, raw heads | 0.0215 | -0.0043 | -0.0121 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -7.32 | -13.11 | -14.88 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.2920 | 0.2573 | 0.3341 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.93 | 84.69 | 98.42 |
| CRPSS vs constant variance | 0.1381 | 0.1410 | 0.1329 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2230 | 6.4090 | 6.5820 |
| PIT KS | 0.0957 | 0.0840 | 0.0927 |
| var / err^2 Spearman | 0.4678 | 0.4748 | 0.4943 |
| coverage of the 90% interval | 0.8811 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.54 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0431 | [0.0110, 0.0762] | WORKS |
| h1 | 0.0241 | [-0.0183, 0.0640] | NOISE |
| h2 | 0.0574 | [0.0064, 0.1062] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7490 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7668 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5626 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7000 | 0.7674 | 0.6892 | 0.5509 |
| expected if the two signs were independent | 0.6541 | 0.7237 | 0.6582 | 0.5093 |

- P(up) unanimity (all three horizons call the same side): 0.8771

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0262 vs 0.0327 (-0.0065): does not beat, noise (boot z -0.49) | 0.0127 vs 0.0296 (-0.0169): does not beat, noise (boot z -0.94) | 0.0001 vs 0.0107 (-0.0106): does not beat, noise (boot z -0.55) |
| logreg_lags | direction/auc | 0.5302 vs 0.5254 (+0.0047): beats, noise (boot z +0.77) | 0.5134 vs 0.5321 (-0.0187): does not beat, noise (boot z -1.59) | 0.5316 vs 0.5523 (-0.0207): does not beat, noise (boot z -1.34) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +0.97) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0127 vs 0.0225 (+0.0099): beats, noise (boot z +1.85) | 0.0104 vs 0.0291 (+0.0188): beats (boot z +2.08) | 0.0114 vs 0.0299 (+0.0185): beats (boot z +1.98) |
| logreg_lags | direction/acc | 0.5056 vs 0.5040 (+0.0016): beats, noise (DM z +0.33) | 0.4935 vs 0.4961 (-0.0026): does not beat, noise (DM z -0.75) | 0.4893 vs 0.4912 (-0.0019): does not beat, noise (DM z -0.60) |
| logreg_lags | direction/bal_acc | 0.5097 vs 0.5090 (+0.0007): beats, noise (boot z +0.14) | 0.5028 vs 0.5056 (-0.0029): does not beat, noise (boot z -0.73) | 0.5000 vs 0.5019 (-0.0019): does not beat, noise (boot z -0.56) |
| contrarian | direction/mcc | 0.0262 vs 0.0307 (-0.0045): does not beat, noise (boot z -0.18) | 0.0127 vs 0.0375 (-0.0248): does not beat, noise (boot z -1.12) | 0.0001 vs 0.0584 (-0.0584): does not beat, significantly worse (boot z -2.39) |
| contrarian | direction/auc | 0.5302 vs 0.5223 (+0.0079): beats, noise (boot z +0.66) | 0.5134 vs 0.5451 (-0.0317): does not beat, significantly worse (boot z -2.36) | 0.5316 vs 0.5628 (-0.0312): does not beat, noise (boot z -1.54) |
| contrarian | direction/brier | 0.2498 vs 0.2502 (+0.0005): beats, noise (DM z +1.48) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0127 vs 0.0223 (+0.0096): beats, noise (boot z +1.65) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.93) | 0.0114 vs 0.0277 (+0.0163): beats (boot z +2.06) |
| contrarian | direction/acc | 0.5056 vs 0.4964 (+0.0092): beats, noise (DM z +1.20) | 0.4935 vs 0.4923 (+0.0012): beats, noise (DM z +0.29) | 0.4893 vs 0.4949 (-0.0056): does not beat, noise (DM z -1.28) |
| contrarian | direction/bal_acc | 0.5097 vs 0.5023 (+0.0073): beats, noise (boot z +1.03) | 0.5028 vs 0.5025 (+0.0003): beats, noise (boot z +0.07) | 0.5000 vs 0.5060 (-0.0060): does not beat, noise (boot z -1.40) |
| class_prior | direction/mcc | 0.0262 vs 0.0000 (+0.0262): beats, noise (boot z +1.38) | 0.0127 vs 0.0000 (+0.0127): beats, noise (boot z +0.64) | 0.0001 vs 0.0000 (+0.0001): beats, noise (boot z +0.00) |
| class_prior | direction/auc | 0.5302 vs 0.5000 (+0.0302): beats (boot z +2.68) | 0.5134 vs 0.5000 (+0.0134): beats, noise (boot z +0.90) | 0.5316 vs 0.5000 (+0.0316): beats, noise (boot z +1.74) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0007): beats (DM z +2.16) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0127 vs 0.0220 (+0.0094): beats, noise (boot z +1.55) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.86) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.83) |
| class_prior | direction/acc | 0.5056 vs 0.4940 (+0.0116): beats, noise (DM z +1.51) | 0.4935 vs 0.4897 (+0.0038): beats, noise (DM z +0.86) | 0.4893 vs 0.4886 (+0.0007): beats, noise (DM z +0.16) |
| class_prior | direction/bal_acc | 0.5097 vs 0.5000 (+0.0097): beats, noise (boot z +1.38) | 0.5028 vs 0.5000 (+0.0028): beats, noise (boot z +0.64) | 0.5000 vs 0.5000 (+0.0000): beats, noise (boot z +0.00) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 69.93 vs 81.14 (+11.21, +13.81%): beats (DM z +27.54) | 84.69 vs 98.59 (+13.90, +14.10%): beats (DM z +21.95) | 98.42 vs 113.51 (+15.09, +13.29%): beats (DM z +20.05) |
| const_var | variance/nll | 6.2230 vs 6.5293 (+0.3063): beats (DM z +20.43) | 6.4090 vs 6.7201 (+0.3111): beats (DM z +15.66) | 6.5820 vs 6.8607 (+0.2787): beats (DM z +14.25) |
| const_var | variance/pit_ks | 0.0957 vs 0.1771 (+0.0813): beats (boot z +9.92) | 0.0840 vs 0.1768 (+0.0928): beats (boot z +9.31) | 0.0927 vs 0.1837 (+0.0910): beats (boot z +9.76) |
| const_var | variance/corr_var_err2_spearman | 0.4678 vs 0.0000 (+0.4678): beats (boot z +20.61) | 0.4748 vs 0.0000 (+0.4748): beats (boot z +20.66) | 0.4943 vs 0.0000 (+0.4943): beats (boot z +19.73) |
| rv_gauss | variance/crps | 69.93 vs 68.03 (-1.91, -2.80%): does not beat, significantly worse (DM z -7.91) | 84.69 vs 83.02 (-1.67, -2.01%): does not beat, significantly worse (DM z -5.24) | 98.42 vs 95.28 (-3.14, -3.30%): does not beat, significantly worse (DM z -6.52) |
| rv_gauss | variance/nll | 6.2230 vs 6.2109 (-0.0121): does not beat, noise (DM z -0.30) | 6.4090 vs 6.4079 (-0.0011): does not beat, noise (DM z -0.03) | 6.5820 vs 6.5370 (-0.0450): does not beat, noise (DM z -1.04) |
| rv_gauss | variance/pit_ks | 0.0957 vs 0.0317 (-0.0640): does not beat, significantly worse (boot z -7.11) | 0.0840 vs 0.0352 (-0.0488): does not beat, significantly worse (boot z -4.80) | 0.0927 vs 0.0321 (-0.0606): does not beat, significantly worse (boot z -5.17) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4678 vs 0.4709 (-0.0031): does not beat, noise (boot z -0.52) | 0.4748 vs 0.4708 (+0.0039): beats, noise (boot z +0.53) | 0.4943 vs 0.4833 (+0.0109): beats, noise (boot z +1.50) |
| har | variance/crps | 69.93 vs 67.62 (-2.31, -3.42%): does not beat, significantly worse (DM z -10.36) | 84.69 vs 82.51 (-2.18, -2.64%): does not beat, significantly worse (DM z -7.81) | 98.42 vs 94.65 (-3.77, -3.98%): does not beat, significantly worse (DM z -8.86) |
| har | variance/nll | 6.2230 vs 6.1640 (-0.0590): does not beat, significantly worse (DM z -2.07) | 6.4090 vs 6.3525 (-0.0565): does not beat, noise (DM z -1.68) | 6.5820 vs 6.4776 (-0.1044): does not beat, significantly worse (DM z -2.96) |
| har | variance/pit_ks | 0.0957 vs 0.0251 (-0.0706): does not beat, significantly worse (boot z -8.03) | 0.0840 vs 0.0237 (-0.0603): does not beat, significantly worse (boot z -5.92) | 0.0927 vs 0.0211 (-0.0716): does not beat, significantly worse (boot z -6.18) |
| har | variance/corr_var_err2_spearman | 0.4678 vs 0.4888 (-0.0210): does not beat, significantly worse (boot z -3.07) | 0.4748 vs 0.4863 (-0.0115): does not beat, noise (boot z -1.56) | 0.4943 vs 0.4975 (-0.0032): does not beat, noise (boot z -0.46) |

## Backtest (costs included)

- n_trades: 930
- total_return: 0.0546
- sharpe_net: 7.1158
- sharpe_gross: 7.1158
- sortino: 10.0670
- max_drawdown: 0.0238
- hit_rate: 0.6011
- hit_rate_gross: 0.6011
- profit_factor: 1.1186
- avg_hold_bars: 5.7237
- exposure: 0.3584
- turnover: 1921.0475
- fees_paid: 0.0000
- traded_notional: 19210518.3374
- breakeven_cost_bps: 0.5682
- gross_edge_per_trade_bps: 0.5822
- costs_paid: 0.0000
- gross_pnl: 545.7378
- net_pnl: 545.7378

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 52.9341, indicator 300.3777 (clip 20).
Clipped steps over the run: main 22.0000, indicator 22.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 6.4171 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.1118 / 4.9159 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.9190 / 8.8851 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 34.6793 / 66.9643 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.6558 / 7.5142 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 17.7089 / 44.9529 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.1402 / 29.8915 | 5.0000 / 1.0000 | 11.6% / 2.3% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 25.5689 / 300.3777 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 49.5782 / 165.1368 | 7.0000 / 8.0000 | 16.3% / 18.6% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 52.9341 / 74.0957 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.806 (corr skip/tower=0.090), h1=0.607 (corr skip/tower=0.004), h2=0.487 (corr skip/tower=0.027).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.362, long_above 0.5003, short_below 0.4857, median 0.4932. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.46% | +7.12 | +2.38% | 930 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.21% .. +5.01%) | -0.28% | -0.48 | | |

The random null enters at the strategy's rate (0.0976 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 96% of its seeds on net return, 92% on net Sharpe and 96% on gross return.
