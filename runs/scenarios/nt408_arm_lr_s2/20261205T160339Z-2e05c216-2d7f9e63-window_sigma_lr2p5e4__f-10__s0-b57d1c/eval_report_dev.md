# Evaluation report - dev split - run `20261205T160339Z-2e05c216-2d7f9e63-window_sigma_lr2p5e4__f-10__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.2394 | 0.1347 | 0.1114 |
| accuracy | 0.5157 | 0.5085 | 0.5097 |
| balanced accuracy | 0.5189 | 0.5160 | 0.5186 |
| precision (up) | 0.5454 | 0.5698 | 0.5948 |
| recall / sensitivity (up) | 0.2580 | 0.1504 | 0.1295 |
| specificity (down) | 0.7797 | 0.8816 | 0.9077 |
| F1 (up) | 0.3503 | 0.2380 | 0.2127 |
| MCC | 0.0442 | 0.0469 | 0.0591 |
| AUC | 0.5373 | 0.5607 | 0.5798 |
| AUC unmasked (every bar that moved, no deadband) | 0.5258 | 0.5547 | 0.5657 |
| Brier | 0.2495 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0141 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 1136 / 947 / 3352 / 3267 | 743 / 561 / 4179 / 4197 | 690 / 470 / 4620 / 4637 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.1394 | 0.2006 | 0.2800 |
| Gaussian readout of the raw heads: MCC | 0.0426 | 0.0676 | 0.0647 |
| Gaussian readout of the raw heads: AUC | 0.5296 | 0.5454 | 0.5563 |
| Gaussian readout of the raw heads: Brier | 0.2545 | 0.2542 | 0.2518 |
| Gaussian readout of the raw heads: ECE | 0.0627 | 0.0695 | 0.0608 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 143.25 | 174.32 | 198.84 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.83 | 113.81 | 131.31 |
| MAE ($), raw heads | 93.63 | 115.21 | 132.11 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0088 | -0.0210 | -0.0152 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0011 | -0.0110 | -0.0086 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0383 | 0.0198 | 0.0449 |
| corr, Spearman, raw heads | 0.0333 | 0.0476 | 0.0706 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -10.55 | -14.26 | -12.28 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.1147 | 0.1753 | 0.2517 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.12 | 83.08 | 95.25 |
| CRPSS vs constant variance | 0.1604 | 0.1573 | 0.1609 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.1219 | 6.3235 | 6.4612 |
| PIT KS | 0.0358 | 0.0346 | 0.0253 |
| var / err^2 Spearman | 0.4731 | 0.4734 | 0.4849 |
| coverage of the 90% interval | 0.8811 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.54 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0167 | [-0.0128, 0.0440] | NOISE |
| h1 | 0.0698 | [0.0371, 0.0995] | WORKS |
| h2 | 0.0937 | [0.0575, 0.1311] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7518 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.6538 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5028 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7253 | 0.7954 | 0.7637 | 0.5939 |
| expected if the two signs were independent | 0.7043 | 0.7462 | 0.7004 | 0.5448 |

- P(up) unanimity (all three horizons call the same side): 0.7972

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0442 vs 0.0327 (+0.0115): beats, noise (boot z +0.70) | 0.0469 vs 0.0296 (+0.0173): beats, noise (boot z +0.96) | 0.0591 vs 0.0107 (+0.0484): beats (boot z +2.21) |
| logreg_lags | direction/auc | 0.5373 vs 0.5254 (+0.0118): beats (boot z +2.99) | 0.5607 vs 0.5321 (+0.0286): beats (boot z +4.84) | 0.5798 vs 0.5523 (+0.0275): beats (boot z +3.33) |
| logreg_lags | direction/brier | 0.2495 vs 0.2501 (+0.0006): beats (DM z +2.18) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0141 vs 0.0225 (+0.0084): beats, noise (boot z +1.34) | 0.0104 vs 0.0291 (+0.0188): beats, noise (boot z +1.40) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.15) |
| logreg_lags | direction/acc | 0.5157 vs 0.5040 (+0.0117): beats, noise (DM z +1.64) | 0.5085 vs 0.4961 (+0.0124): beats (DM z +2.10) | 0.5097 vs 0.4912 (+0.0185): beats (DM z +2.93) |
| logreg_lags | direction/bal_acc | 0.5189 vs 0.5090 (+0.0098): beats, noise (boot z +1.63) | 0.5160 vs 0.5056 (+0.0104): beats, noise (boot z +1.93) | 0.5186 vs 0.5019 (+0.0167): beats (boot z +2.74) |
| contrarian | direction/mcc | 0.0442 vs 0.0307 (+0.0135): beats, noise (boot z +0.57) | 0.0469 vs 0.0375 (+0.0095): beats, noise (boot z +0.40) | 0.0591 vs 0.0584 (+0.0007): beats, noise (boot z +0.03) |
| contrarian | direction/auc | 0.5373 vs 0.5223 (+0.0150): beats, noise (boot z +1.30) | 0.5607 vs 0.5451 (+0.0156): beats, noise (boot z +1.68) | 0.5798 vs 0.5628 (+0.0170): beats, noise (boot z +1.43) |
| contrarian | direction/brier | 0.2495 vs 0.2502 (+0.0007): beats (DM z +2.50) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0141 vs 0.0223 (+0.0082): beats, noise (boot z +1.23) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.29) | 0.0114 vs 0.0277 (+0.0163): beats, noise (boot z +1.09) |
| contrarian | direction/acc | 0.5157 vs 0.4964 (+0.0193): beats (DM z +2.07) | 0.5085 vs 0.4923 (+0.0162): beats (DM z +2.39) | 0.5097 vs 0.4949 (+0.0149): beats (DM z +2.10) |
| contrarian | direction/bal_acc | 0.5189 vs 0.5023 (+0.0165): beats (boot z +2.24) | 0.5160 vs 0.5025 (+0.0135): beats (boot z +2.30) | 0.5186 vs 0.5060 (+0.0126): beats, noise (boot z +1.83) |
| class_prior | direction/mcc | 0.0442 vs 0.0000 (+0.0442): beats (boot z +2.63) | 0.0469 vs 0.0000 (+0.0469): beats (boot z +2.74) | 0.0591 vs 0.0000 (+0.0591): beats (boot z +2.68) |
| class_prior | direction/auc | 0.5373 vs 0.5000 (+0.0373): beats (boot z +3.63) | 0.5607 vs 0.5000 (+0.0607): beats (boot z +5.03) | 0.5798 vs 0.5000 (+0.0798): beats (boot z +5.04) |
| class_prior | direction/brier | 0.2495 vs 0.2504 (+0.0010): beats (DM z +3.09) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0141 vs 0.0220 (+0.0079): beats, noise (boot z +1.16) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.26) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.02) |
| class_prior | direction/acc | 0.5157 vs 0.4940 (+0.0217): beats (DM z +2.32) | 0.5085 vs 0.4897 (+0.0188): beats (DM z +2.73) | 0.5097 vs 0.4886 (+0.0211): beats (DM z +2.96) |
| class_prior | direction/bal_acc | 0.5189 vs 0.5000 (+0.0189): beats (boot z +2.62) | 0.5160 vs 0.5000 (+0.0160): beats (boot z +2.77) | 0.5186 vs 0.5000 (+0.0186): beats (boot z +2.74) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (+0.00, +0.00%): does not beat | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.83 vs 92.83 (+0.00, +0.00%): does not beat | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.25, +0.17%): beats, noise (DM z +1.65) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.83 vs 93.12 (+0.30, +0.32%): beats (DM z +2.30) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 68.12 vs 81.14 (+13.02, +16.04%): beats (DM z +23.19) | 83.08 vs 98.59 (+15.51, +15.73%): beats (DM z +18.98) | 95.25 vs 113.51 (+18.26, +16.09%): beats (DM z +16.87) |
| const_var | variance/nll | 6.1219 vs 6.5293 (+0.4074): beats (DM z +15.16) | 6.3235 vs 6.7201 (+0.3966): beats (DM z +11.63) | 6.4612 vs 6.8607 (+0.3995): beats (DM z +10.18) |
| const_var | variance/pit_ks | 0.0358 vs 0.1771 (+0.1412): beats (boot z +14.76) | 0.0346 vs 0.1768 (+0.1422): beats (boot z +11.86) | 0.0253 vs 0.1837 (+0.1584): beats (boot z +13.13) |
| const_var | variance/corr_var_err2_spearman | 0.4731 vs 0.0000 (+0.4731): beats (boot z +20.42) | 0.4734 vs 0.0000 (+0.4734): beats (boot z +19.34) | 0.4849 vs 0.0000 (+0.4849): beats (boot z +18.54) |
| rv_gauss | variance/crps | 68.12 vs 68.03 (-0.09, -0.14%): does not beat, noise (DM z -0.85) | 83.08 vs 83.02 (-0.06, -0.08%): does not beat, noise (DM z -0.40) | 95.25 vs 95.28 (+0.03, +0.03%): beats, noise (DM z +0.16) |
| rv_gauss | variance/nll | 6.1219 vs 6.2109 (+0.0890): beats (DM z +3.00) | 6.3235 vs 6.4079 (+0.0845): beats (DM z +3.39) | 6.4612 vs 6.5370 (+0.0758): beats (DM z +3.24) |
| rv_gauss | variance/pit_ks | 0.0358 vs 0.0317 (-0.0041): does not beat, noise (boot z -0.53) | 0.0346 vs 0.0352 (+0.0006): beats, noise (boot z +0.06) | 0.0253 vs 0.0321 (+0.0068): beats, noise (boot z +0.68) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4731 vs 0.4709 (+0.0021): beats, noise (boot z +0.89) | 0.4734 vs 0.4708 (+0.0025): beats, noise (boot z +1.47) | 0.4849 vs 0.4833 (+0.0016): beats, noise (boot z +1.24) |
| har | variance/crps | 68.12 vs 67.62 (-0.50, -0.74%): does not beat, significantly worse (DM z -3.36) | 83.08 vs 82.51 (-0.58, -0.70%): does not beat, significantly worse (DM z -2.68) | 95.25 vs 94.65 (-0.60, -0.63%): does not beat, significantly worse (DM z -2.31) |
| har | variance/nll | 6.1219 vs 6.1640 (+0.0421): beats (DM z +2.14) | 6.3235 vs 6.3525 (+0.0291): beats, noise (DM z +1.43) | 6.4612 vs 6.4776 (+0.0164): beats, noise (DM z +0.89) |
| har | variance/pit_ks | 0.0358 vs 0.0251 (-0.0108): does not beat, noise (boot z -1.51) | 0.0346 vs 0.0237 (-0.0109): does not beat, noise (boot z -1.28) | 0.0253 vs 0.0211 (-0.0042): does not beat, noise (boot z -0.45) |
| har | variance/corr_var_err2_spearman | 0.4731 vs 0.4888 (-0.0157): does not beat, significantly worse (boot z -2.60) | 0.4734 vs 0.4863 (-0.0129): does not beat, significantly worse (boot z -2.17) | 0.4849 vs 0.4975 (-0.0125): does not beat, significantly worse (boot z -1.99) |

## Backtest (costs included)

- n_trades: 1094
- total_return: 0.0482
- sharpe_net: 6.9186
- sharpe_gross: 6.9186
- sortino: 9.7161
- max_drawdown: 0.0210
- hit_rate: 0.5914
- hit_rate_gross: 0.5914
- profit_factor: 1.1144
- avg_hold_bars: 5.5521
- exposure: 0.4090
- turnover: 2267.1320
- fees_paid: 0.0000
- traded_notional: 22671197.5859
- breakeven_cost_bps: 0.4255
- gross_edge_per_trade_bps: 0.4382
- costs_paid: 0.0000
- gross_pnl: 482.3145
- net_pnl: 482.3145

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 28.5853, indicator 160.8902 (clip 20).
Clipped steps over the run: main 3.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.5853 / 160.8902 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.6741 / 11.5856 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.2185 / 38.7869 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.3030 / 15.2945 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 4.3631 / 6.8627 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.9442 / 25.8657 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.4948 / 26.2999 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 10.9087 / 40.7203 | 0.0000 / 4.0000 | 0.0% / 9.3% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 18.6225 / 24.6232 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 22.7916 / 26.7128 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.997 (corr skip/tower=0.050), h1=0.962 (corr skip/tower=0.282), h2=0.928 (corr skip/tower=0.334).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2161, long_above 0.5058, short_below 0.4768, median 0.4912. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.82% | +6.92 | +2.10% | 1094 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.18% .. +6.62%) | -0.45% | -0.69 | | |

The random null enters at the strategy's rate (0.1246 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 92% of its seeds on net return, 90% on net Sharpe and 92% on gross return.
