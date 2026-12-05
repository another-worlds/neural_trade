# Evaluation report - dev split - run `20261205T154005Z-ff120b48-7c924bad-control_lr5e4__f-10__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.1563 | 0.0564 | 0.0351 |
| accuracy | 0.5044 | 0.4952 | 0.4909 |
| balanced accuracy | 0.5085 | 0.5044 | 0.5015 |
| precision (up) | 0.5331 | 0.5495 | 0.5328 |
| recall / sensitivity (up) | 0.1647 | 0.0607 | 0.0366 |
| specificity (down) | 0.8523 | 0.9481 | 0.9664 |
| F1 (up) | 0.2516 | 0.1094 | 0.0685 |
| MCC | 0.0233 | 0.0191 | 0.0082 |
| AUC | 0.5314 | 0.5169 | 0.5353 |
| AUC unmasked (every bar that moved, no deadband) | 0.5252 | 0.5275 | 0.5361 |
| Brier | 0.2498 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0131 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 725 / 635 / 3664 / 3678 | 300 / 246 / 4494 / 4640 | 195 / 171 / 4919 / 5132 |
| Gaussian readout: calls up | 0.3427 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0311 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5189 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0126 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3427 | 0.3065 | 0.3986 |
| Gaussian readout of the raw heads: MCC | 0.0311 | 0.0416 | -0.0044 |
| Gaussian readout of the raw heads: AUC | 0.5189 | 0.5086 | 0.5000 |
| Gaussian readout of the raw heads: Brier | 0.2534 | 0.2570 | 0.2635 |
| Gaussian readout of the raw heads: ECE | 0.0469 | 0.0577 | 0.0974 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.63 | 172.52 | 197.34 |
| RMSE ($), raw heads | 145.71 | 178.71 | 208.65 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.82 | 113.81 | 131.31 |
| MAE ($), raw heads | 94.80 | 117.62 | 138.88 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0437 | -0.0730 | -0.1179 |
| EV, served | 0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0408 | -0.0677 | -0.1143 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0015 | -0.0238 | -0.0371 |
| corr, Spearman, raw heads | 0.0227 | 0.0060 | -0.0024 |
| mean predicted ($), served | -0.03 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -5.81 | -9.74 | -8.38 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.3497 | 0.3134 | 0.4029 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0050 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.88 | 84.65 | 98.41 |
| CRPSS vs constant variance | 0.1388 | 0.1414 | 0.1331 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.2211 | 6.4097 | 6.5826 |
| PIT KS | 0.0953 | 0.0827 | 0.0925 |
| var / err^2 Spearman | 0.4677 | 0.4734 | 0.4930 |
| coverage of the 90% interval | 0.8812 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.52 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0473 | [0.0150, 0.0805] | WORKS |
| h1 | 0.0274 | [-0.0152, 0.0678] | NOISE |
| h2 | 0.0680 | [0.0180, 0.1154] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.005 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7298 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7647 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5431 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6497 | 0.7177 | 0.6253 | 0.4926 |
| expected if the two signs were independent | 0.6131 | 0.6702 | 0.5917 | 0.4550 |

- P(up) unanimity (all three horizons call the same side): 0.8842

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0233 vs 0.0327 (-0.0094): does not beat, noise (boot z -0.73) | 0.0191 vs 0.0296 (-0.0105): does not beat, noise (boot z -0.60) | 0.0082 vs 0.0107 (-0.0025): does not beat, noise (boot z -0.12) |
| logreg_lags | direction/auc | 0.5314 vs 0.5254 (+0.0059): beats, noise (boot z +1.01) | 0.5169 vs 0.5321 (-0.0152): does not beat, noise (boot z -1.29) | 0.5353 vs 0.5523 (-0.0170): does not beat, noise (boot z -1.12) |
| logreg_lags | direction/brier | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +1.05) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0131 vs 0.0225 (+0.0094): beats (boot z +2.01) | 0.0104 vs 0.0291 (+0.0188): beats (boot z +1.99) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.92) |
| logreg_lags | direction/acc | 0.5044 vs 0.5040 (+0.0003): beats, noise (DM z +0.07) | 0.4952 vs 0.4961 (-0.0008): does not beat, noise (DM z -0.23) | 0.4909 vs 0.4912 (-0.0003): does not beat, noise (DM z -0.08) |
| logreg_lags | direction/bal_acc | 0.5085 vs 0.5090 (-0.0005): does not beat, noise (boot z -0.12) | 0.5044 vs 0.5056 (-0.0012): does not beat, noise (boot z -0.31) | 0.5015 vs 0.5019 (-0.0004): does not beat, noise (boot z -0.10) |
| contrarian | direction/mcc | 0.0233 vs 0.0307 (-0.0074): does not beat, noise (boot z -0.30) | 0.0191 vs 0.0375 (-0.0183): does not beat, noise (boot z -0.81) | 0.0082 vs 0.0584 (-0.0503): does not beat, significantly worse (boot z -1.98) |
| contrarian | direction/auc | 0.5314 vs 0.5223 (+0.0091): beats, noise (boot z +0.76) | 0.5169 vs 0.5451 (-0.0282): does not beat, significantly worse (boot z -2.10) | 0.5353 vs 0.5628 (-0.0275): does not beat, noise (boot z -1.37) |
| contrarian | direction/brier | 0.2498 vs 0.2502 (+0.0005): beats, noise (DM z +1.57) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0131 vs 0.0223 (+0.0092): beats, noise (boot z +1.76) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.84) | 0.0114 vs 0.0277 (+0.0163): beats (boot z +1.97) |
| contrarian | direction/acc | 0.5044 vs 0.4964 (+0.0079): beats, noise (DM z +1.05) | 0.4952 vs 0.4923 (+0.0030): beats, noise (DM z +0.64) | 0.4909 vs 0.4949 (-0.0039): does not beat, noise (DM z -0.81) |
| contrarian | direction/bal_acc | 0.5085 vs 0.5023 (+0.0061): beats, noise (boot z +0.88) | 0.5044 vs 0.5025 (+0.0019): beats, noise (boot z +0.44) | 0.5015 vs 0.5060 (-0.0045): does not beat, noise (boot z -0.94) |
| class_prior | direction/mcc | 0.0233 vs 0.0000 (+0.0233): beats, noise (boot z +1.23) | 0.0191 vs 0.0000 (+0.0191): beats, noise (boot z +0.96) | 0.0082 vs 0.0000 (+0.0082): beats, noise (boot z +0.31) |
| class_prior | direction/auc | 0.5314 vs 0.5000 (+0.0314): beats (boot z +2.81) | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.13) | 0.5353 vs 0.5000 (+0.0353): beats, noise (boot z +1.95) |
| class_prior | direction/brier | 0.2498 vs 0.2504 (+0.0007): beats (DM z +2.26) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0131 vs 0.0220 (+0.0089): beats, noise (boot z +1.64) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.77) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.76) |
| class_prior | direction/acc | 0.5044 vs 0.4940 (+0.0103): beats, noise (DM z +1.36) | 0.4952 vs 0.4897 (+0.0056): beats, noise (DM z +1.14) | 0.4909 vs 0.4886 (+0.0023): beats, noise (DM z +0.47) |
| class_prior | direction/bal_acc | 0.5085 vs 0.5000 (+0.0085): beats, noise (boot z +1.24) | 0.5044 vs 0.5000 (+0.0044): beats, noise (boot z +0.97) | 0.5015 vs 0.5000 (+0.0015): beats, noise (boot z +0.31) |
| zero_delta | delta/rmse | 142.63 vs 142.63 (-0.00, -0.00%): does not beat, noise (DM z -0.07) | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.82 vs 92.83 (+0.00, +0.00%): beats, noise (DM z +0.74) | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.63 vs 142.87 (+0.24, +0.17%): beats, noise (DM z +1.66) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.82 vs 93.12 (+0.30, +0.32%): beats (DM z +2.32) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 69.88 vs 81.14 (+11.26, +13.88%): beats (DM z +27.40) | 84.65 vs 98.59 (+13.94, +14.14%): beats (DM z +21.88) | 98.41 vs 113.51 (+15.11, +13.31%): beats (DM z +20.04) |
| const_var | variance/nll | 6.2211 vs 6.5293 (+0.3082): beats (DM z +19.46) | 6.4097 vs 6.7201 (+0.3104): beats (DM z +14.90) | 6.5826 vs 6.8607 (+0.2781): beats (DM z +13.79) |
| const_var | variance/pit_ks | 0.0953 vs 0.1771 (+0.0817): beats (boot z +9.78) | 0.0827 vs 0.1768 (+0.0941): beats (boot z +9.47) | 0.0925 vs 0.1837 (+0.0912): beats (boot z +9.72) |
| const_var | variance/corr_var_err2_spearman | 0.4677 vs 0.0000 (+0.4677): beats (boot z +20.44) | 0.4734 vs 0.0000 (+0.4734): beats (boot z +20.42) | 0.4930 vs 0.0000 (+0.4930): beats (boot z +19.47) |
| rv_gauss | variance/crps | 69.88 vs 68.03 (-1.85, -2.72%): does not beat, significantly worse (DM z -7.81) | 84.65 vs 83.02 (-1.63, -1.96%): does not beat, significantly worse (DM z -5.17) | 98.41 vs 95.28 (-3.13, -3.28%): does not beat, significantly worse (DM z -6.49) |
| rv_gauss | variance/nll | 6.2211 vs 6.2109 (-0.0102): does not beat, noise (DM z -0.26) | 6.4097 vs 6.4079 (-0.0017): does not beat, noise (DM z -0.04) | 6.5826 vs 6.5370 (-0.0456): does not beat, noise (DM z -1.08) |
| rv_gauss | variance/pit_ks | 0.0953 vs 0.0317 (-0.0636): does not beat, significantly worse (boot z -7.13) | 0.0827 vs 0.0352 (-0.0476): does not beat, significantly worse (boot z -4.68) | 0.0925 vs 0.0321 (-0.0604): does not beat, significantly worse (boot z -5.15) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4677 vs 0.4709 (-0.0032): does not beat, noise (boot z -0.54) | 0.4734 vs 0.4708 (+0.0026): beats, noise (boot z +0.35) | 0.4930 vs 0.4833 (+0.0097): beats, noise (boot z +1.35) |
| har | variance/crps | 69.88 vs 67.62 (-2.26, -3.34%): does not beat, significantly worse (DM z -10.24) | 84.65 vs 82.51 (-2.14, -2.59%): does not beat, significantly worse (DM z -7.74) | 98.41 vs 94.65 (-3.75, -3.96%): does not beat, significantly worse (DM z -8.82) |
| har | variance/nll | 6.2211 vs 6.1640 (-0.0571): does not beat, significantly worse (DM z -2.07) | 6.4097 vs 6.3525 (-0.0572): does not beat, noise (DM z -1.77) | 6.5826 vs 6.4776 (-0.1050): does not beat, significantly worse (DM z -3.04) |
| har | variance/pit_ks | 0.0953 vs 0.0251 (-0.0702): does not beat, significantly worse (boot z -8.04) | 0.0827 vs 0.0237 (-0.0590): does not beat, significantly worse (boot z -5.81) | 0.0925 vs 0.0211 (-0.0714): does not beat, significantly worse (boot z -6.15) |
| har | variance/corr_var_err2_spearman | 0.4677 vs 0.4888 (-0.0210): does not beat, significantly worse (boot z -3.09) | 0.4734 vs 0.4863 (-0.0129): does not beat, noise (boot z -1.73) | 0.4930 vs 0.4975 (-0.0044): does not beat, noise (boot z -0.63) |

## Backtest (costs included)

- n_trades: 926
- total_return: 0.0369
- sharpe_net: 4.8979
- sharpe_gross: 4.8979
- sortino: 6.8649
- max_drawdown: 0.0232
- hit_rate: 0.6015
- hit_rate_gross: 0.6015
- profit_factor: 1.0781
- avg_hold_bars: 5.7516
- exposure: 0.3586
- turnover: 1896.6347
- fees_paid: 0.0000
- traded_notional: 18966521.6713
- breakeven_cost_bps: 0.3895
- gross_edge_per_trade_bps: 0.4033
- costs_paid: 0.0000
- gross_pnl: 369.3487
- net_pnl: 369.3487

## Training health

10 epoch(s). Pre-clip gradient norm maximum over the run: main 62.8468, indicator 460.1679 (clip 20).
Clipped steps over the run: main 17.0000, indicator 14.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8083 / 18.1852 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.7828 / 3.5217 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.8876 / 5.5024 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 5.6711 / 247.2865 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 23.0630 / 81.9974 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 37.0071 / 460.1679 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.0672 / 31.5446 | 3.0000 / 1.0000 | 7.0% / 2.3% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.3671 / 79.1208 | 7.0000 / 4.0000 | 16.3% / 9.3% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.4872 / 32.0328 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3888.0000 / 4053.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |
| 9 | 62.8468 / 147.2246 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3857.0000 / 4040.0000 / 4196.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.792 (corr skip/tower=0.121), h1=0.585 (corr skip/tower=0.067), h2=0.475 (corr skip/tower=0.077).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3604, long_above 0.5001, short_below 0.4852, median 0.4928. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.69% | +4.90 | +2.32% | 926 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.29% .. +4.97%) | -0.29% | -0.51 | | |

The random null enters at the strategy's rate (0.0972 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 87% of its seeds on net return, 79% on net Sharpe and 87% on gross return.
