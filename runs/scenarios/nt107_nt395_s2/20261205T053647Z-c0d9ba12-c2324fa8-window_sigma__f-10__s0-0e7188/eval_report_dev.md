# Evaluation report - dev split - run `20261205T053647Z-c0d9ba12-c2324fa8-window_sigma__f-10__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.2712 | 0.1620 | 0.1632 |
| accuracy | 0.5179 | 0.5134 | 0.5182 |
| balanced accuracy | 0.5207 | 0.5204 | 0.5259 |
| precision (up) | 0.5441 | 0.5733 | 0.5906 |
| recall / sensitivity (up) | 0.2916 | 0.1820 | 0.1885 |
| specificity (down) | 0.7497 | 0.8589 | 0.8633 |
| F1 (up) | 0.3797 | 0.2763 | 0.2858 |
| MCC | 0.0465 | 0.0554 | 0.0700 |
| AUC | 0.5409 | 0.5571 | 0.5718 |
| AUC unmasked (every bar that moved, no deadband) | 0.5295 | 0.5517 | 0.5599 |
| Brier | 0.2494 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0128 | 0.0134 | 0.0182 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 1284 / 1076 / 3223 / 3119 | 899 / 669 / 4071 / 4041 | 1004 / 696 / 4394 / 4323 |
| Gaussian readout: calls up | 0.2121 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0242 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5105 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0093 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2121 | 0.3947 | 0.4602 |
| Gaussian readout of the raw heads: MCC | 0.0242 | 0.0385 | 0.0522 |
| Gaussian readout of the raw heads: AUC | 0.5105 | 0.5246 | 0.5336 |
| Gaussian readout of the raw heads: Brier | 0.2533 | 0.2530 | 0.2534 |
| Gaussian readout of the raw heads: ECE | 0.0484 | 0.0447 | 0.0482 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.68 | 172.52 | 197.34 |
| RMSE ($), raw heads | 143.93 | 174.53 | 200.16 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.85 | 113.81 | 131.31 |
| MAE ($), raw heads | 93.79 | 115.18 | 133.11 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0007 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0184 | -0.0234 | -0.0288 |
| EV, served | -0.0006 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0139 | -0.0215 | -0.0288 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0345 | -0.0123 | 0.0171 |
| corr, Spearman, raw heads | -0.0161 | 0.0169 | 0.0440 |
| mean predicted ($), served | -0.65 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -7.65 | -4.99 | 0.11 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.1759 | 0.3498 | 0.4194 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0852 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.08 | 83.02 | 95.28 |
| CRPSS vs constant variance | 0.1610 | 0.1579 | 0.1606 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.1225 | 6.3208 | 6.4601 |
| PIT KS | 0.0370 | 0.0370 | 0.0322 |
| var / err^2 Spearman | 0.4724 | 0.4731 | 0.4845 |
| coverage of the 90% interval | 0.8818 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 391.03 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0344 | [0.0050, 0.0627] | WORKS |
| h1 | 0.0595 | [0.0317, 0.0881] | WORKS |
| h2 | 0.0619 | [0.0268, 0.0959] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.085 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6888 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7639 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.5645 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7222 | 0.7071 | 0.6882 | 0.5175 |
| expected if the two signs were independent | 0.6552 | 0.6063 | 0.5571 | 0.4148 |

- P(up) unanimity (all three horizons call the same side): 0.7939

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0465 vs 0.0327 (+0.0137): beats, noise (boot z +0.76) | 0.0554 vs 0.0296 (+0.0258): beats, noise (boot z +1.31) | 0.0700 vs 0.0107 (+0.0593): beats (boot z +2.27) |
| logreg_lags | direction/auc | 0.5409 vs 0.5254 (+0.0154): beats (boot z +3.03) | 0.5571 vs 0.5321 (+0.0249): beats (boot z +3.29) | 0.5718 vs 0.5523 (+0.0195): beats (boot z +2.01) |
| logreg_lags | direction/brier | 0.2494 vs 0.2501 (+0.0007): beats (DM z +2.25) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0128 vs 0.0225 (+0.0097): beats, noise (boot z +1.31) | 0.0134 vs 0.0291 (+0.0157): beats, noise (boot z +1.06) | 0.0182 vs 0.0299 (+0.0118): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.5179 vs 0.5040 (+0.0139): beats, noise (DM z +1.69) | 0.5134 vs 0.4961 (+0.0174): beats (DM z +2.39) | 0.5182 vs 0.4912 (+0.0270): beats (DM z +3.00) |
| logreg_lags | direction/bal_acc | 0.5207 vs 0.5090 (+0.0117): beats, noise (boot z +1.62) | 0.5204 vs 0.5056 (+0.0148): beats (boot z +2.28) | 0.5259 vs 0.5019 (+0.0240): beats (boot z +2.92) |
| contrarian | direction/mcc | 0.0465 vs 0.0307 (+0.0158): beats, noise (boot z +0.63) | 0.0554 vs 0.0375 (+0.0180): beats, noise (boot z +0.72) | 0.0700 vs 0.0584 (+0.0116): beats, noise (boot z +0.45) |
| contrarian | direction/auc | 0.5409 vs 0.5223 (+0.0186): beats, noise (boot z +1.66) | 0.5571 vs 0.5451 (+0.0120): beats, noise (boot z +1.25) | 0.5718 vs 0.5628 (+0.0090): beats, noise (boot z +0.69) |
| contrarian | direction/brier | 0.2494 vs 0.2502 (+0.0008): beats (DM z +2.60) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0128 vs 0.0223 (+0.0094): beats, noise (boot z +1.22) | 0.0134 vs 0.0277 (+0.0143): beats, noise (boot z +0.97) | 0.0182 vs 0.0277 (+0.0096): beats, noise (boot z +0.56) |
| contrarian | direction/acc | 0.5179 vs 0.4964 (+0.0215): beats (DM z +2.06) | 0.5134 vs 0.4923 (+0.0212): beats (DM z +2.61) | 0.5182 vs 0.4949 (+0.0233): beats (DM z +2.46) |
| contrarian | direction/bal_acc | 0.5207 vs 0.5023 (+0.0183): beats (boot z +2.17) | 0.5204 vs 0.5025 (+0.0179): beats (boot z +2.58) | 0.5259 vs 0.5060 (+0.0199): beats (boot z +2.32) |
| class_prior | direction/mcc | 0.0465 vs 0.0000 (+0.0465): beats (boot z +2.49) | 0.0554 vs 0.0000 (+0.0554): beats (boot z +2.98) | 0.0700 vs 0.0000 (+0.0700): beats (boot z +3.05) |
| class_prior | direction/auc | 0.5409 vs 0.5000 (+0.0409): beats (boot z +3.79) | 0.5571 vs 0.5000 (+0.0571): beats (boot z +4.55) | 0.5718 vs 0.5000 (+0.0718): beats (boot z +4.58) |
| class_prior | direction/brier | 0.2494 vs 0.2504 (+0.0011): beats (DM z +3.11) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0128 vs 0.0220 (+0.0092): beats, noise (boot z +1.16) | 0.0134 vs 0.0274 (+0.0140): beats, noise (boot z +0.94) | 0.0182 vs 0.0272 (+0.0091): beats, noise (boot z +0.52) |
| class_prior | direction/acc | 0.5179 vs 0.4940 (+0.0239): beats (DM z +2.29) | 0.5134 vs 0.4897 (+0.0238): beats (DM z +2.91) | 0.5182 vs 0.4886 (+0.0296): beats (DM z +3.13) |
| class_prior | direction/bal_acc | 0.5207 vs 0.5000 (+0.0207): beats (boot z +2.49) | 0.5204 vs 0.5000 (+0.0204): beats (boot z +2.99) | 0.5259 vs 0.5000 (+0.0259): beats (boot z +3.08) |
| zero_delta | delta/rmse | 142.68 vs 142.63 (-0.05, -0.04%): does not beat, noise (DM z -1.59) | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.85 vs 92.83 (-0.02, -0.02%): does not beat, noise (DM z -0.85) | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.68 vs 142.87 (+0.19, +0.13%): beats, noise (DM z +1.44) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.85 vs 93.12 (+0.28, +0.30%): beats (DM z +2.35) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 68.08 vs 81.14 (+13.06, +16.10%): beats (DM z +23.76) | 83.02 vs 98.59 (+15.57, +15.79%): beats (DM z +19.51) | 95.28 vs 113.51 (+18.23, +16.06%): beats (DM z +17.23) |
| const_var | variance/nll | 6.1225 vs 6.5293 (+0.4068): beats (DM z +14.88) | 6.3208 vs 6.7201 (+0.3993): beats (DM z +12.31) | 6.4601 vs 6.8607 (+0.4006): beats (DM z +10.42) |
| const_var | variance/pit_ks | 0.0370 vs 0.1771 (+0.1401): beats (boot z +15.74) | 0.0370 vs 0.1768 (+0.1398): beats (boot z +11.95) | 0.0322 vs 0.1837 (+0.1516): beats (boot z +12.76) |
| const_var | variance/corr_var_err2_spearman | 0.4724 vs 0.0000 (+0.4724): beats (boot z +20.42) | 0.4731 vs 0.0000 (+0.4731): beats (boot z +19.37) | 0.4845 vs 0.0000 (+0.4845): beats (boot z +18.52) |
| rv_gauss | variance/crps | 68.08 vs 68.03 (-0.05, -0.07%): does not beat, noise (DM z -0.49) | 83.02 vs 83.02 (-0.00, -0.00%): does not beat, noise (DM z -0.00) | 95.28 vs 95.28 (-0.00, -0.00%): does not beat, noise (DM z -0.01) |
| rv_gauss | variance/nll | 6.1225 vs 6.2109 (+0.0884): beats (DM z +3.12) | 6.3208 vs 6.4079 (+0.0872): beats (DM z +3.25) | 6.4601 vs 6.5370 (+0.0769): beats (DM z +3.16) |
| rv_gauss | variance/pit_ks | 0.0370 vs 0.0317 (-0.0053): does not beat, noise (boot z -0.66) | 0.0370 vs 0.0352 (-0.0018): does not beat, noise (boot z -0.20) | 0.0322 vs 0.0321 (-0.0001): does not beat, noise (boot z -0.01) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4724 vs 0.4709 (+0.0015): beats, noise (boot z +0.74) | 0.4731 vs 0.4708 (+0.0022): beats, noise (boot z +1.31) | 0.4845 vs 0.4833 (+0.0012): beats, noise (boot z +0.81) |
| har | variance/crps | 68.08 vs 67.62 (-0.46, -0.68%): does not beat, significantly worse (DM z -3.37) | 83.02 vs 82.51 (-0.51, -0.62%): does not beat, significantly worse (DM z -2.50) | 95.28 vs 94.65 (-0.63, -0.66%): does not beat, significantly worse (DM z -2.43) |
| har | variance/nll | 6.1225 vs 6.1640 (+0.0415): beats (DM z +2.20) | 6.3208 vs 6.3525 (+0.0318): beats, noise (DM z +1.46) | 6.4601 vs 6.4776 (+0.0175): beats, noise (DM z +0.95) |
| har | variance/pit_ks | 0.0370 vs 0.0251 (-0.0119): does not beat, noise (boot z -1.65) | 0.0370 vs 0.0237 (-0.0133): does not beat, noise (boot z -1.54) | 0.0322 vs 0.0211 (-0.0111): does not beat, noise (boot z -1.14) |
| har | variance/corr_var_err2_spearman | 0.4724 vs 0.4888 (-0.0164): does not beat, significantly worse (boot z -2.82) | 0.4731 vs 0.4863 (-0.0132): does not beat, significantly worse (boot z -2.15) | 0.4845 vs 0.4975 (-0.0129): does not beat, significantly worse (boot z -2.00) |

## Backtest (costs included)

- n_trades: 1054
- total_return: 0.0411
- sharpe_net: 5.9889
- sharpe_gross: 5.9889
- sortino: 8.4456
- max_drawdown: 0.0247
- hit_rate: 0.5920
- hit_rate_gross: 0.5920
- profit_factor: 1.0986
- avg_hold_bars: 5.8795
- exposure: 0.4173
- turnover: 2176.3921
- fees_paid: 0.0000
- traded_notional: 21763906.7091
- breakeven_cost_bps: 0.3776
- gross_edge_per_trade_bps: 0.3900
- costs_paid: 0.0000
- gross_pnl: 410.9383
- net_pnl: 410.9383

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 64.7053, indicator 160.8902 (clip 20).
Clipped steps over the run: main 21.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.5853 / 160.8902 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.8563 / 5.0218 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.7552 / 9.6029 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 64.7053 / 132.5203 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 33.6656 / 45.8310 | 3.0000 / 5.0000 | 7.0% / 11.6% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 26.5303 / 59.6387 | 6.0000 / 4.0000 | 14.0% / 9.3% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 25.6641 / 32.8037 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.6581 / 130.6913 | 8.0000 / 3.0000 | 18.6% / 7.0% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.953 (corr skip/tower=0.156), h1=0.894 (corr skip/tower=0.035), h2=0.799 (corr skip/tower=0.134).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2234, long_above 0.5068, short_below 0.4776, median 0.4920. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +4.11% | +5.99 | +2.47% | 1054 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.15% .. +6.17%) | -0.47% | -0.72 | | |

The random null enters at the strategy's rate (0.1218 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 88% of its seeds on net return, 88% on net Sharpe and 88% on gross return.
