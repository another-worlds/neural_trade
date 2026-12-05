# Evaluation report - dev split - run `20261205T155742Z-2e05c216-f400e76b-window_sigma_lr5e4__f-10__s0-b57d1c`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8702 | 9680 | 10417 |
| n_eff of the scored moves (n scored // bars ahead) | 870 | 645 | 520 |
| true up-rate | 0.5060 | 0.5103 | 0.5114 |
| calls up (predicted up-rate) | 0.2120 | 0.1251 | 0.1017 |
| accuracy | 0.5137 | 0.5067 | 0.5079 |
| balanced accuracy | 0.5171 | 0.5145 | 0.5170 |
| precision (up) | 0.5463 | 0.5681 | 0.5949 |
| recall / sensitivity (up) | 0.2289 | 0.1393 | 0.1183 |
| specificity (down) | 0.8053 | 0.8897 | 0.9157 |
| F1 (up) | 0.3227 | 0.2237 | 0.1973 |
| MCC | 0.0419 | 0.0437 | 0.0562 |
| AUC | 0.5385 | 0.5579 | 0.5784 |
| AUC unmasked (every bar that moved, no deadband) | 0.5266 | 0.5525 | 0.5643 |
| Brier | 0.2495 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0139 | 0.0104 | 0.0114 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0060 | 0.0103 | 0.0114 |
| TP / FP / TN / FN | 1008 / 837 / 3462 / 3395 | 688 / 523 / 4217 / 4252 | 630 / 429 / 4661 / 4697 |
| Gaussian readout: calls up | 0.0257 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0213 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5321 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0105 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.0257 | 0.0396 | 0.0875 |
| Gaussian readout of the raw heads: MCC | 0.0213 | 0.0260 | 0.0480 |
| Gaussian readout of the raw heads: AUC | 0.5321 | 0.5345 | 0.5478 |
| Gaussian readout of the raw heads: Brier | 0.2541 | 0.2562 | 0.2550 |
| Gaussian readout of the raw heads: ECE | 0.0637 | 0.0818 | 0.0812 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 142.64 | 172.52 | 197.34 |
| RMSE ($), raw heads | 143.38 | 174.92 | 199.66 |
| RMSE ($), zero prediction | 142.63 | 172.52 | 197.34 |
| MAE ($), served | 92.84 | 113.81 | 131.31 |
| MAE ($), raw heads | 93.65 | 115.80 | 133.07 |
| MAE ($), zero prediction | 92.83 | 113.81 | 131.31 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0002 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0106 | -0.0280 | -0.0236 |
| EV, served | 0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0013 | -0.0112 | -0.0071 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0016 | -0.0341 | 0.0064 |
| corr, Spearman, raw heads | 0.0284 | 0.0160 | 0.0370 |
| mean predicted ($), served | -0.90 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -11.77 | -19.30 | -21.32 |
| mean realised ($) | 2.20 | 3.32 | 4.43 |
| share predicted up, raw heads | 0.0195 | 0.0329 | 0.0757 |
| share realised up | 0.5032 | 0.5095 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.0764 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 68.17 | 83.14 | 95.37 |
| CRPSS vs constant variance | 0.1598 | 0.1567 | 0.1598 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1666 | 0.1631 | 0.1661 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1616 | 0.1579 | 0.1606 |
| NLL | 6.1276 | 6.3267 | 6.4644 |
| PIT KS | 0.0364 | 0.0351 | 0.0286 |
| var / err^2 Spearman | 0.4734 | 0.4718 | 0.4831 |
| coverage of the 90% interval | 0.8820 | 0.8852 | 0.8931 |
| width of the 90% interval ($) | 390.94 | 482.45 | 559.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0247 | [-0.0053, 0.0527] | NOISE |
| h1 | 0.0645 | [0.0332, 0.0961] | WORKS |
| h2 | 0.1031 | [0.0656, 0.1436] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.076 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8500 | n/a (beta = 0: served delta is 0) | 0.6066 |
| abs(d h1) <= abs(d h2) | 0.7173 | n/a (beta = 0: served delta is 0) | 0.5859 |
| full chain h0 <= h1 <= h2 | 0.6153 | n/a (beta = 0: served delta is 0) | 0.3260 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7857 | 0.8752 | 0.8717 | 0.7200 |
| expected if the two signs were independent | 0.7819 | 0.8630 | 0.8507 | 0.7019 |

- P(up) unanimity (all three horizons call the same side): 0.8181

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0419 vs 0.0327 (+0.0092): beats, noise (boot z +0.59) | 0.0437 vs 0.0296 (+0.0141): beats, noise (boot z +0.83) | 0.0562 vs 0.0107 (+0.0456): beats (boot z +2.26) |
| logreg_lags | direction/auc | 0.5385 vs 0.5254 (+0.0131): beats (boot z +3.27) | 0.5579 vs 0.5321 (+0.0258): beats (boot z +4.65) | 0.5784 vs 0.5523 (+0.0262): beats (boot z +3.47) |
| logreg_lags | direction/brier | 0.2495 vs 0.2501 (+0.0005): beats, noise (DM z +1.95) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.51) | 0.2500 vs 0.2502 (+0.0002): beats, noise (DM z +0.28) |
| logreg_lags | direction/ece_pos | 0.0139 vs 0.0225 (+0.0086): beats, noise (boot z +1.39) | 0.0104 vs 0.0291 (+0.0188): beats, noise (boot z +1.46) | 0.0114 vs 0.0299 (+0.0185): beats, noise (boot z +1.19) |
| logreg_lags | direction/acc | 0.5137 vs 0.5040 (+0.0097): beats, noise (DM z +1.53) | 0.5067 vs 0.4961 (+0.0106): beats (DM z +1.98) | 0.5079 vs 0.4912 (+0.0167): beats (DM z +2.96) |
| logreg_lags | direction/bal_acc | 0.5171 vs 0.5090 (+0.0081): beats, noise (boot z +1.47) | 0.5145 vs 0.5056 (+0.0088): beats, noise (boot z +1.81) | 0.5170 vs 0.5019 (+0.0151): beats (boot z +2.80) |
| contrarian | direction/mcc | 0.0419 vs 0.0307 (+0.0112): beats, noise (boot z +0.48) | 0.0437 vs 0.0375 (+0.0063): beats, noise (boot z +0.27) | 0.0562 vs 0.0584 (-0.0022): does not beat, noise (boot z -0.10) |
| contrarian | direction/auc | 0.5385 vs 0.5223 (+0.0163): beats, noise (boot z +1.41) | 0.5579 vs 0.5451 (+0.0128): beats, noise (boot z +1.37) | 0.5784 vs 0.5628 (+0.0156): beats, noise (boot z +1.29) |
| contrarian | direction/brier | 0.2495 vs 0.2502 (+0.0007): beats (DM z +2.43) | 0.2500 vs 0.2503 (+0.0003): beats, noise (DM z +0.49) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +0.14) |
| contrarian | direction/ece_pos | 0.0139 vs 0.0223 (+0.0084): beats, noise (boot z +1.26) | 0.0104 vs 0.0277 (+0.0174): beats, noise (boot z +1.35) | 0.0114 vs 0.0277 (+0.0163): beats, noise (boot z +1.14) |
| contrarian | direction/acc | 0.5137 vs 0.4964 (+0.0172): beats (DM z +2.01) | 0.5067 vs 0.4923 (+0.0145): beats (DM z +2.29) | 0.5079 vs 0.4949 (+0.0131): beats (DM z +1.98) |
| contrarian | direction/bal_acc | 0.5171 vs 0.5023 (+0.0148): beats (boot z +2.12) | 0.5145 vs 0.5025 (+0.0120): beats (boot z +2.19) | 0.5170 vs 0.5060 (+0.0110): beats, noise (boot z +1.73) |
| class_prior | direction/mcc | 0.0419 vs 0.0000 (+0.0419): beats (boot z +2.52) | 0.0437 vs 0.0000 (+0.0437): beats (boot z +2.68) | 0.0562 vs 0.0000 (+0.0562): beats (boot z +2.68) |
| class_prior | direction/auc | 0.5385 vs 0.5000 (+0.0385): beats (boot z +3.72) | 0.5579 vs 0.5000 (+0.0579): beats (boot z +4.94) | 0.5784 vs 0.5000 (+0.0784): beats (boot z +5.07) |
| class_prior | direction/brier | 0.2495 vs 0.2504 (+0.0009): beats (DM z +3.08) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.22) | 0.2500 vs 0.2506 (+0.0006): beats, noise (DM z +1.15) |
| class_prior | direction/ece_pos | 0.0139 vs 0.0220 (+0.0081): beats, noise (boot z +1.19) | 0.0104 vs 0.0274 (+0.0170): beats, noise (boot z +1.31) | 0.0114 vs 0.0272 (+0.0158): beats, noise (boot z +1.06) |
| class_prior | direction/acc | 0.5137 vs 0.4940 (+0.0197): beats (DM z +2.28) | 0.5067 vs 0.4897 (+0.0170): beats (DM z +2.67) | 0.5079 vs 0.4886 (+0.0193): beats (DM z +2.93) |
| class_prior | direction/bal_acc | 0.5171 vs 0.5000 (+0.0171): beats (boot z +2.52) | 0.5145 vs 0.5000 (+0.0145): beats (boot z +2.71) | 0.5170 vs 0.5000 (+0.0170): beats (boot z +2.73) |
| zero_delta | delta/rmse | 142.64 vs 142.63 (-0.02, -0.01%): does not beat, noise (DM z -0.63) | 172.52 vs 172.52 (+0.00, +0.00%): does not beat | 197.34 vs 197.34 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 92.84 vs 92.83 (-0.01, -0.01%): does not beat, noise (DM z -0.54) | 113.81 vs 113.81 (+0.00, +0.00%): does not beat | 131.31 vs 131.31 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 142.64 vs 142.87 (+0.23, +0.16%): beats, noise (DM z +1.82) | 172.52 vs 172.98 (+0.46, +0.26%): beats, noise (DM z +1.71) | 197.34 vs 198.05 (+0.71, +0.36%): beats, noise (DM z +1.77) |
| mean_delta | delta/mae | 92.84 vs 93.12 (+0.29, +0.31%): beats (DM z +2.57) | 113.81 vs 114.38 (+0.57, +0.50%): beats (DM z +2.48) | 131.31 vs 132.08 (+0.77, +0.59%): beats (DM z +2.25) |
| const_var | variance/crps | 68.17 vs 81.14 (+12.96, +15.98%): beats (DM z +23.18) | 83.14 vs 98.59 (+15.45, +15.67%): beats (DM z +18.90) | 95.37 vs 113.51 (+18.14, +15.98%): beats (DM z +16.74) |
| const_var | variance/nll | 6.1276 vs 6.5293 (+0.4017): beats (DM z +13.10) | 6.3267 vs 6.7201 (+0.3934): beats (DM z +11.18) | 6.4644 vs 6.8607 (+0.3962): beats (DM z +9.83) |
| const_var | variance/pit_ks | 0.0364 vs 0.1771 (+0.1407): beats (boot z +15.98) | 0.0351 vs 0.1768 (+0.1417): beats (boot z +12.16) | 0.0286 vs 0.1837 (+0.1551): beats (boot z +12.81) |
| const_var | variance/corr_var_err2_spearman | 0.4734 vs 0.0000 (+0.4734): beats (boot z +20.49) | 0.4718 vs 0.0000 (+0.4718): beats (boot z +19.20) | 0.4831 vs 0.0000 (+0.4831): beats (boot z +18.38) |
| rv_gauss | variance/crps | 68.17 vs 68.03 (-0.15, -0.22%): does not beat, noise (DM z -1.26) | 83.14 vs 83.02 (-0.12, -0.14%): does not beat, noise (DM z -0.71) | 95.37 vs 95.28 (-0.09, -0.09%): does not beat, noise (DM z -0.46) |
| rv_gauss | variance/nll | 6.1276 vs 6.2109 (+0.0834): beats (DM z +3.49) | 6.3267 vs 6.4079 (+0.0812): beats (DM z +3.45) | 6.4644 vs 6.5370 (+0.0726): beats (DM z +3.27) |
| rv_gauss | variance/pit_ks | 0.0364 vs 0.0317 (-0.0047): does not beat, noise (boot z -0.57) | 0.0351 vs 0.0352 (+0.0001): beats, noise (boot z +0.01) | 0.0286 vs 0.0321 (+0.0035): beats, noise (boot z +0.34) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4734 vs 0.4709 (+0.0024): beats (boot z +2.02) | 0.4718 vs 0.4708 (+0.0009): beats, noise (boot z +1.01) | 0.4831 vs 0.4833 (-0.0002): does not beat, noise (boot z -0.21) |
| har | variance/crps | 68.17 vs 67.62 (-0.55, -0.82%): does not beat, significantly worse (DM z -3.63) | 83.14 vs 82.51 (-0.63, -0.77%): does not beat, significantly worse (DM z -2.78) | 95.37 vs 94.65 (-0.72, -0.76%): does not beat, significantly worse (DM z -2.56) |
| har | variance/nll | 6.1276 vs 6.1640 (+0.0365): beats (DM z +2.28) | 6.3267 vs 6.3525 (+0.0258): beats, noise (DM z +1.36) | 6.4644 vs 6.4776 (+0.0131): beats, noise (DM z +0.77) |
| har | variance/pit_ks | 0.0364 vs 0.0251 (-0.0113): does not beat, noise (boot z -1.53) | 0.0351 vs 0.0237 (-0.0114): does not beat, noise (boot z -1.33) | 0.0286 vs 0.0211 (-0.0075): does not beat, noise (boot z -0.79) |
| har | variance/corr_var_err2_spearman | 0.4734 vs 0.4888 (-0.0154): does not beat, significantly worse (boot z -2.88) | 0.4718 vs 0.4863 (-0.0145): does not beat, significantly worse (boot z -2.44) | 0.4831 vs 0.4975 (-0.0143): does not beat, significantly worse (boot z -2.25) |

## Backtest (costs included)

- n_trades: 1087
- total_return: 0.0553
- sharpe_net: 7.8134
- sharpe_gross: 7.8134
- sortino: 11.0067
- max_drawdown: 0.0209
- hit_rate: 0.5897
- hit_rate_gross: 0.5897
- profit_factor: 1.1329
- avg_hold_bars: 5.6550
- exposure: 0.4139
- turnover: 2264.6984
- fees_paid: 0.0000
- traded_notional: 22646905.8124
- breakeven_cost_bps: 0.4880
- gross_edge_per_trade_bps: 0.5025
- costs_paid: 0.0000
- gross_pnl: 552.5713
- net_pnl: 552.5713

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 50.4048, indicator 252.0692 (clip 20).
Clipped steps over the run: main 8.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.5853 / 160.8902 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3850.0000 / 4088.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.2114 / 5.4888 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3931.0000 / 4103.0000 / 4250.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.3495 / 2.4604 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3858.0000 / 4098.0000 / 4225.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.2028 / 5.7725 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4670.0000 / 4964.0000 / 5170.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.0312 / 21.1020 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3845.0000 / 4071.0000 / 4228.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 14.4404 / 32.5705 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3883.0000 / 4063.0000 / 4235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.9230 / 26.1471 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3994.0000 / 4228.0000 / 4385.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 50.4048 / 252.0692 | 6.0000 / 5.0000 | 14.0% / 11.6% | 0.0000 | 3911.0000 / 4121.0000 / 4277.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.996 (corr skip/tower=0.204), h1=0.997 (corr skip/tower=-0.001), h2=0.997 (corr skip/tower=-0.011).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -10 (TimeSeriesSplit fold 1, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-01-07T12:43:00 .. 2026-01-17T20:13:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.2192, long_above 0.5040, short_below 0.4791, median 0.4915. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.53% | +7.81 | +2.09% | 1087 |
| buy and hold | +3.59% | +3.71 | +3.57% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -6.63% .. +6.65%) | -0.41% | -0.63 | | |

The random null enters at the strategy's rate (0.1249 per flat bar), holds 6 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 94% of its seeds on net return, 92% on net Sharpe and 94% on gross return.
