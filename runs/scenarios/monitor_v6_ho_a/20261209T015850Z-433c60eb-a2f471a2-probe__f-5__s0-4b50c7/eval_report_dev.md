# Evaluation report - dev split - run `20261209T015850Z-433c60eb-a2f471a2-probe__f-5__s0-4b50c7`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.7677 | 0.6599 | 0.6169 |
| accuracy | 0.5161 | 0.5143 | 0.5093 |
| balanced accuracy | 0.5117 | 0.5118 | 0.5074 |
| precision (up) | 0.5158 | 0.5169 | 0.5139 |
| recall / sensitivity (up) | 0.7792 | 0.6715 | 0.6242 |
| specificity (down) | 0.2443 | 0.3521 | 0.3907 |
| F1 (up) | 0.6207 | 0.5841 | 0.5637 |
| MCC | 0.0278 | 0.0249 | 0.0153 |
| AUC | 0.5210 | 0.5219 | 0.5160 |
| AUC unmasked (every bar that moved, no deadband) | 0.5167 | 0.5181 | 0.5190 |
| Brier | 0.2499 | 0.2498 | 0.2497 |
| ECE (positive class) | 0.0126 | 0.0092 | 0.0055 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3787 / 3555 / 1149 / 1073 | 3602 / 3367 / 1830 / 1762 | 3521 / 3331 / 2136 / 2120 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7408 | 0.7603 | 0.6718 |
| Gaussian readout of the raw heads: MCC | -0.0068 | -0.0064 | -0.0009 |
| Gaussian readout of the raw heads: AUC | 0.4965 | 0.5053 | 0.4928 |
| Gaussian readout of the raw heads: Brier | 0.2524 | 0.2535 | 0.2566 |
| Gaussian readout of the raw heads: ECE | 0.0380 | 0.0492 | 0.0567 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 101.98 | 124.00 | 143.03 |
| RMSE ($), raw heads | 102.78 | 125.19 | 145.68 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.23 | 85.06 | 98.48 |
| MAE ($), raw heads | 69.99 | 86.49 | 101.38 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0157 | -0.0193 | -0.0374 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0136 | -0.0146 | -0.0344 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0186 | -0.0030 | -0.0220 |
| corr, Spearman, raw heads | -0.0135 | -0.0024 | -0.0136 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.81 | 10.19 | 10.02 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.7501 | 0.7693 | 0.6763 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 52.21 | 64.33 | 74.31 |
| CRPSS vs constant variance | 0.0354 | 0.0298 | 0.0304 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9871 | 6.1928 | 6.3332 |
| PIT KS | 0.0922 | 0.0936 | 0.0884 |
| var / err^2 Spearman | 0.2741 | 0.2361 | 0.2185 |
| coverage of the 90% interval | 0.9060 | 0.9059 | 0.9049 |
| width of the 90% interval ($) | 321.44 | 397.26 | 460.24 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0334 | [-0.0111, 0.0787] | NOISE |
| h1 | 0.0323 | [-0.0071, 0.0723] | NOISE |
| h2 | 0.0299 | [-0.0170, 0.0713] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8331 | n/a (beta = 0: served delta is 0) | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.7272 | n/a (beta = 0: served delta is 0) | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.5800 | n/a (beta = 0: served delta is 0) | 0.3134 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7195 | 0.6776 | 0.6770 | 0.5366 |
| expected if the two signs were independent | 0.6338 | 0.5861 | 0.5397 | 0.4299 |

- P(up) unanimity (all three horizons call the same side): 0.8235

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0278 vs 0.0412 (-0.0134): does not beat, noise (boot z -1.23) | 0.0249 vs 0.0409 (-0.0160): does not beat, noise (boot z -1.91) | 0.0153 vs 0.0257 (-0.0104): does not beat, noise (boot z -0.70) |
| logreg_lags | direction/auc | 0.5210 vs 0.5243 (-0.0033): does not beat, noise (boot z -0.83) | 0.5219 vs 0.5249 (-0.0031): does not beat, noise (boot z -1.09) | 0.5160 vs 0.5219 (-0.0059): does not beat, noise (boot z -1.20) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.09) | 0.2498 vs 0.2498 (+0.0000): beats, noise (DM z +0.04) | 0.2497 vs 0.2497 (+0.0000): beats, noise (DM z +0.00) |
| logreg_lags | direction/ece_pos | 0.0126 vs 0.0063 (-0.0063): does not beat, noise (boot z -0.76) | 0.0092 vs 0.0070 (-0.0022): does not beat, noise (boot z -0.26) | 0.0055 vs 0.0098 (+0.0042): beats, noise (boot z +0.41) |
| logreg_lags | direction/acc | 0.5161 vs 0.5222 (-0.0061): does not beat, noise (DM z -1.11) | 0.5143 vs 0.5219 (-0.0076): does not beat, noise (DM z -1.89) | 0.5093 vs 0.5149 (-0.0057): does not beat, noise (DM z -0.74) |
| logreg_lags | direction/bal_acc | 0.5117 vs 0.5190 (-0.0072): does not beat, noise (boot z -1.46) | 0.5118 vs 0.5188 (-0.0070): does not beat, noise (boot z -1.80) | 0.5074 vs 0.5118 (-0.0043): does not beat, noise (boot z -0.60) |
| contrarian | direction/mcc | 0.0278 vs 0.0301 (-0.0023): does not beat, noise (boot z -0.10) | 0.0249 vs 0.0489 (-0.0239): does not beat, noise (boot z -1.47) | 0.0153 vs 0.0284 (-0.0131): does not beat, noise (boot z -0.60) |
| contrarian | direction/auc | 0.5210 vs 0.5218 (-0.0008): does not beat, noise (boot z -0.07) | 0.5219 vs 0.5273 (-0.0055): does not beat, noise (boot z -0.70) | 0.5160 vs 0.5216 (-0.0056): does not beat, noise (boot z -0.67) |
| contrarian | direction/brier | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.44) | 0.2498 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.07) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.29) |
| contrarian | direction/ece_pos | 0.0126 vs 0.0037 (-0.0089): does not beat, noise (boot z -0.91) | 0.0092 vs 0.0102 (+0.0010): beats, noise (boot z +0.13) | 0.0055 vs 0.0091 (+0.0036): beats, noise (boot z +0.34) |
| contrarian | direction/acc | 0.5161 vs 0.5168 (-0.0007): does not beat, noise (DM z -0.08) | 0.5143 vs 0.5252 (-0.0109): does not beat, noise (DM z -1.34) | 0.5093 vs 0.5162 (-0.0069): does not beat, noise (DM z -0.63) |
| contrarian | direction/bal_acc | 0.5117 vs 0.5117 (+0.0000): beats, noise (boot z +0.00) | 0.5118 vs 0.5214 (-0.0096): does not beat, noise (boot z -1.28) | 0.5074 vs 0.5122 (-0.0048): does not beat, noise (boot z -0.47) |
| class_prior | direction/mcc | 0.0278 vs 0.0000 (+0.0278): beats, noise (boot z +1.27) | 0.0249 vs 0.0000 (+0.0249): beats, noise (boot z +1.04) | 0.0153 vs 0.0000 (+0.0153): beats, noise (boot z +0.59) |
| class_prior | direction/auc | 0.5210 vs 0.5000 (+0.0210): beats, noise (boot z +1.45) | 0.5219 vs 0.5000 (+0.0219): beats, noise (boot z +1.41) | 0.5160 vs 0.5000 (+0.0160): beats, noise (boot z +0.95) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.32) | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.44) | 0.2497 vs 0.2500 (+0.0002): beats, noise (DM z +0.49) |
| class_prior | direction/ece_pos | 0.0126 vs 0.0031 (-0.0095): does not beat, noise (boot z -0.89) | 0.0092 vs 0.0036 (-0.0056): does not beat, noise (boot z -0.54) | 0.0055 vs 0.0059 (+0.0004): beats, noise (boot z +0.03) |
| class_prior | direction/acc | 0.5161 vs 0.5082 (+0.0079): beats, noise (DM z +0.69) | 0.5143 vs 0.5079 (+0.0064): beats, noise (DM z +0.42) | 0.5093 vs 0.5078 (+0.0014): beats, noise (DM z +0.08) |
| class_prior | direction/bal_acc | 0.5117 vs 0.5000 (+0.0117): beats, noise (boot z +1.27) | 0.5118 vs 0.5000 (+0.0118): beats, noise (boot z +1.04) | 0.5074 vs 0.5000 (+0.0074): beats, noise (boot z +0.59) |
| zero_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): does not beat | 124.00 vs 124.00 (+0.00, +0.00%): does not beat | 143.03 vs 143.03 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 69.23 vs 69.23 (+0.00, +0.00%): does not beat | 85.06 vs 85.06 (+0.00, +0.00%): does not beat | 98.48 vs 98.48 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 101.98 vs 101.98 (+0.00, +0.00%): beats, noise (DM z +0.05) | 124.00 vs 124.01 (+0.00, +0.00%): beats, noise (DM z +0.05) | 143.03 vs 143.04 (+0.01, +0.01%): beats, noise (DM z +0.05) |
| mean_delta | delta/mae | 69.23 vs 69.24 (+0.01, +0.02%): beats, noise (DM z +0.32) | 85.06 vs 85.09 (+0.02, +0.03%): beats, noise (DM z +0.29) | 98.48 vs 98.52 (+0.04, +0.04%): beats, noise (DM z +0.29) |
| const_var | variance/crps | 52.21 vs 54.13 (+1.92, +3.54%): beats (DM z +13.01) | 64.33 vs 66.30 (+1.98, +2.98%): beats (DM z +9.70) | 74.31 vs 76.64 (+2.33, +3.04%): beats (DM z +9.59) |
| const_var | variance/nll | 5.9871 vs 6.0733 (+0.0862): beats (DM z +7.28) | 6.1928 vs 6.2715 (+0.0787): beats (DM z +6.64) | 6.3332 vs 6.4138 (+0.0805): beats (DM z +7.00) |
| const_var | variance/pit_ks | 0.0922 vs 0.1130 (+0.0207): beats (boot z +2.51) | 0.0936 vs 0.1103 (+0.0167): beats (boot z +2.27) | 0.0884 vs 0.1107 (+0.0224): beats (boot z +2.38) |
| const_var | variance/corr_var_err2_spearman | 0.2741 vs 0.0000 (+0.2741): beats (boot z +11.23) | 0.2361 vs 0.0000 (+0.2361): beats (boot z +8.29) | 0.2185 vs 0.0000 (+0.2185): beats (boot z +7.20) |
| rv_gauss | variance/crps | 52.21 vs 51.07 (-1.15, -2.24%): does not beat, significantly worse (DM z -6.97) | 64.33 vs 62.68 (-1.64, -2.62%): does not beat, significantly worse (DM z -6.00) | 74.31 vs 72.66 (-1.65, -2.27%): does not beat, significantly worse (DM z -4.24) |
| rv_gauss | variance/nll | 5.9871 vs 6.0338 (+0.0467): beats, noise (DM z +1.25) | 6.1928 vs 6.2339 (+0.0411): beats, noise (DM z +0.95) | 6.3332 vs 6.3744 (+0.0411): beats, noise (DM z +0.92) |
| rv_gauss | variance/pit_ks | 0.0922 vs 0.0252 (-0.0670): does not beat, significantly worse (boot z -13.87) | 0.0936 vs 0.0221 (-0.0715): does not beat, significantly worse (boot z -11.18) | 0.0884 vs 0.0214 (-0.0669): does not beat, significantly worse (boot z -8.76) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2741 vs 0.2695 (+0.0046): beats, noise (boot z +0.53) | 0.2361 vs 0.2433 (-0.0073): does not beat, noise (boot z -0.70) | 0.2185 vs 0.2302 (-0.0116): does not beat, noise (boot z -0.96) |
| har | variance/crps | 52.21 vs 50.79 (-1.43, -2.81%): does not beat, significantly worse (DM z -10.48) | 64.33 vs 62.32 (-2.01, -3.22%): does not beat, significantly worse (DM z -9.48) | 74.31 vs 72.18 (-2.13, -2.95%): does not beat, significantly worse (DM z -7.46) |
| har | variance/nll | 5.9871 vs 5.9838 (-0.0033): does not beat, noise (DM z -0.10) | 6.1928 vs 6.1718 (-0.0210): does not beat, noise (DM z -0.61) | 6.3332 vs 6.3089 (-0.0243): does not beat, noise (DM z -0.68) |
| har | variance/pit_ks | 0.0922 vs 0.0316 (-0.0607): does not beat, significantly worse (boot z -13.39) | 0.0936 vs 0.0295 (-0.0641): does not beat, significantly worse (boot z -11.79) | 0.0884 vs 0.0289 (-0.0594): does not beat, significantly worse (boot z -11.07) |
| har | variance/corr_var_err2_spearman | 0.2741 vs 0.2932 (-0.0191): does not beat, significantly worse (boot z -2.34) | 0.2361 vs 0.2687 (-0.0326): does not beat, significantly worse (boot z -2.98) | 0.2185 vs 0.2569 (-0.0384): does not beat, significantly worse (boot z -3.13) |

## Backtest (costs included)

- n_trades: 258
- total_return: 0.0202
- sharpe_net: 2.8990
- sharpe_gross: 2.8990
- sortino: 4.0948
- max_drawdown: 0.0227
- hit_rate: 0.5349
- hit_rate_gross: 0.5349
- profit_factor: 1.0880
- avg_hold_bars: 12.4264
- exposure: 0.2159
- turnover: 520.9159
- fees_paid: 0.0000
- traded_notional: 5209273.6621
- breakeven_cost_bps: 0.7773
- gross_edge_per_trade_bps: 0.8083
- costs_paid: 0.0000
- gross_pnl: 202.4559
- net_pnl: 202.4559

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 125.2268, indicator 581.5021 (clip 20).
Clipped steps over the run: main 9.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8547 / 4.2387 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5858 / 1.4685 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.0306 / 4.1085 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.5157 / 9.2161 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 20.8161 / 243.6651 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 16.9290 / 76.9802 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 125.2268 / 428.8407 | 5.0000 / 7.0000 | 11.6% / 16.3% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 95.8183 / 581.5021 | 2.0000 / 5.0000 | 4.7% / 11.6% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v6.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.911 (corr skip/tower=0.222), h1=0.963 (corr skip/tower=0.169), h2=0.937 (corr skip/tower=0.080).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9822, long_above 0.5124, short_below 0.4957, median 0.5027. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.02% | +2.90 | +2.27% | 258 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.16% .. +4.15%) | -0.24% | -0.42 | | |

The random null enters at the strategy's rate (0.0222 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 77% of its seeds on net return, 72% on net Sharpe and 77% on gross return.
