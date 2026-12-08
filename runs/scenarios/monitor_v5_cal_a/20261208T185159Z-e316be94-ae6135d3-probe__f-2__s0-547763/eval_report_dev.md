# Evaluation report - dev split - run `20261208T185159Z-e316be94-ae6135d3-probe__f-2__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4123 | 0.3826 | 0.3727 |
| accuracy | 0.5146 | 0.5009 | 0.4907 |
| balanced accuracy | 0.5160 | 0.5044 | 0.4945 |
| precision (up) | 0.5277 | 0.5210 | 0.5078 |
| recall / sensitivity (up) | 0.4281 | 0.3869 | 0.3674 |
| specificity (down) | 0.6040 | 0.6220 | 0.6217 |
| F1 (up) | 0.4727 | 0.4440 | 0.4263 |
| MCC | 0.0325 | 0.0091 | -0.0113 |
| AUC | 0.5230 | 0.5072 | 0.5057 |
| AUC unmasked (every bar that moved, no deadband) | 0.5166 | 0.4977 | 0.4984 |
| Brier | 0.2502 | 0.2513 | 0.2510 |
| ECE (positive class) | 0.0172 | 0.0256 | 0.0293 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1943 / 1739 / 2652 / 2596 | 1956 / 1798 / 2959 / 3100 | 1947 / 1887 / 3101 / 3353 |
| Gaussian readout: calls up | 0.4948 | n/a (beta = 0: readout is the constant 0.5) | 0.2706 |
| Gaussian readout: MCC | 0.0394 | n/a (beta = 0: readout is the constant 0.5) | 0.0362 |
| Gaussian readout: AUC | 0.5280 | n/a (beta = 0: readout is the constant 0.5) | 0.5191 |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | 0.2500 |
| Gaussian readout: ECE | 0.0195 | n/a (beta = 0: readout is the constant 0.5) | 0.0205 |
| Gaussian readout of the raw heads: calls up | 0.4948 | 0.3055 | 0.2706 |
| Gaussian readout of the raw heads: MCC | 0.0394 | 0.0134 | 0.0362 |
| Gaussian readout of the raw heads: AUC | 0.5280 | 0.5082 | 0.5191 |
| Gaussian readout of the raw heads: Brier | 0.2504 | 0.2561 | 0.2554 |
| Gaussian readout of the raw heads: ECE | 0.0229 | 0.0620 | 0.0618 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.65 |
| RMSE ($), raw heads | 128.37 | 158.04 | 183.40 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.14 |
| MAE ($), raw heads | 81.64 | 99.59 | 115.23 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0000 | n/a (beta = 0: served delta is 0) | -0.0009 |
| skill vs zero, raw heads | -0.0025 | -0.0201 | -0.0203 |
| EV, served | 0.0000 | n/a (beta = 0: served delta is 0) | 0.0003 |
| EV, raw heads | -0.0027 | -0.0116 | -0.0084 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0224 | 0.0096 | 0.0168 |
| corr, Spearman, raw heads | 0.0428 | 0.0087 | 0.0256 |
| mean predicted ($), served | 0.00 | 0.00 | -1.51 |
| mean predicted ($), raw heads | 0.34 | -8.14 | -11.27 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.5139 | 0.3544 | 0.3062 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0018 | 0.0000 | 0.1341 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.37 | 73.17 | 84.93 |
| CRPSS vs constant variance | 0.0333 | 0.0314 | 0.0305 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1349 | 6.3462 | 6.5363 |
| PIT KS | 0.0239 | 0.0302 | 0.0376 |
| var / err^2 Spearman | 0.4080 | 0.3942 | 0.3967 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8972 |
| width of the 90% interval ($) | 358.77 | 439.25 | 507.92 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0177 | [-0.0210, 0.0560] | NOISE |
| h1 | 0.0062 | [-0.0360, 0.0501] | NOISE |
| h2 | 0.0300 | [-0.0108, 0.0712] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.002 / h1 0.000 / h2 0.134) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7659 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6645 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4905 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6199 | 0.7084 | 0.7244 | 0.4523 |
| expected if the two signs were independent | 0.4998 | 0.5145 | 0.5247 | 0.2916 |

- P(up) unanimity (all three horizons call the same side): 0.8271

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0325 vs 0.0716 (-0.0390): does not beat, significantly worse (boot z -2.71) | 0.0091 vs 0.0301 (-0.0209): does not beat, noise (boot z -1.36) | -0.0113 vs 0.0353 (-0.0466): does not beat, significantly worse (boot z -2.91) |
| logreg_lags | direction/auc | 0.5230 vs 0.5394 (-0.0164): does not beat, significantly worse (boot z -2.61) | 0.5072 vs 0.5258 (-0.0185): does not beat, significantly worse (boot z -2.29) | 0.5057 vs 0.5259 (-0.0201): does not beat, significantly worse (boot z -2.25) |
| logreg_lags | direction/brier | 0.2502 vs 0.2496 (-0.0005): does not beat, noise (DM z -1.87) | 0.2513 vs 0.2506 (-0.0007): does not beat, noise (DM z -1.56) | 0.2510 vs 0.2503 (-0.0008): does not beat, noise (DM z -1.70) |
| logreg_lags | direction/ece_pos | 0.0172 vs 0.0195 (+0.0023): beats, noise (boot z +0.23) | 0.0256 vs 0.0182 (-0.0074): does not beat, noise (boot z -1.05) | 0.0293 vs 0.0182 (-0.0111): does not beat, noise (boot z -1.00) |
| logreg_lags | direction/acc | 0.5146 vs 0.5352 (-0.0206): does not beat, significantly worse (DM z -2.99) | 0.5009 vs 0.5161 (-0.0152): does not beat, noise (DM z -1.75) | 0.4907 vs 0.5183 (-0.0276): does not beat, significantly worse (DM z -2.87) |
| logreg_lags | direction/bal_acc | 0.5160 vs 0.5357 (-0.0197): does not beat, significantly worse (boot z -2.75) | 0.5044 vs 0.5150 (-0.0106): does not beat, noise (boot z -1.39) | 0.4945 vs 0.5176 (-0.0231): does not beat, significantly worse (boot z -2.95) |
| contrarian | direction/mcc | 0.0325 vs 0.0670 (-0.0345): does not beat, noise (boot z -1.53) | 0.0091 vs 0.0384 (-0.0292): does not beat, noise (boot z -1.10) | -0.0113 vs 0.0385 (-0.0499): does not beat, noise (boot z -1.90) |
| contrarian | direction/auc | 0.5230 vs 0.5329 (-0.0099): does not beat, noise (boot z -0.80) | 0.5072 vs 0.5211 (-0.0139): does not beat, noise (boot z -0.89) | 0.5057 vs 0.5267 (-0.0209): does not beat, noise (boot z -1.44) |
| contrarian | direction/brier | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -1.24) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.79) | 0.2510 vs 0.2497 (-0.0013): does not beat, significantly worse (DM z -2.13) |
| contrarian | direction/ece_pos | 0.0172 vs 0.0171 (-0.0000): does not beat, noise (boot z -0.00) | 0.0256 vs 0.0158 (-0.0098): does not beat, noise (boot z -1.00) | 0.0293 vs 0.0170 (-0.0123): does not beat, noise (boot z -1.07) |
| contrarian | direction/acc | 0.5146 vs 0.5324 (-0.0178): does not beat, noise (DM z -1.62) | 0.5009 vs 0.5197 (-0.0189): does not beat, noise (DM z -1.46) | 0.4907 vs 0.5191 (-0.0284): does not beat, significantly worse (DM z -2.12) |
| contrarian | direction/bal_acc | 0.5160 vs 0.5333 (-0.0173): does not beat, noise (boot z -1.55) | 0.5044 vs 0.5192 (-0.0147): does not beat, noise (boot z -1.13) | 0.4945 vs 0.5193 (-0.0248): does not beat, noise (boot z -1.92) |
| class_prior | direction/mcc | 0.0325 vs 0.0000 (+0.0325): beats, noise (boot z +1.38) | 0.0091 vs 0.0000 (+0.0091): beats, noise (boot z +0.33) | -0.0113 vs 0.0000 (-0.0113): does not beat, noise (boot z -0.38) |
| class_prior | direction/auc | 0.5230 vs 0.5000 (+0.0230): beats, noise (boot z +1.46) | 0.5072 vs 0.5000 (+0.0072): beats, noise (boot z +0.38) | 0.5057 vs 0.5000 (+0.0057): beats, noise (boot z +0.28) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0001): does not beat, noise (DM z -0.16) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.24) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.03) |
| class_prior | direction/ece_pos | 0.0172 vs 0.0100 (-0.0072): does not beat, noise (boot z -1.37) | 0.0256 vs 0.0146 (-0.0110): does not beat, noise (boot z -1.42) | 0.0293 vs 0.0152 (-0.0141): does not beat, noise (boot z -1.32) |
| class_prior | direction/acc | 0.5146 vs 0.4917 (+0.0228): beats, noise (DM z +1.47) | 0.5009 vs 0.5152 (-0.0144): does not beat, noise (DM z -0.61) | 0.4907 vs 0.4848 (+0.0058): beats, noise (DM z +0.31) |
| class_prior | direction/bal_acc | 0.5160 vs 0.5000 (+0.0160): beats, noise (boot z +1.38) | 0.5044 vs 0.5000 (+0.0044): beats, noise (boot z +0.33) | 0.4945 vs 0.5000 (-0.0055): does not beat, noise (boot z -0.38) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): beats, noise (DM z +0.84) | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.65 vs 181.57 (-0.08, -0.04%): does not beat, noise (DM z -0.66) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): beats (DM z +2.15) | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.14 vs 114.19 (+0.05, +0.04%): beats, noise (DM z +0.61) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.79) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.65 vs 181.51 (-0.15, -0.08%): does not beat, noise (DM z -0.97) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.00, -0.01%): does not beat, noise (DM z -0.42) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.14 vs 114.18 (+0.04, +0.04%): beats, noise (DM z +0.44) |
| const_var | variance/crps | 60.37 vs 62.45 (+2.08, +3.33%): beats (DM z +12.32) | 73.17 vs 75.54 (+2.38, +3.14%): beats (DM z +9.97) | 84.93 vs 87.60 (+2.67, +3.05%): beats (DM z +8.43) |
| const_var | variance/nll | 6.1349 vs 6.4307 (+0.2958): beats (DM z +5.29) | 6.3462 vs 6.6279 (+0.2817): beats (DM z +4.59) | 6.5363 vs 6.7843 (+0.2480): beats (DM z +4.01) |
| const_var | variance/pit_ks | 0.0239 vs 0.0348 (+0.0109): beats (boot z +1.98) | 0.0302 vs 0.0428 (+0.0126): beats (boot z +2.53) | 0.0376 vs 0.0450 (+0.0074): beats, noise (boot z +1.28) |
| const_var | variance/corr_var_err2_spearman | 0.4080 vs 0.0000 (+0.4080): beats (boot z +14.55) | 0.3942 vs 0.0000 (+0.3942): beats (boot z +13.09) | 0.3967 vs 0.0000 (+0.3967): beats (boot z +12.68) |
| rv_gauss | variance/crps | 60.37 vs 60.07 (-0.30, -0.49%): does not beat, noise (DM z -1.44) | 73.17 vs 72.97 (-0.19, -0.26%): does not beat, noise (DM z -0.67) | 84.93 vs 84.88 (-0.05, -0.06%): does not beat, noise (DM z -0.15) |
| rv_gauss | variance/nll | 6.1349 vs 6.1424 (+0.0075): beats, noise (DM z +0.29) | 6.3462 vs 6.4108 (+0.0646): beats, noise (DM z +1.44) | 6.5363 vs 6.6172 (+0.0810): beats, noise (DM z +1.80) |
| rv_gauss | variance/pit_ks | 0.0239 vs 0.0244 (+0.0005): beats, noise (boot z +0.13) | 0.0302 vs 0.0235 (-0.0067): does not beat, noise (boot z -0.96) | 0.0376 vs 0.0245 (-0.0132): does not beat, noise (boot z -1.75) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4080 vs 0.4047 (+0.0033): beats, noise (boot z +0.49) | 0.3942 vs 0.3970 (-0.0028): does not beat, noise (boot z -0.28) | 0.3967 vs 0.3902 (+0.0066): beats, noise (boot z +0.70) |
| har | variance/crps | 60.37 vs 59.77 (-0.60, -1.00%): does not beat, significantly worse (DM z -3.76) | 73.17 vs 72.56 (-0.61, -0.84%): does not beat, significantly worse (DM z -2.81) | 84.93 vs 84.24 (-0.70, -0.83%): does not beat, significantly worse (DM z -2.68) |
| har | variance/nll | 6.1349 vs 6.0691 (-0.0658): does not beat, significantly worse (DM z -2.32) | 6.3462 vs 6.2998 (-0.0464): does not beat, noise (DM z -1.32) | 6.5363 vs 6.4803 (-0.0560): does not beat, noise (DM z -0.94) |
| har | variance/pit_ks | 0.0239 vs 0.0182 (-0.0057): does not beat, significantly worse (boot z -2.01) | 0.0302 vs 0.0266 (-0.0037): does not beat, noise (boot z -1.19) | 0.0376 vs 0.0296 (-0.0080): does not beat, significantly worse (boot z -2.17) |
| har | variance/corr_var_err2_spearman | 0.4080 vs 0.4177 (-0.0098): does not beat, noise (boot z -1.48) | 0.3942 vs 0.4129 (-0.0187): does not beat, noise (boot z -1.90) | 0.3967 vs 0.4135 (-0.0168): does not beat, noise (boot z -1.69) |

## Backtest (costs included)

- n_trades: 587
- total_return: -0.0524
- sharpe_net: -6.6315
- sharpe_gross: -6.6315
- sortino: -8.9217
- max_drawdown: 0.0720
- hit_rate: 0.5503
- hit_rate_gross: 0.5503
- profit_factor: 0.8769
- avg_hold_bars: 10.6831
- exposure: 0.4223
- turnover: 1142.5127
- fees_paid: 0.0000
- traded_notional: 11425341.5837
- breakeven_cost_bps: -0.9170
- gross_edge_per_trade_bps: -0.8981
- costs_paid: 0.0000
- gross_pnl: -523.8463
- net_pnl: -523.8463

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 35.3438, indicator 138.3127 (clip 20).
Clipped steps over the run: main 5.0000, indicator 15.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8694 / 7.7733 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5936 / 10.4866 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.1442 / 5.0361 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.3735 / 37.2368 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.5102 / 51.0789 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 33.0065 / 138.3127 | 1.0000 / 7.0000 | 2.3% / 16.3% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 19.2706 / 34.0929 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 35.3438 / 128.4511 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.893 (corr skip/tower=0.604), h1=0.840 (corr skip/tower=0.617), h2=0.873 (corr skip/tower=0.563).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.159, long_above 0.5183, short_below 0.4649, median 0.4961. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.24% | -6.63 | +7.20% | 587 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.75% .. +7.09%) | -0.44% | -0.65 | | |

The random null enters at the strategy's rate (0.0684 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 13% of its seeds on net return, 15% on net Sharpe and 13% on gross return.
