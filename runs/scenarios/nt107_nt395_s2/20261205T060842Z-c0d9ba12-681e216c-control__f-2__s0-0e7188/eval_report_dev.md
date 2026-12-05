# Evaluation report - dev split - run `20261205T060842Z-c0d9ba12-681e216c-control__f-2__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4100 | 0.3812 | 0.3669 |
| accuracy | 0.5149 | 0.5008 | 0.4906 |
| balanced accuracy | 0.5164 | 0.5044 | 0.4946 |
| precision (up) | 0.5283 | 0.5210 | 0.5078 |
| recall / sensitivity (up) | 0.4261 | 0.3855 | 0.3617 |
| specificity (down) | 0.6067 | 0.6233 | 0.6275 |
| F1 (up) | 0.4717 | 0.4431 | 0.4225 |
| MCC | 0.0333 | 0.0090 | -0.0112 |
| AUC | 0.5222 | 0.5071 | 0.5051 |
| AUC unmasked (every bar that moved, no deadband) | 0.5161 | 0.4976 | 0.4979 |
| Brier | 0.2502 | 0.2513 | 0.2510 |
| ECE (positive class) | 0.0173 | 0.0257 | 0.0289 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1934 / 1727 / 2664 / 2605 | 1949 / 1792 / 2965 / 3107 | 1917 / 1858 / 3130 / 3383 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2367 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0346 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5147 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0209 |
| Gaussian readout of the raw heads: calls up | 0.4879 | 0.2905 | 0.2367 |
| Gaussian readout of the raw heads: MCC | 0.0275 | 0.0131 | 0.0346 |
| Gaussian readout of the raw heads: AUC | 0.5251 | 0.5071 | 0.5147 |
| Gaussian readout of the raw heads: Brier | 0.2504 | 0.2559 | 0.2562 |
| Gaussian readout of the raw heads: ECE | 0.0271 | 0.0624 | 0.0655 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.70 |
| RMSE ($), raw heads | 128.54 | 158.16 | 183.83 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.16 |
| MAE ($), raw heads | 81.64 | 99.55 | 115.38 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0014 |
| skill vs zero, raw heads | -0.0052 | -0.0216 | -0.0250 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | -0.0002 |
| EV, raw heads | -0.0051 | -0.0129 | -0.0116 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0054 | 0.0018 | -0.0004 |
| corr, Spearman, raw heads | 0.0322 | 0.0076 | 0.0165 |
| mean predicted ($), served | 0.00 | 0.00 | -1.58 |
| mean predicted ($), raw heads | -0.09 | -8.28 | -12.35 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.5016 | 0.3342 | 0.2729 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.1276 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.36 | 73.16 | 84.95 |
| CRPSS vs constant variance | 0.0335 | 0.0315 | 0.0303 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1319 | 6.3373 | 6.5282 |
| PIT KS | 0.0235 | 0.0300 | 0.0385 |
| var / err^2 Spearman | 0.4088 | 0.3948 | 0.3974 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8970 |
| width of the 90% interval ($) | 358.84 | 439.25 | 507.62 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0146 | [-0.0232, 0.0503] | NOISE |
| h1 | 0.0093 | [-0.0313, 0.0520] | NOISE |
| h2 | 0.0321 | [-0.0074, 0.0741] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.128) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7752 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6843 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.5095 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5987 | 0.6876 | 0.7143 | 0.4229 |
| expected if the two signs were independent | 0.5000 | 0.5167 | 0.5314 | 0.2879 |

- P(up) unanimity (all three horizons call the same side): 0.8269

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0333 vs 0.0716 (-0.0382): does not beat, significantly worse (boot z -2.63) | 0.0090 vs 0.0301 (-0.0210): does not beat, noise (boot z -1.36) | -0.0112 vs 0.0353 (-0.0465): does not beat, significantly worse (boot z -2.89) |
| logreg_lags | direction/auc | 0.5222 vs 0.5394 (-0.0172): does not beat, significantly worse (boot z -2.72) | 0.5071 vs 0.5258 (-0.0187): does not beat, significantly worse (boot z -2.32) | 0.5051 vs 0.5259 (-0.0208): does not beat, significantly worse (boot z -2.31) |
| logreg_lags | direction/brier | 0.2502 vs 0.2496 (-0.0006): does not beat, noise (DM z -1.94) | 0.2513 vs 0.2506 (-0.0007): does not beat, noise (DM z -1.59) | 0.2510 vs 0.2503 (-0.0008): does not beat, noise (DM z -1.70) |
| logreg_lags | direction/ece_pos | 0.0173 vs 0.0195 (+0.0022): beats, noise (boot z +0.23) | 0.0257 vs 0.0182 (-0.0075): does not beat, noise (boot z -1.07) | 0.0289 vs 0.0182 (-0.0107): does not beat, noise (boot z -0.98) |
| logreg_lags | direction/acc | 0.5149 vs 0.5352 (-0.0203): does not beat, significantly worse (DM z -2.92) | 0.5008 vs 0.5161 (-0.0153): does not beat, noise (DM z -1.76) | 0.4906 vs 0.5183 (-0.0277): does not beat, significantly worse (DM z -2.84) |
| logreg_lags | direction/bal_acc | 0.5164 vs 0.5357 (-0.0193): does not beat, significantly worse (boot z -2.68) | 0.5044 vs 0.5150 (-0.0106): does not beat, noise (boot z -1.40) | 0.4946 vs 0.5176 (-0.0230): does not beat, significantly worse (boot z -2.94) |
| contrarian | direction/mcc | 0.0333 vs 0.0670 (-0.0337): does not beat, noise (boot z -1.50) | 0.0090 vs 0.0384 (-0.0293): does not beat, noise (boot z -1.12) | -0.0112 vs 0.0385 (-0.0497): does not beat, noise (boot z -1.89) |
| contrarian | direction/auc | 0.5222 vs 0.5329 (-0.0107): does not beat, noise (boot z -0.86) | 0.5071 vs 0.5211 (-0.0140): does not beat, noise (boot z -0.91) | 0.5051 vs 0.5267 (-0.0216): does not beat, noise (boot z -1.47) |
| contrarian | direction/brier | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -1.29) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.80) | 0.2510 vs 0.2497 (-0.0013): does not beat, significantly worse (DM z -2.14) |
| contrarian | direction/ece_pos | 0.0173 vs 0.0171 (-0.0001): does not beat, noise (boot z -0.01) | 0.0257 vs 0.0158 (-0.0099): does not beat, noise (boot z -1.01) | 0.0289 vs 0.0170 (-0.0119): does not beat, noise (boot z -1.06) |
| contrarian | direction/acc | 0.5149 vs 0.5324 (-0.0175): does not beat, noise (DM z -1.59) | 0.5008 vs 0.5197 (-0.0190): does not beat, noise (DM z -1.47) | 0.4906 vs 0.5191 (-0.0285): does not beat, significantly worse (DM z -2.12) |
| contrarian | direction/bal_acc | 0.5164 vs 0.5333 (-0.0169): does not beat, noise (boot z -1.53) | 0.5044 vs 0.5192 (-0.0148): does not beat, noise (boot z -1.14) | 0.4946 vs 0.5193 (-0.0247): does not beat, noise (boot z -1.91) |
| class_prior | direction/mcc | 0.0333 vs 0.0000 (+0.0333): beats, noise (boot z +1.40) | 0.0090 vs 0.0000 (+0.0090): beats, noise (boot z +0.32) | -0.0112 vs 0.0000 (-0.0112): does not beat, noise (boot z -0.37) |
| class_prior | direction/auc | 0.5222 vs 0.5000 (+0.0222): beats, noise (boot z +1.41) | 0.5071 vs 0.5000 (+0.0071): beats, noise (boot z +0.37) | 0.5051 vs 0.5000 (+0.0051): beats, noise (boot z +0.25) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.20) | 0.2513 vs 0.2500 (-0.0013): does not beat, noise (DM z -1.24) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -1.05) |
| class_prior | direction/ece_pos | 0.0173 vs 0.0100 (-0.0073): does not beat, noise (boot z -1.39) | 0.0257 vs 0.0146 (-0.0111): does not beat, noise (boot z -1.45) | 0.0289 vs 0.0152 (-0.0137): does not beat, noise (boot z -1.31) |
| class_prior | direction/acc | 0.5149 vs 0.4917 (+0.0232): beats, noise (DM z +1.49) | 0.5008 vs 0.5152 (-0.0145): does not beat, noise (DM z -0.62) | 0.4906 vs 0.4848 (+0.0057): beats, noise (DM z +0.31) |
| class_prior | direction/bal_acc | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +1.40) | 0.5044 vs 0.5000 (+0.0044): beats, noise (boot z +0.32) | 0.4946 vs 0.5000 (-0.0054): does not beat, noise (boot z -0.37) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (+0.00, +0.00%): does not beat | 181.70 vs 181.57 (-0.13, -0.07%): does not beat, noise (DM z -1.03) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): does not beat | 114.16 vs 114.19 (+0.03, +0.02%): beats, noise (DM z +0.36) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.84) | 181.70 vs 181.51 (-0.19, -0.11%): does not beat, noise (DM z -1.26) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.13) | 114.16 vs 114.18 (+0.02, +0.02%): beats, noise (DM z +0.23) |
| const_var | variance/crps | 60.36 vs 62.45 (+2.09, +3.35%): beats (DM z +12.38) | 73.16 vs 75.54 (+2.38, +3.15%): beats (DM z +10.05) | 84.95 vs 87.60 (+2.65, +3.03%): beats (DM z +8.46) |
| const_var | variance/nll | 6.1319 vs 6.4307 (+0.2988): beats (DM z +5.29) | 6.3373 vs 6.6279 (+0.2906): beats (DM z +4.47) | 6.5282 vs 6.7843 (+0.2561): beats (DM z +4.05) |
| const_var | variance/pit_ks | 0.0235 vs 0.0348 (+0.0113): beats (boot z +2.13) | 0.0300 vs 0.0428 (+0.0128): beats (boot z +2.56) | 0.0385 vs 0.0450 (+0.0065): beats, noise (boot z +1.09) |
| const_var | variance/corr_var_err2_spearman | 0.4088 vs 0.0000 (+0.4088): beats (boot z +14.61) | 0.3948 vs 0.0000 (+0.3948): beats (boot z +13.09) | 0.3974 vs 0.0000 (+0.3974): beats (boot z +12.72) |
| rv_gauss | variance/crps | 60.36 vs 60.07 (-0.29, -0.48%): does not beat, noise (DM z -1.39) | 73.16 vs 72.97 (-0.19, -0.26%): does not beat, noise (DM z -0.65) | 84.95 vs 84.88 (-0.07, -0.08%): does not beat, noise (DM z -0.20) |
| rv_gauss | variance/nll | 6.1319 vs 6.1424 (+0.0105): beats, noise (DM z +0.39) | 6.3373 vs 6.4108 (+0.0734): beats, noise (DM z +1.47) | 6.5282 vs 6.6172 (+0.0890): beats, noise (DM z +1.83) |
| rv_gauss | variance/pit_ks | 0.0235 vs 0.0244 (+0.0009): beats, noise (boot z +0.22) | 0.0300 vs 0.0235 (-0.0065): does not beat, noise (boot z -0.92) | 0.0385 vs 0.0245 (-0.0140): does not beat, noise (boot z -1.82) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4088 vs 0.4047 (+0.0041): beats, noise (boot z +0.62) | 0.3948 vs 0.3970 (-0.0021): does not beat, noise (boot z -0.21) | 0.3974 vs 0.3902 (+0.0072): beats, noise (boot z +0.77) |
| har | variance/crps | 60.36 vs 59.77 (-0.59, -0.99%): does not beat, significantly worse (DM z -3.73) | 73.16 vs 72.56 (-0.60, -0.83%): does not beat, significantly worse (DM z -2.79) | 84.95 vs 84.24 (-0.71, -0.84%): does not beat, significantly worse (DM z -2.77) |
| har | variance/nll | 6.1319 vs 6.0691 (-0.0629): does not beat, significantly worse (DM z -2.32) | 6.3373 vs 6.2998 (-0.0376): does not beat, noise (DM z -1.19) | 6.5282 vs 6.4803 (-0.0479): does not beat, noise (DM z -0.90) |
| har | variance/pit_ks | 0.0235 vs 0.0182 (-0.0053): does not beat, significantly worse (boot z -1.96) | 0.0300 vs 0.0266 (-0.0035): does not beat, noise (boot z -1.14) | 0.0385 vs 0.0296 (-0.0089): does not beat, significantly worse (boot z -2.28) |
| har | variance/corr_var_err2_spearman | 0.4088 vs 0.4177 (-0.0089): does not beat, noise (boot z -1.34) | 0.3948 vs 0.4129 (-0.0181): does not beat, noise (boot z -1.83) | 0.3974 vs 0.4135 (-0.0162): does not beat, noise (boot z -1.65) |

## Backtest (costs included)

- n_trades: 588
- total_return: -0.0534
- sharpe_net: -6.7687
- sharpe_gross: -6.7687
- sortino: -9.1177
- max_drawdown: 0.0729
- hit_rate: 0.5510
- hit_rate_gross: 0.5510
- profit_factor: 0.8737
- avg_hold_bars: 10.7432
- exposure: 0.4254
- turnover: 1145.3579
- fees_paid: 0.0000
- traded_notional: 11453880.0694
- breakeven_cost_bps: -0.9324
- gross_edge_per_trade_bps: -0.9150
- costs_paid: 0.0000
- gross_pnl: -533.9634
- net_pnl: -533.9634

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 110.0247, indicator 275.4900 (clip 20).
Clipped steps over the run: main 7.0000, indicator 13.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8694 / 25.3155 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 8.6035 / 39.3552 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.7912 / 3.9345 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 20.6641 / 115.8856 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.5122 / 9.8304 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 23.4342 / 37.3008 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 23.5290 / 47.0480 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 110.0247 / 275.4900 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.891 (corr skip/tower=0.596), h1=0.836 (corr skip/tower=0.623), h2=0.872 (corr skip/tower=0.559).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.158, long_above 0.5180, short_below 0.4652, median 0.4960. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -5.34% | -6.77 | +7.29% | 588 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.74% .. +7.00%) | -0.40% | -0.60 | | |

The random null enters at the strategy's rate (0.0689 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 12% of its seeds on net return, 13% on net Sharpe and 12% on gross return.
