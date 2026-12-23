# Evaluation report - dev split - run `20261223T112331Z-b434ada3-dirty-93438eac-b161__f-2__s5-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11512 | 11986 | 12294 |
| n_eff of the scored moves (n scored // bars ahead) | 1151 | 799 | 614 |
| true up-rate | 0.5036 | 0.4981 | 0.4993 |
| calls up (predicted up-rate) | 0.7250 | 0.7395 | 0.6647 |
| accuracy | 0.5047 | 0.5156 | 0.5136 |
| balanced accuracy | 0.5030 | 0.5165 | 0.5138 |
| precision (up) | 0.5058 | 0.5093 | 0.5097 |
| recall / sensitivity (up) | 0.7280 | 0.7561 | 0.6786 |
| specificity (down) | 0.2781 | 0.2769 | 0.3491 |
| F1 (up) | 0.5969 | 0.6086 | 0.5821 |
| MCC | 0.0068 | 0.0376 | 0.0293 |
| AUC | 0.5181 | 0.5274 | 0.5253 |
| AUC unmasked (every bar that moved, no deadband) | 0.5192 | 0.5233 | 0.5230 |
| Brier | 0.2498 | 0.2496 | 0.2497 |
| ECE (positive class) | 0.0052 | 0.0123 | 0.0083 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0019 | 0.0007 |
| TP / FP / TN / FN | 4221 / 4125 / 1589 / 1577 | 4514 / 4350 / 1666 / 1456 | 4165 / 4007 / 2149 / 1973 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.8300 | 0.8205 | 0.7860 |
| Gaussian readout of the raw heads: MCC | 0.0308 | 0.0391 | 0.0367 |
| Gaussian readout of the raw heads: AUC | 0.5377 | 0.5319 | 0.5160 |
| Gaussian readout of the raw heads: Brier | 0.2529 | 0.2540 | 0.2587 |
| Gaussian readout of the raw heads: ECE | 0.0592 | 0.0600 | 0.0669 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 52.77 | 65.70 | 75.74 |
| RMSE ($), raw heads | 53.39 | 66.38 | 76.79 |
| RMSE ($), zero prediction | 52.77 | 65.70 | 75.74 |
| MAE ($), served | 35.01 | 42.99 | 49.32 |
| MAE ($), raw heads | 35.49 | 43.83 | 50.93 |
| MAE ($), zero prediction | 35.01 | 42.99 | 49.32 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0236 | -0.0209 | -0.0278 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0092 | -0.0051 | -0.0103 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0318 | 0.0528 | 0.0509 |
| corr, Spearman, raw heads | 0.0581 | 0.0568 | 0.0361 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 5.91 | 7.62 | 9.17 |
| mean realised ($) | -0.45 | -0.67 | -0.89 |
| share predicted up, raw heads | 0.8350 | 0.8233 | 0.7890 |
| share realised up | 0.4949 | 0.4883 | 0.4929 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 25.90 | 32.11 | 37.11 |
| CRPSS vs constant variance | 0.0708 | 0.0650 | 0.0652 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0789 | 0.0752 | 0.0768 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0712 | 0.0673 | 0.0685 |
| NLL | 5.2960 | 5.5193 | 5.6604 |
| PIT KS | 0.0559 | 0.0602 | 0.0690 |
| var / err^2 Spearman | 0.3087 | 0.2927 | 0.2796 |
| coverage of the 90% interval | 0.8856 | 0.8884 | 0.8886 |
| width of the 90% interval ($) | 149.85 | 187.68 | 217.62 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0277 | [0.0041, 0.0537] | WORKS |
| h1 | 0.0101 | [-0.0217, 0.0422] | NOISE |
| h2 | 0.0145 | [-0.0175, 0.0498] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7085 | n/a (beta = 0: served delta is 0) | 0.6028 |
| abs(d h1) <= abs(d h2) | 0.7233 | n/a (beta = 0: served delta is 0) | 0.5731 |
| full chain h0 <= h1 <= h2 | 0.5181 | n/a (beta = 0: served delta is 0) | 0.3155 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7329 | 0.7878 | 0.7470 | 0.6159 |
| expected if the two signs were independent | 0.6566 | 0.6569 | 0.5973 | 0.4904 |

- P(up) unanimity (all three horizons call the same side): 0.8441

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0068 vs 0.0047 (+0.0021): beats, noise (boot z +0.23) | 0.0376 vs 0.0195 (+0.0181): beats, noise (boot z +1.43) | 0.0293 vs 0.0294 (-0.0002): does not beat, noise (boot z -0.01) |
| logreg_lags | direction/auc | 0.5181 vs 0.5110 (+0.0071): beats, noise (boot z +1.55) | 0.5274 vs 0.5198 (+0.0076): beats, noise (boot z +1.20) | 0.5253 vs 0.5246 (+0.0007): beats, noise (boot z +0.10) |
| logreg_lags | direction/brier | 0.2498 vs 0.2506 (+0.0008): beats, noise (DM z +1.71) | 0.2496 vs 0.2501 (+0.0005): beats, noise (DM z +1.01) | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +0.81) |
| logreg_lags | direction/ece_pos | 0.0052 vs 0.0230 (+0.0178): beats (boot z +2.58) | 0.0123 vs 0.0172 (+0.0049): beats, noise (boot z +0.65) | 0.0083 vs 0.0157 (+0.0074): beats, noise (boot z +0.99) |
| logreg_lags | direction/acc | 0.5047 vs 0.5036 (+0.0010): beats, noise (DM z +0.25) | 0.5156 vs 0.5078 (+0.0078): beats, noise (DM z +1.33) | 0.5136 vs 0.5128 (+0.0008): beats, noise (DM z +0.13) |
| logreg_lags | direction/bal_acc | 0.5030 vs 0.5021 (+0.0009): beats, noise (boot z +0.21) | 0.5165 vs 0.5086 (+0.0079): beats, noise (boot z +1.39) | 0.5138 vs 0.5131 (+0.0007): beats, noise (boot z +0.12) |
| contrarian | direction/mcc | 0.0068 vs 0.0001 (+0.0068): beats, noise (boot z +0.33) | 0.0376 vs 0.0165 (+0.0212): beats, noise (boot z +0.87) | 0.0293 vs 0.0398 (-0.0105): does not beat, noise (boot z -0.41) |
| contrarian | direction/auc | 0.5181 vs 0.5351 (-0.0171): does not beat, noise (boot z -1.28) | 0.5274 vs 0.5550 (-0.0276): does not beat, noise (boot z -1.70) | 0.5253 vs 0.5384 (-0.0131): does not beat, noise (boot z -0.82) |
| contrarian | direction/brier | 0.2498 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.00) | 0.2496 vs 0.2497 (+0.0001): beats, noise (DM z +0.19) | 0.2497 vs 0.2499 (+0.0002): beats, noise (DM z +0.29) |
| contrarian | direction/ece_pos | 0.0052 vs 0.0148 (+0.0096): beats, noise (boot z +1.27) | 0.0123 vs 0.0169 (+0.0046): beats, noise (boot z +0.78) | 0.0083 vs 0.0160 (+0.0077): beats, noise (boot z +1.11) |
| contrarian | direction/acc | 0.5047 vs 0.5028 (+0.0019): beats, noise (DM z +0.22) | 0.5156 vs 0.5026 (+0.0130): beats, noise (DM z +1.26) | 0.5136 vs 0.5136 (+0.0000): does not beat, noise (DM z +0.00) |
| contrarian | direction/bal_acc | 0.5030 vs 0.5000 (+0.0030): beats, noise (boot z +0.38) | 0.5165 vs 0.5042 (+0.0123): beats, noise (boot z +1.40) | 0.5138 vs 0.5141 (-0.0003): does not beat, noise (boot z -0.03) |
| class_prior | direction/mcc | 0.0068 vs 0.0000 (+0.0068): beats, noise (boot z +0.36) | 0.0376 vs 0.0000 (+0.0376): beats, noise (boot z +1.84) | 0.0293 vs 0.0000 (+0.0293): beats, noise (boot z +1.23) |
| class_prior | direction/auc | 0.5181 vs 0.5000 (+0.0181): beats, noise (boot z +1.52) | 0.5274 vs 0.5000 (+0.0274): beats (boot z +1.96) | 0.5253 vs 0.5000 (+0.0253): beats, noise (boot z +1.59) |
| class_prior | direction/brier | 0.2498 vs 0.2501 (+0.0003): beats, noise (DM z +1.05) | 0.2496 vs 0.2503 (+0.0006): beats, noise (DM z +1.41) | 0.2497 vs 0.2502 (+0.0005): beats, noise (DM z +0.97) |
| class_prior | direction/ece_pos | 0.0052 vs 0.0110 (+0.0058): beats, noise (boot z +0.77) | 0.0123 vs 0.0166 (+0.0043): beats, noise (boot z +0.71) | 0.0083 vs 0.0153 (+0.0071): beats, noise (boot z +0.86) |
| class_prior | direction/acc | 0.5047 vs 0.5036 (+0.0010): beats, noise (DM z +0.10) | 0.5156 vs 0.4981 (+0.0175): beats, noise (DM z +1.53) | 0.5136 vs 0.4993 (+0.0143): beats, noise (DM z +0.94) |
| class_prior | direction/bal_acc | 0.5030 vs 0.5000 (+0.0030): beats, noise (boot z +0.36) | 0.5165 vs 0.5000 (+0.0165): beats, noise (boot z +1.86) | 0.5138 vs 0.5000 (+0.0138): beats, noise (boot z +1.24) |
| zero_delta | delta/rmse | 52.77 vs 52.77 (+0.00, +0.00%): does not beat | 65.70 vs 65.70 (+0.00, +0.00%): does not beat | 75.74 vs 75.74 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 35.01 vs 35.01 (+0.00, +0.00%): does not beat | 42.99 vs 42.99 (+0.00, +0.00%): does not beat | 49.32 vs 49.32 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 52.77 vs 52.78 (+0.01, +0.02%): beats, noise (DM z +0.64) | 65.70 vs 65.72 (+0.02, +0.03%): beats, noise (DM z +0.64) | 75.74 vs 75.77 (+0.03, +0.04%): beats, noise (DM z +0.65) |
| mean_delta | delta/mae | 35.01 vs 35.02 (+0.01, +0.02%): beats, noise (DM z +0.52) | 42.99 vs 43.02 (+0.03, +0.06%): beats, noise (DM z +1.10) | 49.32 vs 49.35 (+0.03, +0.06%): beats, noise (DM z +0.77) |
| const_var | variance/crps | 25.90 vs 27.87 (+1.97, +7.08%): beats (DM z +18.18) | 32.11 vs 34.34 (+2.23, +6.50%): beats (DM z +15.17) | 37.11 vs 39.70 (+2.59, +6.52%): beats (DM z +13.06) |
| const_var | variance/nll | 5.2960 vs 5.4287 (+0.1328): beats (DM z +3.24) | 5.5193 vs 5.6393 (+0.1200): beats (DM z +2.58) | 5.6604 vs 5.7824 (+0.1220): beats (DM z +2.59) |
| const_var | variance/pit_ks | 0.0559 vs 0.1227 (+0.0668): beats (boot z +10.73) | 0.0602 vs 0.1267 (+0.0665): beats (boot z +9.62) | 0.0690 vs 0.1305 (+0.0615): beats (boot z +9.13) |
| const_var | variance/corr_var_err2_spearman | 0.3087 vs 0.0000 (+0.3087): beats (boot z +12.66) | 0.2927 vs 0.0000 (+0.2927): beats (boot z +10.89) | 0.2796 vs 0.0000 (+0.2796): beats (boot z +9.67) |
| rv_gauss | variance/crps | 25.90 vs 25.89 (-0.01, -0.04%): does not beat, noise (DM z -0.10) | 32.11 vs 32.03 (-0.08, -0.25%): does not beat, noise (DM z -0.57) | 37.11 vs 36.98 (-0.13, -0.34%): does not beat, noise (DM z -0.68) |
| rv_gauss | variance/nll | 5.2960 vs 5.5366 (+0.2407): beats (DM z +2.48) | 5.5193 vs 5.7883 (+0.2690): beats (DM z +2.28) | 5.6604 vs 5.9763 (+0.3159): beats (DM z +2.14) |
| rv_gauss | variance/pit_ks | 0.0559 vs 0.0268 (-0.0290): does not beat, significantly worse (boot z -3.47) | 0.0602 vs 0.0288 (-0.0314): does not beat, significantly worse (boot z -3.53) | 0.0690 vs 0.0308 (-0.0382): does not beat, significantly worse (boot z -3.85) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3087 vs 0.3244 (-0.0156): does not beat, noise (boot z -1.30) | 0.2927 vs 0.2963 (-0.0036): does not beat, noise (boot z -0.27) | 0.2796 vs 0.2667 (+0.0129): beats, noise (boot z +0.90) |
| har | variance/crps | 25.90 vs 25.67 (-0.22, -0.87%): does not beat, significantly worse (DM z -3.66) | 32.11 vs 31.76 (-0.35, -1.10%): does not beat, significantly worse (DM z -3.69) | 37.11 vs 36.65 (-0.46, -1.26%): does not beat, significantly worse (DM z -3.52) |
| har | variance/nll | 5.2960 vs 5.3857 (+0.0898): beats (DM z +1.96) | 5.5193 vs 5.6206 (+0.1013): beats, noise (DM z +1.79) | 5.6604 vs 5.7879 (+0.1275): beats, noise (DM z +1.67) |
| har | variance/pit_ks | 0.0559 vs 0.0198 (-0.0360): does not beat, significantly worse (boot z -4.85) | 0.0602 vs 0.0212 (-0.0390): does not beat, significantly worse (boot z -5.27) | 0.0690 vs 0.0244 (-0.0446): does not beat, significantly worse (boot z -5.84) |
| har | variance/corr_var_err2_spearman | 0.3087 vs 0.3370 (-0.0283): does not beat, significantly worse (boot z -2.59) | 0.2927 vs 0.3140 (-0.0213): does not beat, noise (boot z -1.71) | 0.2796 vs 0.2931 (-0.0136): does not beat, noise (boot z -1.01) |

## Backtest (costs included)

- n_trades: 704
- total_return: 0.0555
- sharpe_net: 3.6002
- sharpe_gross: 3.6002
- sortino: 5.8173
- max_drawdown: 0.0863
- hit_rate: 0.5881
- hit_rate_gross: 0.5881
- profit_factor: 1.0758
- avg_hold_bars: 8.9858
- exposure: 0.4260
- turnover: 1421.6879
- fees_paid: 0.0000
- traded_notional: 14217576.3453
- breakeven_cost_bps: 0.7810
- gross_edge_per_trade_bps: 0.8280
- costs_paid: 0.0000
- gross_pnl: 555.2122
- net_pnl: 555.2122

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 46.8985, indicator 132.6540 (clip 20).
Clipped steps over the run: main 5.0000, indicator 12.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 14.2435 / 3.7720 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4075.0000 / 4298.0000 / 4388.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.8216 / 1.6996 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4093.0000 / 4269.0000 / 4414.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.2622 / 18.0889 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4072.0000 / 4293.0000 / 4414.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.8995 / 17.9846 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4889.0000 / 5137.0000 / 5262.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.2412 / 53.9493 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 4080.0000 / 4246.0000 / 4397.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 27.6877 / 45.1082 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 4079.0000 / 4283.0000 / 4407.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 46.8985 / 87.8891 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4188.0000 / 4442.0000 / 4536.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.5354 / 45.3588 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4060.0000 / 4308.0000 / 4399.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 27.0139 / 132.6540 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 4104.0000 / 4286.0000 / 4424.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.870 (corr skip/tower=0.153), h1=0.726 (corr skip/tower=0.238), h2=0.783 (corr skip/tower=0.219).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2022-09-16T10:11:00 .. 2022-09-26T17:41:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.4671, long_above 0.5206, short_below 0.4928, median 0.5070. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.55% | +3.60 | +8.63% | 704 |
| buy and hold | -3.48% | -1.43 | +9.86% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -11.83% .. +9.80%) | -0.59% | -0.36 | | |

The random null enters at the strategy's rate (0.0826 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 82% of its seeds on net return, 77% on net Sharpe and 82% on gross return.
