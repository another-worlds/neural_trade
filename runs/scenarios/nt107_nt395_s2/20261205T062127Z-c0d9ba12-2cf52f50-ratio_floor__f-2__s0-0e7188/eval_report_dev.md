# Evaluation report - dev split - run `20261205T062127Z-c0d9ba12-2cf52f50-ratio_floor__f-2__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4102 | 0.3879 | 0.3743 |
| accuracy | 0.5131 | 0.5003 | 0.4902 |
| balanced accuracy | 0.5146 | 0.5037 | 0.4940 |
| precision (up) | 0.5261 | 0.5200 | 0.5071 |
| recall / sensitivity (up) | 0.4245 | 0.3914 | 0.3685 |
| specificity (down) | 0.6046 | 0.6159 | 0.6195 |
| F1 (up) | 0.4699 | 0.4466 | 0.4268 |
| MCC | 0.0297 | 0.0075 | -0.0124 |
| AUC | 0.5220 | 0.5061 | 0.5049 |
| AUC unmasked (every bar that moved, no deadband) | 0.5160 | 0.4969 | 0.4978 |
| Brier | 0.2502 | 0.2513 | 0.2511 |
| ECE (positive class) | 0.0174 | 0.0255 | 0.0297 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 1927 / 1736 / 2655 / 2612 | 1979 / 1827 / 2930 / 3077 | 1953 / 1898 / 3090 / 3347 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.3198 | 0.2781 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0119 | 0.0170 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5039 | 0.5111 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2500 | 0.2501 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0153 | 0.0200 |
| Gaussian readout of the raw heads: calls up | 0.4549 | 0.3198 | 0.2781 |
| Gaussian readout of the raw heads: MCC | 0.0235 | 0.0119 | 0.0170 |
| Gaussian readout of the raw heads: AUC | 0.5177 | 0.5040 | 0.5111 |
| Gaussian readout of the raw heads: Brier | 0.2512 | 0.2562 | 0.2556 |
| Gaussian readout of the raw heads: ECE | 0.0287 | 0.0603 | 0.0590 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.21 | 156.48 | 181.69 |
| RMSE ($), raw heads | 128.56 | 158.20 | 183.44 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.64 | 98.60 | 114.17 |
| MAE ($), raw heads | 81.75 | 99.59 | 115.23 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0013 |
| skill vs zero, raw heads | -0.0055 | -0.0220 | -0.0206 |
| EV, served | n/a (beta = 0: served delta is 0) | -0.0000 | -0.0002 |
| EV, raw heads | -0.0053 | -0.0147 | -0.0105 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0002 | -0.0093 | -0.0019 |
| corr, Spearman, raw heads | 0.0234 | 0.0011 | 0.0107 |
| mean predicted ($), served | 0.00 | -0.02 | -1.37 |
| mean predicted ($), raw heads | -0.21 | -7.27 | -10.00 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.4770 | 0.3658 | 0.3143 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0031 | 0.1371 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.36 | 73.20 | 84.99 |
| CRPSS vs constant variance | 0.0335 | 0.0309 | 0.0298 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.1308 | 6.3468 | 6.5360 |
| PIT KS | 0.0227 | 0.0302 | 0.0387 |
| var / err^2 Spearman | 0.4082 | 0.3914 | 0.3937 |
| coverage of the 90% interval | 0.8970 | 0.8995 | 0.8971 |
| width of the 90% interval ($) | 358.84 | 439.32 | 508.13 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0145 | [-0.0240, 0.0512] | NOISE |
| h1 | 0.0076 | [-0.0350, 0.0516] | NOISE |
| h2 | 0.0322 | [-0.0090, 0.0734] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.003 / h2 0.137) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7804 | n/a (beta = 0: served delta is 0) | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.6371 | 0.9946 | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.4749 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6058 | 0.6808 | 0.6944 | 0.4363 |
| expected if the two signs were independent | 0.5005 | 0.5120 | 0.5230 | 0.2994 |

- P(up) unanimity (all three horizons call the same side): 0.8253

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0297 vs 0.0716 (-0.0419): does not beat, significantly worse (boot z -2.92) | 0.0075 vs 0.0301 (-0.0225): does not beat, noise (boot z -1.46) | -0.0124 vs 0.0353 (-0.0477): does not beat, significantly worse (boot z -2.99) |
| logreg_lags | direction/auc | 0.5220 vs 0.5394 (-0.0175): does not beat, significantly worse (boot z -2.71) | 0.5061 vs 0.5258 (-0.0196): does not beat, significantly worse (boot z -2.42) | 0.5049 vs 0.5259 (-0.0210): does not beat, significantly worse (boot z -2.32) |
| logreg_lags | direction/brier | 0.2502 vs 0.2496 (-0.0006): does not beat, significantly worse (DM z -2.00) | 0.2513 vs 0.2506 (-0.0007): does not beat, noise (DM z -1.72) | 0.2511 vs 0.2503 (-0.0008): does not beat, noise (DM z -1.79) |
| logreg_lags | direction/ece_pos | 0.0174 vs 0.0195 (+0.0021): beats, noise (boot z +0.20) | 0.0255 vs 0.0182 (-0.0074): does not beat, noise (boot z -1.04) | 0.0297 vs 0.0182 (-0.0115): does not beat, noise (boot z -1.03) |
| logreg_lags | direction/acc | 0.5131 vs 0.5352 (-0.0221): does not beat, significantly worse (DM z -3.16) | 0.5003 vs 0.5161 (-0.0158): does not beat, noise (DM z -1.85) | 0.4902 vs 0.5183 (-0.0281): does not beat, significantly worse (DM z -2.92) |
| logreg_lags | direction/bal_acc | 0.5146 vs 0.5357 (-0.0211): does not beat, significantly worse (boot z -2.97) | 0.5037 vs 0.5150 (-0.0113): does not beat, noise (boot z -1.49) | 0.4940 vs 0.5176 (-0.0236): does not beat, significantly worse (boot z -3.03) |
| contrarian | direction/mcc | 0.0297 vs 0.0670 (-0.0374): does not beat, noise (boot z -1.66) | 0.0075 vs 0.0384 (-0.0308): does not beat, noise (boot z -1.17) | -0.0124 vs 0.0385 (-0.0510): does not beat, noise (boot z -1.96) |
| contrarian | direction/auc | 0.5220 vs 0.5329 (-0.0109): does not beat, noise (boot z -0.88) | 0.5061 vs 0.5211 (-0.0150): does not beat, noise (boot z -0.97) | 0.5049 vs 0.5267 (-0.0218): does not beat, noise (boot z -1.49) |
| contrarian | direction/brier | 0.2502 vs 0.2495 (-0.0007): does not beat, noise (DM z -1.31) | 0.2513 vs 0.2500 (-0.0014): does not beat, noise (DM z -1.86) | 0.2511 vs 0.2497 (-0.0013): does not beat, significantly worse (DM z -2.19) |
| contrarian | direction/ece_pos | 0.0174 vs 0.0171 (-0.0002): does not beat, noise (boot z -0.02) | 0.0255 vs 0.0158 (-0.0097): does not beat, noise (boot z -0.99) | 0.0297 vs 0.0170 (-0.0127): does not beat, noise (boot z -1.11) |
| contrarian | direction/acc | 0.5131 vs 0.5324 (-0.0193): does not beat, noise (DM z -1.75) | 0.5003 vs 0.5197 (-0.0195): does not beat, noise (DM z -1.52) | 0.4902 vs 0.5191 (-0.0289): does not beat, significantly worse (DM z -2.17) |
| contrarian | direction/bal_acc | 0.5146 vs 0.5333 (-0.0187): does not beat, noise (boot z -1.69) | 0.5037 vs 0.5192 (-0.0155): does not beat, noise (boot z -1.19) | 0.4940 vs 0.5193 (-0.0253): does not beat, significantly worse (boot z -1.98) |
| class_prior | direction/mcc | 0.0297 vs 0.0000 (+0.0297): beats, noise (boot z +1.27) | 0.0075 vs 0.0000 (+0.0075): beats, noise (boot z +0.27) | -0.0124 vs 0.0000 (-0.0124): does not beat, noise (boot z -0.42) |
| class_prior | direction/auc | 0.5220 vs 0.5000 (+0.0220): beats, noise (boot z +1.39) | 0.5061 vs 0.5000 (+0.0061): beats, noise (boot z +0.32) | 0.5049 vs 0.5000 (+0.0049): beats, noise (boot z +0.24) |
| class_prior | direction/brier | 0.2502 vs 0.2500 (-0.0002): does not beat, noise (DM z -0.22) | 0.2513 vs 0.2500 (-0.0014): does not beat, noise (DM z -1.29) | 0.2511 vs 0.2500 (-0.0011): does not beat, noise (DM z -1.07) |
| class_prior | direction/ece_pos | 0.0174 vs 0.0100 (-0.0074): does not beat, noise (boot z -1.37) | 0.0255 vs 0.0146 (-0.0110): does not beat, noise (boot z -1.40) | 0.0297 vs 0.0152 (-0.0145): does not beat, noise (boot z -1.35) |
| class_prior | direction/acc | 0.5131 vs 0.4917 (+0.0214): beats, noise (DM z +1.38) | 0.5003 vs 0.5152 (-0.0150): does not beat, noise (DM z -0.65) | 0.4902 vs 0.4848 (+0.0053): beats, noise (DM z +0.29) |
| class_prior | direction/bal_acc | 0.5146 vs 0.5000 (+0.0146): beats, noise (boot z +1.27) | 0.5037 vs 0.5000 (+0.0037): beats, noise (boot z +0.27) | 0.4940 vs 0.5000 (-0.0060): does not beat, noise (boot z -0.42) |
| zero_delta | delta/rmse | 128.21 vs 128.21 (+0.00, +0.00%): does not beat | 156.48 vs 156.48 (-0.00, -0.00%): does not beat, noise (DM z -0.91) | 181.69 vs 181.57 (-0.12, -0.06%): does not beat, noise (DM z -1.05) |
| zero_delta | delta/mae | 81.64 vs 81.64 (+0.00, +0.00%): does not beat | 98.60 vs 98.60 (+0.00, +0.00%): beats, noise (DM z +0.18) | 114.17 vs 114.19 (+0.02, +0.02%): beats, noise (DM z +0.28) |
| mean_delta | delta/rmse | 128.21 vs 128.19 (-0.02, -0.02%): does not beat, noise (DM z -1.83) | 156.48 vs 156.44 (-0.04, -0.03%): does not beat, noise (DM z -1.82) | 181.69 vs 181.51 (-0.18, -0.10%): does not beat, noise (DM z -1.31) |
| mean_delta | delta/mae | 81.64 vs 81.63 (-0.01, -0.01%): does not beat, noise (DM z -0.49) | 98.60 vs 98.60 (-0.00, -0.00%): does not beat, noise (DM z -0.11) | 114.17 vs 114.18 (+0.01, +0.01%): beats, noise (DM z +0.16) |
| const_var | variance/crps | 60.36 vs 62.45 (+2.09, +3.35%): beats (DM z +12.27) | 73.20 vs 75.54 (+2.34, +3.09%): beats (DM z +9.92) | 84.99 vs 87.60 (+2.61, +2.98%): beats (DM z +8.33) |
| const_var | variance/nll | 6.1308 vs 6.4307 (+0.2999): beats (DM z +5.30) | 6.3468 vs 6.6279 (+0.2811): beats (DM z +4.60) | 6.5360 vs 6.7843 (+0.2483): beats (DM z +4.11) |
| const_var | variance/pit_ks | 0.0227 vs 0.0348 (+0.0121): beats (boot z +2.41) | 0.0302 vs 0.0428 (+0.0126): beats (boot z +2.51) | 0.0387 vs 0.0450 (+0.0063): beats, noise (boot z +1.11) |
| const_var | variance/corr_var_err2_spearman | 0.4082 vs 0.0000 (+0.4082): beats (boot z +14.59) | 0.3914 vs 0.0000 (+0.3914): beats (boot z +13.00) | 0.3937 vs 0.0000 (+0.3937): beats (boot z +12.54) |
| rv_gauss | variance/crps | 60.36 vs 60.07 (-0.29, -0.48%): does not beat, noise (DM z -1.41) | 73.20 vs 72.97 (-0.23, -0.32%): does not beat, noise (DM z -0.79) | 84.99 vs 84.88 (-0.11, -0.13%): does not beat, noise (DM z -0.32) |
| rv_gauss | variance/nll | 6.1308 vs 6.1424 (+0.0116): beats, noise (DM z +0.43) | 6.3468 vs 6.4108 (+0.0640): beats, noise (DM z +1.33) | 6.5360 vs 6.6172 (+0.0813): beats, noise (DM z +1.77) |
| rv_gauss | variance/pit_ks | 0.0227 vs 0.0244 (+0.0017): beats, noise (boot z +0.41) | 0.0302 vs 0.0235 (-0.0067): does not beat, noise (boot z -0.95) | 0.0387 vs 0.0245 (-0.0142): does not beat, noise (boot z -1.86) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4082 vs 0.4047 (+0.0036): beats, noise (boot z +0.54) | 0.3914 vs 0.3970 (-0.0056): does not beat, noise (boot z -0.55) | 0.3937 vs 0.3902 (+0.0035): beats, noise (boot z +0.37) |
| har | variance/crps | 60.36 vs 59.77 (-0.59, -0.99%): does not beat, significantly worse (DM z -3.75) | 73.20 vs 72.56 (-0.64, -0.89%): does not beat, significantly worse (DM z -2.95) | 84.99 vs 84.24 (-0.75, -0.90%): does not beat, significantly worse (DM z -2.88) |
| har | variance/nll | 6.1308 vs 6.0691 (-0.0617): does not beat, significantly worse (DM z -2.31) | 6.3468 vs 6.2998 (-0.0470): does not beat, noise (DM z -1.48) | 6.5360 vs 6.4803 (-0.0557): does not beat, noise (DM z -1.00) |
| har | variance/pit_ks | 0.0227 vs 0.0182 (-0.0045): does not beat, noise (boot z -1.75) | 0.0302 vs 0.0266 (-0.0037): does not beat, noise (boot z -1.17) | 0.0387 vs 0.0296 (-0.0091): does not beat, significantly worse (boot z -2.48) |
| har | variance/corr_var_err2_spearman | 0.4082 vs 0.4177 (-0.0095): does not beat, noise (boot z -1.45) | 0.3914 vs 0.4129 (-0.0215): does not beat, significantly worse (boot z -2.14) | 0.3937 vs 0.4135 (-0.0199): does not beat, significantly worse (boot z -2.05) |

## Backtest (costs included)

- n_trades: 592
- total_return: -0.0442
- sharpe_net: -5.5879
- sharpe_gross: -5.5879
- sortino: -7.5485
- max_drawdown: 0.0657
- hit_rate: 0.5507
- hit_rate_gross: 0.5507
- profit_factor: 0.8959
- avg_hold_bars: 10.7027
- exposure: 0.4267
- turnover: 1153.0609
- fees_paid: 0.0000
- traded_notional: 11530834.9085
- breakeven_cost_bps: -0.7671
- gross_edge_per_trade_bps: -0.7456
- costs_paid: 0.0000
- gross_pnl: -442.2725
- net_pnl: -442.2725

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8975, indicator 232.6861 (clip 20).
Clipped steps over the run: main 13.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.8975 / 4.4078 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.7967 / 9.4402 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 8.3671 / 26.4780 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.1501 / 39.6331 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 25.1627 / 56.9441 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.0335 / 99.4713 | 2.0000 / 8.0000 | 4.7% / 18.6% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.6343 / 33.6854 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 23.0724 / 232.6861 | 5.0000 / 4.0000 | 11.6% / 9.3% | 0.0000 | 3096.0000 / 3401.0000 / 3598.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.579), h1=0.842 (corr skip/tower=0.603), h2=0.875 (corr skip/tower=0.554).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.177, long_above 0.5183, short_below 0.4648, median 0.4961. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -4.42% | -5.59 | +6.57% | 592 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.88% .. +6.99%) | -0.44% | -0.66 | | |

The random null enters at the strategy's rate (0.0695 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 15% of its seeds on net return, 18% on net Sharpe and 15% on gross return.
