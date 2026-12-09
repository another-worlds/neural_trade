# Evaluation report - dev split - run `20261208T215106Z-1ba20f8e-0faab67a-compact__f-5__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9564 | 10561 | 11108 |
| n_eff of the scored moves (n scored // bars ahead) | 956 | 704 | 555 |
| true up-rate | 0.5082 | 0.5079 | 0.5078 |
| calls up (predicted up-rate) | 0.6933 | 0.6915 | 0.5555 |
| accuracy | 0.5135 | 0.5160 | 0.4927 |
| balanced accuracy | 0.5103 | 0.5130 | 0.4918 |
| precision (up) | 0.5156 | 0.5173 | 0.5005 |
| recall / sensitivity (up) | 0.7035 | 0.7043 | 0.5474 |
| specificity (down) | 0.3172 | 0.3217 | 0.4363 |
| F1 (up) | 0.5951 | 0.5965 | 0.5229 |
| MCC | 0.0224 | 0.0282 | -0.0164 |
| AUC | 0.5167 | 0.5169 | 0.5009 |
| AUC unmasked (every bar that moved, no deadband) | 0.5146 | 0.5145 | 0.5080 |
| Brier | 0.2499 | 0.2499 | 0.2499 |
| ECE (positive class) | 0.0104 | 0.0124 | 0.0103 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0082 | 0.0079 | 0.0078 |
| TP / FP / TN / FN | 3419 / 3212 / 1492 / 1441 | 3778 / 3525 / 1672 / 1586 | 3088 / 3082 / 2385 / 2553 |
| Gaussian readout: calls up | 0.5049 | 0.2469 | 0.2992 |
| Gaussian readout: MCC | -0.0121 | -0.0134 | -0.0472 |
| Gaussian readout: AUC | 0.4974 | 0.4830 | 0.4707 |
| Gaussian readout: Brier | 0.2500 | 0.2507 | 0.2512 |
| Gaussian readout: ECE | 0.0081 | 0.0222 | 0.0393 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 102.00 | 124.25 | 143.60 |
| RMSE ($), raw heads | 103.11 | 127.36 | 148.17 |
| RMSE ($), zero prediction | 101.98 | 124.00 | 143.03 |
| MAE ($), served | 69.22 | 85.16 | 98.79 |
| MAE ($), raw heads | 69.80 | 87.64 | 102.40 |
| MAE ($), zero prediction | 69.23 | 85.06 | 98.48 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0003 | -0.0040 | -0.0079 |
| skill vs zero, raw heads | -0.0223 | -0.0549 | -0.0731 |
| EV, served | -0.0003 | -0.0034 | -0.0074 |
| EV, raw heads | -0.0224 | -0.0455 | -0.0686 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0334 | -0.0449 | -0.0652 |
| corr, Spearman, raw heads | -0.0051 | -0.0279 | -0.0433 |
| mean predicted ($), served | 0.05 | -1.77 | -1.63 |
| mean predicted ($), raw heads | 1.36 | -10.56 | -7.80 |
| mean realised ($) | 1.02 | 1.53 | 2.02 |
| share predicted up, raw heads | 0.4798 | 0.2320 | 0.2855 |
| share realised up | 0.5035 | 0.5032 | 0.5045 |
| shrink beta (served = beta x raw, fit on cal) | 0.0399 | 0.1676 | 0.2095 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 51.39 | 63.07 | 73.24 |
| CRPSS vs constant variance | 0.0506 | 0.0488 | 0.0444 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0617 | 0.0601 | 0.0582 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0566 | 0.0546 | 0.0519 |
| NLL | 5.9528 | 6.1541 | 6.2979 |
| PIT KS | 0.0716 | 0.0703 | 0.0724 |
| var / err^2 Spearman | 0.2941 | 0.2662 | 0.2482 |
| coverage of the 90% interval | 0.9059 | 0.9048 | 0.9032 |
| width of the 90% interval ($) | 321.29 | 395.99 | 459.02 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0347 | [-0.0112, 0.0811] | NOISE |
| h1 | 0.0210 | [-0.0220, 0.0627] | NOISE |
| h2 | 0.0446 | [0.0011, 0.0888] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.040 / h1 0.168 / h2 0.210) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8055 | 0.9563 | 0.6030 |
| abs(d h1) <= abs(d h2) | 0.5414 | 0.7714 | 0.5762 |
| full chain h0 <= h1 <= h2 | 0.3801 | 0.7300 | 0.3134 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7303 | 0.5173 | 0.7094 | 0.4489 |
| expected if the two signs were independent | 0.4927 | 0.3977 | 0.4836 | 0.2498 |

- P(up) unanimity (all three horizons call the same side): 0.7853

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0224 vs 0.0412 (-0.0188): does not beat, significantly worse (boot z -2.12) | 0.0282 vs 0.0409 (-0.0127): does not beat, noise (boot z -1.31) | -0.0164 vs 0.0257 (-0.0422): does not beat, significantly worse (boot z -2.24) |
| logreg_lags | direction/auc | 0.5167 vs 0.5243 (-0.0076): does not beat, significantly worse (boot z -2.28) | 0.5169 vs 0.5249 (-0.0080): does not beat, noise (boot z -1.92) | 0.5009 vs 0.5219 (-0.0210): does not beat, significantly worse (boot z -3.67) |
| logreg_lags | direction/brier | 0.2499 vs 0.2499 (+0.0000): beats, noise (DM z +0.05) | 0.2499 vs 0.2498 (-0.0000): does not beat, noise (DM z -0.03) | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.21) |
| logreg_lags | direction/ece_pos | 0.0104 vs 0.0063 (-0.0041): does not beat, noise (boot z -0.54) | 0.0124 vs 0.0070 (-0.0054): does not beat, noise (boot z -0.58) | 0.0103 vs 0.0098 (-0.0006): does not beat, noise (boot z -0.06) |
| logreg_lags | direction/acc | 0.5135 vs 0.5222 (-0.0087): does not beat, significantly worse (DM z -2.17) | 0.5160 vs 0.5219 (-0.0059): does not beat, noise (DM z -1.26) | 0.4927 vs 0.5149 (-0.0222): does not beat, significantly worse (DM z -2.11) |
| logreg_lags | direction/bal_acc | 0.5103 vs 0.5190 (-0.0087): does not beat, significantly worse (boot z -2.13) | 0.5130 vs 0.5188 (-0.0058): does not beat, noise (boot z -1.30) | 0.4918 vs 0.5118 (-0.0199): does not beat, significantly worse (boot z -2.17) |
| contrarian | direction/mcc | 0.0224 vs 0.0301 (-0.0077): does not beat, noise (boot z -0.31) | 0.0282 vs 0.0489 (-0.0207): does not beat, noise (boot z -1.38) | -0.0164 vs 0.0284 (-0.0448): does not beat, noise (boot z -1.69) |
| contrarian | direction/auc | 0.5167 vs 0.5218 (-0.0051): does not beat, noise (boot z -0.42) | 0.5169 vs 0.5273 (-0.0104): does not beat, noise (boot z -1.34) | 0.5009 vs 0.5216 (-0.0207): does not beat, significantly worse (boot z -2.03) |
| contrarian | direction/brier | 0.2499 vs 0.2497 (-0.0002): does not beat, noise (DM z -0.50) | 0.2499 vs 0.2498 (-0.0001): does not beat, noise (DM z -0.15) | 0.2499 vs 0.2500 (+0.0000): beats, noise (DM z +0.02) |
| contrarian | direction/ece_pos | 0.0104 vs 0.0037 (-0.0067): does not beat, noise (boot z -0.70) | 0.0124 vs 0.0102 (-0.0022): does not beat, noise (boot z -0.26) | 0.0103 vs 0.0091 (-0.0012): does not beat, noise (boot z -0.10) |
| contrarian | direction/acc | 0.5135 vs 0.5168 (-0.0033): does not beat, noise (DM z -0.31) | 0.5160 vs 0.5252 (-0.0092): does not beat, noise (DM z -1.31) | 0.4927 vs 0.5162 (-0.0235): does not beat, noise (DM z -1.65) |
| contrarian | direction/bal_acc | 0.5103 vs 0.5117 (-0.0014): does not beat, noise (boot z -0.13) | 0.5130 vs 0.5214 (-0.0084): does not beat, noise (boot z -1.23) | 0.4918 vs 0.5122 (-0.0204): does not beat, noise (boot z -1.64) |
| class_prior | direction/mcc | 0.0224 vs 0.0000 (+0.0224): beats, noise (boot z +0.98) | 0.0282 vs 0.0000 (+0.0282): beats, noise (boot z +1.18) | -0.0164 vs 0.0000 (-0.0164): does not beat, noise (boot z -0.60) |
| class_prior | direction/auc | 0.5167 vs 0.5000 (+0.0167): beats, noise (boot z +1.18) | 0.5169 vs 0.5000 (+0.0169): beats, noise (boot z +1.12) | 0.5009 vs 0.5000 (+0.0009): beats, noise (boot z +0.05) |
| class_prior | direction/brier | 0.2499 vs 0.2499 (+0.0001): beats, noise (DM z +0.19) | 0.2499 vs 0.2500 (+0.0001): beats, noise (DM z +0.30) | 0.2499 vs 0.2500 (+0.0000): beats, noise (DM z +0.06) |
| class_prior | direction/ece_pos | 0.0104 vs 0.0031 (-0.0073): does not beat, noise (boot z -0.71) | 0.0124 vs 0.0036 (-0.0089): does not beat, noise (boot z -0.77) | 0.0103 vs 0.0059 (-0.0044): does not beat, noise (boot z -0.37) |
| class_prior | direction/acc | 0.5135 vs 0.5082 (+0.0053): beats, noise (DM z +0.39) | 0.5160 vs 0.5079 (+0.0081): beats, noise (DM z +0.56) | 0.4927 vs 0.5078 (-0.0151): does not beat, noise (DM z -0.73) |
| class_prior | direction/bal_acc | 0.5103 vs 0.5000 (+0.0103): beats, noise (boot z +0.98) | 0.5130 vs 0.5000 (+0.0130): beats, noise (boot z +1.18) | 0.4918 vs 0.5000 (-0.0082): does not beat, noise (boot z -0.60) |
| zero_delta | delta/rmse | 102.00 vs 101.98 (-0.02, -0.02%): does not beat, noise (DM z -0.95) | 124.25 vs 124.00 (-0.25, -0.20%): does not beat, noise (DM z -1.91) | 143.60 vs 143.03 (-0.56, -0.39%): does not beat, significantly worse (DM z -2.33) |
| zero_delta | delta/mae | 69.22 vs 69.23 (+0.00, +0.00%): beats, noise (DM z +0.09) | 85.16 vs 85.06 (-0.10, -0.11%): does not beat, noise (DM z -1.13) | 98.79 vs 98.48 (-0.30, -0.31%): does not beat, significantly worse (DM z -2.10) |
| mean_delta | delta/rmse | 102.00 vs 101.98 (-0.01, -0.01%): does not beat, noise (DM z -0.29) | 124.25 vs 124.01 (-0.24, -0.20%): does not beat, noise (DM z -1.41) | 143.60 vs 143.04 (-0.56, -0.39%): does not beat, noise (DM z -1.93) |
| mean_delta | delta/mae | 69.22 vs 69.24 (+0.02, +0.02%): beats, noise (DM z +0.34) | 85.16 vs 85.09 (-0.07, -0.08%): does not beat, noise (DM z -0.50) | 98.79 vs 98.52 (-0.27, -0.27%): does not beat, noise (DM z -1.23) |
| const_var | variance/crps | 51.39 vs 54.13 (+2.74, +5.06%): beats (DM z +14.92) | 63.07 vs 66.30 (+3.23, +4.88%): beats (DM z +11.27) | 73.24 vs 76.64 (+3.40, +4.44%): beats (DM z +9.68) |
| const_var | variance/nll | 5.9528 vs 6.0733 (+0.1204): beats (DM z +6.08) | 6.1541 vs 6.2715 (+0.1174): beats (DM z +5.11) | 6.2979 vs 6.4138 (+0.1159): beats (DM z +5.48) |
| const_var | variance/pit_ks | 0.0716 vs 0.1130 (+0.0414): beats (boot z +4.97) | 0.0703 vs 0.1103 (+0.0400): beats (boot z +3.72) | 0.0724 vs 0.1107 (+0.0383): beats (boot z +3.22) |
| const_var | variance/corr_var_err2_spearman | 0.2941 vs 0.0000 (+0.2941): beats (boot z +12.16) | 0.2662 vs 0.0000 (+0.2662): beats (boot z +9.52) | 0.2482 vs 0.0000 (+0.2482): beats (boot z +8.20) |
| rv_gauss | variance/crps | 51.39 vs 51.07 (-0.32, -0.63%): does not beat, significantly worse (DM z -2.54) | 63.07 vs 62.68 (-0.39, -0.62%): does not beat, noise (DM z -1.86) | 73.24 vs 72.66 (-0.58, -0.79%): does not beat, noise (DM z -1.81) |
| rv_gauss | variance/nll | 5.9528 vs 6.0338 (+0.0810): beats (DM z +2.67) | 6.1541 vs 6.2339 (+0.0798): beats (DM z +2.56) | 6.2979 vs 6.3744 (+0.0765): beats (DM z +2.20) |
| rv_gauss | variance/pit_ks | 0.0716 vs 0.0252 (-0.0464): does not beat, significantly worse (boot z -10.79) | 0.0703 vs 0.0221 (-0.0482): does not beat, significantly worse (boot z -7.83) | 0.0724 vs 0.0214 (-0.0510): does not beat, significantly worse (boot z -6.44) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2941 vs 0.2695 (+0.0246): beats (boot z +3.06) | 0.2662 vs 0.2433 (+0.0229): beats (boot z +2.48) | 0.2482 vs 0.2302 (+0.0181): beats, noise (boot z +1.82) |
| har | variance/crps | 51.39 vs 50.79 (-0.60, -1.19%): does not beat, significantly worse (DM z -6.34) | 63.07 vs 62.32 (-0.75, -1.21%): does not beat, significantly worse (DM z -5.22) | 73.24 vs 72.18 (-1.06, -1.47%): does not beat, significantly worse (DM z -4.93) |
| har | variance/nll | 5.9528 vs 5.9838 (+0.0310): beats, noise (DM z +1.19) | 6.1541 vs 6.1718 (+0.0177): beats, noise (DM z +0.79) | 6.2979 vs 6.3089 (+0.0110): beats, noise (DM z +0.44) |
| har | variance/pit_ks | 0.0716 vs 0.0316 (-0.0400): does not beat, significantly worse (boot z -10.02) | 0.0703 vs 0.0295 (-0.0408): does not beat, significantly worse (boot z -10.07) | 0.0724 vs 0.0289 (-0.0435): does not beat, significantly worse (boot z -8.29) |
| har | variance/corr_var_err2_spearman | 0.2941 vs 0.2932 (+0.0008): beats, noise (boot z +0.13) | 0.2662 vs 0.2687 (-0.0025): does not beat, noise (boot z -0.33) | 0.2482 vs 0.2569 (-0.0087): does not beat, noise (boot z -1.09) |

## Backtest (costs included)

- n_trades: 253
- total_return: 0.0143
- sharpe_net: 2.0876
- sharpe_gross: 2.0876
- sortino: 2.9002
- max_drawdown: 0.0250
- hit_rate: 0.5613
- hit_rate_gross: 0.5613
- profit_factor: 1.0646
- avg_hold_bars: 12.7787
- exposure: 0.2178
- turnover: 509.1320
- fees_paid: 0.0000
- traded_notional: 5091572.9141
- breakeven_cost_bps: 0.5598
- gross_edge_per_trade_bps: 0.5894
- costs_paid: 0.0000
- gross_pnl: 142.5035
- net_pnl: 142.5035

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 14.1452, indicator 40.5196 (clip 20).
Clipped steps over the run: main 0.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 9.2374 / 5.8762 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3329.0000 / 3642.0000 / 3846.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 1.9260 / 2.3233 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3401.0000 / 3677.0000 / 3814.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.6172 / 1.1049 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3258.0000 / 3573.0000 / 3828.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 3.2780 / 2.7121 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4020.0000 / 4386.0000 / 4580.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.9636 / 21.5120 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3331.0000 / 3578.0000 / 3788.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 7.8108 / 19.2933 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3264.0000 / 3614.0000 / 3822.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 14.1452 / 40.5196 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3431.0000 / 3784.0000 / 3948.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 10.4294 / 36.1785 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3381.0000 / 3692.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 13.8335 / 23.2976 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3316.0000 / 3644.0000 / 3792.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.782 (corr skip/tower=0.654), h1=0.757 (corr skip/tower=0.644), h2=0.696 (corr skip/tower=0.372).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8364, long_above 0.5091, short_below 0.4972, median 0.5017. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.43% | +2.09 | +2.50% | 253 |
| buy and hold | +2.58% | +2.52 | +7.37% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.60% .. +4.42%) | -0.11% | -0.18 | | |

The random null enters at the strategy's rate (0.0218 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 66% of its seeds on net return, 62% on net Sharpe and 66% on gross return.
