# Evaluation report - dev split - run `20261205T061509Z-c0d9ba12-08b71699-window_sigma__f-2__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8930 | 9813 | 10288 |
| n_eff of the scored moves (n scored // bars ahead) | 893 | 654 | 514 |
| true up-rate | 0.5083 | 0.5152 | 0.5152 |
| calls up (predicted up-rate) | 0.4718 | 0.4837 | 0.4871 |
| accuracy | 0.5254 | 0.5148 | 0.5180 |
| balanced accuracy | 0.5259 | 0.5153 | 0.5184 |
| precision (up) | 0.5357 | 0.5311 | 0.5340 |
| recall / sensitivity (up) | 0.4972 | 0.4986 | 0.5049 |
| specificity (down) | 0.5545 | 0.5321 | 0.5319 |
| F1 (up) | 0.5158 | 0.5143 | 0.5191 |
| MCC | 0.0519 | 0.0307 | 0.0368 |
| AUC | 0.5295 | 0.5151 | 0.5164 |
| AUC unmasked (every bar that moved, no deadband) | 0.5234 | 0.5085 | 0.5097 |
| Brier | 0.2497 | 0.2509 | 0.2510 |
| ECE (positive class) | 0.0113 | 0.0180 | 0.0176 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0083 | 0.0152 | 0.0152 |
| TP / FP / TN / FN | 2257 / 1956 / 2435 / 2282 | 2521 / 2226 / 2531 / 2535 | 2676 / 2335 / 2653 / 2624 |
| Gaussian readout: calls up | 0.2467 | 0.2655 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0136 | 0.0419 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5126 | 0.5355 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | 0.2499 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0133 | 0.0160 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.2467 | 0.2655 | 0.2356 |
| Gaussian readout of the raw heads: MCC | 0.0136 | 0.0419 | 0.0400 |
| Gaussian readout of the raw heads: AUC | 0.5126 | 0.5355 | 0.5370 |
| Gaussian readout of the raw heads: Brier | 0.2500 | 0.2499 | 0.2506 |
| Gaussian readout of the raw heads: ECE | 0.0170 | 0.0314 | 0.0395 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 128.35 | 156.47 | 181.57 |
| RMSE ($), raw heads | 128.48 | 156.57 | 182.37 |
| RMSE ($), zero prediction | 128.21 | 156.48 | 181.57 |
| MAE ($), served | 81.68 | 98.58 | 114.19 |
| MAE ($), raw heads | 81.73 | 98.61 | 114.58 |
| MAE ($), zero prediction | 81.64 | 98.60 | 114.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0021 | 0.0001 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0042 | -0.0011 | -0.0088 |
| EV, served | -0.0012 | 0.0003 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0025 | 0.0027 | -0.0017 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0239 | 0.0520 | 0.0278 |
| corr, Spearman, raw heads | -0.0014 | 0.0375 | 0.0273 |
| mean predicted ($), served | -1.15 | -0.21 | 0.00 |
| mean predicted ($), raw heads | -2.02 | -4.21 | -7.49 |
| mean realised ($) | 5.84 | 8.83 | 11.84 |
| share predicted up, raw heads | 0.2645 | 0.2738 | 0.2365 |
| share realised up | 0.5064 | 0.5041 | 0.5044 |
| shrink beta (served = beta x raw, fit on cal) | 0.5706 | 0.0490 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 60.20 | 73.18 | 85.01 |
| CRPSS vs constant variance | 0.0361 | 0.0312 | 0.0296 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0430 | 0.0395 | 0.0384 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0381 | 0.0340 | 0.0311 |
| NLL | 6.0747 | 6.3206 | 6.5208 |
| PIT KS | 0.0366 | 0.0471 | 0.0413 |
| var / err^2 Spearman | 0.4042 | 0.3942 | 0.3867 |
| coverage of the 90% interval | 0.8972 | 0.8995 | 0.8968 |
| width of the 90% interval ($) | 358.30 | 438.95 | 508.52 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0093 | [-0.0301, 0.0441] | NOISE |
| h1 | 0.0063 | [-0.0357, 0.0500] | NOISE |
| h2 | -0.0099 | [-0.0512, 0.0325] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.571 / h1 0.049 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8086 | 0.0706 | 0.5940 |
| abs(d h1) <= abs(d h2) | 0.8035 | n/a (beta = 0: served delta is 0) | 0.5837 |
| full chain h0 <= h1 <= h2 | 0.6259 | n/a (beta = 0: served delta is 0) | 0.3133 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6084 | 0.6247 | 0.6219 | 0.4553 |
| expected if the two signs were independent | 0.4861 | 0.4842 | 0.4847 | 0.3216 |

- P(up) unanimity (all three horizons call the same side): 0.8449

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0519 vs 0.0716 (-0.0197): does not beat, noise (boot z -1.96) | 0.0307 vs 0.0301 (+0.0006): beats, noise (boot z +0.07) | 0.0368 vs 0.0353 (+0.0015): beats, noise (boot z +0.17) |
| logreg_lags | direction/auc | 0.5295 vs 0.5394 (-0.0100): does not beat, noise (boot z -1.89) | 0.5151 vs 0.5258 (-0.0106): does not beat, significantly worse (boot z -2.32) | 0.5164 vs 0.5259 (-0.0095): does not beat, noise (boot z -1.50) |
| logreg_lags | direction/brier | 0.2497 vs 0.2496 (-0.0001): does not beat, noise (DM z -0.22) | 0.2509 vs 0.2506 (-0.0003): does not beat, noise (DM z -0.46) | 0.2510 vs 0.2503 (-0.0007): does not beat, noise (DM z -1.03) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0195 (+0.0082): beats, noise (boot z +0.91) | 0.0180 vs 0.0182 (+0.0001): beats, noise (boot z +0.02) | 0.0176 vs 0.0182 (+0.0007): beats, noise (boot z +0.10) |
| logreg_lags | direction/acc | 0.5254 vs 0.5352 (-0.0097): does not beat, significantly worse (DM z -2.00) | 0.5148 vs 0.5161 (-0.0012): does not beat, noise (DM z -0.28) | 0.5180 vs 0.5183 (-0.0003): does not beat, noise (DM z -0.06) |
| logreg_lags | direction/bal_acc | 0.5259 vs 0.5357 (-0.0098): does not beat, noise (boot z -1.96) | 0.5153 vs 0.5150 (+0.0003): beats, noise (boot z +0.08) | 0.5184 vs 0.5176 (+0.0008): beats, noise (boot z +0.17) |
| contrarian | direction/mcc | 0.0519 vs 0.0670 (-0.0152): does not beat, noise (boot z -0.74) | 0.0307 vs 0.0384 (-0.0077): does not beat, noise (boot z -0.34) | 0.0368 vs 0.0385 (-0.0018): does not beat, noise (boot z -0.08) |
| contrarian | direction/auc | 0.5295 vs 0.5329 (-0.0034): does not beat, noise (boot z -0.29) | 0.5151 vs 0.5211 (-0.0060): does not beat, noise (boot z -0.44) | 0.5164 vs 0.5267 (-0.0103): does not beat, noise (boot z -0.78) |
| contrarian | direction/brier | 0.2497 vs 0.2495 (-0.0003): does not beat, noise (DM z -0.40) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -1.15) | 0.2510 vs 0.2497 (-0.0013): does not beat, noise (DM z -1.49) |
| contrarian | direction/ece_pos | 0.0113 vs 0.0171 (+0.0058): beats, noise (boot z +0.66) | 0.0180 vs 0.0158 (-0.0022): does not beat, noise (boot z -0.24) | 0.0176 vs 0.0170 (-0.0005): does not beat, noise (boot z -0.07) |
| contrarian | direction/acc | 0.5254 vs 0.5324 (-0.0069): does not beat, noise (DM z -0.67) | 0.5148 vs 0.5197 (-0.0049): does not beat, noise (DM z -0.47) | 0.5180 vs 0.5191 (-0.0011): does not beat, noise (DM z -0.10) |
| contrarian | direction/bal_acc | 0.5259 vs 0.5333 (-0.0074): does not beat, noise (boot z -0.72) | 0.5153 vs 0.5192 (-0.0038): does not beat, noise (boot z -0.34) | 0.5184 vs 0.5193 (-0.0009): does not beat, noise (boot z -0.08) |
| class_prior | direction/mcc | 0.0519 vs 0.0000 (+0.0519): beats (boot z +2.04) | 0.0307 vs 0.0000 (+0.0307): beats, noise (boot z +1.08) | 0.0368 vs 0.0000 (+0.0368): beats, noise (boot z +1.21) |
| class_prior | direction/auc | 0.5295 vs 0.5000 (+0.0295): beats, noise (boot z +1.75) | 0.5151 vs 0.5000 (+0.0151): beats, noise (boot z +0.78) | 0.5164 vs 0.5000 (+0.0164): beats, noise (boot z +0.77) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.30) | 0.2509 vs 0.2500 (-0.0009): does not beat, noise (DM z -0.78) | 0.2510 vs 0.2500 (-0.0010): does not beat, noise (DM z -0.75) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0100 (-0.0013): does not beat, noise (boot z -0.22) | 0.0180 vs 0.0146 (-0.0035): does not beat, noise (boot z -0.43) | 0.0176 vs 0.0152 (-0.0024): does not beat, noise (boot z -0.29) |
| class_prior | direction/acc | 0.5254 vs 0.4917 (+0.0337): beats, noise (DM z +1.95) | 0.5148 vs 0.5152 (-0.0004): does not beat, noise (DM z -0.02) | 0.5180 vs 0.4848 (+0.0331): beats, noise (DM z +1.48) |
| class_prior | direction/bal_acc | 0.5259 vs 0.5000 (+0.0259): beats (boot z +2.04) | 0.5153 vs 0.5000 (+0.0153): beats, noise (boot z +1.08) | 0.5184 vs 0.5000 (+0.0184): beats, noise (boot z +1.21) |
| zero_delta | delta/rmse | 128.35 vs 128.21 (-0.13, -0.10%): does not beat, noise (DM z -1.68) | 156.47 vs 156.48 (+0.01, +0.01%): beats, noise (DM z +0.54) | 181.57 vs 181.57 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 81.68 vs 81.64 (-0.04, -0.05%): does not beat, noise (DM z -0.80) | 98.58 vs 98.60 (+0.01, +0.01%): beats, noise (DM z +1.20) | 114.19 vs 114.19 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 128.35 vs 128.19 (-0.16, -0.12%): does not beat, noise (DM z -1.79) | 156.47 vs 156.44 (-0.03, -0.02%): does not beat, noise (DM z -0.86) | 181.57 vs 181.51 (-0.07, -0.04%): does not beat, noise (DM z -1.84) |
| mean_delta | delta/mae | 81.68 vs 81.63 (-0.04, -0.05%): does not beat, noise (DM z -0.81) | 98.58 vs 98.60 (+0.01, +0.01%): beats, noise (DM z +0.42) | 114.19 vs 114.18 (-0.01, -0.00%): does not beat, noise (DM z -0.19) |
| const_var | variance/crps | 60.20 vs 62.45 (+2.25, +3.61%): beats (DM z +6.53) | 73.18 vs 75.54 (+2.36, +3.12%): beats (DM z +5.13) | 85.01 vs 87.60 (+2.59, +2.96%): beats (DM z +4.50) |
| const_var | variance/nll | 6.0747 vs 6.4307 (+0.3560): beats (DM z +4.75) | 6.3206 vs 6.6279 (+0.3073): beats (DM z +4.10) | 6.5208 vs 6.7843 (+0.2635): beats (DM z +3.73) |
| const_var | variance/pit_ks | 0.0366 vs 0.0348 (-0.0018): does not beat, noise (boot z -0.27) | 0.0471 vs 0.0428 (-0.0042): does not beat, noise (boot z -0.62) | 0.0413 vs 0.0450 (+0.0037): beats, noise (boot z +0.52) |
| const_var | variance/corr_var_err2_spearman | 0.4042 vs 0.0000 (+0.4042): beats (boot z +14.35) | 0.3942 vs 0.0000 (+0.3942): beats (boot z +12.91) | 0.3867 vs 0.0000 (+0.3867): beats (boot z +11.71) |
| rv_gauss | variance/crps | 60.20 vs 60.07 (-0.12, -0.21%): does not beat, noise (DM z -1.80) | 73.18 vs 72.97 (-0.21, -0.29%): does not beat, significantly worse (DM z -2.10) | 85.01 vs 84.88 (-0.13, -0.15%): does not beat, noise (DM z -1.17) |
| rv_gauss | variance/nll | 6.0747 vs 6.1424 (+0.0677): beats (DM z +3.63) | 6.3206 vs 6.4108 (+0.0902): beats (DM z +2.80) | 6.5208 vs 6.6172 (+0.0964): beats (DM z +2.67) |
| rv_gauss | variance/pit_ks | 0.0366 vs 0.0244 (-0.0122): does not beat, noise (boot z -1.65) | 0.0471 vs 0.0235 (-0.0236): does not beat, significantly worse (boot z -2.81) | 0.0413 vs 0.0245 (-0.0168): does not beat, significantly worse (boot z -2.20) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4042 vs 0.4047 (-0.0005): does not beat, noise (boot z -0.35) | 0.3942 vs 0.3970 (-0.0028): does not beat, significantly worse (boot z -2.51) | 0.3867 vs 0.3902 (-0.0035): does not beat, significantly worse (boot z -2.40) |
| har | variance/crps | 60.20 vs 59.77 (-0.43, -0.72%): does not beat, significantly worse (DM z -3.37) | 73.18 vs 72.56 (-0.63, -0.86%): does not beat, significantly worse (DM z -3.42) | 85.01 vs 84.24 (-0.77, -0.92%): does not beat, significantly worse (DM z -3.40) |
| har | variance/nll | 6.0747 vs 6.0691 (-0.0056): does not beat, noise (DM z -0.28) | 6.3206 vs 6.2998 (-0.0208): does not beat, noise (DM z -0.59) | 6.5208 vs 6.4803 (-0.0405): does not beat, noise (DM z -0.86) |
| har | variance/pit_ks | 0.0366 vs 0.0182 (-0.0184): does not beat, significantly worse (boot z -3.66) | 0.0471 vs 0.0266 (-0.0205): does not beat, significantly worse (boot z -6.20) | 0.0413 vs 0.0296 (-0.0117): does not beat, significantly worse (boot z -3.58) |
| har | variance/corr_var_err2_spearman | 0.4042 vs 0.4177 (-0.0135): does not beat, significantly worse (boot z -1.99) | 0.3942 vs 0.4129 (-0.0187): does not beat, significantly worse (boot z -2.38) | 0.3867 vs 0.4135 (-0.0268): does not beat, significantly worse (boot z -2.97) |

## Backtest (costs included)

- n_trades: 526
- total_return: 0.0132
- sharpe_net: 1.8770
- sharpe_gross: 1.8770
- sortino: 2.6040
- max_drawdown: 0.0420
- hit_rate: 0.5513
- hit_rate_gross: 0.5513
- profit_factor: 1.0379
- avg_hold_bars: 11.6464
- exposure: 0.4126
- turnover: 1060.9120
- fees_paid: 0.0000
- traded_notional: 10609437.7845
- breakeven_cost_bps: 0.2496
- gross_edge_per_trade_bps: 0.2672
- costs_paid: 0.0000
- gross_pnl: 132.3853
- net_pnl: 132.3853

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 34.7738, indicator 54.7532 (clip 20).
Clipped steps over the run: main 3.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 28.6965 / 2.8795 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3109.0000 / 3406.0000 / 3610.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 4.5457 / 10.1626 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3095.0000 / 3406.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.2882 / 19.8962 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3031.0000 / 3373.0000 / 3602.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.2487 / 17.7739 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3692.0000 / 4068.0000 / 4352.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 14.1104 / 45.1550 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3097.0000 / 3373.0000 / 3648.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 19.8671 / 54.7532 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 3138.0000 / 3402.0000 / 3572.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 34.7738 / 29.1894 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 3209.0000 / 3521.0000 / 3742.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.994 (corr skip/tower=0.200), h1=0.997 (corr skip/tower=0.144), h2=0.996 (corr skip/tower=0.214).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-12T01:07:00 .. 2026-09-22T08:37:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.249, long_above 0.5433, short_below 0.4597, median 0.5009. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.32% | +1.88 | +4.20% | 526 |
| buy and hold | +10.97% | +10.31 | +5.59% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.28% .. +6.73%) | -0.37% | -0.52 | | |

The random null enters at the strategy's rate (0.0603 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 64% of its seeds on net return, 64% on net Sharpe and 64% on gross return.
