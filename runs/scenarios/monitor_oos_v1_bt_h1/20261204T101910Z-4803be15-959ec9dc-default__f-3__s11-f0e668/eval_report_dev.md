# Evaluation report - dev split - run `20261204T101910Z-4803be15-959ec9dc-default__f-3__s11-f0e668`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5732 | 6728 | 7462 |
| n_eff of the scored moves (n scored // bars ahead) | 573 | 448 | 373 |
| true up-rate | 0.5005 | 0.5089 | 0.5086 |
| calls up (predicted up-rate) | 0.4834 | 0.2114 | 0.4087 |
| accuracy | 0.5307 | 0.5202 | 0.5375 |
| balanced accuracy | 0.5307 | 0.5254 | 0.5391 |
| precision (up) | 0.5323 | 0.5689 | 0.5564 |
| recall / sensitivity (up) | 0.5141 | 0.2363 | 0.4472 |
| specificity (down) | 0.5473 | 0.8145 | 0.6310 |
| F1 (up) | 0.5230 | 0.3339 | 0.4958 |
| MCC | 0.0615 | 0.0621 | 0.0795 |
| AUC | 0.5336 | 0.5525 | 0.5502 |
| AUC unmasked (every bar that moved, no deadband) | 0.5148 | 0.5207 | 0.5176 |
| Brier | 0.2492 | 0.2492 | 0.2487 |
| ECE (positive class) | 0.0136 | 0.0225 | 0.0186 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0005 | 0.0089 | 0.0086 |
| TP / FP / TN / FN | 1475 / 1296 / 1567 / 1394 | 809 / 613 / 2691 / 2615 | 1697 / 1353 / 2314 / 2098 |
| Gaussian readout: calls up | 0.2430 | 0.1199 | 0.3169 |
| Gaussian readout: MCC | 0.0193 | 0.0131 | -0.0022 |
| Gaussian readout: AUC | 0.5120 | 0.5096 | 0.5147 |
| Gaussian readout: Brier | 0.2502 | 0.2503 | 0.2500 |
| Gaussian readout: ECE | 0.0106 | 0.0188 | 0.0141 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 54.06 | 65.50 | 74.48 |
| RMSE ($), raw heads | 54.63 | 66.82 | 76.08 |
| RMSE ($), zero prediction | 54.10 | 65.55 | 74.58 |
| MAE ($), served | 35.97 | 44.03 | 50.62 |
| MAE ($), raw heads | 37.07 | 46.23 | 53.04 |
| MAE ($), zero prediction | 35.83 | 43.95 | 50.62 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0014 | 0.0015 | 0.0026 |
| skill vs zero, raw heads | -0.0195 | -0.0392 | -0.0406 |
| EV, served | 0.0015 | 0.0016 | 0.0024 |
| EV, raw heads | -0.0143 | -0.0144 | -0.0330 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0389 | 0.0430 | 0.0547 |
| corr, Spearman, raw heads | 0.0104 | 0.0220 | 0.0313 |
| mean predicted ($), served | -1.18 | -1.72 | -0.96 |
| mean predicted ($), raw heads | -4.46 | -11.14 | -7.65 |
| mean realised ($) | -0.53 | -0.79 | -1.04 |
| share predicted up, raw heads | 0.2947 | 0.1570 | 0.3380 |
| share realised up | 0.4948 | 0.4953 | 0.4959 |
| shrink beta (served = beta x raw, fit on cal) | 0.2651 | 0.1541 | 0.1258 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 28.40 | 34.91 | 39.97 |
| CRPSS vs constant variance | 0.2905 | 0.2852 | 0.2873 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.3404 | 0.3385 | 0.3389 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.3369 | 0.3346 | 0.3344 |
| NLL | 5.3618 | 5.5739 | 5.7087 |
| PIT KS | 0.1306 | 0.1427 | 0.1368 |
| var / err^2 Spearman | 0.4399 | 0.4528 | 0.4192 |
| coverage of the 90% interval | 0.8779 | 0.8785 | 0.8771 |
| width of the 90% interval ($) | 161.14 | 201.04 | 233.68 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | -0.0009 | [-0.0525, 0.0525] | NOISE |
| h1 | 0.0390 | [-0.0213, 0.0993] | NOISE |
| h2 | 0.0197 | [-0.0332, 0.0715] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.265 / h1 0.154 / h2 0.126) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7907 | 0.4936 | 0.6175 |
| abs(d h1) <= abs(d h2) | 0.5719 | 0.4620 | 0.5984 |
| full chain h0 <= h1 <= h2 | 0.4047 | 0.1780 | 0.3445 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5474 | 0.6668 | 0.6205 | 0.3508 |
| expected if the two signs were independent | 0.4394 | 0.5890 | 0.4855 | 0.2508 |

- P(up) unanimity (all three horizons call the same side): 0.7072

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0615 vs 0.0208 (+0.0407): beats, noise (boot z +1.15) | 0.0621 vs 0.0084 (+0.0537): beats, noise (boot z +1.58) | 0.0795 vs 0.0041 (+0.0754): beats, noise (boot z +1.85) |
| logreg_lags | direction/auc | 0.5336 vs 0.5049 (+0.0286): beats, noise (boot z +1.62) | 0.5525 vs 0.5113 (+0.0413): beats, noise (boot z +1.95) | 0.5502 vs 0.5085 (+0.0417): beats, noise (boot z +1.52) |
| logreg_lags | direction/brier | 0.2492 vs 0.2502 (+0.0010): beats, noise (DM z +1.14) | 0.2492 vs 0.2507 (+0.0016): beats (DM z +2.16) | 0.2487 vs 0.2507 (+0.0020): beats, noise (DM z +1.63) |
| logreg_lags | direction/ece_pos | 0.0136 vs 0.0181 (+0.0045): beats, noise (boot z +0.31) | 0.0225 vs 0.0321 (+0.0097): beats, noise (boot z +0.81) | 0.0186 vs 0.0309 (+0.0123): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.5307 vs 0.5040 (+0.0267): beats, noise (DM z +1.25) | 0.5202 vs 0.4929 (+0.0273): beats, noise (DM z +1.79) | 0.5375 vs 0.4928 (+0.0448): beats, noise (DM z +1.87) |
| logreg_lags | direction/bal_acc | 0.5307 vs 0.5045 (+0.0262): beats, noise (boot z +1.69) | 0.5254 vs 0.5013 (+0.0240): beats, noise (boot z +1.93) | 0.5391 vs 0.5007 (+0.0384): beats (boot z +2.27) |
| contrarian | direction/mcc | 0.0615 vs 0.0559 (+0.0056): beats, noise (boot z +0.17) | 0.0621 vs 0.0556 (+0.0066): beats, noise (boot z +0.21) | 0.0795 vs 0.0426 (+0.0369): beats, noise (boot z +1.05) |
| contrarian | direction/auc | 0.5336 vs 0.5267 (+0.0069): beats, noise (boot z +0.31) | 0.5525 vs 0.5453 (+0.0073): beats, noise (boot z +0.28) | 0.5502 vs 0.5485 (+0.0017): beats, noise (boot z +0.06) |
| contrarian | direction/brier | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +0.82) | 0.2492 vs 0.2503 (+0.0011): beats, noise (DM z +1.53) | 0.2487 vs 0.2503 (+0.0016): beats, noise (DM z +1.26) |
| contrarian | direction/ece_pos | 0.0136 vs 0.0207 (+0.0071): beats, noise (boot z +0.48) | 0.0225 vs 0.0305 (+0.0080): beats, noise (boot z +0.74) | 0.0186 vs 0.0300 (+0.0114): beats, noise (boot z +0.63) |
| contrarian | direction/acc | 0.5307 vs 0.5044 (+0.0263): beats, noise (DM z +1.20) | 0.5202 vs 0.4948 (+0.0254): beats, noise (DM z +1.65) | 0.5375 vs 0.4933 (+0.0442): beats, noise (DM z +1.84) |
| contrarian | direction/bal_acc | 0.5307 vs 0.5049 (+0.0258): beats, noise (boot z +1.70) | 0.5254 vs 0.5036 (+0.0217): beats, noise (boot z +1.76) | 0.5391 vs 0.5018 (+0.0373): beats (boot z +2.29) |
| class_prior | direction/mcc | 0.0615 vs 0.0000 (+0.0615): beats (boot z +1.96) | 0.0621 vs 0.0000 (+0.0621): beats (boot z +2.08) | 0.0795 vs 0.0000 (+0.0795): beats (boot z +2.41) |
| class_prior | direction/auc | 0.5336 vs 0.5000 (+0.0336): beats, noise (boot z +1.73) | 0.5525 vs 0.5000 (+0.0525): beats (boot z +2.64) | 0.5502 vs 0.5000 (+0.0502): beats (boot z +2.35) |
| class_prior | direction/brier | 0.2492 vs 0.2504 (+0.0012): beats, noise (DM z +1.25) | 0.2492 vs 0.2508 (+0.0016): beats (DM z +2.33) | 0.2487 vs 0.2508 (+0.0021): beats, noise (DM z +1.72) |
| class_prior | direction/ece_pos | 0.0136 vs 0.0202 (+0.0067): beats, noise (boot z +0.43) | 0.0225 vs 0.0300 (+0.0075): beats, noise (boot z +0.66) | 0.0186 vs 0.0295 (+0.0109): beats, noise (boot z +0.60) |
| class_prior | direction/acc | 0.5307 vs 0.4995 (+0.0312): beats, noise (DM z +1.42) | 0.5202 vs 0.4911 (+0.0291): beats, noise (DM z +1.90) | 0.5375 vs 0.4914 (+0.0461): beats, noise (DM z +1.92) |
| class_prior | direction/bal_acc | 0.5307 vs 0.5000 (+0.0307): beats (boot z +1.96) | 0.5254 vs 0.5000 (+0.0254): beats (boot z +2.05) | 0.5391 vs 0.5000 (+0.0391): beats (boot z +2.40) |
| zero_delta | delta/rmse | 54.06 vs 54.10 (+0.04, +0.07%): beats, noise (DM z +0.58) | 65.50 vs 65.55 (+0.05, +0.08%): beats, noise (DM z +0.66) | 74.48 vs 74.58 (+0.10, +0.13%): beats, noise (DM z +1.21) |
| zero_delta | delta/mae | 35.97 vs 35.83 (-0.14, -0.38%): does not beat, significantly worse (DM z -2.76) | 44.03 vs 43.95 (-0.07, -0.17%): does not beat, noise (DM z -1.35) | 50.62 vs 50.62 (+0.01, +0.01%): beats, noise (DM z +0.12) |
| mean_delta | delta/rmse | 54.06 vs 54.21 (+0.15, +0.27%): beats (DM z +2.21) | 65.50 vs 65.75 (+0.25, +0.38%): beats (DM z +2.32) | 74.48 vs 74.90 (+0.41, +0.55%): beats, noise (DM z +1.93) |
| mean_delta | delta/mae | 35.97 vs 36.16 (+0.20, +0.54%): beats (DM z +2.71) | 44.03 vs 44.45 (+0.42, +0.95%): beats (DM z +3.81) | 50.62 vs 51.25 (+0.64, +1.25%): beats (DM z +3.16) |
| const_var | variance/crps | 28.40 vs 40.03 (+11.63, +29.05%): beats (DM z +43.87) | 34.91 vs 48.83 (+13.92, +28.52%): beats (DM z +36.13) | 39.97 vs 56.08 (+16.11, +28.73%): beats (DM z +31.39) |
| const_var | variance/nll | 5.3618 vs 5.9236 (+0.5618): beats (DM z +39.54) | 5.5739 vs 6.1226 (+0.5487): beats (DM z +33.30) | 5.7087 vs 6.2626 (+0.5539): beats (DM z +29.57) |
| const_var | variance/pit_ks | 0.1306 vs 0.2491 (+0.1184): beats (boot z +20.56) | 0.1427 vs 0.2499 (+0.1071): beats (boot z +19.60) | 0.1368 vs 0.2547 (+0.1179): beats (boot z +15.19) |
| const_var | variance/corr_var_err2_spearman | 0.4399 vs 0.0000 (+0.4399): beats (boot z +19.19) | 0.4528 vs 0.0000 (+0.4528): beats (boot z +17.96) | 0.4192 vs 0.0000 (+0.4192): beats (boot z +15.36) |
| rv_gauss | variance/crps | 28.40 vs 26.54 (-1.86, -7.00%): does not beat, significantly worse (DM z -13.31) | 34.91 vs 32.49 (-2.41, -7.43%): does not beat, significantly worse (DM z -11.88) | 39.97 vs 37.33 (-2.65, -7.09%): does not beat, significantly worse (DM z -10.24) |
| rv_gauss | variance/nll | 5.3618 vs 563.7441 (+558.3823): beats, noise (DM z +1.02) | 5.5739 vs 1425.6164 (+1420.0424): beats, noise (DM z +1.02) | 5.7087 vs 566.8469 (+561.1383): beats, noise (DM z +1.02) |
| rv_gauss | variance/pit_ks | 0.1306 vs 0.0353 (-0.0953): does not beat, significantly worse (boot z -11.86) | 0.1427 vs 0.0379 (-0.1048): does not beat, significantly worse (boot z -10.98) | 0.1368 vs 0.0410 (-0.0958): does not beat, significantly worse (boot z -9.50) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4399 vs 0.4690 (-0.0291): does not beat, significantly worse (boot z -3.19) | 0.4528 vs 0.4521 (+0.0007): beats, noise (boot z +0.08) | 0.4192 vs 0.4389 (-0.0198): does not beat, noise (boot z -1.87) |
| har | variance/crps | 28.40 vs 26.40 (-2.00, -7.58%): does not beat, significantly worse (DM z -14.88) | 34.91 vs 32.30 (-2.60, -8.06%): does not beat, significantly worse (DM z -13.78) | 39.97 vs 37.08 (-2.90, -7.81%): does not beat, significantly worse (DM z -12.18) |
| har | variance/nll | 5.3618 vs 5.8600 (+0.4981): beats, noise (DM z +1.02) | 5.5739 vs 6.3064 (+0.7325): beats, noise (DM z +0.95) | 5.7087 vs 5.9421 (+0.2334): beats, noise (DM z +0.78) |
| har | variance/pit_ks | 0.1306 vs 0.0326 (-0.0980): does not beat, significantly worse (boot z -12.41) | 0.1427 vs 0.0293 (-0.1134): does not beat, significantly worse (boot z -12.91) | 0.1368 vs 0.0311 (-0.1057): does not beat, significantly worse (boot z -11.81) |
| har | variance/corr_var_err2_spearman | 0.4399 vs 0.4832 (-0.0433): does not beat, significantly worse (boot z -5.03) | 0.4528 vs 0.4629 (-0.0101): does not beat, noise (boot z -1.39) | 0.4192 vs 0.4498 (-0.0306): does not beat, significantly worse (boot z -2.87) |

## Backtest (costs included)

- n_trades: 479
- total_return: 0.0338
- sharpe_net: 10.3346
- sharpe_gross: 10.3346
- sortino: 14.6852
- max_drawdown: 0.0127
- hit_rate: 0.5449
- hit_rate_gross: 0.5449
- profit_factor: 1.2571
- avg_hold_bars: 13.7015
- exposure: 0.4419
- turnover: 978.4611
- fees_paid: 0.0000
- traded_notional: 9784316.9470
- breakeven_cost_bps: 0.6915
- gross_edge_per_trade_bps: 0.6991
- costs_paid: 0.0000
- gross_pnl: 338.2755
- net_pnl: 338.2755

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 36.1601, indicator 131.9790 (clip 20).
Clipped steps over the run: main 3.0000, indicator 6.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 19.4773 / 6.4735 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3616.0000 / 3860.0000 / 4041.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.6218 / 2.8956 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3632.0000 / 3858.0000 / 4042.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.8614 / 52.8715 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3593.0000 / 3875.0000 / 4002.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 4.0765 / 1.9267 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4331.0000 / 4662.0000 / 4830.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 7.8334 / 11.1397 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3564.0000 / 3846.0000 / 4050.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 36.1601 / 131.9790 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3573.0000 / 3869.0000 / 4047.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 13.3940 / 15.6961 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3717.0000 / 3989.0000 / 4174.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 21.0957 / 38.6119 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3612.0000 / 3896.0000 / 4036.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 20.1885 / 49.8143 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3592.0000 / 3873.0000 / 4023.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.883 (corr skip/tower=0.361), h1=0.964 (corr skip/tower=0.028), h2=0.809 (corr skip/tower=0.228).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -3 (TimeSeriesSplit fold 8, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-08-06T22:49:00 .. 2026-08-17T06:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3557, long_above 0.5156, short_below 0.4584, median 0.4905. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.38% | +10.33 | +1.27% | 479 |
| buy and hold | -1.21% | -2.05 | +4.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.42% .. +2.85%) | -0.04% | -0.05 | | |

The random null enters at the strategy's rate (0.0578 per flat bar), holds 14 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 99% on net Sharpe and 98% on gross return.
