# Evaluation report - dev split - run `20261208T225037Z-1ba20f8e-290b0f8d-control__f-7__s0-538e63`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9950 | 10794 | 11303 |
| n_eff of the scored moves (n scored // bars ahead) | 995 | 719 | 565 |
| true up-rate | 0.5172 | 0.5207 | 0.5198 |
| calls up (predicted up-rate) | 0.3241 | 0.5469 | 0.4926 |
| accuracy | 0.5213 | 0.5256 | 0.5298 |
| balanced accuracy | 0.5274 | 0.5237 | 0.5301 |
| precision (up) | 0.5594 | 0.5423 | 0.5503 |
| recall / sensitivity (up) | 0.3506 | 0.5696 | 0.5215 |
| specificity (down) | 0.7042 | 0.4778 | 0.5387 |
| F1 (up) | 0.4310 | 0.5556 | 0.5355 |
| MCC | 0.0585 | 0.0475 | 0.0602 |
| AUC | 0.5285 | 0.5334 | 0.5391 |
| AUC unmasked (every bar that moved, no deadband) | 0.5284 | 0.5287 | 0.5321 |
| Brier | 0.2504 | 0.2499 | 0.2494 |
| ECE (positive class) | 0.0306 | 0.0227 | 0.0247 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0172 | 0.0207 | 0.0198 |
| TP / FP / TN / FN | 1804 / 1421 / 3383 / 3342 | 3201 / 2702 / 2472 / 2419 | 3064 / 2504 / 2924 / 2811 |
| Gaussian readout: calls up | 0.4375 | 0.3874 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0214 | -0.0215 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.5076 | 0.4918 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2499 | 0.2500 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0176 | 0.0207 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4375 | 0.3874 | 0.7442 |
| Gaussian readout of the raw heads: MCC | 0.0214 | -0.0215 | -0.0046 |
| Gaussian readout of the raw heads: AUC | 0.5076 | 0.4918 | 0.4829 |
| Gaussian readout of the raw heads: Brier | 0.2509 | 0.2529 | 0.2528 |
| Gaussian readout of the raw heads: ECE | 0.0217 | 0.0532 | 0.0324 |

beta = 0 for h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 124.91 | 153.35 | 177.09 |
| RMSE ($), raw heads | 125.23 | 154.14 | 178.75 |
| RMSE ($), zero prediction | 124.94 | 153.35 | 177.09 |
| MAE ($), served | 85.92 | 105.70 | 122.06 |
| MAE ($), raw heads | 86.22 | 106.69 | 123.25 |
| MAE ($), zero prediction | 85.93 | 105.70 | 122.06 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0005 | 0.0000 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0047 | -0.0103 | -0.0189 |
| EV, served | 0.0005 | 0.0000 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0043 | -0.0087 | -0.0192 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0253 | 0.0174 | -0.0258 |
| corr, Spearman, raw heads | 0.0065 | -0.0179 | -0.0154 |
| mean predicted ($), served | -0.16 | -0.01 | 0.00 |
| mean predicted ($), raw heads | -1.05 | -3.25 | 9.64 |
| mean realised ($) | 2.68 | 3.99 | 5.24 |
| share predicted up, raw heads | 0.4467 | 0.3830 | 0.7531 |
| share realised up | 0.5113 | 0.5193 | 0.5196 |
| shrink beta (served = beta x raw, fit on cal) | 0.1562 | 0.0029 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 63.71 | 78.38 | 90.86 |
| CRPSS vs constant variance | 0.1459 | 0.1423 | 0.1375 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.1582 | 0.1552 | 0.1541 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.1527 | 0.1489 | 0.1476 |
| NLL | 6.1722 | 6.3982 | 6.5468 |
| PIT KS | 0.0638 | 0.0636 | 0.0723 |
| var / err^2 Spearman | 0.3114 | 0.2994 | 0.3026 |
| coverage of the 90% interval | 0.9055 | 0.9049 | 0.9040 |
| width of the 90% interval ($) | 393.17 | 486.22 | 562.36 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0215 | [-0.0153, 0.0638] | NOISE |
| h1 | 0.0251 | [-0.0109, 0.0611] | NOISE |
| h2 | 0.0333 | [-0.0011, 0.0678] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.156 / h1 0.003 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6958 | 0.0136 | 0.5972 |
| abs(d h1) <= abs(d h2) | 0.5836 | n/a (beta = 0: served delta is 0) | 0.5736 |
| full chain h0 <= h1 <= h2 | 0.3285 | n/a (beta = 0: served delta is 0) | 0.3075 |

beta = 0 for h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5150 | 0.4944 | 0.5625 | 0.2052 |
| expected if the two signs were independent | 0.5204 | 0.4855 | 0.4996 | 0.1803 |

- P(up) unanimity (all three horizons call the same side): 0.6894

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0585 vs 0.0527 (+0.0058): beats, noise (boot z +0.77) | 0.0475 vs 0.0799 (-0.0324): does not beat, noise (boot z -1.41) | 0.0602 vs 0.0776 (-0.0175): does not beat, noise (boot z -0.79) |
| logreg_lags | direction/auc | 0.5285 vs 0.5297 (-0.0012): does not beat, noise (boot z -0.61) | 0.5334 vs 0.5412 (-0.0079): does not beat, noise (boot z -1.40) | 0.5391 vs 0.5441 (-0.0050): does not beat, noise (boot z -1.13) |
| logreg_lags | direction/brier | 0.2504 vs 0.2498 (-0.0006): does not beat, noise (DM z -1.03) | 0.2499 vs 0.2496 (-0.0003): does not beat, noise (DM z -0.49) | 0.2494 vs 0.2495 (+0.0001): beats, noise (DM z +0.22) |
| logreg_lags | direction/ece_pos | 0.0306 vs 0.0246 (-0.0060): does not beat, noise (boot z -1.47) | 0.0227 vs 0.0294 (+0.0067): beats, noise (boot z +1.15) | 0.0247 vs 0.0312 (+0.0064): beats, noise (boot z +1.28) |
| logreg_lags | direction/acc | 0.5213 vs 0.5148 (+0.0065): beats, noise (DM z +1.62) | 0.5256 vs 0.5245 (+0.0011): beats, noise (DM z +0.08) | 0.5298 vs 0.5198 (+0.0100): beats, noise (DM z +0.71) |
| logreg_lags | direction/bal_acc | 0.5274 vs 0.5231 (+0.0043): beats, noise (boot z +1.20) | 0.5237 vs 0.5347 (-0.0111): does not beat, noise (boot z -0.99) | 0.5301 vs 0.5314 (-0.0013): does not beat, noise (boot z -0.13) |
| contrarian | direction/mcc | 0.0585 vs 0.0416 (+0.0169): beats, noise (boot z +0.93) | 0.0475 vs 0.0705 (-0.0230): does not beat, noise (boot z -0.81) | 0.0602 vs 0.0775 (-0.0174): does not beat, noise (boot z -0.72) |
| contrarian | direction/auc | 0.5285 vs 0.5233 (+0.0052): beats, noise (boot z +0.53) | 0.5334 vs 0.5366 (-0.0032): does not beat, noise (boot z -0.32) | 0.5391 vs 0.5462 (-0.0072): does not beat, noise (boot z -0.74) |
| contrarian | direction/brier | 0.2504 vs 0.2500 (-0.0004): does not beat, noise (DM z -0.56) | 0.2499 vs 0.2499 (-0.0001): does not beat, noise (DM z -0.11) | 0.2494 vs 0.2497 (+0.0003): beats, noise (DM z +0.46) |
| contrarian | direction/ece_pos | 0.0306 vs 0.0231 (-0.0074): does not beat, noise (boot z -1.88) | 0.0227 vs 0.0284 (+0.0057): beats, noise (boot z +0.94) | 0.0247 vs 0.0274 (+0.0026): beats, noise (boot z +0.41) |
| contrarian | direction/acc | 0.5213 vs 0.5089 (+0.0124): beats, noise (DM z +1.51) | 0.5256 vs 0.5205 (+0.0051): beats, noise (DM z +0.34) | 0.5298 vs 0.5216 (+0.0081): beats, noise (DM z +0.56) |
| contrarian | direction/bal_acc | 0.5274 vs 0.5178 (+0.0096): beats, noise (boot z +1.16) | 0.5237 vs 0.5307 (-0.0070): does not beat, noise (boot z -0.52) | 0.5301 vs 0.5325 (-0.0024): does not beat, noise (boot z -0.21) |
| class_prior | direction/mcc | 0.0585 vs 0.0000 (+0.0585): beats (boot z +2.75) | 0.0475 vs 0.0000 (+0.0475): beats, noise (boot z +1.84) | 0.0602 vs 0.0000 (+0.0602): beats (boot z +2.52) |
| class_prior | direction/auc | 0.5285 vs 0.5000 (+0.0285): beats (boot z +2.05) | 0.5334 vs 0.5000 (+0.0334): beats (boot z +2.21) | 0.5391 vs 0.5000 (+0.0391): beats (boot z +2.66) |
| class_prior | direction/brier | 0.2504 vs 0.2502 (-0.0002): does not beat, noise (DM z -0.23) | 0.2499 vs 0.2503 (+0.0004): beats, noise (DM z +0.38) | 0.2494 vs 0.2503 (+0.0009): beats, noise (DM z +1.06) |
| class_prior | direction/ece_pos | 0.0306 vs 0.0225 (-0.0081): does not beat, significantly worse (boot z -2.69) | 0.0227 vs 0.0268 (+0.0041): beats, noise (boot z +0.62) | 0.0247 vs 0.0260 (+0.0013): beats, noise (boot z +0.22) |
| class_prior | direction/acc | 0.5213 vs 0.4828 (+0.0385): beats (DM z +2.95) | 0.5256 vs 0.4793 (+0.0462): beats (DM z +2.34) | 0.5298 vs 0.4802 (+0.0495): beats (DM z +2.55) |
| class_prior | direction/bal_acc | 0.5274 vs 0.5000 (+0.0274): beats (boot z +2.75) | 0.5237 vs 0.5000 (+0.0237): beats, noise (boot z +1.84) | 0.5301 vs 0.5000 (+0.0301): beats (boot z +2.52) |
| zero_delta | delta/rmse | 124.91 vs 124.94 (+0.03, +0.02%): beats, noise (DM z +0.63) | 153.35 vs 153.35 (+0.00, +0.00%): beats, noise (DM z +0.42) | 177.09 vs 177.09 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 85.92 vs 85.93 (+0.01, +0.01%): beats, noise (DM z +0.31) | 105.70 vs 105.70 (-0.00, -0.00%): does not beat, noise (DM z -0.37) | 122.06 vs 122.06 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 124.91 vs 125.18 (+0.27, +0.22%): beats (DM z +2.01) | 153.35 vs 153.79 (+0.44, +0.29%): beats, noise (DM z +1.84) | 177.09 vs 177.76 (+0.67, +0.38%): beats, noise (DM z +1.84) |
| mean_delta | delta/mae | 85.92 vs 86.21 (+0.29, +0.34%): beats (DM z +2.61) | 105.70 vs 106.28 (+0.57, +0.54%): beats (DM z +2.93) | 122.06 vs 122.89 (+0.84, +0.68%): beats (DM z +2.84) |
| const_var | variance/crps | 63.71 vs 74.59 (+10.88, +14.59%): beats (DM z +26.26) | 78.38 vs 91.38 (+13.01, +14.23%): beats (DM z +21.18) | 90.86 vs 105.35 (+14.49, +13.75%): beats (DM z +18.58) |
| const_var | variance/nll | 6.1722 vs 6.4531 (+0.2809): beats (DM z +8.79) | 6.3982 vs 6.6533 (+0.2552): beats (DM z +5.27) | 6.5468 vs 6.7937 (+0.2469): beats (DM z +5.26) |
| const_var | variance/pit_ks | 0.0638 vs 0.1888 (+0.1251): beats (boot z +17.35) | 0.0636 vs 0.1882 (+0.1246): beats (boot z +14.30) | 0.0723 vs 0.1886 (+0.1164): beats (boot z +12.60) |
| const_var | variance/corr_var_err2_spearman | 0.3114 vs 0.0000 (+0.3114): beats (boot z +12.99) | 0.2994 vs 0.0000 (+0.2994): beats (boot z +11.12) | 0.3026 vs 0.0000 (+0.3026): beats (boot z +10.51) |
| rv_gauss | variance/crps | 63.71 vs 63.20 (-0.51, -0.81%): does not beat, significantly worse (DM z -3.44) | 78.38 vs 77.78 (-0.60, -0.77%): does not beat, significantly worse (DM z -2.85) | 90.86 vs 89.80 (-1.06, -1.18%): does not beat, significantly worse (DM z -3.38) |
| rv_gauss | variance/nll | 6.1722 vs 6.2683 (+0.0961): beats (DM z +2.50) | 6.3982 vs 6.5126 (+0.1144): beats (DM z +2.16) | 6.5468 vs 6.6740 (+0.1272): beats, noise (DM z +1.69) |
| rv_gauss | variance/pit_ks | 0.0638 vs 0.0204 (-0.0434): does not beat, significantly worse (boot z -8.07) | 0.0636 vs 0.0247 (-0.0389): does not beat, significantly worse (boot z -5.10) | 0.0723 vs 0.0225 (-0.0497): does not beat, significantly worse (boot z -5.73) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3114 vs 0.2901 (+0.0213): beats (boot z +2.70) | 0.2994 vs 0.2788 (+0.0206): beats (boot z +2.19) | 0.3026 vs 0.2815 (+0.0210): beats, noise (boot z +1.92) |
| har | variance/crps | 63.71 vs 62.79 (-0.92, -1.47%): does not beat, significantly worse (DM z -7.16) | 78.38 vs 77.21 (-1.17, -1.52%): does not beat, significantly worse (DM z -6.36) | 90.86 vs 89.12 (-1.74, -1.96%): does not beat, significantly worse (DM z -6.38) |
| har | variance/nll | 6.1722 vs 6.1923 (+0.0201): beats, noise (DM z +0.75) | 6.3982 vs 6.4195 (+0.0214): beats, noise (DM z +0.63) | 6.5468 vs 6.5682 (+0.0214): beats, noise (DM z +0.44) |
| har | variance/pit_ks | 0.0638 vs 0.0243 (-0.0395): does not beat, significantly worse (boot z -8.23) | 0.0636 vs 0.0277 (-0.0359): does not beat, significantly worse (boot z -5.11) | 0.0723 vs 0.0251 (-0.0472): does not beat, significantly worse (boot z -6.95) |
| har | variance/corr_var_err2_spearman | 0.3114 vs 0.3103 (+0.0011): beats, noise (boot z +0.16) | 0.2994 vs 0.3016 (-0.0022): does not beat, noise (boot z -0.26) | 0.3026 vs 0.3101 (-0.0075): does not beat, noise (boot z -0.77) |

## Backtest (costs included)

- n_trades: 421
- total_return: 0.0567
- sharpe_net: 6.5709
- sharpe_gross: 6.5709
- sortino: 8.9318
- max_drawdown: 0.0336
- hit_rate: 0.6128
- hit_rate_gross: 0.6128
- profit_factor: 1.1488
- avg_hold_bars: 11.4418
- exposure: 0.3244
- turnover: 865.0222
- fees_paid: 0.0000
- traded_notional: 8650523.0857
- breakeven_cost_bps: 1.3117
- gross_edge_per_trade_bps: 1.3419
- costs_paid: 0.0000
- gross_pnl: 567.3387
- net_pnl: 567.3387

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 31.8123, indicator 74.8751 (clip 20).
Clipped steps over the run: main 2.0000, indicator 4.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.0955 / 6.6883 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3978.0000 / 4192.0000 / 4309.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.9348 / 4.3149 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3943.0000 / 4166.0000 / 4276.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 3.3931 / 6.3157 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3971.0000 / 4181.0000 / 4290.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.4637 / 6.2665 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4805.0000 / 4994.0000 / 5165.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 10.8481 / 31.0658 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3967.0000 / 4197.0000 / 4299.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 31.8123 / 74.8751 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 4017.0000 / 4209.0000 / 4269.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 15.5855 / 21.2881 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 4179.0000 / 4356.0000 / 4462.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.5920 / 18.6107 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3953.0000 / 4154.0000 / 4285.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.894 (corr skip/tower=0.546), h1=0.885 (corr skip/tower=0.330), h2=0.936 (corr skip/tower=0.078).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -7 (TimeSeriesSplit fold 4, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-04-10T08:22:00 .. 2026-04-20T15:52:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.3183, long_above 0.5316, short_below 0.4568, median 0.4979. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.67% | +6.57 | +3.36% | 421 |
| buy and hold | +5.54% | +4.90 | +5.78% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.97% .. +5.26%) | +0.15% | +0.26 | | |

The random null enters at the strategy's rate (0.0420 per flat bar), holds 11 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 95% of its seeds on net return, 92% on net Sharpe and 95% on gross return.
