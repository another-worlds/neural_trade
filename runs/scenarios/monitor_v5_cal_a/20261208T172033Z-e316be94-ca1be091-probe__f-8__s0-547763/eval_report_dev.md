# Evaluation report - dev split - run `20261208T172033Z-e316be94-ca1be091-probe__f-8__s0-547763`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.3941 | 0.3881 | 0.3737 |
| accuracy | 0.5105 | 0.5218 | 0.5150 |
| balanced accuracy | 0.5103 | 0.5227 | 0.5155 |
| precision (up) | 0.5125 | 0.5334 | 0.5229 |
| recall / sensitivity (up) | 0.4045 | 0.4106 | 0.3892 |
| specificity (down) | 0.6162 | 0.6349 | 0.6418 |
| F1 (up) | 0.4521 | 0.4640 | 0.4462 |
| MCC | 0.0211 | 0.0467 | 0.0321 |
| AUC | 0.5161 | 0.5314 | 0.5288 |
| AUC unmasked (every bar that moved, no deadband) | 0.5188 | 0.5228 | 0.5250 |
| Brier | 0.2497 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0097 | 0.0096 | 0.0092 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2231 / 2122 / 3407 / 3285 | 2419 / 2116 / 3679 / 3472 | 2397 / 2187 / 3919 / 3762 |
| Gaussian readout: calls up | 0.4604 | 0.4037 | 0.5153 |
| Gaussian readout: MCC | 0.0125 | 0.0501 | 0.0520 |
| Gaussian readout: AUC | 0.5100 | 0.5254 | 0.5295 |
| Gaussian readout: Brier | 0.2501 | 0.2497 | 0.2496 |
| Gaussian readout: ECE | 0.0021 | 0.0123 | 0.0162 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.46 | 188.90 | 216.74 |
| RMSE ($), raw heads | 159.19 | 193.53 | 223.10 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.82 | 132.32 | 152.98 |
| MAE ($), raw heads | 111.19 | 135.94 | 157.25 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0017 | -0.0004 | 0.0002 |
| skill vs zero, raw heads | -0.0503 | -0.0500 | -0.0593 |
| EV, served | -0.0016 | -0.0004 | 0.0003 |
| EV, raw heads | -0.0484 | -0.0500 | -0.0562 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0115 | 0.0107 | 0.0195 |
| corr, Spearman, raw heads | 0.0024 | 0.0310 | 0.0377 |
| mean predicted ($), served | 0.86 | -0.06 | 1.12 |
| mean predicted ($), raw heads | 5.97 | -0.45 | 10.44 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4519 | 0.3927 | 0.5076 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1433 | 0.1394 | 0.1071 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.46 | 98.20 | 112.42 |
| CRPSS vs constant variance | 0.0110 | 0.0085 | 0.0124 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3913 | 6.5980 | 6.7357 |
| PIT KS | 0.0582 | 0.0556 | 0.0493 |
| var / err^2 Spearman | 0.3017 | 0.2600 | 0.2587 |
| coverage of the 90% interval | 0.9014 | 0.9036 | 0.9061 |
| width of the 90% interval ($) | 473.24 | 586.63 | 685.12 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0243 | [-0.0064, 0.0572] | NOISE |
| h1 | 0.0308 | [-0.0045, 0.0703] | NOISE |
| h2 | 0.0326 | [-0.0042, 0.0664] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.143 / h1 0.139 / h2 0.107) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8228 | 0.8117 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6571 | 0.4195 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5066 | 0.2759 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6482 | 0.7461 | 0.7308 | 0.5480 |
| expected if the two signs were independent | 0.5113 | 0.5261 | 0.4980 | 0.3563 |

- P(up) unanimity (all three horizons call the same side): 0.8597

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0211 vs 0.0272 (-0.0060): does not beat, noise (boot z -0.58) | 0.0467 vs 0.0519 (-0.0053): does not beat, noise (boot z -0.39) | 0.0321 vs 0.0380 (-0.0060): does not beat, noise (boot z -0.36) |
| logreg_lags | direction/auc | 0.5161 vs 0.5190 (-0.0030): does not beat, noise (boot z -1.16) | 0.5314 vs 0.5338 (-0.0024): does not beat, noise (boot z -0.72) | 0.5288 vs 0.5302 (-0.0014): does not beat, noise (boot z -0.33) |
| logreg_lags | direction/brier | 0.2497 vs 0.2503 (+0.0006): beats, noise (DM z +1.09) | 0.2492 vs 0.2496 (+0.0004): beats, noise (DM z +0.58) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +0.89) |
| logreg_lags | direction/ece_pos | 0.0097 vs 0.0205 (+0.0108): beats, noise (boot z +1.44) | 0.0096 vs 0.0132 (+0.0036): beats, noise (boot z +0.32) | 0.0092 vs 0.0240 (+0.0148): beats, noise (boot z +1.12) |
| logreg_lags | direction/acc | 0.5105 vs 0.5135 (-0.0031): does not beat, noise (DM z -0.52) | 0.5218 vs 0.5263 (-0.0044): does not beat, noise (DM z -0.50) | 0.5150 vs 0.5190 (-0.0041): does not beat, noise (DM z -0.35) |
| logreg_lags | direction/bal_acc | 0.5103 vs 0.5136 (-0.0032): does not beat, noise (boot z -0.63) | 0.5227 vs 0.5257 (-0.0030): does not beat, noise (boot z -0.45) | 0.5155 vs 0.5186 (-0.0031): does not beat, noise (boot z -0.38) |
| contrarian | direction/mcc | 0.0211 vs 0.0360 (-0.0149): does not beat, noise (boot z -0.65) | 0.0467 vs 0.0239 (+0.0228): beats, noise (boot z +0.93) | 0.0321 vs 0.0288 (+0.0032): beats, noise (boot z +0.15) |
| contrarian | direction/auc | 0.5161 vs 0.5233 (-0.0073): does not beat, noise (boot z -0.54) | 0.5314 vs 0.5236 (+0.0078): beats, noise (boot z +0.59) | 0.5288 vs 0.5263 (+0.0026): beats, noise (boot z +0.25) |
| contrarian | direction/brier | 0.2497 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.39) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.14) | 0.2491 vs 0.2496 (+0.0005): beats, noise (DM z +0.67) |
| contrarian | direction/ece_pos | 0.0097 vs 0.0036 (-0.0061): does not beat, noise (boot z -0.78) | 0.0096 vs 0.0103 (+0.0006): beats, noise (boot z +0.07) | 0.0092 vs 0.0181 (+0.0089): beats, noise (boot z +0.94) |
| contrarian | direction/acc | 0.5105 vs 0.5180 (-0.0075): does not beat, noise (DM z -0.62) | 0.5218 vs 0.5122 (+0.0096): beats, noise (DM z +0.73) | 0.5150 vs 0.5146 (+0.0004): beats, noise (DM z +0.03) |
| contrarian | direction/bal_acc | 0.5103 vs 0.5180 (-0.0077): does not beat, noise (boot z -0.68) | 0.5227 vs 0.5119 (+0.0108): beats, noise (boot z +0.90) | 0.5155 vs 0.5144 (+0.0011): beats, noise (boot z +0.11) |
| class_prior | direction/mcc | 0.0211 vs 0.0000 (+0.0211): beats, noise (boot z +1.11) | 0.0467 vs 0.0000 (+0.0467): beats, noise (boot z +1.95) | 0.0321 vs 0.0000 (+0.0321): beats, noise (boot z +1.26) |
| class_prior | direction/auc | 0.5161 vs 0.5000 (+0.0161): beats, noise (boot z +1.45) | 0.5314 vs 0.5000 (+0.0314): beats (boot z +2.17) | 0.5288 vs 0.5000 (+0.0288): beats, noise (boot z +1.80) |
| class_prior | direction/brier | 0.2497 vs 0.2500 (+0.0003): beats, noise (DM z +0.58) | 0.2492 vs 0.2500 (+0.0008): beats, noise (DM z +0.98) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.14) |
| class_prior | direction/ece_pos | 0.0097 vs 0.0015 (-0.0083): does not beat, noise (boot z -1.18) | 0.0096 vs 0.0014 (-0.0082): does not beat, noise (boot z -1.22) | 0.0092 vs 0.0022 (-0.0069): does not beat, noise (boot z -0.78) |
| class_prior | direction/acc | 0.5105 vs 0.4994 (+0.0110): beats, noise (DM z +0.63) | 0.5218 vs 0.5041 (+0.0177): beats, noise (DM z +0.83) | 0.5150 vs 0.5022 (+0.0128): beats, noise (DM z +0.53) |
| class_prior | direction/bal_acc | 0.5103 vs 0.5000 (+0.0103): beats, noise (boot z +1.11) | 0.5227 vs 0.5000 (+0.0227): beats, noise (boot z +1.96) | 0.5155 vs 0.5000 (+0.0155): beats, noise (boot z +1.26) |
| zero_delta | delta/rmse | 155.46 vs 155.33 (-0.13, -0.08%): does not beat, noise (DM z -0.99) | 188.90 vs 188.86 (-0.03, -0.02%): does not beat, noise (DM z -0.19) | 216.74 vs 216.76 (+0.02, +0.01%): beats, noise (DM z +0.10) |
| zero_delta | delta/mae | 108.82 vs 108.76 (-0.05, -0.05%): does not beat, noise (DM z -0.56) | 132.32 vs 132.39 (+0.07, +0.05%): beats, noise (DM z +0.50) | 152.98 vs 153.19 (+0.21, +0.14%): beats, noise (DM z +1.34) |
| mean_delta | delta/rmse | 155.46 vs 155.33 (-0.13, -0.08%): does not beat, noise (DM z -0.99) | 188.90 vs 188.86 (-0.03, -0.02%): does not beat, noise (DM z -0.19) | 216.74 vs 216.76 (+0.02, +0.01%): beats, noise (DM z +0.10) |
| mean_delta | delta/mae | 108.82 vs 108.76 (-0.05, -0.05%): does not beat, noise (DM z -0.56) | 132.32 vs 132.39 (+0.07, +0.05%): beats, noise (DM z +0.50) | 152.98 vs 153.19 (+0.21, +0.14%): beats, noise (DM z +1.34) |
| const_var | variance/crps | 80.46 vs 81.35 (+0.89, +1.10%): beats (DM z +3.15) | 98.20 vs 99.04 (+0.84, +0.85%): beats (DM z +2.49) | 112.42 vs 113.83 (+1.41, +1.24%): beats (DM z +3.75) |
| const_var | variance/nll | 6.3913 vs 6.4797 (+0.0885): beats (DM z +4.34) | 6.5980 vs 6.6737 (+0.0757): beats (DM z +3.69) | 6.7357 vs 6.8097 (+0.0740): beats (DM z +3.50) |
| const_var | variance/pit_ks | 0.0582 vs 0.0395 (-0.0188): does not beat, significantly worse (boot z -3.29) | 0.0556 vs 0.0423 (-0.0133): does not beat, significantly worse (boot z -3.25) | 0.0493 vs 0.0396 (-0.0097): does not beat, noise (boot z -1.58) |
| const_var | variance/corr_var_err2_spearman | 0.3017 vs 0.0000 (+0.3017): beats (boot z +11.34) | 0.2600 vs 0.0000 (+0.2600): beats (boot z +9.28) | 0.2587 vs 0.0000 (+0.2587): beats (boot z +8.73) |
| rv_gauss | variance/crps | 80.46 vs 79.35 (-1.11, -1.40%): does not beat, significantly worse (DM z -5.08) | 98.20 vs 96.94 (-1.26, -1.30%): does not beat, significantly worse (DM z -3.86) | 112.42 vs 111.50 (-0.92, -0.83%): does not beat, significantly worse (DM z -2.45) |
| rv_gauss | variance/nll | 6.3913 vs 6.4555 (+0.0643): beats (DM z +2.20) | 6.5980 vs 6.6668 (+0.0689): beats, noise (DM z +1.90) | 6.7357 vs 6.8028 (+0.0671): beats, noise (DM z +1.84) |
| rv_gauss | variance/pit_ks | 0.0582 vs 0.0231 (-0.0352): does not beat, significantly worse (boot z -4.72) | 0.0556 vs 0.0246 (-0.0310): does not beat, significantly worse (boot z -3.65) | 0.0493 vs 0.0249 (-0.0244): does not beat, significantly worse (boot z -2.44) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3017 vs 0.3149 (-0.0132): does not beat, noise (boot z -1.26) | 0.2600 vs 0.2873 (-0.0273): does not beat, significantly worse (boot z -2.19) | 0.2587 vs 0.2917 (-0.0330): does not beat, significantly worse (boot z -2.35) |
| har | variance/crps | 80.46 vs 78.99 (-1.47, -1.87%): does not beat, significantly worse (DM z -7.36) | 98.20 vs 96.47 (-1.74, -1.80%): does not beat, significantly worse (DM z -5.83) | 112.42 vs 110.97 (-1.45, -1.31%): does not beat, significantly worse (DM z -4.16) |
| har | variance/nll | 6.3913 vs 6.4020 (+0.0107): beats, noise (DM z +0.49) | 6.5980 vs 6.6089 (+0.0110): beats, noise (DM z +0.41) | 6.7357 vs 6.7439 (+0.0083): beats, noise (DM z +0.33) |
| har | variance/pit_ks | 0.0582 vs 0.0172 (-0.0411): does not beat, significantly worse (boot z -6.71) | 0.0556 vs 0.0158 (-0.0397): does not beat, significantly worse (boot z -6.81) | 0.0493 vs 0.0166 (-0.0326): does not beat, significantly worse (boot z -3.96) |
| har | variance/corr_var_err2_spearman | 0.3017 vs 0.3264 (-0.0247): does not beat, significantly worse (boot z -2.42) | 0.2600 vs 0.2969 (-0.0369): does not beat, significantly worse (boot z -3.08) | 0.2587 vs 0.2963 (-0.0376): does not beat, significantly worse (boot z -2.69) |

## Backtest (costs included)

- n_trades: 411
- total_return: 0.0283
- sharpe_net: 2.9532
- sharpe_gross: 2.9532
- sortino: 4.1347
- max_drawdown: 0.0324
- hit_rate: 0.5645
- hit_rate_gross: 0.5645
- profit_factor: 1.0695
- avg_hold_bars: 12.5207
- exposure: 0.3465
- turnover: 831.4493
- fees_paid: 0.0000
- traded_notional: 8313833.6614
- breakeven_cost_bps: 0.6818
- gross_edge_per_trade_bps: 0.7170
- costs_paid: 0.0000
- gross_pnl: 283.4255
- net_pnl: 283.4255

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 38.9303, indicator 119.5430 (clip 20).
Clipped steps over the run: main 11.0000, indicator 20.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 9.2882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.2777 / 2.5195 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.5395 / 9.7321 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 34.2047 / 119.5430 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 38.9303 / 43.8804 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.9788 / 29.5386 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.2516 / 69.2693 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 24.5336 / 99.7772 | 5.0000 / 11.0000 | 11.6% / 25.6% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 1.9637 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 7 | val_far_below_baseline | soft | 0.5612 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |
| 8 | gap_growth | soft | 2.3346 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.6837 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.993 (corr skip/tower=-0.078), h1=0.899 (corr skip/tower=0.332), h2=0.903 (corr skip/tower=0.287).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.416, long_above 0.5299, short_below 0.4687, median 0.4944. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +2.83% | +2.95 | +3.24% | 411 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.13% .. +7.77%) | -0.32% | -0.33 | | |

The random null enters at the strategy's rate (0.0423 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 73% of its seeds on net return, 73% on net Sharpe and 73% on gross return.
