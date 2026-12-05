# Evaluation report - dev split - run `20261205T064215Z-c0d9ba12-41f66ccd-ratio_floor__f-8__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.3949 | 0.3914 | 0.3769 |
| accuracy | 0.5113 | 0.5214 | 0.5165 |
| balanced accuracy | 0.5111 | 0.5223 | 0.5170 |
| precision (up) | 0.5135 | 0.5326 | 0.5248 |
| recall / sensitivity (up) | 0.4061 | 0.4135 | 0.3939 |
| specificity (down) | 0.6162 | 0.6311 | 0.6402 |
| F1 (up) | 0.4535 | 0.4656 | 0.4500 |
| MCC | 0.0228 | 0.0457 | 0.0352 |
| AUC | 0.5179 | 0.5314 | 0.5292 |
| AUC unmasked (every bar that moved, no deadband) | 0.5200 | 0.5229 | 0.5255 |
| Brier | 0.2496 | 0.2492 | 0.2491 |
| ECE (positive class) | 0.0089 | 0.0092 | 0.0077 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2240 / 2122 / 3407 / 3276 | 2436 / 2138 / 3657 / 3455 | 2426 / 2197 / 3909 / 3733 |
| Gaussian readout: calls up | 0.4215 | 0.3525 | 0.4852 |
| Gaussian readout: MCC | 0.0428 | 0.0622 | 0.0625 |
| Gaussian readout: AUC | 0.5224 | 0.5329 | 0.5313 |
| Gaussian readout: Brier | 0.2500 | 0.2497 | 0.2495 |
| Gaussian readout: ECE | 0.0103 | 0.0130 | 0.0179 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.47 | 189.01 | 216.78 |
| RMSE ($), raw heads | 159.12 | 195.45 | 223.05 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.80 | 132.32 | 152.95 |
| MAE ($), raw heads | 110.91 | 136.88 | 157.06 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0018 | -0.0016 | -0.0001 |
| skill vs zero, raw heads | -0.0494 | -0.0709 | -0.0589 |
| EV, served | -0.0017 | -0.0016 | -0.0001 |
| EV, raw heads | -0.0483 | -0.0710 | -0.0575 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0005 | 0.0061 | 0.0180 |
| corr, Spearman, raw heads | 0.0260 | 0.0417 | 0.0428 |
| mean predicted ($), served | 0.81 | -0.25 | 0.93 |
| mean predicted ($), raw heads | 4.28 | -1.48 | 6.42 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4137 | 0.3423 | 0.4805 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1900 | 0.1708 | 0.1446 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.23 | 98.07 | 112.23 |
| CRPSS vs constant variance | 0.0138 | 0.0098 | 0.0140 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3883 | 6.5954 | 6.7322 |
| PIT KS | 0.0539 | 0.0515 | 0.0461 |
| var / err^2 Spearman | 0.3061 | 0.2586 | 0.2654 |
| coverage of the 90% interval | 0.9014 | 0.9036 | 0.9057 |
| width of the 90% interval ($) | 473.79 | 586.23 | 684.63 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0270 | [-0.0051, 0.0578] | NOISE |
| h1 | 0.0362 | [-0.0007, 0.0752] | NOISE |
| h2 | 0.0290 | [-0.0077, 0.0634] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.190 / h1 0.171 / h2 0.145) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8651 | 0.8371 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.5983 | 0.4424 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.4819 | 0.3134 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6783 | 0.7582 | 0.7313 | 0.5662 |
| expected if the two signs were independent | 0.5201 | 0.5368 | 0.5050 | 0.3672 |

- P(up) unanimity (all three horizons call the same side): 0.8663

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0228 vs 0.0272 (-0.0044): does not beat, noise (boot z -0.42) | 0.0457 vs 0.0519 (-0.0063): does not beat, noise (boot z -0.48) | 0.0352 vs 0.0380 (-0.0029): does not beat, noise (boot z -0.18) |
| logreg_lags | direction/auc | 0.5179 vs 0.5190 (-0.0011): does not beat, noise (boot z -0.41) | 0.5314 vs 0.5338 (-0.0024): does not beat, noise (boot z -0.73) | 0.5292 vs 0.5302 (-0.0011): does not beat, noise (boot z -0.25) |
| logreg_lags | direction/brier | 0.2496 vs 0.2503 (+0.0006): beats, noise (DM z +1.22) | 0.2492 vs 0.2496 (+0.0004): beats, noise (DM z +0.57) | 0.2491 vs 0.2501 (+0.0010): beats, noise (DM z +0.90) |
| logreg_lags | direction/ece_pos | 0.0089 vs 0.0205 (+0.0116): beats, noise (boot z +1.50) | 0.0092 vs 0.0132 (+0.0040): beats, noise (boot z +0.37) | 0.0077 vs 0.0240 (+0.0162): beats, noise (boot z +1.21) |
| logreg_lags | direction/acc | 0.5113 vs 0.5135 (-0.0023): does not beat, noise (DM z -0.38) | 0.5214 vs 0.5263 (-0.0049): does not beat, noise (DM z -0.56) | 0.5165 vs 0.5190 (-0.0025): does not beat, noise (DM z -0.22) |
| logreg_lags | direction/bal_acc | 0.5111 vs 0.5136 (-0.0024): does not beat, noise (boot z -0.47) | 0.5223 vs 0.5257 (-0.0035): does not beat, noise (boot z -0.54) | 0.5170 vs 0.5186 (-0.0015): does not beat, noise (boot z -0.20) |
| contrarian | direction/mcc | 0.0228 vs 0.0360 (-0.0132): does not beat, noise (boot z -0.58) | 0.0457 vs 0.0239 (+0.0218): beats, noise (boot z +0.91) | 0.0352 vs 0.0288 (+0.0063): beats, noise (boot z +0.30) |
| contrarian | direction/auc | 0.5179 vs 0.5233 (-0.0054): does not beat, noise (boot z -0.40) | 0.5314 vs 0.5236 (+0.0078): beats, noise (boot z +0.61) | 0.5292 vs 0.5263 (+0.0029): beats, noise (boot z +0.30) |
| contrarian | direction/brier | 0.2496 vs 0.2495 (-0.0001): does not beat, noise (DM z -0.25) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.11) | 0.2491 vs 0.2496 (+0.0005): beats, noise (DM z +0.73) |
| contrarian | direction/ece_pos | 0.0089 vs 0.0036 (-0.0053): does not beat, noise (boot z -0.70) | 0.0092 vs 0.0103 (+0.0010): beats, noise (boot z +0.12) | 0.0077 vs 0.0181 (+0.0104): beats, noise (boot z +1.06) |
| contrarian | direction/acc | 0.5113 vs 0.5180 (-0.0067): does not beat, noise (DM z -0.56) | 0.5214 vs 0.5122 (+0.0092): beats, noise (DM z +0.71) | 0.5165 vs 0.5146 (+0.0020): beats, noise (DM z +0.16) |
| contrarian | direction/bal_acc | 0.5111 vs 0.5180 (-0.0068): does not beat, noise (boot z -0.61) | 0.5223 vs 0.5119 (+0.0104): beats, noise (boot z +0.88) | 0.5170 vs 0.5144 (+0.0027): beats, noise (boot z +0.26) |
| class_prior | direction/mcc | 0.0228 vs 0.0000 (+0.0228): beats, noise (boot z +1.18) | 0.0457 vs 0.0000 (+0.0457): beats, noise (boot z +1.90) | 0.0352 vs 0.0000 (+0.0352): beats, noise (boot z +1.39) |
| class_prior | direction/auc | 0.5179 vs 0.5000 (+0.0179): beats, noise (boot z +1.62) | 0.5314 vs 0.5000 (+0.0314): beats (boot z +2.17) | 0.5292 vs 0.5000 (+0.0292): beats, noise (boot z +1.81) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.73) | 0.2492 vs 0.2500 (+0.0007): beats, noise (DM z +0.92) | 0.2491 vs 0.2500 (+0.0009): beats, noise (DM z +1.18) |
| class_prior | direction/ece_pos | 0.0089 vs 0.0015 (-0.0075): does not beat, noise (boot z -1.10) | 0.0092 vs 0.0014 (-0.0078): does not beat, noise (boot z -1.16) | 0.0077 vs 0.0022 (-0.0055): does not beat, noise (boot z -0.63) |
| class_prior | direction/acc | 0.5113 vs 0.4994 (+0.0119): beats, noise (DM z +0.67) | 0.5214 vs 0.5041 (+0.0173): beats, noise (DM z +0.81) | 0.5165 vs 0.5022 (+0.0143): beats, noise (DM z +0.60) |
| class_prior | direction/bal_acc | 0.5111 vs 0.5000 (+0.0111): beats, noise (boot z +1.19) | 0.5223 vs 0.5000 (+0.0223): beats, noise (boot z +1.90) | 0.5170 vs 0.5000 (+0.0170): beats, noise (boot z +1.39) |
| zero_delta | delta/rmse | 155.47 vs 155.33 (-0.14, -0.09%): does not beat, noise (DM z -0.81) | 189.01 vs 188.86 (-0.15, -0.08%): does not beat, noise (DM z -0.58) | 216.78 vs 216.76 (-0.02, -0.01%): does not beat, noise (DM z -0.06) |
| zero_delta | delta/mae | 108.80 vs 108.76 (-0.04, -0.03%): does not beat, noise (DM z -0.29) | 132.32 vs 132.39 (+0.07, +0.05%): beats, noise (DM z +0.36) | 152.95 vs 153.19 (+0.24, +0.15%): beats, noise (DM z +1.15) |
| mean_delta | delta/rmse | 155.47 vs 155.33 (-0.14, -0.09%): does not beat, noise (DM z -0.81) | 189.01 vs 188.86 (-0.15, -0.08%): does not beat, noise (DM z -0.58) | 216.78 vs 216.76 (-0.02, -0.01%): does not beat, noise (DM z -0.06) |
| mean_delta | delta/mae | 108.80 vs 108.76 (-0.04, -0.03%): does not beat, noise (DM z -0.29) | 132.32 vs 132.39 (+0.07, +0.05%): beats, noise (DM z +0.36) | 152.95 vs 153.19 (+0.23, +0.15%): beats, noise (DM z +1.15) |
| const_var | variance/crps | 80.23 vs 81.35 (+1.12, +1.38%): beats (DM z +4.07) | 98.07 vs 99.04 (+0.97, +0.98%): beats (DM z +2.86) | 112.23 vs 113.83 (+1.59, +1.40%): beats (DM z +4.19) |
| const_var | variance/nll | 6.3883 vs 6.4797 (+0.0915): beats (DM z +4.64) | 6.5954 vs 6.6737 (+0.0783): beats (DM z +3.86) | 6.7322 vs 6.8097 (+0.0775): beats (DM z +3.64) |
| const_var | variance/pit_ks | 0.0539 vs 0.0395 (-0.0144): does not beat, significantly worse (boot z -2.51) | 0.0515 vs 0.0423 (-0.0092): does not beat, significantly worse (boot z -2.33) | 0.0461 vs 0.0396 (-0.0065): does not beat, noise (boot z -1.09) |
| const_var | variance/corr_var_err2_spearman | 0.3061 vs 0.0000 (+0.3061): beats (boot z +11.50) | 0.2586 vs 0.0000 (+0.2586): beats (boot z +9.26) | 0.2654 vs 0.0000 (+0.2654): beats (boot z +8.93) |
| rv_gauss | variance/crps | 80.23 vs 79.35 (-0.88, -1.11%): does not beat, significantly worse (DM z -4.16) | 98.07 vs 96.94 (-1.13, -1.17%): does not beat, significantly worse (DM z -3.43) | 112.23 vs 111.50 (-0.74, -0.66%): does not beat, noise (DM z -1.96) |
| rv_gauss | variance/nll | 6.3883 vs 6.4555 (+0.0673): beats (DM z +2.43) | 6.5954 vs 6.6668 (+0.0714): beats (DM z +2.01) | 6.7322 vs 6.8028 (+0.0706): beats (DM z +1.97) |
| rv_gauss | variance/pit_ks | 0.0539 vs 0.0231 (-0.0308): does not beat, significantly worse (boot z -4.16) | 0.0515 vs 0.0246 (-0.0270): does not beat, significantly worse (boot z -3.15) | 0.0461 vs 0.0249 (-0.0212): does not beat, significantly worse (boot z -2.16) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3061 vs 0.3149 (-0.0088): does not beat, noise (boot z -0.81) | 0.2586 vs 0.2873 (-0.0287): does not beat, significantly worse (boot z -2.26) | 0.2654 vs 0.2917 (-0.0263): does not beat, noise (boot z -1.88) |
| har | variance/crps | 80.23 vs 78.99 (-1.25, -1.58%): does not beat, significantly worse (DM z -6.41) | 98.07 vs 96.47 (-1.61, -1.66%): does not beat, significantly worse (DM z -5.29) | 112.23 vs 110.97 (-1.27, -1.14%): does not beat, significantly worse (DM z -3.59) |
| har | variance/nll | 6.3883 vs 6.4020 (+0.0137): beats, noise (DM z +0.68) | 6.5954 vs 6.6089 (+0.0135): beats, noise (DM z +0.52) | 6.7322 vs 6.7439 (+0.0118): beats, noise (DM z +0.48) |
| har | variance/pit_ks | 0.0539 vs 0.0172 (-0.0367): does not beat, significantly worse (boot z -6.05) | 0.0515 vs 0.0158 (-0.0357): does not beat, significantly worse (boot z -6.29) | 0.0461 vs 0.0166 (-0.0295): does not beat, significantly worse (boot z -3.67) |
| har | variance/corr_var_err2_spearman | 0.3061 vs 0.3264 (-0.0202): does not beat, noise (boot z -1.93) | 0.2586 vs 0.2969 (-0.0382): does not beat, significantly worse (boot z -3.15) | 0.2654 vs 0.2963 (-0.0309): does not beat, significantly worse (boot z -2.24) |

## Backtest (costs included)

- n_trades: 406
- total_return: 0.0090
- sharpe_net: 1.0600
- sharpe_gross: 1.0600
- sortino: 1.4769
- max_drawdown: 0.0330
- hit_rate: 0.5616
- hit_rate_gross: 0.5616
- profit_factor: 1.0211
- avg_hold_bars: 12.5764
- exposure: 0.3438
- turnover: 809.2589
- fees_paid: 0.0000
- traded_notional: 8092072.0970
- breakeven_cost_bps: 0.2214
- gross_edge_per_trade_bps: 0.2592
- costs_paid: 0.0000
- gross_pnl: 89.5655
- net_pnl: 89.5655

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 37.4014, indicator 224.0042 (clip 20).
Clipped steps over the run: main 10.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9851 / 9.3816 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.3284 / 13.3582 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.4115 / 10.0657 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 10.2502 / 19.6001 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 24.9334 / 141.3510 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 37.0916 / 73.3321 | 1.0000 / 6.0000 | 2.3% / 14.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 26.9716 / 53.7321 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 37.4014 / 224.0042 | 5.0000 / 6.0000 | 11.6% / 14.0% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 2.0821 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 7 | val_far_below_baseline | soft | 0.6047 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |
| 8 | gap_growth | soft | 2.2595 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.7027 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.067), h1=0.837 (corr skip/tower=0.429), h2=0.914 (corr skip/tower=0.378).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.355, long_above 0.5305, short_below 0.4683, median 0.4944. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.90% | +1.06 | +3.30% | 406 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.18% .. +7.25%) | -0.35% | -0.37 | | |

The random null enters at the strategy's rate (0.0417 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 57% of its seeds on net return, 57% on net Sharpe and 57% on gross return.
