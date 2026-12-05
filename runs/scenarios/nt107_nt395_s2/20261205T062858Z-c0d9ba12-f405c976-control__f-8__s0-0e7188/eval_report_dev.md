# Evaluation report - dev split - run `20261205T062858Z-c0d9ba12-f405c976-control__f-8__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.3974 | 0.3908 | 0.3741 |
| accuracy | 0.5114 | 0.5189 | 0.5177 |
| balanced accuracy | 0.5112 | 0.5198 | 0.5183 |
| precision (up) | 0.5136 | 0.5295 | 0.5266 |
| recall / sensitivity (up) | 0.4086 | 0.4105 | 0.3923 |
| specificity (down) | 0.6139 | 0.6292 | 0.6443 |
| F1 (up) | 0.4551 | 0.4624 | 0.4496 |
| MCC | 0.0230 | 0.0406 | 0.0378 |
| AUC | 0.5174 | 0.5288 | 0.5302 |
| AUC unmasked (every bar that moved, no deadband) | 0.5198 | 0.5207 | 0.5264 |
| Brier | 0.2496 | 0.2493 | 0.2490 |
| ECE (positive class) | 0.0093 | 0.0092 | 0.0076 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2254 / 2135 / 3394 / 3262 | 2418 / 2149 / 3646 / 3473 | 2416 / 2172 / 3934 / 3743 |
| Gaussian readout: calls up | 0.4395 | 0.3832 | 0.4965 |
| Gaussian readout: MCC | 0.0244 | 0.0530 | 0.0573 |
| Gaussian readout: AUC | 0.5144 | 0.5251 | 0.5315 |
| Gaussian readout: Brier | 0.2501 | 0.2499 | 0.2495 |
| Gaussian readout: ECE | 0.0034 | 0.0128 | 0.0174 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.50 | 189.09 | 216.77 |
| RMSE ($), raw heads | 159.14 | 195.29 | 223.07 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.84 | 132.40 | 152.96 |
| MAE ($), raw heads | 110.98 | 136.68 | 156.92 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0022 | -0.0024 | -0.0001 |
| skill vs zero, raw heads | -0.0496 | -0.0692 | -0.0591 |
| EV, served | -0.0021 | -0.0024 | 0.0000 |
| EV, raw heads | -0.0486 | -0.0693 | -0.0571 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0164 | -0.0156 | 0.0161 |
| corr, Spearman, raw heads | 0.0101 | 0.0262 | 0.0418 |
| mean predicted ($), served | 0.65 | -0.20 | 1.00 |
| mean predicted ($), raw heads | 4.09 | -1.37 | 8.01 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.4328 | 0.3748 | 0.4911 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1576 | 0.1433 | 0.1249 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.28 | 98.21 | 112.32 |
| CRPSS vs constant variance | 0.0132 | 0.0085 | 0.0132 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3911 | 6.6000 | 6.7347 |
| PIT KS | 0.0547 | 0.0531 | 0.0475 |
| var / err^2 Spearman | 0.3068 | 0.2594 | 0.2624 |
| coverage of the 90% interval | 0.9016 | 0.9038 | 0.9058 |
| width of the 90% interval ($) | 473.91 | 586.64 | 684.96 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0222 | [-0.0098, 0.0543] | NOISE |
| h1 | 0.0257 | [-0.0099, 0.0671] | NOISE |
| h2 | 0.0226 | [-0.0130, 0.0565] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.158 / h1 0.143 / h2 0.125) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8354 | 0.8016 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6228 | 0.5076 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.4852 | 0.3487 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6449 | 0.7360 | 0.7249 | 0.5462 |
| expected if the two signs were independent | 0.5154 | 0.5295 | 0.5024 | 0.3611 |

- P(up) unanimity (all three horizons call the same side): 0.8611

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0230 vs 0.0272 (-0.0042): does not beat, noise (boot z -0.40) | 0.0406 vs 0.0519 (-0.0113): does not beat, noise (boot z -0.86) | 0.0378 vs 0.0380 (-0.0003): does not beat, noise (boot z -0.02) |
| logreg_lags | direction/auc | 0.5174 vs 0.5190 (-0.0016): does not beat, noise (boot z -0.64) | 0.5288 vs 0.5338 (-0.0050): does not beat, noise (boot z -1.39) | 0.5302 vs 0.5302 (+0.0000): beats, noise (boot z +0.00) |
| logreg_lags | direction/brier | 0.2496 vs 0.2503 (+0.0006): beats, noise (DM z +1.22) | 0.2493 vs 0.2496 (+0.0003): beats, noise (DM z +0.42) | 0.2490 vs 0.2501 (+0.0010): beats, noise (DM z +0.96) |
| logreg_lags | direction/ece_pos | 0.0093 vs 0.0205 (+0.0113): beats, noise (boot z +1.51) | 0.0092 vs 0.0132 (+0.0040): beats, noise (boot z +0.37) | 0.0076 vs 0.0240 (+0.0163): beats, noise (boot z +1.21) |
| logreg_lags | direction/acc | 0.5114 vs 0.5135 (-0.0022): does not beat, noise (DM z -0.37) | 0.5189 vs 0.5263 (-0.0074): does not beat, noise (DM z -0.83) | 0.5177 vs 0.5190 (-0.0013): does not beat, noise (DM z -0.11) |
| logreg_lags | direction/bal_acc | 0.5112 vs 0.5136 (-0.0023): does not beat, noise (boot z -0.45) | 0.5198 vs 0.5257 (-0.0059): does not beat, noise (boot z -0.91) | 0.5183 vs 0.5186 (-0.0003): does not beat, noise (boot z -0.04) |
| contrarian | direction/mcc | 0.0230 vs 0.0360 (-0.0131): does not beat, noise (boot z -0.58) | 0.0406 vs 0.0239 (+0.0167): beats, noise (boot z +0.71) | 0.0378 vs 0.0288 (+0.0089): beats, noise (boot z +0.42) |
| contrarian | direction/auc | 0.5174 vs 0.5233 (-0.0059): does not beat, noise (boot z -0.44) | 0.5288 vs 0.5236 (+0.0052): beats, noise (boot z +0.41) | 0.5302 vs 0.5263 (+0.0040): beats, noise (boot z +0.40) |
| contrarian | direction/brier | 0.2496 vs 0.2495 (-0.0002): does not beat, noise (DM z -0.29) | 0.2493 vs 0.2493 (-0.0000): does not beat, noise (DM z -0.00) | 0.2490 vs 0.2496 (+0.0006): beats, noise (DM z +0.79) |
| contrarian | direction/ece_pos | 0.0093 vs 0.0036 (-0.0056): does not beat, noise (boot z -0.74) | 0.0092 vs 0.0103 (+0.0011): beats, noise (boot z +0.13) | 0.0076 vs 0.0181 (+0.0104): beats, noise (boot z +1.05) |
| contrarian | direction/acc | 0.5114 vs 0.5180 (-0.0066): does not beat, noise (DM z -0.55) | 0.5189 vs 0.5122 (+0.0067): beats, noise (DM z +0.52) | 0.5177 vs 0.5146 (+0.0032): beats, noise (DM z +0.25) |
| contrarian | direction/bal_acc | 0.5112 vs 0.5180 (-0.0068): does not beat, noise (boot z -0.60) | 0.5198 vs 0.5119 (+0.0079): beats, noise (boot z +0.68) | 0.5183 vs 0.5144 (+0.0039): beats, noise (boot z +0.37) |
| class_prior | direction/mcc | 0.0230 vs 0.0000 (+0.0230): beats, noise (boot z +1.22) | 0.0406 vs 0.0000 (+0.0406): beats, noise (boot z +1.72) | 0.0378 vs 0.0000 (+0.0378): beats, noise (boot z +1.49) |
| class_prior | direction/auc | 0.5174 vs 0.5000 (+0.0174): beats, noise (boot z +1.58) | 0.5288 vs 0.5000 (+0.0288): beats (boot z +2.00) | 0.5302 vs 0.5000 (+0.0302): beats, noise (boot z +1.91) |
| class_prior | direction/brier | 0.2496 vs 0.2500 (+0.0004): beats, noise (DM z +0.66) | 0.2493 vs 0.2500 (+0.0007): beats, noise (DM z +0.86) | 0.2490 vs 0.2500 (+0.0010): beats, noise (DM z +1.22) |
| class_prior | direction/ece_pos | 0.0093 vs 0.0015 (-0.0078): does not beat, noise (boot z -1.15) | 0.0092 vs 0.0014 (-0.0078): does not beat, noise (boot z -1.15) | 0.0076 vs 0.0022 (-0.0054): does not beat, noise (boot z -0.63) |
| class_prior | direction/acc | 0.5114 vs 0.4994 (+0.0120): beats, noise (DM z +0.68) | 0.5189 vs 0.5041 (+0.0148): beats, noise (DM z +0.69) | 0.5177 vs 0.5022 (+0.0156): beats, noise (DM z +0.65) |
| class_prior | direction/bal_acc | 0.5112 vs 0.5000 (+0.0112): beats, noise (boot z +1.22) | 0.5198 vs 0.5000 (+0.0198): beats, noise (boot z +1.73) | 0.5183 vs 0.5000 (+0.0183): beats, noise (boot z +1.49) |
| zero_delta | delta/rmse | 155.50 vs 155.33 (-0.17, -0.11%): does not beat, noise (DM z -1.21) | 189.09 vs 188.86 (-0.22, -0.12%): does not beat, noise (DM z -1.05) | 216.77 vs 216.76 (-0.01, -0.00%): does not beat, noise (DM z -0.04) |
| zero_delta | delta/mae | 108.84 vs 108.76 (-0.08, -0.07%): does not beat, noise (DM z -0.78) | 132.40 vs 132.39 (-0.01, -0.00%): does not beat, noise (DM z -0.04) | 152.96 vs 153.19 (+0.22, +0.15%): beats, noise (DM z +1.27) |
| mean_delta | delta/rmse | 155.50 vs 155.33 (-0.17, -0.11%): does not beat, noise (DM z -1.21) | 189.09 vs 188.86 (-0.22, -0.12%): does not beat, noise (DM z -1.05) | 216.77 vs 216.76 (-0.01, -0.00%): does not beat, noise (DM z -0.04) |
| mean_delta | delta/mae | 108.84 vs 108.76 (-0.08, -0.07%): does not beat, noise (DM z -0.78) | 132.40 vs 132.39 (-0.01, -0.00%): does not beat, noise (DM z -0.04) | 152.96 vs 153.19 (+0.22, +0.15%): beats, noise (DM z +1.27) |
| const_var | variance/crps | 80.28 vs 81.35 (+1.07, +1.32%): beats (DM z +3.90) | 98.21 vs 99.04 (+0.84, +0.85%): beats (DM z +2.50) | 112.32 vs 113.83 (+1.50, +1.32%): beats (DM z +3.99) |
| const_var | variance/nll | 6.3911 vs 6.4797 (+0.0886): beats (DM z +4.47) | 6.6000 vs 6.6737 (+0.0737): beats (DM z +3.61) | 6.7347 vs 6.8097 (+0.0750): beats (DM z +3.41) |
| const_var | variance/pit_ks | 0.0547 vs 0.0395 (-0.0152): does not beat, significantly worse (boot z -2.70) | 0.0531 vs 0.0423 (-0.0108): does not beat, significantly worse (boot z -2.58) | 0.0475 vs 0.0396 (-0.0079): does not beat, noise (boot z -1.30) |
| const_var | variance/corr_var_err2_spearman | 0.3068 vs 0.0000 (+0.3068): beats (boot z +11.55) | 0.2594 vs 0.0000 (+0.2594): beats (boot z +9.47) | 0.2624 vs 0.0000 (+0.2624): beats (boot z +8.83) |
| rv_gauss | variance/crps | 80.28 vs 79.35 (-0.93, -1.17%): does not beat, significantly worse (DM z -4.50) | 98.21 vs 96.94 (-1.26, -1.30%): does not beat, significantly worse (DM z -3.90) | 112.32 vs 111.50 (-0.83, -0.74%): does not beat, significantly worse (DM z -2.21) |
| rv_gauss | variance/nll | 6.3911 vs 6.4555 (+0.0644): beats (DM z +2.45) | 6.6000 vs 6.6668 (+0.0668): beats, noise (DM z +1.94) | 6.7347 vs 6.8028 (+0.0681): beats, noise (DM z +1.95) |
| rv_gauss | variance/pit_ks | 0.0547 vs 0.0231 (-0.0316): does not beat, significantly worse (boot z -4.26) | 0.0531 vs 0.0246 (-0.0285): does not beat, significantly worse (boot z -3.35) | 0.0475 vs 0.0249 (-0.0226): does not beat, significantly worse (boot z -2.26) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3068 vs 0.3149 (-0.0081): does not beat, noise (boot z -0.80) | 0.2594 vs 0.2873 (-0.0279): does not beat, significantly worse (boot z -2.23) | 0.2624 vs 0.2917 (-0.0293): does not beat, significantly worse (boot z -2.17) |
| har | variance/crps | 80.28 vs 78.99 (-1.29, -1.64%): does not beat, significantly worse (DM z -6.81) | 98.21 vs 96.47 (-1.74, -1.80%): does not beat, significantly worse (DM z -5.82) | 112.32 vs 110.97 (-1.36, -1.22%): does not beat, significantly worse (DM z -3.88) |
| har | variance/nll | 6.3911 vs 6.4020 (+0.0109): beats, noise (DM z +0.58) | 6.6000 vs 6.6089 (+0.0089): beats, noise (DM z +0.36) | 6.7347 vs 6.7439 (+0.0092): beats, noise (DM z +0.38) |
| har | variance/pit_ks | 0.0547 vs 0.0172 (-0.0375): does not beat, significantly worse (boot z -6.22) | 0.0531 vs 0.0158 (-0.0372): does not beat, significantly worse (boot z -6.44) | 0.0475 vs 0.0166 (-0.0308): does not beat, significantly worse (boot z -3.77) |
| har | variance/corr_var_err2_spearman | 0.3068 vs 0.3264 (-0.0196): does not beat, noise (boot z -1.94) | 0.2594 vs 0.2969 (-0.0374): does not beat, significantly worse (boot z -3.03) | 0.2624 vs 0.2963 (-0.0339): does not beat, significantly worse (boot z -2.47) |

## Backtest (costs included)

- n_trades: 415
- total_return: 0.0110
- sharpe_net: 1.2599
- sharpe_gross: 1.2599
- sortino: 1.7580
- max_drawdown: 0.0386
- hit_rate: 0.5735
- hit_rate_gross: 0.5735
- profit_factor: 1.0259
- avg_hold_bars: 12.4723
- exposure: 0.3485
- turnover: 832.7164
- fees_paid: 0.0000
- traded_notional: 8326357.0266
- breakeven_cost_bps: 0.2642
- gross_edge_per_trade_bps: 0.3018
- costs_paid: 0.0000
- gross_pnl: 110.0075
- net_pnl: 110.0075

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 38.3673, indicator 187.0879 (clip 20).
Clipped steps over the run: main 10.0000, indicator 18.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9061 / 9.2882 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 10.8658 / 7.3035 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 7.3094 / 22.1558 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 13.7968 / 59.2418 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 38.3673 / 47.5349 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 21.3353 / 187.0879 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.8053 / 113.9253 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.9697 / 113.1841 | 3.0000 / 3.0000 | 7.0% / 7.0% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 1.9696 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 7 | val_far_below_baseline | soft | 0.5875 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |
| 8 | gap_growth | soft | 2.0738 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.6676 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.981 (corr skip/tower=0.039), h1=0.893 (corr skip/tower=0.216), h2=0.908 (corr skip/tower=0.348).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.384, long_above 0.5299, short_below 0.4685, median 0.4944. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.10% | +1.26 | +3.86% | 415 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.06% .. +8.07%) | +0.07% | +0.11 | | |

The random null enters at the strategy's rate (0.0429 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 56% of its seeds on net return, 52% on net Sharpe and 56% on gross return.
