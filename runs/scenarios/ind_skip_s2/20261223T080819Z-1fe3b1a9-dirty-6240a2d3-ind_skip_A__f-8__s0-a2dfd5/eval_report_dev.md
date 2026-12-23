# Evaluation report - dev split - run `20261223T080819Z-1fe3b1a9-dirty-6240a2d3-ind_skip_A__f-8__s0-a2dfd5`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.4408 | 0.4159 | 0.3896 |
| accuracy | 0.5085 | 0.5115 | 0.5106 |
| balanced accuracy | 0.5084 | 0.5122 | 0.5111 |
| precision (up) | 0.5089 | 0.5187 | 0.5164 |
| recall / sensitivity (up) | 0.4492 | 0.4279 | 0.4007 |
| specificity (down) | 0.5676 | 0.5964 | 0.6215 |
| F1 (up) | 0.4772 | 0.4690 | 0.4513 |
| MCC | 0.0169 | 0.0247 | 0.0228 |
| AUC | 0.5223 | 0.5318 | 0.5344 |
| AUC unmasked (every bar that moved, no deadband) | 0.5230 | 0.5247 | 0.5327 |
| Brier | 0.2495 | 0.2487 | 0.2484 |
| ECE (positive class) | 0.0162 | 0.0193 | 0.0195 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 2478 / 2391 / 3138 / 3038 | 2521 / 2339 / 3456 / 3370 | 2468 / 2311 / 3795 / 3691 |
| Gaussian readout: calls up | 0.4062 | 0.3437 | 0.4620 |
| Gaussian readout: MCC | 0.0159 | 0.0422 | 0.0572 |
| Gaussian readout: AUC | 0.5134 | 0.5264 | 0.5314 |
| Gaussian readout: Brier | 0.2501 | 0.2499 | 0.2495 |
| Gaussian readout: ECE | 0.0005 | 0.0096 | 0.0132 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.46 | 189.05 | 216.74 |
| RMSE ($), raw heads | 158.85 | 193.67 | 223.28 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.82 | 132.41 | 152.94 |
| MAE ($), raw heads | 111.09 | 136.13 | 157.60 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0016 | -0.0019 | 0.0002 |
| skill vs zero, raw heads | -0.0458 | -0.0515 | -0.0610 |
| EV, served | -0.0016 | -0.0020 | 0.0003 |
| EV, raw heads | -0.0453 | -0.0508 | -0.0598 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0131 | 0.0019 | 0.0244 |
| corr, Spearman, raw heads | 0.0056 | 0.0292 | 0.0433 |
| mean predicted ($), served | 0.38 | -1.37 | 0.89 |
| mean predicted ($), raw heads | 2.64 | -6.72 | 5.80 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.3951 | 0.3335 | 0.4544 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.1422 | 0.2039 | 0.1539 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.26 | 98.00 | 112.23 |
| CRPSS vs constant variance | 0.0134 | 0.0105 | 0.0140 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3887 | 6.5953 | 6.7341 |
| PIT KS | 0.0545 | 0.0506 | 0.0457 |
| var / err^2 Spearman | 0.3061 | 0.2726 | 0.2635 |
| coverage of the 90% interval | 0.9010 | 0.9041 | 0.9058 |
| width of the 90% interval ($) | 473.41 | 587.07 | 683.47 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0359 | [0.0080, 0.0667] | WORKS |
| h1 | 0.0450 | [0.0107, 0.0776] | WORKS |
| h2 | 0.0525 | [0.0146, 0.0894] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.142 / h1 0.204 / h2 0.154) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8330 | 0.9051 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.6607 | 0.4050 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.5156 | 0.3223 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6374 | 0.7056 | 0.7199 | 0.5198 |
| expected if the two signs were independent | 0.5130 | 0.5294 | 0.5103 | 0.3539 |

- P(up) unanimity (all three horizons call the same side): 0.8201

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0169 vs 0.0272 (-0.0103): does not beat, noise (boot z -0.62) | 0.0247 vs 0.0519 (-0.0273): does not beat, noise (boot z -1.53) | 0.0228 vs 0.0380 (-0.0152): does not beat, noise (boot z -0.74) |
| logreg_lags | direction/auc | 0.5223 vs 0.5190 (+0.0033): beats, noise (boot z +0.40) | 0.5318 vs 0.5338 (-0.0021): does not beat, noise (boot z -0.25) | 0.5344 vs 0.5302 (+0.0042): beats, noise (boot z +0.42) |
| logreg_lags | direction/brier | 0.2495 vs 0.2503 (+0.0008): beats, noise (DM z +1.14) | 0.2487 vs 0.2496 (+0.0010): beats, noise (DM z +1.04) | 0.2484 vs 0.2501 (+0.0017): beats, noise (DM z +1.36) |
| logreg_lags | direction/ece_pos | 0.0162 vs 0.0205 (+0.0044): beats, noise (boot z +0.57) | 0.0193 vs 0.0132 (-0.0061): does not beat, noise (boot z -0.56) | 0.0195 vs 0.0240 (+0.0045): beats, noise (boot z +0.33) |
| logreg_lags | direction/acc | 0.5085 vs 0.5135 (-0.0051): does not beat, noise (DM z -0.60) | 0.5115 vs 0.5263 (-0.0148): does not beat, noise (DM z -1.48) | 0.5106 vs 0.5190 (-0.0084): does not beat, noise (DM z -0.68) |
| logreg_lags | direction/bal_acc | 0.5084 vs 0.5136 (-0.0052): does not beat, noise (boot z -0.63) | 0.5122 vs 0.5257 (-0.0136): does not beat, noise (boot z -1.55) | 0.5111 vs 0.5186 (-0.0075): does not beat, noise (boot z -0.74) |
| contrarian | direction/mcc | 0.0169 vs 0.0360 (-0.0191): does not beat, noise (boot z -0.80) | 0.0247 vs 0.0239 (+0.0008): beats, noise (boot z +0.03) | 0.0228 vs 0.0288 (-0.0061): does not beat, noise (boot z -0.26) |
| contrarian | direction/auc | 0.5223 vs 0.5233 (-0.0010): does not beat, noise (boot z -0.07) | 0.5318 vs 0.5236 (+0.0082): beats, noise (boot z +0.62) | 0.5344 vs 0.5263 (+0.0082): beats, noise (boot z +0.68) |
| contrarian | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.05) | 0.2487 vs 0.2493 (+0.0007): beats, noise (DM z +0.84) | 0.2484 vs 0.2496 (+0.0013): beats, noise (DM z +1.47) |
| contrarian | direction/ece_pos | 0.0162 vs 0.0036 (-0.0125): does not beat, noise (boot z -1.40) | 0.0193 vs 0.0103 (-0.0090): does not beat, noise (boot z -1.02) | 0.0195 vs 0.0181 (-0.0014): does not beat, noise (boot z -0.14) |
| contrarian | direction/acc | 0.5085 vs 0.5180 (-0.0095): does not beat, noise (DM z -0.78) | 0.5115 vs 0.5122 (-0.0008): does not beat, noise (DM z -0.06) | 0.5106 vs 0.5146 (-0.0039): does not beat, noise (DM z -0.32) |
| contrarian | direction/bal_acc | 0.5084 vs 0.5180 (-0.0096): does not beat, noise (boot z -0.81) | 0.5122 vs 0.5119 (+0.0003): beats, noise (boot z +0.02) | 0.5111 vs 0.5144 (-0.0033): does not beat, noise (boot z -0.29) |
| class_prior | direction/mcc | 0.0169 vs 0.0000 (+0.0169): beats, noise (boot z +0.87) | 0.0247 vs 0.0000 (+0.0247): beats, noise (boot z +1.01) | 0.0228 vs 0.0000 (+0.0228): beats, noise (boot z +0.87) |
| class_prior | direction/auc | 0.5223 vs 0.5000 (+0.0223): beats, noise (boot z +1.90) | 0.5318 vs 0.5000 (+0.0318): beats (boot z +2.24) | 0.5344 vs 0.5000 (+0.0344): beats (boot z +2.14) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +0.84) | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.46) | 0.2484 vs 0.2500 (+0.0016): beats, noise (DM z +1.64) |
| class_prior | direction/ece_pos | 0.0162 vs 0.0015 (-0.0147): does not beat, noise (boot z -1.75) | 0.0193 vs 0.0014 (-0.0179): does not beat, noise (boot z -1.85) | 0.0195 vs 0.0022 (-0.0172): does not beat, noise (boot z -1.52) |
| class_prior | direction/acc | 0.5085 vs 0.4994 (+0.0091): beats, noise (DM z +0.54) | 0.5115 vs 0.5041 (+0.0074): beats, noise (DM z +0.36) | 0.5106 vs 0.5022 (+0.0085): beats, noise (DM z +0.37) |
| class_prior | direction/bal_acc | 0.5084 vs 0.5000 (+0.0084): beats, noise (boot z +0.87) | 0.5122 vs 0.5000 (+0.0122): beats, noise (boot z +1.01) | 0.5111 vs 0.5000 (+0.0111): beats, noise (boot z +0.87) |
| zero_delta | delta/rmse | 155.46 vs 155.33 (-0.12, -0.08%): does not beat, noise (DM z -1.03) | 189.05 vs 188.86 (-0.18, -0.10%): does not beat, noise (DM z -0.71) | 216.74 vs 216.76 (+0.02, +0.01%): beats, noise (DM z +0.07) |
| zero_delta | delta/mae | 108.82 vs 108.76 (-0.06, -0.05%): does not beat, noise (DM z -0.70) | 132.41 vs 132.39 (-0.02, -0.01%): does not beat, noise (DM z -0.09) | 152.94 vs 153.19 (+0.24, +0.16%): beats, noise (DM z +1.10) |
| mean_delta | delta/rmse | 155.46 vs 155.33 (-0.12, -0.08%): does not beat, noise (DM z -1.03) | 189.05 vs 188.86 (-0.18, -0.10%): does not beat, noise (DM z -0.71) | 216.74 vs 216.76 (+0.02, +0.01%): beats, noise (DM z +0.08) |
| mean_delta | delta/mae | 108.82 vs 108.76 (-0.06, -0.05%): does not beat, noise (DM z -0.70) | 132.41 vs 132.39 (-0.02, -0.01%): does not beat, noise (DM z -0.09) | 152.94 vs 153.19 (+0.24, +0.16%): beats, noise (DM z +1.10) |
| const_var | variance/crps | 80.26 vs 81.35 (+1.09, +1.34%): beats (DM z +3.94) | 98.00 vs 99.04 (+1.04, +1.05%): beats (DM z +3.04) | 112.23 vs 113.83 (+1.60, +1.40%): beats (DM z +4.08) |
| const_var | variance/nll | 6.3887 vs 6.4797 (+0.0910): beats (DM z +4.58) | 6.5953 vs 6.6737 (+0.0785): beats (DM z +3.78) | 6.7341 vs 6.8097 (+0.0756): beats (DM z +3.46) |
| const_var | variance/pit_ks | 0.0545 vs 0.0395 (-0.0151): does not beat, significantly worse (boot z -2.75) | 0.0506 vs 0.0423 (-0.0083): does not beat, noise (boot z -1.88) | 0.0457 vs 0.0396 (-0.0061): does not beat, noise (boot z -1.06) |
| const_var | variance/corr_var_err2_spearman | 0.3061 vs 0.0000 (+0.3061): beats (boot z +11.66) | 0.2726 vs 0.0000 (+0.2726): beats (boot z +9.84) | 0.2635 vs 0.0000 (+0.2635): beats (boot z +9.09) |
| rv_gauss | variance/crps | 80.26 vs 79.35 (-0.91, -1.15%): does not beat, significantly worse (DM z -4.46) | 98.00 vs 96.94 (-1.06, -1.10%): does not beat, significantly worse (DM z -3.31) | 112.23 vs 111.50 (-0.73, -0.66%): does not beat, significantly worse (DM z -1.96) |
| rv_gauss | variance/nll | 6.3887 vs 6.4555 (+0.0668): beats (DM z +2.47) | 6.5953 vs 6.6668 (+0.0716): beats (DM z +2.11) | 6.7341 vs 6.8028 (+0.0687): beats (DM z +1.98) |
| rv_gauss | variance/pit_ks | 0.0545 vs 0.0231 (-0.0314): does not beat, significantly worse (boot z -4.30) | 0.0506 vs 0.0246 (-0.0260): does not beat, significantly worse (boot z -2.87) | 0.0457 vs 0.0249 (-0.0209): does not beat, significantly worse (boot z -2.15) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3061 vs 0.3149 (-0.0088): does not beat, noise (boot z -0.88) | 0.2726 vs 0.2873 (-0.0148): does not beat, noise (boot z -1.31) | 0.2635 vs 0.2917 (-0.0282): does not beat, significantly worse (boot z -2.12) |
| har | variance/crps | 80.26 vs 78.99 (-1.28, -1.62%): does not beat, significantly worse (DM z -6.80) | 98.00 vs 96.47 (-1.54, -1.59%): does not beat, significantly worse (DM z -5.19) | 112.23 vs 110.97 (-1.26, -1.14%): does not beat, significantly worse (DM z -3.56) |
| har | variance/nll | 6.3887 vs 6.4020 (+0.0133): beats, noise (DM z +0.67) | 6.5953 vs 6.6089 (+0.0137): beats, noise (DM z +0.56) | 6.7341 vs 6.7439 (+0.0098): beats, noise (DM z +0.41) |
| har | variance/pit_ks | 0.0545 vs 0.0172 (-0.0374): does not beat, significantly worse (boot z -6.39) | 0.0506 vs 0.0158 (-0.0348): does not beat, significantly worse (boot z -5.89) | 0.0457 vs 0.0166 (-0.0291): does not beat, significantly worse (boot z -3.71) |
| har | variance/corr_var_err2_spearman | 0.3061 vs 0.3264 (-0.0203): does not beat, significantly worse (boot z -2.05) | 0.2726 vs 0.2969 (-0.0243): does not beat, significantly worse (boot z -2.21) | 0.2635 vs 0.2963 (-0.0328): does not beat, significantly worse (boot z -2.35) |

## Backtest (costs included)

- n_trades: 403
- total_return: 0.0969
- sharpe_net: 10.0103
- sharpe_gross: 10.0103
- sortino: 14.1932
- max_drawdown: 0.0336
- hit_rate: 0.5732
- hit_rate_gross: 0.5732
- profit_factor: 1.2575
- avg_hold_bars: 12.7295
- exposure: 0.3454
- turnover: 848.6355
- fees_paid: 0.0000
- traded_notional: 8486391.2456
- breakeven_cost_bps: 2.2837
- gross_edge_per_trade_bps: 2.3320
- costs_paid: 0.0000
- gross_pnl: 969.0198
- net_pnl: 969.0198

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 34.8552, indicator 445.3021 (clip 20).
Clipped steps over the run: main 4.0000, indicator 16.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.8892 / 9.2839 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 9.0087 / 33.3489 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.9290 / 5.3018 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 34.8552 / 445.3021 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.8342 / 11.7835 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 12.7205 / 50.6743 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 18.0319 / 47.5982 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 20.7244 / 63.7010 | 2.0000 / 3.0000 | 4.7% / 7.0% | 0.0000 | 2958.0000 / 3322.0000 / 3607.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 8 | gap_growth | soft | 2.2585 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.7152 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.976 (corr skip/tower=-0.013), h1=0.891 (corr skip/tower=0.122), h2=0.833 (corr skip/tower=0.224).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.36, long_above 0.5361, short_below 0.4555, median 0.4948. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +9.69% | +10.01 | +3.36% | 403 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.98% .. +7.24%) | -0.37% | -0.38 | | |

The random null enters at the strategy's rate (0.0415 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 98% of its seeds on net return, 97% on net Sharpe and 98% on gross return.
