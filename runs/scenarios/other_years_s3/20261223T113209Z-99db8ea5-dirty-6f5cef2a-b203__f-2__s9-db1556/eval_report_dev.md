# Evaluation report - dev split - run `20261223T113209Z-99db8ea5-dirty-6f5cef2a-b203__f-2__s9-db1556`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8990 | 9982 | 10568 |
| n_eff of the scored moves (n scored // bars ahead) | 899 | 665 | 528 |
| true up-rate | 0.5242 | 0.5196 | 0.5175 |
| calls up (predicted up-rate) | 0.4628 | 0.4007 | 0.5146 |
| accuracy | 0.5217 | 0.5343 | 0.5398 |
| balanced accuracy | 0.5235 | 0.5382 | 0.5394 |
| precision (up) | 0.5496 | 0.5673 | 0.5557 |
| recall / sensitivity (up) | 0.4853 | 0.4374 | 0.5526 |
| specificity (down) | 0.5618 | 0.6390 | 0.5262 |
| F1 (up) | 0.5154 | 0.4940 | 0.5541 |
| MCC | 0.0472 | 0.0779 | 0.0787 |
| AUC | 0.5373 | 0.5470 | 0.5586 |
| AUC unmasked (every bar that moved, no deadband) | 0.5192 | 0.5347 | 0.5438 |
| Brier | 0.2493 | 0.2489 | 0.2482 |
| ECE (positive class) | 0.0290 | 0.0257 | 0.0203 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0242 | 0.0196 | 0.0175 |
| TP / FP / TN / FN | 2287 / 1874 / 2403 / 2426 | 2269 / 1731 / 3064 / 2918 | 3022 / 2416 / 2683 / 2447 |
| Gaussian readout: calls up | 0.5120 | 0.4623 | 0.3829 |
| Gaussian readout: MCC | 0.0351 | 0.0880 | 0.0994 |
| Gaussian readout: AUC | 0.5251 | 0.5540 | 0.5604 |
| Gaussian readout: Brier | 0.2496 | 0.2491 | 0.2484 |
| Gaussian readout: ECE | 0.0232 | 0.0302 | 0.0240 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 50.78 | 60.85 | 70.01 |
| RMSE ($), raw heads | 51.06 | 61.11 | 70.80 |
| RMSE ($), zero prediction | 50.77 | 60.85 | 69.96 |
| MAE ($), served | 35.20 | 42.84 | 49.24 |
| MAE ($), raw heads | 35.38 | 42.88 | 49.37 |
| MAE ($), zero prediction | 35.21 | 42.90 | 49.40 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0004 | 0.0000 | -0.0014 |
| skill vs zero, raw heads | -0.0114 | -0.0086 | -0.0240 |
| EV, served | -0.0002 | 0.0004 | 0.0000 |
| EV, raw heads | -0.0107 | -0.0067 | -0.0167 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0143 | 0.0194 | 0.0210 |
| corr, Spearman, raw heads | 0.0287 | 0.0630 | 0.0768 |
| mean predicted ($), served | -0.14 | -0.25 | -0.97 |
| mean predicted ($), raw heads | -0.50 | -1.19 | -3.60 |
| mean realised ($) | 1.61 | 2.42 | 3.23 |
| share predicted up, raw heads | 0.5526 | 0.4513 | 0.3695 |
| share realised up | 0.5136 | 0.5107 | 0.5072 |
| shrink beta (served = beta x raw, fit on cal) | 0.2846 | 0.2058 | 0.2691 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 25.65 | 31.24 | 36.15 |
| CRPSS vs constant variance | 0.0262 | 0.0234 | 0.0189 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0388 | 0.0361 | 0.0340 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0335 | 0.0297 | 0.0270 |
| NLL | 5.3235 | 5.5250 | 5.6536 |
| PIT KS | 0.0448 | 0.0469 | 0.0453 |
| var / err^2 Spearman | 0.3774 | 0.3519 | 0.3066 |
| coverage of the 90% interval | 0.9018 | 0.9001 | 0.9038 |
| width of the 90% interval ($) | 153.93 | 188.10 | 217.65 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0304 | [-0.0093, 0.0646] | NOISE |
| h1 | 0.0202 | [-0.0150, 0.0529] | NOISE |
| h2 | 0.0574 | [0.0154, 0.1026] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.285 / h1 0.206 / h2 0.269) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5186 | 0.4081 | 0.6292 |
| abs(d h1) <= abs(d h2) | 0.7613 | 0.8415 | 0.6053 |
| full chain h0 <= h1 <= h2 | 0.3798 | 0.3435 | 0.3505 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6886 | 0.7357 | 0.7167 | 0.4608 |
| expected if the two signs were independent | 0.4991 | 0.5085 | 0.4912 | 0.2498 |

- P(up) unanimity (all three horizons call the same side): 0.8084

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0472 vs 0.0377 (+0.0095): beats, noise (boot z +0.69) | 0.0779 vs 0.0572 (+0.0208): beats, noise (boot z +1.23) | 0.0787 vs 0.0548 (+0.0240): beats, noise (boot z +1.50) |
| logreg_lags | direction/auc | 0.5373 vs 0.5401 (-0.0028): does not beat, noise (boot z -1.07) | 0.5470 vs 0.5456 (+0.0014): beats, noise (boot z +0.47) | 0.5586 vs 0.5586 (-0.0000): does not beat, noise (boot z -0.00) |
| logreg_lags | direction/brier | 0.2493 vs 0.2485 (-0.0008): does not beat, noise (DM z -1.82) | 0.2489 vs 0.2483 (-0.0006): does not beat, noise (DM z -1.20) | 0.2482 vs 0.2475 (-0.0007): does not beat, noise (DM z -1.21) |
| logreg_lags | direction/ece_pos | 0.0290 vs 0.0175 (-0.0115): does not beat, significantly worse (boot z -2.14) | 0.0257 vs 0.0129 (-0.0128): does not beat, noise (boot z -1.75) | 0.0203 vs 0.0066 (-0.0137): does not beat, noise (boot z -1.28) |
| logreg_lags | direction/acc | 0.5217 vs 0.5256 (-0.0039): does not beat, noise (DM z -0.44) | 0.5343 vs 0.5331 (+0.0012): beats, noise (DM z +0.11) | 0.5398 vs 0.5320 (+0.0079): beats, noise (DM z +0.81) |
| logreg_lags | direction/bal_acc | 0.5235 vs 0.5179 (+0.0057): beats, noise (boot z +0.83) | 0.5382 vs 0.5273 (+0.0109): beats, noise (boot z +1.31) | 0.5394 vs 0.5253 (+0.0141): beats, noise (boot z +1.78) |
| contrarian | direction/mcc | 0.0472 vs 0.0031 (+0.0440): beats (boot z +2.38) | 0.0779 vs 0.0188 (+0.0591): beats (boot z +2.49) | 0.0787 vs 0.0497 (+0.0290): beats, noise (boot z +1.34) |
| contrarian | direction/auc | 0.5373 vs 0.5193 (+0.0179): beats, noise (boot z +1.77) | 0.5470 vs 0.5365 (+0.0105): beats, noise (boot z +0.87) | 0.5586 vs 0.5519 (+0.0067): beats, noise (boot z +0.58) |
| contrarian | direction/brier | 0.2493 vs 0.2493 (+0.0001): beats, noise (DM z +0.11) | 0.2489 vs 0.2487 (-0.0003): does not beat, noise (DM z -0.42) | 0.2482 vs 0.2479 (-0.0002): does not beat, noise (DM z -0.34) |
| contrarian | direction/ece_pos | 0.0290 vs 0.0162 (-0.0129): does not beat, noise (boot z -1.46) | 0.0257 vs 0.0113 (-0.0143): does not beat, noise (boot z -1.41) | 0.0203 vs 0.0052 (-0.0151): does not beat, noise (boot z -1.33) |
| contrarian | direction/acc | 0.5217 vs 0.5097 (+0.0120): beats, noise (DM z +1.13) | 0.5343 vs 0.5157 (+0.0185): beats, noise (DM z +1.32) | 0.5398 vs 0.5299 (+0.0099): beats, noise (DM z +0.82) |
| contrarian | direction/bal_acc | 0.5235 vs 0.5015 (+0.0221): beats (boot z +2.43) | 0.5382 vs 0.5088 (+0.0294): beats (boot z +2.57) | 0.5394 vs 0.5225 (+0.0168): beats, noise (boot z +1.62) |
| class_prior | direction/mcc | 0.0472 vs 0.0000 (+0.0472): beats (boot z +2.20) | 0.0779 vs 0.0000 (+0.0779): beats (boot z +3.29) | 0.0787 vs 0.0000 (+0.0787): beats (boot z +2.87) |
| class_prior | direction/auc | 0.5373 vs 0.5000 (+0.0373): beats (boot z +2.73) | 0.5470 vs 0.5000 (+0.0470): beats (boot z +3.19) | 0.5586 vs 0.5000 (+0.0586): beats (boot z +3.42) |
| class_prior | direction/brier | 0.2493 vs 0.2496 (+0.0004): beats, noise (DM z +0.62) | 0.2489 vs 0.2497 (+0.0008): beats, noise (DM z +1.11) | 0.2482 vs 0.2497 (+0.0016): beats, noise (DM z +1.57) |
| class_prior | direction/ece_pos | 0.0290 vs 0.0148 (-0.0142): does not beat, significantly worse (boot z -2.94) | 0.0257 vs 0.0105 (-0.0151): does not beat, significantly worse (boot z -1.97) | 0.0203 vs 0.0041 (-0.0162): does not beat, noise (boot z -1.39) |
| class_prior | direction/acc | 0.5217 vs 0.5242 (-0.0026): does not beat, noise (DM z -0.14) | 0.5343 vs 0.5196 (+0.0146): beats, noise (DM z +0.65) | 0.5398 vs 0.5175 (+0.0223): beats, noise (DM z +1.02) |
| class_prior | direction/bal_acc | 0.5235 vs 0.5000 (+0.0235): beats (boot z +2.20) | 0.5382 vs 0.5000 (+0.0382): beats (boot z +3.28) | 0.5394 vs 0.5000 (+0.0394): beats (boot z +2.88) |
| zero_delta | delta/rmse | 50.78 vs 50.77 (-0.01, -0.02%): does not beat, noise (DM z -0.22) | 60.85 vs 60.85 (+0.00, +0.00%): beats, noise (DM z +0.03) | 70.01 vs 69.96 (-0.05, -0.07%): does not beat, noise (DM z -0.43) |
| zero_delta | delta/mae | 35.20 vs 35.21 (+0.01, +0.03%): beats, noise (DM z +0.34) | 42.84 vs 42.90 (+0.05, +0.13%): beats, noise (DM z +1.82) | 49.24 vs 49.40 (+0.16, +0.32%): beats (DM z +2.07) |
| mean_delta | delta/rmse | 50.78 vs 50.77 (-0.01, -0.03%): does not beat, noise (DM z -0.33) | 60.85 vs 60.84 (-0.01, -0.01%): does not beat, noise (DM z -0.20) | 70.01 vs 69.95 (-0.06, -0.09%): does not beat, noise (DM z -0.53) |
| mean_delta | delta/mae | 35.20 vs 35.21 (+0.01, +0.02%): beats, noise (DM z +0.19) | 42.84 vs 42.89 (+0.05, +0.11%): beats, noise (DM z +1.55) | 49.24 vs 49.39 (+0.16, +0.31%): beats, noise (DM z +1.93) |
| const_var | variance/crps | 25.65 vs 26.34 (+0.69, +2.62%): beats (DM z +8.75) | 31.24 vs 31.99 (+0.75, +2.34%): beats (DM z +7.82) | 36.15 vs 36.85 (+0.70, +1.89%): beats (DM z +4.45) |
| const_var | variance/nll | 5.3235 vs 5.5039 (+0.1804): beats (DM z +4.93) | 5.5250 vs 5.6687 (+0.1438): beats (DM z +4.26) | 5.6536 vs 5.8053 (+0.1517): beats (DM z +3.61) |
| const_var | variance/pit_ks | 0.0448 vs 0.0424 (-0.0025): does not beat, noise (boot z -0.48) | 0.0469 vs 0.0446 (-0.0023): does not beat, noise (boot z -0.44) | 0.0453 vs 0.0467 (+0.0014): beats, noise (boot z +0.24) |
| const_var | variance/corr_var_err2_spearman | 0.3774 vs 0.0000 (+0.3774): beats (boot z +15.86) | 0.3519 vs 0.0000 (+0.3519): beats (boot z +12.78) | 0.3066 vs 0.0000 (+0.3066): beats (boot z +10.04) |
| rv_gauss | variance/crps | 25.65 vs 25.46 (-0.19, -0.76%): does not beat, significantly worse (DM z -2.66) | 31.24 vs 31.04 (-0.20, -0.66%): does not beat, significantly worse (DM z -2.04) | 36.15 vs 35.86 (-0.30, -0.83%): does not beat, significantly worse (DM z -2.09) |
| rv_gauss | variance/nll | 5.3235 vs 5.2330 (-0.0904): does not beat, significantly worse (DM z -2.96) | 5.5250 vs 5.4297 (-0.0952): does not beat, significantly worse (DM z -2.61) | 5.6536 vs 5.5807 (-0.0729): does not beat, significantly worse (DM z -2.93) |
| rv_gauss | variance/pit_ks | 0.0448 vs 0.0274 (-0.0175): does not beat, significantly worse (boot z -2.90) | 0.0469 vs 0.0243 (-0.0226): does not beat, significantly worse (boot z -4.75) | 0.0453 vs 0.0286 (-0.0167): does not beat, significantly worse (boot z -3.45) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3774 vs 0.4074 (-0.0300): does not beat, significantly worse (boot z -3.22) | 0.3519 vs 0.3947 (-0.0429): does not beat, significantly worse (boot z -4.00) | 0.3066 vs 0.3791 (-0.0725): does not beat, significantly worse (boot z -5.10) |
| har | variance/crps | 25.65 vs 25.32 (-0.33, -1.31%): does not beat, significantly worse (DM z -5.10) | 31.24 vs 30.83 (-0.41, -1.32%): does not beat, significantly worse (DM z -4.62) | 36.15 vs 35.60 (-0.56, -1.56%): does not beat, significantly worse (DM z -4.72) |
| har | variance/nll | 5.3235 vs 5.2052 (-0.1183): does not beat, significantly worse (DM z -5.37) | 5.5250 vs 5.3941 (-0.1309): does not beat, significantly worse (DM z -4.16) | 5.6536 vs 5.5391 (-0.1145): does not beat, significantly worse (DM z -5.21) |
| har | variance/pit_ks | 0.0448 vs 0.0274 (-0.0175): does not beat, significantly worse (boot z -2.28) | 0.0469 vs 0.0194 (-0.0275): does not beat, significantly worse (boot z -3.74) | 0.0453 vs 0.0212 (-0.0242): does not beat, significantly worse (boot z -2.98) |
| har | variance/corr_var_err2_spearman | 0.3774 vs 0.4118 (-0.0344): does not beat, significantly worse (boot z -3.84) | 0.3519 vs 0.4000 (-0.0482): does not beat, significantly worse (boot z -4.81) | 0.3066 vs 0.3891 (-0.0825): does not beat, significantly worse (boot z -6.13) |

## Backtest (costs included)

- n_trades: 436
- total_return: 0.0374
- sharpe_net: 5.5949
- sharpe_gross: 5.5949
- sortino: 7.9049
- max_drawdown: 0.0261
- hit_rate: 0.5757
- hit_rate_gross: 0.5757
- profit_factor: 1.1262
- avg_hold_bars: 10.3463
- exposure: 0.3038
- turnover: 887.0416
- fees_paid: 0.0000
- traded_notional: 8870634.5780
- breakeven_cost_bps: 0.8430
- gross_edge_per_trade_bps: 0.8586
- costs_paid: 0.0000
- gross_pnl: 373.9171
- net_pnl: 373.9171

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 166.1575, indicator 132.2280 (clip 20).
Clipped steps over the run: main 4.0000, indicator 5.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 37.3581 / 6.9024 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2774.0000 / 3146.0000 / 3323.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.5282 / 5.7421 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2741.0000 / 3088.0000 / 3268.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.3723 / 2.8679 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2682.0000 / 3043.0000 / 3219.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 8.5576 / 12.6340 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3259.0000 / 3698.0000 / 3974.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 19.9587 / 12.7433 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2668.0000 / 3031.0000 / 3235.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.2378 / 40.2908 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2700.0000 / 3037.0000 / 3239.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 37.7676 / 132.2280 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 2878.0000 / 3164.0000 / 3344.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 166.1575 / 34.0186 | 2.0000 / 1.0000 | 4.7% / 2.3% | 0.0000 | 2720.0000 / 3072.0000 / 3193.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 2.1926 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | gap_growth | soft | 2.3767 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.5572 | > 0.5401 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (on the healthy calibration runs of configs/monitor_thresholds_v2.yaml a typical epoch sits +0.03 nats above it, and the median run's worst epoch +0.29) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.939 (corr skip/tower=0.302), h1=0.987 (corr skip/tower=-0.047), h2=0.943 (corr skip/tower=0.361).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 1, 2 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2023-11-23T13:53:00 .. 2023-12-03T21:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.123, long_above 0.5223, short_below 0.4671, median 0.4975. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.74% | +5.59 | +2.61% | 436 |
| buy and hold | +6.33% | +6.93 | +4.32% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -3.67% .. +4.97%) | +0.39% | +0.79 | | |

The random null enters at the strategy's rate (0.0422 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 84% of its seeds on net return, 80% on net Sharpe and 84% on gross return.
