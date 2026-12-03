# Evaluation report - dev split - run `20261203T160407Z-31e4106a-5250c572-noprobe__f-8__s0-97af37`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11552 | 12297 | 12730 |
| n_eff of the scored moves (n scored // bars ahead) | 1155 | 819 | 636 |
| true up-rate | 0.4973 | 0.4911 | 0.4885 |
| calls up (predicted up-rate) | 0.6193 | 0.6366 | 0.6102 |
| accuracy | 0.5093 | 0.5169 | 0.5218 |
| balanced accuracy | 0.5099 | 0.5193 | 0.5243 |
| precision (up) | 0.5053 | 0.5063 | 0.5084 |
| recall / sensitivity (up) | 0.6292 | 0.6562 | 0.6351 |
| specificity (down) | 0.3906 | 0.3824 | 0.4135 |
| F1 (up) | 0.5605 | 0.5716 | 0.5647 |
| MCC | 0.0204 | 0.0401 | 0.0498 |
| AUC | 0.5293 | 0.5453 | 0.5453 |
| AUC unmasked (every bar that moved, no deadband) | 0.5280 | 0.5411 | 0.5422 |
| Brier | 0.2498 | 0.2492 | 0.2494 |
| ECE (positive class) | 0.0174 | 0.0246 | 0.0271 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0027 | 0.0089 | 0.0115 |
| TP / FP / TN / FN | 3615 / 3539 / 2268 / 2130 | 3963 / 3865 / 2393 / 2076 | 3949 / 3819 / 2693 / 2269 |
| Gaussian readout: calls up | 0.6908 | 0.3820 | 0.4077 |
| Gaussian readout: MCC | 0.0200 | 0.0530 | 0.0441 |
| Gaussian readout: AUC | 0.5180 | 0.5361 | 0.5430 |
| Gaussian readout: Brier | 0.2498 | 0.2492 | 0.2490 |
| Gaussian readout: ECE | 0.0051 | 0.0173 | 0.0120 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 184.60 | 227.26 | 260.95 |
| RMSE ($), raw heads | 185.53 | 229.28 | 263.37 |
| RMSE ($), zero prediction | 184.65 | 227.35 | 261.14 |
| MAE ($), served | 127.37 | 158.27 | 182.86 |
| MAE ($), raw heads | 128.16 | 159.55 | 184.81 |
| MAE ($), zero prediction | 127.43 | 158.51 | 183.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0008 | 0.0015 |
| skill vs zero, raw heads | -0.0095 | -0.0170 | -0.0172 |
| EV, served | 0.0004 | 0.0010 | 0.0016 |
| EV, raw heads | -0.0082 | -0.0157 | -0.0160 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0250 | 0.0311 | 0.0426 |
| corr, Spearman, raw heads | 0.0157 | 0.0368 | 0.0467 |
| mean predicted ($), served | 1.01 | -0.78 | -0.71 |
| mean predicted ($), raw heads | 10.99 | -4.43 | -4.35 |
| mean realised ($) | 3.45 | 5.16 | 6.84 |
| share predicted up, raw heads | 0.6839 | 0.3788 | 0.4035 |
| share realised up | 0.4965 | 0.4920 | 0.4878 |
| shrink beta (served = beta x raw, fit on cal) | 0.0915 | 0.1771 | 0.1624 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 95.15 | 117.96 | 135.51 |
| CRPSS vs constant variance | 0.0097 | 0.0084 | 0.0096 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0228 | 0.0206 | 0.0174 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0195 | 0.0179 | 0.0145 |
| NLL | 6.5851 | 6.8140 | 6.9752 |
| PIT KS | 0.0577 | 0.0552 | 0.0427 |
| var / err^2 Spearman | 0.2698 | 0.2382 | 0.2165 |
| coverage of the 90% interval | 0.8886 | 0.8902 | 0.8904 |
| width of the 90% interval ($) | 544.06 | 677.23 | 786.20 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0315 | [0.0017, 0.0589] | WORKS |
| h1 | 0.0519 | [0.0128, 0.0862] | WORKS |
| h2 | 0.0450 | [0.0051, 0.0791] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.092 / h1 0.177 / h2 0.162) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7496 | 0.8810 | 0.5997 |
| abs(d h1) <= abs(d h2) | 0.7096 | 0.6501 | 0.5743 |
| full chain h0 <= h1 <= h2 | 0.5104 | 0.5496 | 0.3095 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6013 | 0.6163 | 0.6410 | 0.3896 |
| expected if the two signs were independent | 0.5455 | 0.4672 | 0.4781 | 0.2743 |

- P(up) unanimity (all three horizons call the same side): 0.8561

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0204 vs 0.0282 (-0.0078): does not beat, noise (boot z -1.32) | 0.0401 vs 0.0353 (+0.0049): beats, noise (boot z +0.69) | 0.0498 vs 0.0433 (+0.0065): beats, noise (boot z +0.60) |
| logreg_lags | direction/auc | 0.5293 vs 0.5321 (-0.0028): does not beat, noise (boot z -1.29) | 0.5453 vs 0.5466 (-0.0013): does not beat, noise (boot z -0.58) | 0.5453 vs 0.5469 (-0.0016): does not beat, noise (boot z -0.51) |
| logreg_lags | direction/brier | 0.2498 vs 0.2514 (+0.0016): beats (DM z +2.15) | 0.2492 vs 0.2513 (+0.0021): beats, noise (DM z +1.90) | 0.2494 vs 0.2520 (+0.0026): beats (DM z +2.10) |
| logreg_lags | direction/ece_pos | 0.0174 vs 0.0370 (+0.0196): beats (boot z +4.25) | 0.0246 vs 0.0428 (+0.0182): beats (boot z +2.60) | 0.0271 vs 0.0529 (+0.0258): beats (boot z +4.61) |
| logreg_lags | direction/acc | 0.5093 vs 0.5127 (-0.0035): does not beat, noise (DM z -1.20) | 0.5169 vs 0.5131 (+0.0038): beats, noise (DM z +1.06) | 0.5218 vs 0.5145 (+0.0072): beats, noise (DM z +1.16) |
| logreg_lags | direction/bal_acc | 0.5099 vs 0.5135 (-0.0036): does not beat, noise (boot z -1.25) | 0.5193 vs 0.5164 (+0.0029): beats, noise (boot z +0.88) | 0.5243 vs 0.5195 (+0.0048): beats, noise (boot z +0.91) |
| contrarian | direction/mcc | 0.0204 vs -0.0083 (+0.0287): beats, noise (boot z +1.17) | 0.0401 vs 0.0081 (+0.0321): beats, noise (boot z +1.32) | 0.0498 vs 0.0029 (+0.0469): beats (boot z +2.78) |
| contrarian | direction/auc | 0.5293 vs 0.5187 (+0.0106): beats, noise (boot z +0.74) | 0.5453 vs 0.5314 (+0.0139): beats, noise (boot z +0.99) | 0.5453 vs 0.5286 (+0.0168): beats (boot z +2.10) |
| contrarian | direction/brier | 0.2498 vs 0.2500 (+0.0002): beats, noise (DM z +0.26) | 0.2492 vs 0.2503 (+0.0011): beats, noise (DM z +1.31) | 0.2494 vs 0.2523 (+0.0029): beats (DM z +3.21) |
| contrarian | direction/ece_pos | 0.0174 vs 0.0255 (+0.0081): beats, noise (boot z +0.93) | 0.0246 vs 0.0337 (+0.0091): beats, noise (boot z +1.18) | 0.0271 vs 0.0520 (+0.0250): beats (boot z +2.29) |
| contrarian | direction/acc | 0.5093 vs 0.4951 (+0.0142): beats, noise (DM z +1.30) | 0.5169 vs 0.4996 (+0.0172): beats, noise (DM z +1.65) | 0.5218 vs 0.4976 (+0.0242): beats (DM z +3.13) |
| contrarian | direction/bal_acc | 0.5099 vs 0.4963 (+0.0136): beats, noise (boot z +1.19) | 0.5193 vs 0.5036 (+0.0157): beats, noise (boot z +1.39) | 0.5243 vs 0.5014 (+0.0229): beats (boot z +2.83) |
| class_prior | direction/mcc | 0.0204 vs 0.0000 (+0.0204): beats, noise (boot z +1.04) | 0.0401 vs 0.0000 (+0.0401): beats, noise (boot z +1.74) | 0.0498 vs 0.0000 (+0.0498): beats (boot z +2.10) |
| class_prior | direction/auc | 0.5293 vs 0.5000 (+0.0293): beats (boot z +2.33) | 0.5453 vs 0.5000 (+0.0453): beats (boot z +2.97) | 0.5453 vs 0.5000 (+0.0453): beats (boot z +2.94) |
| class_prior | direction/brier | 0.2498 vs 0.2502 (+0.0004): beats, noise (DM z +0.41) | 0.2492 vs 0.2506 (+0.0014): beats, noise (DM z +1.35) | 0.2494 vs 0.2508 (+0.0014): beats, noise (DM z +1.16) |
| class_prior | direction/ece_pos | 0.0174 vs 0.0132 (-0.0042): does not beat, noise (boot z -0.53) | 0.0246 vs 0.0260 (+0.0013): beats, noise (boot z +0.23) | 0.0271 vs 0.0302 (+0.0031): beats, noise (boot z +0.49) |
| class_prior | direction/acc | 0.5093 vs 0.4973 (+0.0119): beats, noise (DM z +0.90) | 0.5169 vs 0.4911 (+0.0258): beats, noise (DM z +1.76) | 0.5218 vs 0.4885 (+0.0333): beats (DM z +2.02) |
| class_prior | direction/bal_acc | 0.5099 vs 0.5000 (+0.0099): beats, noise (boot z +1.05) | 0.5193 vs 0.5000 (+0.0193): beats, noise (boot z +1.74) | 0.5243 vs 0.5000 (+0.0243): beats (boot z +2.10) |
| zero_delta | delta/rmse | 184.60 vs 184.65 (+0.06, +0.03%): beats, noise (DM z +1.13) | 227.26 vs 227.35 (+0.09, +0.04%): beats, noise (DM z +0.46) | 260.95 vs 261.14 (+0.19, +0.07%): beats, noise (DM z +0.81) |
| zero_delta | delta/mae | 127.37 vs 127.43 (+0.07, +0.05%): beats, noise (DM z +1.72) | 158.27 vs 158.51 (+0.24, +0.15%): beats, noise (DM z +1.65) | 182.86 vs 183.19 (+0.32, +0.18%): beats, noise (DM z +1.75) |
| mean_delta | delta/rmse | 184.60 vs 184.63 (+0.03, +0.02%): beats, noise (DM z +0.55) | 227.26 vs 227.30 (+0.04, +0.02%): beats, noise (DM z +0.17) | 260.95 vs 261.06 (+0.12, +0.04%): beats, noise (DM z +0.39) |
| mean_delta | delta/mae | 127.37 vs 127.46 (+0.09, +0.07%): beats (DM z +2.26) | 158.27 vs 158.58 (+0.31, +0.19%): beats, noise (DM z +1.80) | 182.86 vs 183.33 (+0.46, +0.25%): beats (DM z +2.03) |
| const_var | variance/crps | 95.15 vs 96.09 (+0.94, +0.97%): beats (DM z +3.00) | 117.96 vs 118.96 (+1.00, +0.84%): beats (DM z +2.41) | 135.51 vs 136.82 (+1.32, +0.96%): beats (DM z +2.65) |
| const_var | variance/nll | 6.5851 vs 6.7308 (+0.1457): beats (DM z +5.27) | 6.8140 vs 6.9427 (+0.1287): beats (DM z +4.10) | 6.9752 vs 7.0764 (+0.1012): beats (DM z +2.71) |
| const_var | variance/pit_ks | 0.0577 vs 0.0327 (-0.0249): does not beat, significantly worse (boot z -3.45) | 0.0552 vs 0.0368 (-0.0184): does not beat, noise (boot z -1.88) | 0.0427 vs 0.0354 (-0.0073): does not beat, noise (boot z -0.72) |
| const_var | variance/corr_var_err2_spearman | 0.2698 vs 0.0000 (+0.2698): beats (boot z +10.34) | 0.2382 vs 0.0000 (+0.2382): beats (boot z +8.62) | 0.2165 vs 0.0000 (+0.2165): beats (boot z +7.19) |
| rv_gauss | variance/crps | 95.15 vs 94.22 (-0.93, -0.99%): does not beat, significantly worse (DM z -4.00) | 117.96 vs 116.83 (-1.13, -0.97%): does not beat, significantly worse (DM z -2.87) | 135.51 vs 134.84 (-0.67, -0.50%): does not beat, noise (DM z -1.45) |
| rv_gauss | variance/nll | 6.5851 vs 6.6368 (+0.0517): beats (DM z +2.49) | 6.8140 vs 6.8753 (+0.0612): beats (DM z +2.00) | 6.9752 vs 7.0498 (+0.0746): beats (DM z +1.98) |
| rv_gauss | variance/pit_ks | 0.0577 vs 0.0256 (-0.0321): does not beat, significantly worse (boot z -4.41) | 0.0552 vs 0.0301 (-0.0251): does not beat, significantly worse (boot z -2.49) | 0.0427 vs 0.0321 (-0.0106): does not beat, noise (boot z -1.00) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2698 vs 0.2685 (+0.0014): beats, noise (boot z +0.12) | 0.2382 vs 0.2674 (-0.0292): does not beat, noise (boot z -1.78) | 0.2165 vs 0.2566 (-0.0401): does not beat, significantly worse (boot z -2.28) |
| har | variance/crps | 95.15 vs 93.90 (-1.25, -1.33%): does not beat, significantly worse (DM z -5.82) | 117.96 vs 116.50 (-1.46, -1.25%): does not beat, significantly worse (DM z -3.95) | 135.51 vs 134.44 (-1.07, -0.80%): does not beat, significantly worse (DM z -2.39) |
| har | variance/nll | 6.5851 vs 6.6183 (+0.0332): beats, noise (DM z +1.65) | 6.8140 vs 6.8560 (+0.0419): beats, noise (DM z +1.44) | 6.9752 vs 7.0205 (+0.0454): beats, noise (DM z +1.44) |
| har | variance/pit_ks | 0.0577 vs 0.0241 (-0.0336): does not beat, significantly worse (boot z -4.92) | 0.0552 vs 0.0284 (-0.0268): does not beat, significantly worse (boot z -2.77) | 0.0427 vs 0.0297 (-0.0130): does not beat, noise (boot z -1.25) |
| har | variance/corr_var_err2_spearman | 0.2698 vs 0.2894 (-0.0196): does not beat, noise (boot z -1.85) | 0.2382 vs 0.2811 (-0.0429): does not beat, significantly worse (boot z -2.76) | 0.2165 vs 0.2626 (-0.0461): does not beat, significantly worse (boot z -2.53) |

## Backtest (costs included)

- n_trades: 532
- total_return: -0.0104
- sharpe_net: -0.5571
- sharpe_gross: -0.5571
- sortino: -0.7568
- max_drawdown: 0.0825
- hit_rate: 0.5695
- hit_rate_gross: 0.5695
- profit_factor: 0.9847
- avg_hold_bars: 11.9267
- exposure: 0.4273
- turnover: 1038.1311
- fees_paid: 0.0000
- traded_notional: 10382378.4707
- breakeven_cost_bps: -0.2013
- gross_edge_per_trade_bps: -0.1388
- costs_paid: 0.0000
- gross_pnl: -104.4838
- net_pnl: -104.4838

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 42.2004, indicator 213.0142 (clip 20).
Clipped steps over the run: main 3.0000, indicator 19.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 31.6450 / 68.0648 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3009.0000 / 3311.0000 / 3542.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 6.5020 / 13.8004 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 2981.0000 / 3327.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 9.5778 / 47.2998 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2943.0000 / 3361.0000 / 3538.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 14.0486 / 9.0583 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3607.0000 / 4005.0000 / 4275.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 13.6670 / 40.9843 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 2977.0000 / 3320.0000 / 3567.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 42.2004 / 213.0142 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3039.0000 / 3338.0000 / 3528.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 24.6026 / 58.3776 | 1.0000 / 4.0000 | 2.3% / 9.3% | 0.0000 | 3077.0000 / 3459.0000 / 3652.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 19.9044 / 120.9789 | 0.0000 / 7.0000 | 0.0% / 16.3% | 0.0000 | 3014.0000 / 3357.0000 / 3581.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v1.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 1.6701 | > 1.5720 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | gap_growth | soft | 1.8678 | > 1.5720 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |
| 8 | val_far_below_baseline | soft | 0.5400 | > 0.5266 | the validation direction loss is FAR worse than the base-rate predictor after epoch 1 (healthy stored runs sit about +0.19 nats above it, median; the threshold is in the thresholds file) | val_dir_loss_h* against the base-rate BCE; the direction head; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.964 (corr skip/tower=0.495), h1=0.930 (corr skip/tower=0.362), h2=0.894 (corr skip/tower=0.560).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-28T02:18:00 .. 2026-03-10T09:48:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.369, long_above 0.5439, short_below 0.4768, median 0.5065. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -1.04% | -0.56 | +8.25% | 532 |
| buy and hold | +7.70% | +4.57 | +11.31% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -10.02% .. +11.11%) | +0.19% | +0.15 | | |

The random null enters at the strategy's rate (0.0626 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 45% of its seeds on net return, 47% on net Sharpe and 45% on gross return.
