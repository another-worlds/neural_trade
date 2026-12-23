# Evaluation report - dev split - run `20261223T091947Z-b9bd468e-dirty-b3576e0c-default_X20__f-5__s3-44ab47`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9989 | 11117 | 11613 |
| n_eff of the scored moves (n scored // bars ahead) | 998 | 741 | 580 |
| true up-rate | 0.4605 | 0.4435 | 0.4281 |
| calls up (predicted up-rate) | 0.0675 | 0.0389 | 0.0133 |
| accuracy | 0.5507 | 0.5610 | 0.5726 |
| balanced accuracy | 0.5166 | 0.5090 | 0.5028 |
| precision (up) | 0.5831 | 0.5579 | 0.5290 |
| recall / sensitivity (up) | 0.0854 | 0.0489 | 0.0165 |
| specificity (down) | 0.9479 | 0.9691 | 0.9890 |
| F1 (up) | 0.1490 | 0.0899 | 0.0320 |
| MCC | 0.0662 | 0.0463 | 0.0237 |
| AUC | 0.5469 | 0.5453 | 0.5419 |
| AUC unmasked (every bar that moved, no deadband) | 0.5385 | 0.5370 | 0.5371 |
| Brier | 0.2470 | 0.2459 | 0.2443 |
| ECE (positive class) | 0.0118 | 0.0192 | 0.0198 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0395 | 0.0565 | 0.0719 |
| TP / FP / TN / FN | 393 / 281 / 5108 / 4207 | 241 / 191 / 5996 / 4689 | 82 / 73 / 6568 / 4890 |
| Gaussian readout: calls up | 0.3373 | 0.3160 | 0.3743 |
| Gaussian readout: MCC | 0.0979 | 0.0818 | 0.0694 |
| Gaussian readout: AUC | 0.5585 | 0.5490 | 0.5357 |
| Gaussian readout: Brier | 0.2467 | 0.2469 | 0.2477 |
| Gaussian readout: ECE | 0.0289 | 0.0402 | 0.0618 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 141.81 | 176.35 | 205.41 |
| RMSE ($), raw heads | 144.06 | 180.82 | 212.34 |
| RMSE ($), zero prediction | 141.76 | 176.29 | 205.47 |
| MAE ($), served | 97.31 | 122.73 | 144.40 |
| MAE ($), raw heads | 98.25 | 124.37 | 147.55 |
| MAE ($), zero prediction | 97.97 | 123.60 | 145.27 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0006 | -0.0007 | 0.0005 |
| skill vs zero, raw heads | -0.0327 | -0.0521 | -0.0680 |
| EV, served | -0.0012 | -0.0017 | -0.0007 |
| EV, raw heads | -0.0294 | -0.0473 | -0.0655 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0391 | 0.0289 | 0.0330 |
| corr, Spearman, raw heads | 0.0882 | 0.0755 | 0.0704 |
| mean predicted ($), served | -5.39 | -6.16 | -5.28 |
| mean predicted ($), raw heads | -12.72 | -19.18 | -20.43 |
| mean realised ($) | -3.78 | -5.68 | -7.57 |
| share predicted up, raw heads | 0.3372 | 0.3125 | 0.3768 |
| share realised up | 0.4625 | 0.4475 | 0.4351 |
| shrink beta (served = beta x raw, fit on cal) | 0.4237 | 0.3210 | 0.2584 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 71.73 | 89.63 | 105.53 |
| CRPSS vs constant variance | 0.0546 | 0.0514 | 0.0468 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0572 | 0.0504 | 0.0463 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0523 | 0.0446 | 0.0401 |
| NLL | 6.2691 | 6.4839 | 6.6447 |
| PIT KS | 0.0523 | 0.0480 | 0.0659 |
| var / err^2 Spearman | 0.2919 | 0.2959 | 0.2745 |
| coverage of the 90% interval | 0.8940 | 0.8903 | 0.8850 |
| width of the 90% interval ($) | 430.73 | 534.66 | 623.79 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0297 | [-0.0209, 0.0696] | NOISE |
| h1 | 0.0479 | [-0.0036, 0.1066] | NOISE |
| h2 | 0.0528 | [-0.0087, 0.1096] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.424 / h1 0.321 / h2 0.258) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.7381 | 0.5142 | 0.6272 |
| abs(d h1) <= abs(d h2) | 0.7037 | 0.5587 | 0.6009 |
| full chain h0 <= h1 <= h2 | 0.4887 | 0.2310 | 0.3513 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7092 | 0.7163 | 0.6344 | 0.5746 |
| expected if the two signs were independent | 0.6440 | 0.6748 | 0.6204 | 0.5360 |

- P(up) unanimity (all three horizons call the same side): 0.9496

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0662 vs 0.0352 (+0.0309): beats, noise (boot z +1.74) | 0.0463 vs 0.0498 (-0.0035): does not beat, noise (boot z -0.26) | 0.0237 vs 0.0130 (+0.0108): beats, noise (boot z +0.59) |
| logreg_lags | direction/auc | 0.5469 vs 0.5432 (+0.0037): beats, noise (boot z +0.34) | 0.5453 vs 0.5436 (+0.0017): beats, noise (boot z +0.21) | 0.5419 vs 0.5493 (-0.0073): does not beat, noise (boot z -0.59) |
| logreg_lags | direction/brier | 0.2470 vs 0.2476 (+0.0006): beats, noise (DM z +1.10) | 0.2459 vs 0.2461 (+0.0002): beats, noise (DM z +0.51) | 0.2443 vs 0.2439 (-0.0003): does not beat, noise (DM z -0.66) |
| logreg_lags | direction/ece_pos | 0.0118 vs 0.0129 (+0.0011): beats, noise (boot z +0.17) | 0.0192 vs 0.0211 (+0.0018): beats, noise (boot z +0.57) | 0.0198 vs 0.0161 (-0.0037): does not beat, noise (boot z -0.93) |
| logreg_lags | direction/acc | 0.5507 vs 0.5416 (+0.0091): beats, noise (DM z +1.74) | 0.5610 vs 0.5617 (-0.0006): does not beat, noise (DM z -0.23) | 0.5726 vs 0.5718 (+0.0009): beats, noise (DM z +0.41) |
| logreg_lags | direction/bal_acc | 0.5166 vs 0.5113 (+0.0053): beats, noise (boot z +1.01) | 0.5090 vs 0.5110 (-0.0020): does not beat, noise (boot z -0.70) | 0.5028 vs 0.5012 (+0.0015): beats, noise (boot z +0.65) |
| contrarian | direction/mcc | 0.0662 vs 0.0298 (+0.0363): beats, noise (boot z +1.24) | 0.0463 vs 0.0515 (-0.0052): does not beat, noise (boot z -0.26) | 0.0237 vs -0.0128 (+0.0365): beats, noise (boot z +1.48) |
| contrarian | direction/auc | 0.5469 vs 0.5462 (+0.0007): beats, noise (boot z +0.04) | 0.5453 vs 0.5461 (-0.0008): does not beat, noise (boot z -0.06) | 0.5419 vs 0.5530 (-0.0111): does not beat, noise (boot z -0.63) |
| contrarian | direction/brier | 0.2470 vs 0.2480 (+0.0010): beats, noise (DM z +1.51) | 0.2459 vs 0.2462 (+0.0003): beats, noise (DM z +0.48) | 0.2443 vs 0.2441 (-0.0002): does not beat, noise (DM z -0.26) |
| contrarian | direction/ece_pos | 0.0118 vs 0.0124 (+0.0006): beats, noise (boot z +0.09) | 0.0192 vs 0.0230 (+0.0038): beats, noise (boot z +1.00) | 0.0198 vs 0.0160 (-0.0038): does not beat, noise (boot z -0.86) |
| contrarian | direction/acc | 0.5507 vs 0.5415 (+0.0092): beats, noise (DM z +1.39) | 0.5610 vs 0.5619 (-0.0009): does not beat, noise (DM z -0.24) | 0.5726 vs 0.5694 (+0.0033): beats, noise (DM z +1.20) |
| contrarian | direction/bal_acc | 0.5166 vs 0.5026 (+0.0140): beats (boot z +2.04) | 0.5090 vs 0.5092 (-0.0001): does not beat, noise (boot z -0.04) | 0.5028 vs 0.4988 (+0.0040): beats, noise (boot z +1.33) |
| class_prior | direction/mcc | 0.0662 vs 0.0000 (+0.0662): beats (boot z +2.65) | 0.0463 vs 0.0000 (+0.0463): beats, noise (boot z +1.65) | 0.0237 vs 0.0000 (+0.0237): beats, noise (boot z +0.79) |
| class_prior | direction/auc | 0.5469 vs 0.5000 (+0.0469): beats (boot z +2.96) | 0.5453 vs 0.5000 (+0.0453): beats (boot z +2.41) | 0.5419 vs 0.5000 (+0.0419): beats (boot z +2.06) |
| class_prior | direction/brier | 0.2470 vs 0.2486 (+0.0015): beats (DM z +2.29) | 0.2459 vs 0.2470 (+0.0011): beats, noise (DM z +1.61) | 0.2443 vs 0.2451 (+0.0008): beats, noise (DM z +1.16) |
| class_prior | direction/ece_pos | 0.0118 vs 0.0106 (-0.0012): does not beat, noise (boot z -0.18) | 0.0192 vs 0.0155 (-0.0038): does not beat, noise (boot z -0.86) | 0.0198 vs 0.0165 (-0.0033): does not beat, noise (boot z -0.86) |
| class_prior | direction/acc | 0.5507 vs 0.5395 (+0.0112): beats, noise (DM z +1.67) | 0.5610 vs 0.5565 (+0.0045): beats, noise (DM z +0.83) | 0.5726 vs 0.5719 (+0.0008): beats, noise (DM z +0.23) |
| class_prior | direction/bal_acc | 0.5166 vs 0.5000 (+0.0166): beats (boot z +2.45) | 0.5090 vs 0.5000 (+0.0090): beats, noise (boot z +1.55) | 0.5028 vs 0.5000 (+0.0028): beats, noise (boot z +0.75) |
| zero_delta | delta/rmse | 141.81 vs 141.76 (-0.04, -0.03%): does not beat, noise (DM z -0.09) | 176.35 vs 176.29 (-0.06, -0.04%): does not beat, noise (DM z -0.10) | 205.41 vs 205.47 (+0.05, +0.03%): beats, noise (DM z +0.07) |
| zero_delta | delta/mae | 97.31 vs 97.97 (+0.66, +0.67%): beats (DM z +2.41) | 122.73 vs 123.60 (+0.87, +0.70%): beats (DM z +2.40) | 144.40 vs 145.27 (+0.87, +0.60%): beats, noise (DM z +1.93) |
| mean_delta | delta/rmse | 141.81 vs 141.73 (-0.08, -0.05%): does not beat, noise (DM z -0.16) | 176.35 vs 176.23 (-0.12, -0.07%): does not beat, noise (DM z -0.21) | 205.41 vs 205.37 (-0.04, -0.02%): does not beat, noise (DM z -0.05) |
| mean_delta | delta/mae | 97.31 vs 97.86 (+0.55, +0.56%): beats (DM z +2.10) | 122.73 vs 123.37 (+0.64, +0.52%): beats, noise (DM z +1.87) | 144.40 vs 144.88 (+0.48, +0.33%): beats, noise (DM z +1.13) |
| const_var | variance/crps | 71.73 vs 75.87 (+4.14, +5.46%): beats (DM z +13.59) | 89.63 vs 94.49 (+4.86, +5.14%): beats (DM z +11.59) | 105.53 vs 110.71 (+5.18, +4.68%): beats (DM z +10.03) |
| const_var | variance/nll | 6.2691 vs 6.4023 (+0.1332): beats (DM z +9.23) | 6.4839 vs 6.6156 (+0.1316): beats (DM z +8.43) | 6.6447 vs 6.7676 (+0.1229): beats (DM z +8.04) |
| const_var | variance/pit_ks | 0.0523 vs 0.1064 (+0.0541): beats (boot z +9.65) | 0.0480 vs 0.1010 (+0.0530): beats (boot z +9.92) | 0.0659 vs 0.1004 (+0.0346): beats (boot z +3.94) |
| const_var | variance/corr_var_err2_spearman | 0.2919 vs 0.0000 (+0.2919): beats (boot z +12.07) | 0.2959 vs 0.0000 (+0.2959): beats (boot z +11.35) | 0.2745 vs 0.0000 (+0.2745): beats (boot z +9.48) |
| rv_gauss | variance/crps | 71.73 vs 71.90 (+0.17, +0.23%): beats, noise (DM z +0.66) | 89.63 vs 90.27 (+0.64, +0.71%): beats, noise (DM z +1.86) | 105.53 vs 106.27 (+0.73, +0.69%): beats, noise (DM z +1.67) |
| rv_gauss | variance/nll | 6.2691 vs 6.3393 (+0.0702): beats (DM z +2.70) | 6.4839 vs 6.5662 (+0.0822): beats (DM z +3.20) | 6.6447 vs 6.7366 (+0.0919): beats (DM z +3.28) |
| rv_gauss | variance/pit_ks | 0.0523 vs 0.0389 (-0.0134): does not beat, noise (boot z -1.52) | 0.0480 vs 0.0544 (+0.0063): beats, noise (boot z +0.76) | 0.0659 vs 0.0668 (+0.0009): beats, noise (boot z +0.19) |
| rv_gauss | variance/corr_var_err2_spearman | 0.2919 vs 0.2777 (+0.0142): beats, noise (boot z +1.50) | 0.2959 vs 0.2682 (+0.0277): beats (boot z +2.60) | 0.2745 vs 0.2531 (+0.0214): beats, noise (boot z +1.91) |
| har | variance/crps | 71.73 vs 71.53 (-0.20, -0.28%): does not beat, noise (DM z -0.86) | 89.63 vs 89.73 (+0.10, +0.11%): beats, noise (DM z +0.33) | 105.53 vs 105.58 (+0.05, +0.04%): beats, noise (DM z +0.12) |
| har | variance/nll | 6.2691 vs 6.2901 (+0.0210): beats, noise (DM z +1.29) | 6.4839 vs 6.5127 (+0.0288): beats, noise (DM z +1.83) | 6.6447 vs 6.6784 (+0.0337): beats, noise (DM z +1.90) |
| har | variance/pit_ks | 0.0523 vs 0.0401 (-0.0122): does not beat, noise (boot z -1.17) | 0.0480 vs 0.0540 (+0.0060): beats, noise (boot z +0.61) | 0.0659 vs 0.0669 (+0.0010): beats, noise (boot z +0.19) |
| har | variance/corr_var_err2_spearman | 0.2919 vs 0.2957 (-0.0038): does not beat, noise (boot z -0.42) | 0.2959 vs 0.2870 (+0.0089): beats, noise (boot z +0.82) | 0.2745 vs 0.2738 (+0.0007): beats, noise (boot z +0.06) |

## Backtest (costs included)

- n_trades: 252
- total_return: 0.1080
- sharpe_net: 16.6719
- sharpe_gross: 16.6719
- sortino: 24.7989
- max_drawdown: 0.0171
- hit_rate: 0.5833
- hit_rate_gross: 0.5833
- profit_factor: 1.5300
- avg_hold_bars: 12.9603
- exposure: 0.2199
- turnover: 528.0719
- fees_paid: 0.0000
- traded_notional: 5281116.2799
- breakeven_cost_bps: 4.0892
- gross_edge_per_trade_bps: 4.0997
- costs_paid: 0.0000
- gross_pnl: 1079.7850
- net_pnl: 1079.7850

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 22.8167, indicator 192.4770 (clip 20).
Clipped steps over the run: main 4.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 12.4643 / 6.7763 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3424.0000 / 3716.0000 / 3874.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 19.7286 / 74.8731 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3425.0000 / 3697.0000 / 3907.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 6.1205 / 11.1543 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3387.0000 / 3707.0000 / 3919.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.0298 / 2.9246 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 4124.0000 / 4493.0000 / 4677.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 16.7685 / 17.0033 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3477.0000 / 3698.0000 / 3923.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 20.5827 / 31.5325 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3427.0000 / 3743.0000 / 3902.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 16.9097 / 47.2711 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3526.0000 / 3865.0000 / 4065.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 18.4057 / 23.5206 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3436.0000 / 3790.0000 / 3943.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 22.8167 / 192.4770 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3415.0000 / 3736.0000 / 3932.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 2 | p_up_collapsed | soft | 0.0082 | < 0.0200 | P(up) collapsed to one side: the direction head predicts a constant class | val_pred_up_rate_h*, val_mean_dir_prob_h*; the direction head and its skip; the temperature fit |
| 3 | p_up_collapsed | soft | 0.0133 | < 0.0200 | P(up) collapsed to one side: the direction head predicts a constant class | val_pred_up_rate_h*, val_mean_dir_prob_h*; the direction head and its skip; the temperature fit |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.560 (corr skip/tower=-0.012), h1=0.784 (corr skip/tower=0.105), h2=0.543 (corr skip/tower=0.129).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -5 (TimeSeriesSplit fold 6, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-06-11T05:28:00 .. 2026-06-21T12:58:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.7677, long_above 0.4824, short_below 0.4171, median 0.4521. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +10.80% | +16.67 | +1.71% | 252 |
| buy and hold | -6.39% | -5.83 | +10.66% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.95% .. +5.04%) | +0.08% | +0.17 | | |

The random null enters at the strategy's rate (0.0218 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 100% of its seeds on net return, 100% on net Sharpe and 100% on gross return.
