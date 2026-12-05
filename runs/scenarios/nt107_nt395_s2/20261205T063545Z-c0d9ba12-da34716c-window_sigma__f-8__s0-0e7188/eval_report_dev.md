# Evaluation report - dev split - run `20261205T063545Z-c0d9ba12-da34716c-window_sigma__f-8__s0-0e7188`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 11045 | 11686 | 12265 |
| n_eff of the scored moves (n scored // bars ahead) | 1104 | 779 | 613 |
| true up-rate | 0.4994 | 0.5041 | 0.5022 |
| calls up (predicted up-rate) | 0.5534 | 0.5633 | 0.6298 |
| accuracy | 0.5243 | 0.5256 | 0.5215 |
| balanced accuracy | 0.5244 | 0.5251 | 0.5209 |
| precision (up) | 0.5214 | 0.5264 | 0.5188 |
| recall / sensitivity (up) | 0.5778 | 0.5882 | 0.6506 |
| specificity (down) | 0.4710 | 0.4619 | 0.3913 |
| F1 (up) | 0.5482 | 0.5556 | 0.5773 |
| MCC | 0.0490 | 0.0505 | 0.0433 |
| AUC | 0.5360 | 0.5435 | 0.5383 |
| AUC unmasked (every bar that moved, no deadband) | 0.5348 | 0.5330 | 0.5318 |
| Brier | 0.2489 | 0.2483 | 0.2487 |
| ECE (positive class) | 0.0057 | 0.0032 | 0.0077 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0006 | 0.0041 | 0.0022 |
| TP / FP / TN / FN | 3187 / 2925 / 2604 / 2329 | 3465 / 3118 / 2677 / 2426 | 4007 / 3717 / 2389 / 2152 |
| Gaussian readout: calls up | 0.6779 | 0.6511 | 0.6192 |
| Gaussian readout: MCC | 0.0678 | 0.0432 | 0.0496 |
| Gaussian readout: AUC | 0.5321 | 0.5268 | 0.5325 |
| Gaussian readout: Brier | 0.2494 | 0.2495 | 0.2494 |
| Gaussian readout: ECE | 0.0192 | 0.0117 | 0.0137 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 155.17 | 188.79 | 216.46 |
| RMSE ($), raw heads | 155.22 | 189.33 | 217.14 |
| RMSE ($), zero prediction | 155.33 | 188.86 | 216.76 |
| MAE ($), served | 108.56 | 132.26 | 152.84 |
| MAE ($), raw heads | 108.51 | 132.50 | 153.08 |
| MAE ($), zero prediction | 108.76 | 132.39 | 153.19 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0021 | 0.0008 | 0.0028 |
| skill vs zero, raw heads | 0.0014 | -0.0049 | -0.0035 |
| EV, served | 0.0025 | 0.0010 | 0.0030 |
| EV, raw heads | 0.0027 | -0.0031 | -0.0007 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0547 | 0.0323 | 0.0658 |
| corr, Spearman, raw heads | 0.0551 | 0.0378 | 0.0596 |
| mean predicted ($), served | 2.13 | 1.92 | 2.11 |
| mean predicted ($), raw heads | 4.80 | 6.76 | 9.66 |
| mean realised ($) | -0.90 | -1.38 | -1.86 |
| share predicted up, raw heads | 0.6651 | 0.6482 | 0.6144 |
| share realised up | 0.4995 | 0.5038 | 0.5057 |
| shrink beta (served = beta x raw, fit on cal) | 0.4441 | 0.2844 | 0.2180 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 79.38 | 97.35 | 111.58 |
| CRPSS vs constant variance | 0.0242 | 0.0171 | 0.0198 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0291 | 0.0260 | 0.0251 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0246 | 0.0212 | 0.0205 |
| NLL | 6.3916 | 6.6013 | 6.7437 |
| PIT KS | 0.0365 | 0.0444 | 0.0364 |
| var / err^2 Spearman | 0.3095 | 0.2839 | 0.2863 |
| coverage of the 90% interval | 0.9024 | 0.9036 | 0.9065 |
| width of the 90% interval ($) | 474.09 | 588.21 | 687.81 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0380 | [0.0044, 0.0681] | WORKS |
| h1 | 0.0617 | [0.0233, 0.0982] | WORKS |
| h2 | 0.0506 | [0.0127, 0.0876] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.444 / h1 0.284 / h2 0.218) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8348 | 0.6078 | 0.5985 |
| abs(d h1) <= abs(d h2) | 0.8042 | 0.6639 | 0.5849 |
| full chain h0 <= h1 <= h2 | 0.6598 | 0.3345 | 0.3171 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7828 | 0.7688 | 0.8127 | 0.6552 |
| expected if the two signs were independent | 0.5140 | 0.5160 | 0.5278 | 0.3874 |

- P(up) unanimity (all three horizons call the same side): 0.8704

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0490 vs 0.0272 (+0.0218): beats, noise (boot z +1.70) | 0.0505 vs 0.0519 (-0.0014): does not beat, noise (boot z -0.12) | 0.0433 vs 0.0380 (+0.0053): beats, noise (boot z +0.47) |
| logreg_lags | direction/auc | 0.5360 vs 0.5190 (+0.0169): beats (boot z +2.86) | 0.5435 vs 0.5338 (+0.0096): beats, noise (boot z +1.72) | 0.5383 vs 0.5302 (+0.0081): beats, noise (boot z +1.36) |
| logreg_lags | direction/brier | 0.2489 vs 0.2503 (+0.0014): beats (DM z +2.66) | 0.2483 vs 0.2496 (+0.0013): beats, noise (DM z +1.94) | 0.2487 vs 0.2501 (+0.0014): beats, noise (DM z +1.49) |
| logreg_lags | direction/ece_pos | 0.0057 vs 0.0205 (+0.0148): beats, noise (boot z +1.59) | 0.0032 vs 0.0132 (+0.0099): beats, noise (boot z +1.68) | 0.0077 vs 0.0240 (+0.0163): beats, noise (boot z +1.82) |
| logreg_lags | direction/acc | 0.5243 vs 0.5135 (+0.0108): beats, noise (DM z +1.79) | 0.5256 vs 0.5263 (-0.0007): does not beat, noise (DM z -0.13) | 0.5215 vs 0.5190 (+0.0024): beats, noise (DM z +0.44) |
| logreg_lags | direction/bal_acc | 0.5244 vs 0.5136 (+0.0108): beats, noise (boot z +1.69) | 0.5251 vs 0.5257 (-0.0007): does not beat, noise (boot z -0.12) | 0.5209 vs 0.5186 (+0.0024): beats, noise (boot z +0.43) |
| contrarian | direction/mcc | 0.0490 vs 0.0360 (+0.0130): beats, noise (boot z +0.59) | 0.0505 vs 0.0239 (+0.0267): beats, noise (boot z +1.23) | 0.0433 vs 0.0288 (+0.0145): beats, noise (boot z +0.84) |
| contrarian | direction/auc | 0.5360 vs 0.5233 (+0.0127): beats, noise (boot z +1.02) | 0.5435 vs 0.5236 (+0.0199): beats, noise (boot z +1.65) | 0.5383 vs 0.5263 (+0.0121): beats, noise (boot z +1.38) |
| contrarian | direction/brier | 0.2489 vs 0.2495 (+0.0006): beats, noise (DM z +1.11) | 0.2483 vs 0.2493 (+0.0010): beats, noise (DM z +1.44) | 0.2487 vs 0.2496 (+0.0009): beats, noise (DM z +1.44) |
| contrarian | direction/ece_pos | 0.0057 vs 0.0036 (-0.0021): does not beat, noise (boot z -0.32) | 0.0032 vs 0.0103 (+0.0070): beats, noise (boot z +1.00) | 0.0077 vs 0.0181 (+0.0104): beats, noise (boot z +1.15) |
| contrarian | direction/acc | 0.5243 vs 0.5180 (+0.0063): beats, noise (DM z +0.59) | 0.5256 vs 0.5122 (+0.0133): beats, noise (DM z +1.26) | 0.5215 vs 0.5146 (+0.0069): beats, noise (DM z +0.74) |
| contrarian | direction/bal_acc | 0.5244 vs 0.5180 (+0.0064): beats, noise (boot z +0.58) | 0.5251 vs 0.5119 (+0.0132): beats, noise (boot z +1.23) | 0.5209 vs 0.5144 (+0.0065): beats, noise (boot z +0.77) |
| class_prior | direction/mcc | 0.0490 vs 0.0000 (+0.0490): beats (boot z +2.30) | 0.0505 vs 0.0000 (+0.0505): beats (boot z +2.09) | 0.0433 vs 0.0000 (+0.0433): beats, noise (boot z +1.75) |
| class_prior | direction/auc | 0.5360 vs 0.5000 (+0.0360): beats (boot z +2.96) | 0.5435 vs 0.5000 (+0.0435): beats (boot z +2.92) | 0.5383 vs 0.5000 (+0.0383): beats (boot z +2.38) |
| class_prior | direction/brier | 0.2489 vs 0.2500 (+0.0011): beats, noise (DM z +1.76) | 0.2483 vs 0.2500 (+0.0016): beats, noise (DM z +1.95) | 0.2487 vs 0.2500 (+0.0013): beats, noise (DM z +1.71) |
| class_prior | direction/ece_pos | 0.0057 vs 0.0015 (-0.0043): does not beat, noise (boot z -0.75) | 0.0032 vs 0.0014 (-0.0018): does not beat, noise (boot z -0.28) | 0.0077 vs 0.0022 (-0.0054): does not beat, noise (boot z -0.85) |
| class_prior | direction/acc | 0.5243 vs 0.4994 (+0.0249): beats, noise (DM z +1.69) | 0.5256 vs 0.5041 (+0.0215): beats, noise (DM z +1.28) | 0.5215 vs 0.5022 (+0.0193): beats, noise (DM z +1.18) |
| class_prior | direction/bal_acc | 0.5244 vs 0.5000 (+0.0244): beats (boot z +2.30) | 0.5251 vs 0.5000 (+0.0251): beats (boot z +2.08) | 0.5209 vs 0.5000 (+0.0209): beats, noise (boot z +1.74) |
| zero_delta | delta/rmse | 155.17 vs 155.33 (+0.16, +0.11%): beats, noise (DM z +1.13) | 188.79 vs 188.86 (+0.07, +0.04%): beats, noise (DM z +0.47) | 216.46 vs 216.76 (+0.30, +0.14%): beats, noise (DM z +1.44) |
| zero_delta | delta/mae | 108.56 vs 108.76 (+0.20, +0.19%): beats (DM z +2.07) | 132.26 vs 132.39 (+0.13, +0.10%): beats, noise (DM z +1.09) | 152.84 vs 153.19 (+0.35, +0.23%): beats (DM z +2.10) |
| mean_delta | delta/rmse | 155.17 vs 155.33 (+0.16, +0.11%): beats, noise (DM z +1.13) | 188.79 vs 188.86 (+0.07, +0.04%): beats, noise (DM z +0.47) | 216.46 vs 216.76 (+0.30, +0.14%): beats, noise (DM z +1.45) |
| mean_delta | delta/mae | 108.56 vs 108.76 (+0.20, +0.19%): beats (DM z +2.08) | 132.26 vs 132.39 (+0.13, +0.10%): beats, noise (DM z +1.09) | 152.84 vs 153.19 (+0.35, +0.23%): beats (DM z +2.10) |
| const_var | variance/crps | 79.38 vs 81.35 (+1.97, +2.42%): beats (DM z +6.46) | 97.35 vs 99.04 (+1.69, +1.71%): beats (DM z +3.67) | 111.58 vs 113.83 (+2.25, +1.98%): beats (DM z +3.85) |
| const_var | variance/nll | 6.3916 vs 6.4797 (+0.0881): beats (DM z +3.81) | 6.6013 vs 6.6737 (+0.0724): beats (DM z +2.44) | 6.7437 vs 6.8097 (+0.0660): beats, noise (DM z +1.80) |
| const_var | variance/pit_ks | 0.0365 vs 0.0395 (+0.0029): beats, noise (boot z +0.43) | 0.0444 vs 0.0423 (-0.0021): does not beat, noise (boot z -0.29) | 0.0364 vs 0.0396 (+0.0032): beats, noise (boot z +0.40) |
| const_var | variance/corr_var_err2_spearman | 0.3095 vs 0.0000 (+0.3095): beats (boot z +11.51) | 0.2839 vs 0.0000 (+0.2839): beats (boot z +9.93) | 0.2863 vs 0.0000 (+0.2863): beats (boot z +9.71) |
| rv_gauss | variance/crps | 79.38 vs 79.35 (-0.03, -0.04%): does not beat, noise (DM z -0.28) | 97.35 vs 96.94 (-0.41, -0.42%): does not beat, significantly worse (DM z -2.31) | 111.58 vs 111.50 (-0.08, -0.07%): does not beat, noise (DM z -0.43) |
| rv_gauss | variance/nll | 6.3916 vs 6.4555 (+0.0639): beats (DM z +3.93) | 6.6013 vs 6.6668 (+0.0655): beats (DM z +3.16) | 6.7437 vs 6.8028 (+0.0591): beats (DM z +3.16) |
| rv_gauss | variance/pit_ks | 0.0365 vs 0.0231 (-0.0135): does not beat, noise (boot z -1.85) | 0.0444 vs 0.0246 (-0.0198): does not beat, significantly worse (boot z -2.29) | 0.0364 vs 0.0249 (-0.0115): does not beat, noise (boot z -1.10) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3095 vs 0.3149 (-0.0054): does not beat, significantly worse (boot z -2.27) | 0.2839 vs 0.2873 (-0.0034): does not beat, noise (boot z -1.83) | 0.2863 vs 0.2917 (-0.0054): does not beat, significantly worse (boot z -2.50) |
| har | variance/crps | 79.38 vs 78.99 (-0.39, -0.50%): does not beat, significantly worse (DM z -3.29) | 97.35 vs 96.47 (-0.88, -0.92%): does not beat, significantly worse (DM z -4.49) | 111.58 vs 110.97 (-0.61, -0.55%): does not beat, significantly worse (DM z -2.60) |
| har | variance/nll | 6.3916 vs 6.4020 (+0.0104): beats, noise (DM z +0.80) | 6.6013 vs 6.6089 (+0.0076): beats, noise (DM z +0.51) | 6.7437 vs 6.7439 (+0.0003): beats, noise (DM z +0.02) |
| har | variance/pit_ks | 0.0365 vs 0.0172 (-0.0194): does not beat, significantly worse (boot z -3.24) | 0.0444 vs 0.0158 (-0.0286): does not beat, significantly worse (boot z -4.09) | 0.0364 vs 0.0166 (-0.0197): does not beat, significantly worse (boot z -2.31) |
| har | variance/corr_var_err2_spearman | 0.3095 vs 0.3264 (-0.0169): does not beat, significantly worse (boot z -2.43) | 0.2839 vs 0.2969 (-0.0129): does not beat, noise (boot z -1.62) | 0.2863 vs 0.2963 (-0.0100): does not beat, noise (boot z -1.07) |

## Backtest (costs included)

- n_trades: 432
- total_return: 0.0528
- sharpe_net: 5.4862
- sharpe_gross: 5.4862
- sortino: 7.6314
- max_drawdown: 0.0496
- hit_rate: 0.5718
- hit_rate_gross: 0.5718
- profit_factor: 1.1328
- avg_hold_bars: 13.1343
- exposure: 0.3821
- turnover: 869.6410
- fees_paid: 0.0000
- traded_notional: 8695901.3573
- breakeven_cost_bps: 1.2136
- gross_edge_per_trade_bps: 1.2269
- costs_paid: 0.0000
- gross_pnl: 527.6747
- net_pnl: 527.6747

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 27.3815, indicator 79.8126 (clip 20).
Clipped steps over the run: main 4.0000, indicator 7.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 27.3815 / 3.0635 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 2953.0000 / 3386.0000 / 3603.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 2.4541 / 4.2854 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3045.0000 / 3397.0000 / 3557.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.5883 / 32.2527 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 2989.0000 / 3354.0000 / 3515.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.1751 / 34.9483 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3588.0000 / 4036.0000 / 4310.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 22.5423 / 27.0893 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3002.0000 / 3386.0000 / 3574.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 18.2988 / 79.8126 | 0.0000 / 3.0000 | 0.0% / 7.0% | 0.0000 | 2967.0000 / 3369.0000 / 3577.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 22.1845 / 18.4504 | 2.0000 / 0.0000 | 4.7% / 0.0% | 0.0000 | 3127.0000 / 3539.0000 / 3713.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

| epoch | detector | severity | value | threshold | likely cause | check |
|---|---|---|---|---|---|---|
| 7 | gap_growth | soft | 1.9463 | > 1.8680 | the train-validation gap grows every epoch: overfitting | loss against val_loss per epoch; the epoch chosen by early stopping; the capacity |

Skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.977 (corr skip/tower=0.692), h1=0.978 (corr skip/tower=0.693), h2=0.995 (corr skip/tower=0.575).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-10T09:49:00 .. 2026-03-20T17:19:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.9955, long_above 0.5435, short_below 0.4695, median 0.5060. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +5.28% | +5.49 | +4.96% | 432 |
| buy and hold | -1.65% | -0.92 | +9.42% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -8.38% .. +8.12%) | -0.16% | -0.15 | | |

The random null enters at the strategy's rate (0.0471 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 86% of its seeds on net return, 81% on net Sharpe and 86% on gross return.
