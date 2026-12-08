# Evaluation report - dev split - run `20261208T170204Z-e316be94-f6748645-probe__f-2__s0-58c554`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 8946 | 9920 | 10549 |
| n_eff of the scored moves (n scored // bars ahead) | 894 | 661 | 527 |
| true up-rate | 0.4964 | 0.5032 | 0.5045 |
| calls up (predicted up-rate) | 0.3562 | 0.2999 | 0.2893 |
| accuracy | 0.5269 | 0.5233 | 0.5334 |
| balanced accuracy | 0.5259 | 0.5246 | 0.5353 |
| precision (up) | 0.5328 | 0.5442 | 0.5655 |
| recall / sensitivity (up) | 0.3823 | 0.3243 | 0.3243 |
| specificity (down) | 0.6695 | 0.7248 | 0.7463 |
| F1 (up) | 0.4452 | 0.4064 | 0.4122 |
| MCC | 0.0541 | 0.0536 | 0.0779 |
| AUC | 0.5277 | 0.5367 | 0.5328 |
| AUC unmasked (every bar that moved, no deadband) | 0.5205 | 0.5247 | 0.5248 |
| Brier | 0.2495 | 0.2492 | 0.2494 |
| ECE (positive class) | 0.0113 | 0.0121 | 0.0148 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0036 | 0.0032 | 0.0045 |
| TP / FP / TN / FN | 1698 / 1489 / 3016 / 2743 | 1619 / 1356 / 3572 / 3373 | 1726 / 1326 / 3901 / 3596 |
| Gaussian readout: calls up | 0.2913 | 0.2539 | 0.2819 |
| Gaussian readout: MCC | 0.0415 | 0.0502 | 0.0416 |
| Gaussian readout: AUC | 0.5133 | 0.5195 | 0.5159 |
| Gaussian readout: Brier | 0.2500 | 0.2499 | 0.2503 |
| Gaussian readout: ECE | 0.0093 | 0.0161 | 0.0174 |

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 121.16 | 147.48 | 170.47 |
| RMSE ($), raw heads | 121.86 | 149.60 | 173.65 |
| RMSE ($), zero prediction | 121.20 | 147.57 | 170.49 |
| MAE ($), served | 78.46 | 95.83 | 110.36 |
| MAE ($), raw heads | 79.18 | 98.23 | 113.96 |
| MAE ($), zero prediction | 78.43 | 95.85 | 110.32 |
| skill vs zero (1 - MSE / MSE of 0), served | 0.0006 | 0.0011 | 0.0003 |
| skill vs zero, raw heads | -0.0109 | -0.0277 | -0.0374 |
| EV, served | 0.0007 | 0.0014 | 0.0005 |
| EV, raw heads | -0.0099 | -0.0185 | -0.0280 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0327 | 0.0378 | 0.0232 |
| corr, Spearman, raw heads | 0.0187 | 0.0288 | 0.0231 |
| mean predicted ($), served | -1.51 | -2.43 | -2.71 |
| mean predicted ($), raw heads | -4.05 | -14.33 | -16.69 |
| mean realised ($) | -0.16 | -0.18 | -0.19 |
| share predicted up, raw heads | 0.2827 | 0.2388 | 0.2753 |
| share realised up | 0.4953 | 0.4997 | 0.4996 |
| shrink beta (served = beta x raw, fit on cal) | 0.3727 | 0.1693 | 0.1623 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 57.67 | 70.46 | 81.26 |
| CRPSS vs constant variance | 0.0376 | 0.0375 | 0.0347 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0405 | 0.0394 | 0.0364 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0362 | 0.0346 | 0.0306 |
| NLL | 6.0759 | 6.2687 | 6.4340 |
| PIT KS | 0.0276 | 0.0332 | 0.0284 |
| var / err^2 Spearman | 0.3602 | 0.3555 | 0.3437 |
| coverage of the 90% interval | 0.9109 | 0.9083 | 0.9110 |
| width of the 90% interval ($) | 364.60 | 443.01 | 517.12 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0076 | [-0.0214, 0.0398] | NOISE |
| h1 | 0.0311 | [-0.0060, 0.0700] | NOISE |
| h2 | -0.0091 | [-0.0539, 0.0325] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.373 / h1 0.169 / h2 0.162) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.8285 | 0.4590 | 0.6003 |
| abs(d h1) <= abs(d h2) | 0.7370 | 0.6998 | 0.5806 |
| full chain h0 <= h1 <= h2 | 0.6013 | 0.3051 | 0.3178 |

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7253 | 0.7898 | 0.8310 | 0.6313 |
| expected if the two signs were independent | 0.5682 | 0.6044 | 0.5979 | 0.4394 |

- P(up) unanimity (all three horizons call the same side): 0.8310

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0541 vs 0.0456 (+0.0086): beats, noise (boot z +0.75) | 0.0536 vs 0.0441 (+0.0095): beats, noise (boot z +0.49) | 0.0779 vs 0.0532 (+0.0247): beats, noise (boot z +1.04) |
| logreg_lags | direction/auc | 0.5277 vs 0.5289 (-0.0012): does not beat, noise (boot z -0.21) | 0.5367 vs 0.5338 (+0.0029): beats, noise (boot z +0.33) | 0.5328 vs 0.5344 (-0.0016): does not beat, noise (boot z -0.13) |
| logreg_lags | direction/brier | 0.2495 vs 0.2495 (+0.0000): beats, noise (DM z +0.05) | 0.2492 vs 0.2493 (+0.0001): beats, noise (DM z +0.51) | 0.2494 vs 0.2495 (+0.0000): beats, noise (DM z +0.07) |
| logreg_lags | direction/ece_pos | 0.0113 vs 0.0068 (-0.0044): does not beat, noise (boot z -0.93) | 0.0121 vs 0.0100 (-0.0021): does not beat, noise (boot z -0.38) | 0.0148 vs 0.0117 (-0.0030): does not beat, noise (boot z -0.41) |
| logreg_lags | direction/acc | 0.5269 vs 0.5225 (+0.0045): beats, noise (DM z +0.83) | 0.5233 vs 0.5201 (+0.0032): beats, noise (DM z +0.36) | 0.5334 vs 0.5240 (+0.0094): beats, noise (DM z +0.85) |
| logreg_lags | direction/bal_acc | 0.5259 vs 0.5211 (+0.0048): beats, noise (boot z +0.89) | 0.5246 vs 0.5210 (+0.0035): beats, noise (boot z +0.39) | 0.5353 vs 0.5254 (+0.0099): beats, noise (boot z +0.90) |
| contrarian | direction/mcc | 0.0541 vs 0.0111 (+0.0430): beats (boot z +2.09) | 0.0536 vs 0.0271 (+0.0266): beats, noise (boot z +0.93) | 0.0779 vs 0.0355 (+0.0423): beats, noise (boot z +1.32) |
| contrarian | direction/auc | 0.5277 vs 0.5252 (+0.0024): beats, noise (boot z +0.18) | 0.5367 vs 0.5244 (+0.0123): beats, noise (boot z +0.79) | 0.5328 vs 0.5222 (+0.0106): beats, noise (boot z +0.60) |
| contrarian | direction/brier | 0.2495 vs 0.2496 (+0.0002): beats, noise (DM z +0.36) | 0.2492 vs 0.2498 (+0.0006): beats, noise (DM z +1.24) | 0.2494 vs 0.2499 (+0.0005): beats, noise (DM z +0.60) |
| contrarian | direction/ece_pos | 0.0113 vs 0.0031 (-0.0081): does not beat, noise (boot z -1.01) | 0.0121 vs 0.0078 (-0.0043): does not beat, noise (boot z -0.58) | 0.0148 vs 0.0093 (-0.0055): does not beat, noise (boot z -0.57) |
| contrarian | direction/acc | 0.5269 vs 0.5066 (+0.0203): beats (DM z +1.98) | 0.5233 vs 0.5112 (+0.0121): beats, noise (DM z +1.00) | 0.5334 vs 0.5153 (+0.0181): beats, noise (DM z +1.25) |
| contrarian | direction/bal_acc | 0.5259 vs 0.5047 (+0.0212): beats (boot z +2.28) | 0.5246 vs 0.5125 (+0.0121): beats, noise (boot z +0.93) | 0.5353 vs 0.5168 (+0.0185): beats, noise (boot z +1.26) |
| class_prior | direction/mcc | 0.0541 vs 0.0000 (+0.0541): beats (boot z +2.73) | 0.0536 vs 0.0000 (+0.0536): beats (boot z +2.36) | 0.0779 vs 0.0000 (+0.0779): beats (boot z +2.99) |
| class_prior | direction/auc | 0.5277 vs 0.5000 (+0.0277): beats (boot z +2.12) | 0.5367 vs 0.5000 (+0.0367): beats (boot z +2.51) | 0.5328 vs 0.5000 (+0.0328): beats (boot z +2.03) |
| class_prior | direction/brier | 0.2495 vs 0.2500 (+0.0005): beats, noise (DM z +1.04) | 0.2492 vs 0.2500 (+0.0009): beats, noise (DM z +1.47) | 0.2494 vs 0.2501 (+0.0006): beats, noise (DM z +0.69) |
| class_prior | direction/ece_pos | 0.0113 vs 0.0024 (-0.0089): does not beat, noise (boot z -1.14) | 0.0121 vs 0.0075 (-0.0045): does not beat, noise (boot z -0.75) | 0.0148 vs 0.0086 (-0.0061): does not beat, noise (boot z -0.71) |
| class_prior | direction/acc | 0.5269 vs 0.5036 (+0.0234): beats, noise (DM z +1.72) | 0.5233 vs 0.4968 (+0.0265): beats, noise (DM z +1.94) | 0.5334 vs 0.4955 (+0.0379): beats (DM z +2.52) |
| class_prior | direction/bal_acc | 0.5259 vs 0.5000 (+0.0259): beats (boot z +2.75) | 0.5246 vs 0.5000 (+0.0246): beats (boot z +2.38) | 0.5353 vs 0.5000 (+0.0353): beats (boot z +3.02) |
| zero_delta | delta/rmse | 121.16 vs 121.20 (+0.04, +0.03%): beats, noise (DM z +0.20) | 147.48 vs 147.57 (+0.08, +0.06%): beats, noise (DM z +0.62) | 170.47 vs 170.49 (+0.02, +0.01%): beats, noise (DM z +0.13) |
| zero_delta | delta/mae | 78.46 vs 78.43 (-0.03, -0.04%): does not beat, noise (DM z -0.26) | 95.83 vs 95.85 (+0.02, +0.02%): beats, noise (DM z +0.15) | 110.36 vs 110.32 (-0.04, -0.04%): does not beat, noise (DM z -0.29) |
| mean_delta | delta/rmse | 121.16 vs 121.20 (+0.04, +0.03%): beats, noise (DM z +0.21) | 147.48 vs 147.57 (+0.09, +0.06%): beats, noise (DM z +0.61) | 170.47 vs 170.50 (+0.03, +0.02%): beats, noise (DM z +0.15) |
| mean_delta | delta/mae | 78.46 vs 78.44 (-0.02, -0.03%): does not beat, noise (DM z -0.19) | 95.83 vs 95.85 (+0.02, +0.02%): beats, noise (DM z +0.17) | 110.36 vs 110.33 (-0.04, -0.03%): does not beat, noise (DM z -0.22) |
| const_var | variance/crps | 57.67 vs 59.92 (+2.25, +3.76%): beats (DM z +9.83) | 70.46 vs 73.20 (+2.74, +3.75%): beats (DM z +9.17) | 81.26 vs 84.18 (+2.92, +3.47%): beats (DM z +7.29) |
| const_var | variance/nll | 6.0759 vs 6.2286 (+0.1527): beats (DM z +4.29) | 6.2687 vs 6.4227 (+0.1540): beats (DM z +4.32) | 6.4340 vs 6.5670 (+0.1330): beats (DM z +3.05) |
| const_var | variance/pit_ks | 0.0276 vs 0.0694 (+0.0419): beats (boot z +5.46) | 0.0332 vs 0.0696 (+0.0364): beats (boot z +4.93) | 0.0284 vs 0.0689 (+0.0406): beats (boot z +4.73) |
| const_var | variance/corr_var_err2_spearman | 0.3602 vs 0.0000 (+0.3602): beats (boot z +14.05) | 0.3555 vs 0.0000 (+0.3555): beats (boot z +12.75) | 0.3437 vs 0.0000 (+0.3437): beats (boot z +11.97) |
| rv_gauss | variance/crps | 57.67 vs 57.76 (+0.08, +0.15%): beats, noise (DM z +0.52) | 70.46 vs 70.67 (+0.21, +0.30%): beats, noise (DM z +0.90) | 81.26 vs 81.60 (+0.35, +0.43%): beats, noise (DM z +1.15) |
| rv_gauss | variance/nll | 6.0759 vs 6.1004 (+0.0245): beats, noise (DM z +1.73) | 6.2687 vs 6.2968 (+0.0281): beats, noise (DM z +1.60) | 6.4340 vs 6.4499 (+0.0159): beats, noise (DM z +0.85) |
| rv_gauss | variance/pit_ks | 0.0276 vs 0.0208 (-0.0068): does not beat, noise (boot z -0.91) | 0.0332 vs 0.0222 (-0.0110): does not beat, noise (boot z -1.15) | 0.0284 vs 0.0225 (-0.0059): does not beat, noise (boot z -0.63) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3602 vs 0.3541 (+0.0061): beats, noise (boot z +0.62) | 0.3555 vs 0.3572 (-0.0017): does not beat, noise (boot z -0.15) | 0.3437 vs 0.3386 (+0.0051): beats, noise (boot z +0.42) |
| har | variance/crps | 57.67 vs 57.49 (-0.18, -0.31%): does not beat, noise (DM z -1.03) | 70.46 vs 70.32 (-0.14, -0.20%): does not beat, noise (DM z -0.68) | 81.26 vs 81.12 (-0.14, -0.17%): does not beat, noise (DM z -0.56) |
| har | variance/nll | 6.0759 vs 6.0792 (+0.0033): beats, noise (DM z +0.12) | 6.2687 vs 6.2565 (-0.0122): does not beat, noise (DM z -0.48) | 6.4340 vs 6.3922 (-0.0418): does not beat, noise (DM z -1.18) |
| har | variance/pit_ks | 0.0276 vs 0.0270 (-0.0006): does not beat, noise (boot z -0.07) | 0.0332 vs 0.0243 (-0.0089): does not beat, noise (boot z -0.98) | 0.0284 vs 0.0199 (-0.0084): does not beat, noise (boot z -1.00) |
| har | variance/corr_var_err2_spearman | 0.3602 vs 0.3658 (-0.0056): does not beat, noise (boot z -0.72) | 0.3555 vs 0.3673 (-0.0118): does not beat, noise (boot z -1.28) | 0.3437 vs 0.3497 (-0.0060): does not beat, noise (boot z -0.61) |

## Backtest (costs included)

- n_trades: 543
- total_return: 0.0181
- sharpe_net: 2.5275
- sharpe_gross: 2.5275
- sortino: 3.5242
- max_drawdown: 0.0294
- hit_rate: 0.6059
- hit_rate_gross: 0.6059
- profit_factor: 1.0513
- avg_hold_bars: 8.8729
- exposure: 0.3244
- turnover: 1093.7232
- fees_paid: 0.0000
- traded_notional: 10937134.9413
- breakeven_cost_bps: 0.3318
- gross_edge_per_trade_bps: 0.3485
- costs_paid: 0.0000
- gross_pnl: 181.4471
- net_pnl: 181.4471

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 188.3214, indicator 765.3123 (clip 20).
Clipped steps over the run: main 13.0000, indicator 24.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 30.9743 / 25.0574 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3403.0000 / 3652.0000 / 3829.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.1960 / 1.9211 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3372.0000 / 3677.0000 / 3889.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 2.7341 / 7.1770 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3380.0000 / 3679.0000 / 3854.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 9.5023 / 25.4584 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3997.0000 / 4332.0000 / 4588.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 49.7679 / 98.0293 | 1.0000 / 3.0000 | 2.3% / 7.0% | 0.0000 | 3332.0000 / 3678.0000 / 3800.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 101.9305 / 169.3772 | 3.0000 / 2.0000 | 7.0% / 4.7% | 0.0000 | 3386.0000 / 3637.0000 / 3880.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 188.3214 / 765.3123 | 5.0000 / 4.0000 | 11.6% / 9.3% | 0.0000 | 3519.0000 / 3768.0000 / 4022.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 16.6627 / 30.0369 | 0.0000 / 6.0000 | 0.0% / 14.0% | 0.0000 | 3332.0000 / 3640.0000 / 3836.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 56.4775 / 458.5204 | 3.0000 / 7.0000 | 7.0% / 16.3% | 0.0000 | 3330.0000 / 3650.0000 / 3839.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.802 (corr skip/tower=0.147), h1=0.621 (corr skip/tower=0.190), h2=0.532 (corr skip/tower=0.171).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-01T17:36:00 .. 2026-09-12T01:06:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.5921, long_above 0.5157, short_below 0.4679, median 0.4946. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +1.81% | +2.53 | +2.94% | 543 |
| buy and hold | -0.45% | -0.27 | +6.89% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.82% .. +4.87%) | -0.56% | -0.94 | | |

The random null enters at the strategy's rate (0.0541 per flat bar), holds 9 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 80% of its seeds on net return, 70% on net Sharpe and 80% on gross return.
