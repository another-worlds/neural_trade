# Evaluation report - dev split - run `20261204T092159Z-717fb7bb-21e41344-default__f-9__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10362 | 11128 | 11615 |
| n_eff of the scored moves (n scored // bars ahead) | 1036 | 741 | 580 |
| true up-rate | 0.5123 | 0.5173 | 0.5143 |
| calls up (predicted up-rate) | 0.5445 | 0.7351 | 0.5841 |
| accuracy | 0.5265 | 0.5353 | 0.5356 |
| balanced accuracy | 0.5255 | 0.5272 | 0.5332 |
| precision (up) | 0.5356 | 0.5358 | 0.5427 |
| recall / sensitivity (up) | 0.5693 | 0.7613 | 0.6163 |
| specificity (down) | 0.4816 | 0.2931 | 0.4501 |
| F1 (up) | 0.5520 | 0.6290 | 0.5772 |
| MCC | 0.0511 | 0.0616 | 0.0674 |
| AUC | 0.5391 | 0.5510 | 0.5489 |
| AUC unmasked (every bar that moved, no deadband) | 0.5323 | 0.5455 | 0.5437 |
| Brier | 0.2491 | 0.2487 | 0.2486 |
| ECE (positive class) | 0.0150 | 0.0223 | 0.0209 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0123 | 0.0173 | 0.0143 |
| TP / FP / TN / FN | 3022 / 2620 / 2434 / 2286 | 4383 / 3797 / 1574 / 1374 | 3682 / 3102 / 2539 / 2292 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.7239 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0291 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.5291 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.2497 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | 0.0137 |
| Gaussian readout of the raw heads: calls up | 0.7880 | 0.7188 | 0.7239 |
| Gaussian readout of the raw heads: MCC | 0.0130 | 0.0179 | 0.0291 |
| Gaussian readout of the raw heads: AUC | 0.5079 | 0.5224 | 0.5291 |
| Gaussian readout of the raw heads: Brier | 0.2555 | 0.2535 | 0.2559 |
| Gaussian readout of the raw heads: ECE | 0.0605 | 0.0551 | 0.0668 |

beta = 0 for h0, h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 137.93 | 166.15 | 189.58 |
| RMSE ($), raw heads | 141.20 | 169.62 | 196.89 |
| RMSE ($), zero prediction | 137.93 | 166.15 | 189.62 |
| MAE ($), served | 92.49 | 112.47 | 128.92 |
| MAE ($), raw heads | 94.57 | 114.47 | 133.40 |
| MAE ($), zero prediction | 92.49 | 112.47 | 129.07 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0004 |
| skill vs zero, raw heads | -0.0480 | -0.0422 | -0.0781 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | 0.0004 |
| EV, raw heads | -0.0392 | -0.0364 | -0.0708 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0023 | 0.0131 | 0.0202 |
| corr, Spearman, raw heads | 0.0144 | 0.0341 | 0.0466 |
| mean predicted ($), served | 0.00 | 0.00 | 1.07 |
| mean predicted ($), raw heads | 13.12 | 12.83 | 16.51 |
| mean realised ($) | 0.18 | 0.27 | 0.33 |
| share predicted up, raw heads | 0.7884 | 0.7104 | 0.7171 |
| share realised up | 0.5105 | 0.5129 | 0.5193 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0646 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 69.16 | 84.02 | 96.63 |
| CRPSS vs constant variance | 0.0534 | 0.0551 | 0.0546 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0705 | 0.0681 | 0.0680 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0699 | 0.0668 | 0.0662 |
| NLL | 6.2171 | 6.4147 | 6.5551 |
| PIT KS | 0.0749 | 0.0709 | 0.0689 |
| var / err^2 Spearman | 0.3504 | 0.3293 | 0.3064 |
| coverage of the 90% interval | 0.9152 | 0.9117 | 0.9101 |
| width of the 90% interval ($) | 440.43 | 539.48 | 625.09 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0451 | [0.0083, 0.0809] | WORKS |
| h1 | 0.0478 | [0.0097, 0.0906] | WORKS |
| h2 | 0.0445 | [0.0065, 0.0875] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.065) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6000 | n/a (beta = 0: served delta is 0) | 0.5862 |
| abs(d h1) <= abs(d h2) | 0.7587 | n/a (beta = 0: served delta is 0) | 0.5614 |
| full chain h0 <= h1 <= h2 | 0.4458 | n/a (beta = 0: served delta is 0) | 0.2899 |

beta = 0 for h0, h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.6441 | 0.7925 | 0.7595 | 0.5423 |
| expected if the two signs were independent | 0.5065 | 0.5995 | 0.5301 | 0.3554 |

- P(up) unanimity (all three horizons call the same side): 0.7254

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0511 vs 0.0564 (-0.0053): does not beat, noise (boot z -0.34) | 0.0616 vs 0.0638 (-0.0022): does not beat, noise (boot z -0.16) | 0.0674 vs 0.0764 (-0.0090): does not beat, noise (boot z -0.45) |
| logreg_lags | direction/auc | 0.5391 vs 0.5453 (-0.0063): does not beat, noise (boot z -0.83) | 0.5510 vs 0.5520 (-0.0010): does not beat, noise (boot z -0.16) | 0.5489 vs 0.5533 (-0.0044): does not beat, noise (boot z -0.46) |
| logreg_lags | direction/brier | 0.2491 vs 0.2486 (-0.0005): does not beat, noise (DM z -1.38) | 0.2487 vs 0.2479 (-0.0007): does not beat, noise (DM z -1.95) | 0.2486 vs 0.2478 (-0.0008): does not beat, noise (DM z -1.62) |
| logreg_lags | direction/ece_pos | 0.0150 vs 0.0093 (-0.0057): does not beat, noise (boot z -0.99) | 0.0223 vs 0.0140 (-0.0083): does not beat, noise (boot z -1.34) | 0.0209 vs 0.0172 (-0.0037): does not beat, noise (boot z -0.44) |
| logreg_lags | direction/acc | 0.5265 vs 0.5290 (-0.0024): does not beat, noise (DM z -0.31) | 0.5353 vs 0.5359 (-0.0006): does not beat, noise (DM z -0.10) | 0.5356 vs 0.5408 (-0.0052): does not beat, noise (DM z -0.50) |
| logreg_lags | direction/bal_acc | 0.5255 vs 0.5281 (-0.0027): does not beat, noise (boot z -0.35) | 0.5272 vs 0.5298 (-0.0026): does not beat, noise (boot z -0.43) | 0.5332 vs 0.5357 (-0.0025): does not beat, noise (boot z -0.26) |
| contrarian | direction/mcc | 0.0511 vs 0.0649 (-0.0138): does not beat, noise (boot z -0.58) | 0.0616 vs 0.0570 (+0.0046): beats, noise (boot z +0.22) | 0.0674 vs 0.0631 (+0.0042): beats, noise (boot z +0.15) |
| contrarian | direction/auc | 0.5391 vs 0.5449 (-0.0058): does not beat, noise (boot z -0.47) | 0.5510 vs 0.5468 (+0.0042): beats, noise (boot z +0.40) | 0.5489 vs 0.5484 (+0.0005): beats, noise (boot z +0.04) |
| contrarian | direction/brier | 0.2491 vs 0.2490 (-0.0001): does not beat, noise (DM z -0.21) | 0.2487 vs 0.2485 (-0.0002): does not beat, noise (DM z -0.52) | 0.2486 vs 0.2485 (-0.0001): does not beat, noise (DM z -0.16) |
| contrarian | direction/ece_pos | 0.0150 vs 0.0216 (+0.0066): beats, noise (boot z +0.70) | 0.0223 vs 0.0152 (-0.0071): does not beat, noise (boot z -0.90) | 0.0209 vs 0.0172 (-0.0037): does not beat, noise (boot z -0.36) |
| contrarian | direction/acc | 0.5265 vs 0.5343 (-0.0077): does not beat, noise (DM z -0.67) | 0.5353 vs 0.5332 (+0.0021): beats, noise (DM z +0.23) | 0.5356 vs 0.5345 (+0.0011): beats, noise (DM z +0.08) |
| contrarian | direction/bal_acc | 0.5255 vs 0.5318 (-0.0063): does not beat, noise (boot z -0.53) | 0.5272 vs 0.5253 (+0.0019): beats, noise (boot z +0.21) | 0.5332 vs 0.5273 (+0.0059): beats, noise (boot z +0.44) |
| class_prior | direction/mcc | 0.0511 vs 0.0000 (+0.0511): beats (boot z +2.33) | 0.0616 vs 0.0000 (+0.0616): beats (boot z +2.82) | 0.0674 vs 0.0000 (+0.0674): beats (boot z +2.72) |
| class_prior | direction/auc | 0.5391 vs 0.5000 (+0.0391): beats (boot z +2.97) | 0.5510 vs 0.5000 (+0.0510): beats (boot z +3.54) | 0.5489 vs 0.5000 (+0.0489): beats (boot z +2.99) |
| class_prior | direction/brier | 0.2491 vs 0.2499 (+0.0008): beats (DM z +2.67) | 0.2487 vs 0.2498 (+0.0011): beats (DM z +3.07) | 0.2486 vs 0.2498 (+0.0012): beats (DM z +2.35) |
| class_prior | direction/ece_pos | 0.0150 vs 0.0087 (-0.0064): does not beat, noise (boot z -0.77) | 0.0223 vs 0.0073 (-0.0150): does not beat, noise (boot z -1.61) | 0.0209 vs 0.0037 (-0.0172): does not beat, noise (boot z -1.65) |
| class_prior | direction/acc | 0.5265 vs 0.5123 (+0.0143): beats, noise (DM z +0.94) | 0.5353 vs 0.5173 (+0.0180): beats, noise (DM z +1.52) | 0.5356 vs 0.5143 (+0.0213): beats, noise (DM z +1.17) |
| class_prior | direction/bal_acc | 0.5255 vs 0.5000 (+0.0255): beats (boot z +2.33) | 0.5272 vs 0.5000 (+0.0272): beats (boot z +2.82) | 0.5332 vs 0.5000 (+0.0332): beats (boot z +2.72) |
| zero_delta | delta/rmse | 137.93 vs 137.93 (+0.00, +0.00%): does not beat | 166.15 vs 166.15 (+0.00, +0.00%): does not beat | 189.58 vs 189.62 (+0.04, +0.02%): beats, noise (DM z +0.25) |
| zero_delta | delta/mae | 92.49 vs 92.49 (+0.00, +0.00%): does not beat | 112.47 vs 112.47 (+0.00, +0.00%): does not beat | 128.92 vs 129.07 (+0.15, +0.11%): beats, noise (DM z +1.80) |
| mean_delta | delta/rmse | 137.93 vs 137.94 (+0.00, +0.00%): beats, noise (DM z +0.20) | 166.15 vs 166.16 (+0.01, +0.00%): beats, noise (DM z +0.20) | 189.58 vs 189.63 (+0.05, +0.03%): beats, noise (DM z +0.29) |
| mean_delta | delta/mae | 92.49 vs 92.51 (+0.02, +0.03%): beats, noise (DM z +1.39) | 112.47 vs 112.51 (+0.04, +0.04%): beats, noise (DM z +1.36) | 128.92 vs 129.15 (+0.23, +0.18%): beats (DM z +2.08) |
| const_var | variance/crps | 69.16 vs 73.06 (+3.90, +5.34%): beats (DM z +11.83) | 84.02 vs 88.92 (+4.90, +5.51%): beats (DM z +9.56) | 96.63 vs 102.22 (+5.58, +5.46%): beats (DM z +8.25) |
| const_var | variance/nll | 6.2171 vs 6.3711 (+0.1539): beats (DM z +8.45) | 6.4147 vs 6.5636 (+0.1489): beats (DM z +6.54) | 6.5551 vs 6.7006 (+0.1455): beats (DM z +5.72) |
| const_var | variance/pit_ks | 0.0749 vs 0.1186 (+0.0437): beats (boot z +7.03) | 0.0709 vs 0.1231 (+0.0522): beats (boot z +7.69) | 0.0689 vs 0.1244 (+0.0555): beats (boot z +6.95) |
| const_var | variance/corr_var_err2_spearman | 0.3504 vs 0.0000 (+0.3504): beats (boot z +13.44) | 0.3293 vs 0.0000 (+0.3293): beats (boot z +11.74) | 0.3064 vs 0.0000 (+0.3064): beats (boot z +10.31) |
| rv_gauss | variance/crps | 69.16 vs 67.96 (-1.21, -1.77%): does not beat, significantly worse (DM z -7.40) | 84.02 vs 82.98 (-1.05, -1.26%): does not beat, significantly worse (DM z -4.38) | 96.63 vs 95.45 (-1.18, -1.23%): does not beat, significantly worse (DM z -3.57) |
| rv_gauss | variance/nll | 6.2171 vs 6.2466 (+0.0295): beats, noise (DM z +1.40) | 6.4147 vs 6.4539 (+0.0392): beats, noise (DM z +1.70) | 6.5551 vs 6.6002 (+0.0451): beats, noise (DM z +1.61) |
| rv_gauss | variance/pit_ks | 0.0749 vs 0.0290 (-0.0460): does not beat, significantly worse (boot z -12.44) | 0.0709 vs 0.0338 (-0.0370): does not beat, significantly worse (boot z -8.56) | 0.0689 vs 0.0322 (-0.0368): does not beat, significantly worse (boot z -6.57) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3504 vs 0.3448 (+0.0056): beats, noise (boot z +0.71) | 0.3293 vs 0.3123 (+0.0171): beats, noise (boot z +1.70) | 0.3064 vs 0.2959 (+0.0106): beats, noise (boot z +0.88) |
| har | variance/crps | 69.16 vs 67.91 (-1.25, -1.84%): does not beat, significantly worse (DM z -7.96) | 84.02 vs 82.86 (-1.16, -1.40%): does not beat, significantly worse (DM z -4.98) | 96.63 vs 95.27 (-1.36, -1.43%): does not beat, significantly worse (DM z -4.21) |
| har | variance/nll | 6.2171 vs 6.2227 (+0.0056): beats, noise (DM z +0.34) | 6.4147 vs 6.4112 (-0.0035): does not beat, noise (DM z -0.25) | 6.5551 vs 6.5444 (-0.0107): does not beat, noise (DM z -0.72) |
| har | variance/pit_ks | 0.0749 vs 0.0303 (-0.0446): does not beat, significantly worse (boot z -11.86) | 0.0709 vs 0.0370 (-0.0339): does not beat, significantly worse (boot z -8.65) | 0.0689 vs 0.0367 (-0.0322): does not beat, significantly worse (boot z -7.15) |
| har | variance/corr_var_err2_spearman | 0.3504 vs 0.3539 (-0.0036): does not beat, noise (boot z -0.47) | 0.3293 vs 0.3272 (+0.0021): beats, noise (boot z +0.22) | 0.3064 vs 0.3131 (-0.0066): does not beat, noise (boot z -0.56) |

## Backtest (costs included)

- n_trades: 336
- total_return: 0.0381
- sharpe_net: 4.1982
- sharpe_gross: 4.1982
- sortino: 5.6801
- max_drawdown: 0.0378
- hit_rate: 0.6012
- hit_rate_gross: 0.6012
- profit_factor: 1.1168
- avg_hold_bars: 11.6190
- exposure: 0.2629
- turnover: 670.8700
- fees_paid: 0.0000
- traded_notional: 6708318.2438
- breakeven_cost_bps: 1.1348
- gross_edge_per_trade_bps: 1.1520
- costs_paid: 0.0000
- gross_pnl: 380.6190
- net_pnl: 380.6190

## Training health

9 epoch(s). Pre-clip gradient norm maximum over the run: main 93.6510, indicator 155.8649 (clip 20).
Clipped steps over the run: main 23.0000, indicator 17.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 74.4705 / 18.7403 | 1.0000 / 0.0000 | 2.3% / 0.0% | 0.0000 | 3181.0000 / 3488.0000 / 3640.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.5335 / 4.0416 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3171.0000 / 3463.0000 / 3646.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 5.8300 / 4.7993 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3204.0000 / 3479.0000 / 3654.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 12.9390 / 23.8866 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3793.0000 / 4135.0000 / 4375.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 15.5514 / 38.2287 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 3142.0000 / 3452.0000 / 3689.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 93.6510 / 139.9426 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3245.0000 / 3500.0000 / 3704.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 27.3276 / 69.5053 | 3.0000 / 4.0000 | 7.0% / 9.3% | 0.0000 | 3268.0000 / 3617.0000 / 3807.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 38.5464 / 155.8649 | 4.0000 / 3.0000 | 9.3% / 7.0% | 0.0000 | 3145.0000 / 3489.0000 / 3693.0000 | 0.0000 / 0.0000 / 0.0000 |
| 8 | 32.9268 / 68.0355 | 14.0000 / 6.0000 | 32.6% / 14.0% | 0.0000 | 3149.0000 / 3414.0000 / 3680.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.365 (corr skip/tower=0.185), h1=0.692 (corr skip/tower=0.070), h2=0.328 (corr skip/tower=0.152).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -9 (TimeSeriesSplit fold 2, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-02-12T15:02:00 .. 2026-02-22T22:32:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.116, long_above 0.5341, short_below 0.4862, median 0.5064. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +3.81% | +4.20 | +3.78% | 336 |
| buy and hold | -0.01% | +0.24 | +7.41% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -7.85% .. +7.15%) | -0.27% | -0.33 | | |

The random null enters at the strategy's rate (0.0307 per flat bar), holds 12 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 80% of its seeds on net return, 76% on net Sharpe and 80% on gross return.
