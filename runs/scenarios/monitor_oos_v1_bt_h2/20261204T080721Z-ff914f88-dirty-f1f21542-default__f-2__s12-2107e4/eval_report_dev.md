# Evaluation report - dev split - run `20261204T080721Z-ff914f88-dirty-f1f21542-default__f-2__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 9221 | 10041 | 10672 |
| n_eff of the scored moves (n scored // bars ahead) | 922 | 669 | 533 |
| true up-rate | 0.5173 | 0.5211 | 0.5230 |
| calls up (predicted up-rate) | 0.3820 | 0.4366 | 0.4487 |
| accuracy | 0.5363 | 0.5449 | 0.5459 |
| balanced accuracy | 0.5404 | 0.5476 | 0.5484 |
| precision (up) | 0.5701 | 0.5755 | 0.5767 |
| recall / sensitivity (up) | 0.4210 | 0.4822 | 0.4949 |
| specificity (down) | 0.6599 | 0.6130 | 0.6018 |
| F1 (up) | 0.4843 | 0.5248 | 0.5327 |
| MCC | 0.0831 | 0.0959 | 0.0971 |
| AUC | 0.5598 | 0.5634 | 0.5651 |
| AUC unmasked (every bar that moved, no deadband) | 0.5516 | 0.5440 | 0.5508 |
| Brier | 0.2493 | 0.2493 | 0.2489 |
| ECE (positive class) | 0.0270 | 0.0351 | 0.0356 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0173 | 0.0211 | 0.0230 |
| TP / FP / TN / FN | 2008 / 1514 / 2937 / 2762 | 2523 / 1861 / 2948 / 2709 | 2762 / 2027 / 3064 / 2819 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.6812 | 0.6545 |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0261 | 0.0344 |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5303 | 0.5359 |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2497 | 0.2494 |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0191 | 0.0194 |
| Gaussian readout of the raw heads: calls up | 0.6331 | 0.6812 | 0.6545 |
| Gaussian readout of the raw heads: MCC | 0.0180 | 0.0261 | 0.0344 |
| Gaussian readout of the raw heads: AUC | 0.5172 | 0.5303 | 0.5359 |
| Gaussian readout of the raw heads: Brier | 0.2533 | 0.2506 | 0.2514 |
| Gaussian readout of the raw heads: ECE | 0.0539 | 0.0415 | 0.0525 |

beta = 0 for h0: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 132.89 | 164.08 | 190.52 |
| RMSE ($), raw heads | 133.10 | 163.87 | 190.38 |
| RMSE ($), zero prediction | 132.89 | 164.13 | 190.69 |
| MAE ($), served | 87.04 | 106.04 | 122.77 |
| MAE ($), raw heads | 87.32 | 106.14 | 123.00 |
| MAE ($), zero prediction | 87.04 | 106.08 | 122.91 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0007 | 0.0017 |
| skill vs zero, raw heads | -0.0031 | 0.0032 | 0.0033 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0005 | 0.0012 |
| EV, raw heads | -0.0050 | 0.0007 | -0.0001 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0309 | 0.0471 | 0.0597 |
| corr, Spearman, raw heads | 0.0379 | 0.0552 | 0.0667 |
| mean predicted ($), served | 0.00 | 0.39 | 0.85 |
| mean predicted ($), raw heads | 5.74 | 6.39 | 9.01 |
| mean realised ($) | 5.68 | 8.53 | 11.40 |
| share predicted up, raw heads | 0.6383 | 0.6885 | 0.6617 |
| share realised up | 0.5100 | 0.5132 | 0.5194 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0611 | 0.0946 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 64.40 | 78.75 | 90.98 |
| CRPSS vs constant variance | 0.0264 | 0.0267 | 0.0274 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0362 | 0.0346 | 0.0355 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0308 | 0.0295 | 0.0300 |
| NLL | 6.2425 | 6.4952 | 6.6556 |
| PIT KS | 0.0320 | 0.0389 | 0.0338 |
| var / err^2 Spearman | 0.3650 | 0.3525 | 0.3615 |
| coverage of the 90% interval | 0.8933 | 0.8929 | 0.8985 |
| width of the 90% interval ($) | 377.29 | 462.59 | 539.74 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0448 | [0.0081, 0.0794] | WORKS |
| h1 | 0.0562 | [0.0128, 0.0988] | WORKS |
| h2 | 0.0496 | [0.0050, 0.0907] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.061 / h2 0.095) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5862 | n/a (beta = 0: served delta is 0) | 0.5956 |
| abs(d h1) <= abs(d h2) | 0.7864 | 0.8911 | 0.5848 |
| full chain h0 <= h1 <= h2 | 0.4499 | n/a (beta = 0: served delta is 0) | 0.3167 |

beta = 0 for h0: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5992 | 0.6449 | 0.6977 | 0.4963 |
| expected if the two signs were independent | 0.4766 | 0.4884 | 0.4919 | 0.3391 |

- P(up) unanimity (all three horizons call the same side): 0.8678

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0831 vs 0.0962 (-0.0131): does not beat, noise (boot z -1.05) | 0.0959 vs 0.0940 (+0.0020): beats, noise (boot z +0.21) | 0.0971 vs 0.1017 (-0.0046): does not beat, noise (boot z -0.33) |
| logreg_lags | direction/auc | 0.5598 vs 0.5610 (-0.0013): does not beat, noise (boot z -0.28) | 0.5634 vs 0.5671 (-0.0037): does not beat, noise (boot z -0.96) | 0.5651 vs 0.5663 (-0.0012): does not beat, noise (boot z -0.21) |
| logreg_lags | direction/brier | 0.2493 vs 0.2496 (+0.0004): beats, noise (DM z +1.51) | 0.2493 vs 0.2495 (+0.0003): beats, noise (DM z +0.65) | 0.2489 vs 0.2494 (+0.0005): beats, noise (DM z +0.77) |
| logreg_lags | direction/ece_pos | 0.0270 vs 0.0295 (+0.0026): beats, noise (boot z +0.57) | 0.0351 vs 0.0325 (-0.0026): does not beat, noise (boot z -0.61) | 0.0356 vs 0.0343 (-0.0013): does not beat, noise (boot z -0.23) |
| logreg_lags | direction/acc | 0.5363 vs 0.5408 (-0.0046): does not beat, noise (DM z -0.80) | 0.5449 vs 0.5445 (+0.0004): beats, noise (DM z +0.09) | 0.5459 vs 0.5477 (-0.0018): does not beat, noise (DM z -0.27) |
| logreg_lags | direction/bal_acc | 0.5404 vs 0.5460 (-0.0056): does not beat, noise (boot z -0.92) | 0.5476 vs 0.5468 (+0.0009): beats, noise (boot z +0.18) | 0.5484 vs 0.5505 (-0.0022): does not beat, noise (boot z -0.31) |
| contrarian | direction/mcc | 0.0831 vs 0.0501 (+0.0330): beats, noise (boot z +1.26) | 0.0959 vs 0.0508 (+0.0451): beats, noise (boot z +1.68) | 0.0971 vs 0.0743 (+0.0228): beats, noise (boot z +0.90) |
| contrarian | direction/auc | 0.5598 vs 0.5325 (+0.0272): beats, noise (boot z +1.93) | 0.5634 vs 0.5343 (+0.0291): beats (boot z +2.00) | 0.5651 vs 0.5472 (+0.0180): beats, noise (boot z +1.30) |
| contrarian | direction/brier | 0.2493 vs 0.2499 (+0.0006): beats, noise (DM z +0.87) | 0.2493 vs 0.2497 (+0.0005): beats, noise (DM z +0.60) | 0.2489 vs 0.2493 (+0.0004): beats, noise (DM z +0.60) |
| contrarian | direction/ece_pos | 0.0270 vs 0.0264 (-0.0006): does not beat, noise (boot z -0.08) | 0.0351 vs 0.0252 (-0.0099): does not beat, noise (boot z -0.88) | 0.0356 vs 0.0277 (-0.0079): does not beat, noise (boot z -0.75) |
| contrarian | direction/acc | 0.5363 vs 0.5159 (+0.0204): beats, noise (DM z +1.66) | 0.5449 vs 0.5211 (+0.0238): beats, noise (DM z +1.81) | 0.5459 vs 0.5335 (+0.0125): beats, noise (DM z +1.02) |
| contrarian | direction/bal_acc | 0.5404 vs 0.5229 (+0.0175): beats, noise (boot z +1.42) | 0.5476 vs 0.5250 (+0.0226): beats, noise (boot z +1.71) | 0.5484 vs 0.5368 (+0.0116): beats, noise (boot z +0.92) |
| class_prior | direction/mcc | 0.0831 vs 0.0000 (+0.0831): beats (boot z +3.72) | 0.0959 vs 0.0000 (+0.0959): beats (boot z +3.68) | 0.0971 vs 0.0000 (+0.0971): beats (boot z +3.45) |
| class_prior | direction/auc | 0.5598 vs 0.5000 (+0.0598): beats (boot z +4.25) | 0.5634 vs 0.5000 (+0.0634): beats (boot z +3.74) | 0.5651 vs 0.5000 (+0.0651): beats (boot z +3.59) |
| class_prior | direction/brier | 0.2493 vs 0.2503 (+0.0010): beats, noise (DM z +1.18) | 0.2493 vs 0.2501 (+0.0009): beats, noise (DM z +0.77) | 0.2489 vs 0.2501 (+0.0012): beats, noise (DM z +1.13) |
| class_prior | direction/ece_pos | 0.0270 vs 0.0241 (-0.0028): does not beat, noise (boot z -0.32) | 0.0351 vs 0.0239 (-0.0112): does not beat, noise (boot z -0.87) | 0.0356 vs 0.0258 (-0.0098): does not beat, noise (boot z -0.69) |
| class_prior | direction/acc | 0.5363 vs 0.4827 (+0.0536): beats (DM z +3.69) | 0.5449 vs 0.4789 (+0.0659): beats (DM z +3.67) | 0.5459 vs 0.4770 (+0.0689): beats (DM z +3.47) |
| class_prior | direction/bal_acc | 0.5404 vs 0.5000 (+0.0404): beats (boot z +3.73) | 0.5476 vs 0.5000 (+0.0476): beats (boot z +3.68) | 0.5484 vs 0.5000 (+0.0484): beats (boot z +3.45) |
| zero_delta | delta/rmse | 132.89 vs 132.89 (+0.00, +0.00%): does not beat | 164.08 vs 164.13 (+0.06, +0.04%): beats (DM z +2.60) | 190.52 vs 190.69 (+0.17, +0.09%): beats (DM z +2.47) |
| zero_delta | delta/mae | 87.04 vs 87.04 (+0.00, +0.00%): does not beat | 106.04 vs 106.08 (+0.05, +0.04%): beats (DM z +2.30) | 122.77 vs 122.91 (+0.14, +0.12%): beats (DM z +2.65) |
| mean_delta | delta/rmse | 132.89 vs 132.87 (-0.02, -0.01%): does not beat, noise (DM z -1.70) | 164.08 vs 164.10 (+0.03, +0.02%): beats, noise (DM z +1.19) | 190.52 vs 190.65 (+0.12, +0.06%): beats, noise (DM z +1.95) |
| mean_delta | delta/mae | 87.04 vs 87.03 (-0.01, -0.01%): does not beat, noise (DM z -0.87) | 106.04 vs 106.07 (+0.03, +0.03%): beats, noise (DM z +1.66) | 122.77 vs 122.88 (+0.11, +0.09%): beats (DM z +2.25) |
| const_var | variance/crps | 64.40 vs 66.15 (+1.75, +2.64%): beats (DM z +11.19) | 78.75 vs 80.91 (+2.16, +2.67%): beats (DM z +9.22) | 90.98 vs 93.55 (+2.57, +2.74%): beats (DM z +8.61) |
| const_var | variance/nll | 6.2425 vs 6.5761 (+0.3336): beats (DM z +5.24) | 6.4952 vs 6.8032 (+0.3079): beats (DM z +4.57) | 6.6556 vs 6.9662 (+0.3106): beats (DM z +4.46) |
| const_var | variance/pit_ks | 0.0320 vs 0.0491 (+0.0171): beats (boot z +4.35) | 0.0389 vs 0.0527 (+0.0139): beats (boot z +3.01) | 0.0338 vs 0.0540 (+0.0202): beats (boot z +3.86) |
| const_var | variance/corr_var_err2_spearman | 0.3650 vs 0.0000 (+0.3650): beats (boot z +15.43) | 0.3525 vs 0.0000 (+0.3525): beats (boot z +13.89) | 0.3615 vs 0.0000 (+0.3615): beats (boot z +13.26) |
| rv_gauss | variance/crps | 64.40 vs 64.11 (-0.29, -0.45%): does not beat, noise (DM z -1.48) | 78.75 vs 78.52 (-0.23, -0.29%): does not beat, noise (DM z -0.90) | 90.98 vs 90.74 (-0.24, -0.27%): does not beat, noise (DM z -0.75) |
| rv_gauss | variance/nll | 6.2425 vs 6.2378 (-0.0047): does not beat, noise (DM z -0.19) | 6.4952 vs 6.4924 (-0.0028): does not beat, noise (DM z -0.10) | 6.6556 vs 6.6760 (+0.0203): beats, noise (DM z +0.65) |
| rv_gauss | variance/pit_ks | 0.0320 vs 0.0287 (-0.0032): does not beat, noise (boot z -0.92) | 0.0389 vs 0.0324 (-0.0065): does not beat, noise (boot z -1.57) | 0.0338 vs 0.0296 (-0.0042): does not beat, noise (boot z -0.99) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3650 vs 0.3641 (+0.0009): beats, noise (boot z +0.13) | 0.3525 vs 0.3528 (-0.0003): does not beat, noise (boot z -0.04) | 0.3615 vs 0.3592 (+0.0023): beats, noise (boot z +0.27) |
| har | variance/crps | 64.40 vs 63.76 (-0.64, -1.01%): does not beat, significantly worse (DM z -3.56) | 78.75 vs 78.11 (-0.63, -0.81%): does not beat, significantly worse (DM z -2.84) | 90.98 vs 90.23 (-0.75, -0.83%): does not beat, significantly worse (DM z -2.52) |
| har | variance/nll | 6.2425 vs 6.1884 (-0.0541): does not beat, noise (DM z -1.85) | 6.4952 vs 6.4059 (-0.0894): does not beat, significantly worse (DM z -2.13) | 6.6556 vs 6.5662 (-0.0895): does not beat, noise (DM z -1.56) |
| har | variance/pit_ks | 0.0320 vs 0.0261 (-0.0059): does not beat, noise (boot z -1.55) | 0.0389 vs 0.0263 (-0.0126): does not beat, noise (boot z -1.92) | 0.0338 vs 0.0271 (-0.0067): does not beat, noise (boot z -0.98) |
| har | variance/corr_var_err2_spearman | 0.3650 vs 0.3745 (-0.0095): does not beat, noise (boot z -1.35) | 0.3525 vs 0.3613 (-0.0087): does not beat, noise (boot z -1.13) | 0.3615 vs 0.3698 (-0.0083): does not beat, noise (boot z -0.86) |

## Backtest (costs included)

- n_trades: 544
- total_return: 0.0049
- sharpe_net: 0.7653
- sharpe_gross: 0.7653
- sortino: 1.0554
- max_drawdown: 0.0438
- hit_rate: 0.5772
- hit_rate_gross: 0.5772
- profit_factor: 1.0123
- avg_hold_bars: 10.4173
- exposure: 0.3816
- turnover: 1077.4382
- fees_paid: 0.0000
- traded_notional: 10774679.7105
- breakeven_cost_bps: 0.0916
- gross_edge_per_trade_bps: 0.1093
- costs_paid: 0.0000
- gross_pnl: 49.3621
- net_pnl: 49.3621

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 155.0114, indicator 279.0370 (clip 20).
Clipped steps over the run: main 23.0000, indicator 25.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 78.5362 / 23.8665 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 2934.0000 / 3306.0000 / 3471.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 9.9359 / 33.4457 | 0.0000 / 1.0000 | 0.0% / 2.3% | 0.0000 | 2985.0000 / 3278.0000 / 3476.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 155.0114 / 181.1711 | 2.0000 / 2.0000 | 4.7% / 4.7% | 0.0000 | 2957.0000 / 3283.0000 / 3500.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 17.2729 / 35.1993 | 0.0000 / 2.0000 | 0.0% / 4.7% | 0.0000 | 3520.0000 / 3951.0000 / 4252.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 31.8933 / 25.0454 | 2.0000 / 4.0000 | 4.7% / 9.3% | 0.0000 | 3024.0000 / 3353.0000 / 3513.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 103.2003 / 279.0370 | 1.0000 / 5.0000 | 2.3% / 11.6% | 0.0000 | 2973.0000 / 3286.0000 / 3512.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 77.0526 / 36.2426 | 8.0000 / 6.0000 | 18.6% / 14.0% | 0.0000 | 3060.0000 / 3445.0000 / 3628.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 32.7735 / 60.8742 | 9.0000 / 4.0000 | 20.9% / 9.3% | 0.0000 | 2972.0000 / 3227.0000 / 3420.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=1.004 (corr skip/tower=-0.221), h1=1.043 (corr skip/tower=-0.392), h2=0.953 (corr skip/tower=-0.070).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 9, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-09-17T04:53:00 .. 2026-09-27T12:23:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.075, long_above 0.5242, short_below 0.4698, median 0.5011. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | +0.49% | +0.77 | +4.38% | 544 |
| buy and hold | +11.13% | +10.74 | +5.03% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -5.75% .. +5.68%) | +0.08% | +0.12 | | |

The random null enters at the strategy's rate (0.0592 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 54% of its seeds on net return, 52% on net Sharpe and 54% on gross return.
