# Evaluation report - dev split - run `20261204T082905Z-ff914f88-dirty-e12f276b-default__f-8__s12-2107e4`

n = 14851 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 10875 | 11596 | 12168 |
| n_eff of the scored moves (n scored // bars ahead) | 1087 | 773 | 608 |
| true up-rate | 0.4951 | 0.4972 | 0.5001 |
| calls up (predicted up-rate) | 0.4366 | 0.4521 | 0.4661 |
| accuracy | 0.5264 | 0.5391 | 0.5348 |
| balanced accuracy | 0.5258 | 0.5388 | 0.5348 |
| precision (up) | 0.5246 | 0.5401 | 0.5374 |
| recall / sensitivity (up) | 0.4627 | 0.4912 | 0.5009 |
| specificity (down) | 0.5890 | 0.5864 | 0.5686 |
| F1 (up) | 0.4917 | 0.5145 | 0.5185 |
| MCC | 0.0520 | 0.0780 | 0.0697 |
| AUC | 0.5412 | 0.5549 | 0.5542 |
| AUC unmasked (every bar that moved, no deadband) | 0.5371 | 0.5437 | 0.5474 |
| Brier | 0.2488 | 0.2482 | 0.2483 |
| ECE (positive class) | 0.0093 | 0.0189 | 0.0155 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0049 | 0.0028 | 0.0001 |
| TP / FP / TN / FN | 2491 / 2257 / 3234 / 2893 | 2832 / 2411 / 3419 / 2934 | 3048 / 2624 / 3459 / 3037 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | 0.4669 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | 0.0715 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | 0.5438 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | 0.2498 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | 0.0341 | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3491 | 0.4669 | 0.4361 |
| Gaussian readout of the raw heads: MCC | 0.0560 | 0.0715 | 0.0466 |
| Gaussian readout of the raw heads: AUC | 0.5347 | 0.5438 | 0.5298 |
| Gaussian readout of the raw heads: Brier | 0.2508 | 0.2495 | 0.2533 |
| Gaussian readout of the raw heads: ECE | 0.0258 | 0.0167 | 0.0466 |

beta = 0 for h0, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 161.21 | 196.81 | 225.48 |
| RMSE ($), raw heads | 162.79 | 198.19 | 229.31 |
| RMSE ($), zero prediction | 161.21 | 196.83 | 225.48 |
| MAE ($), served | 107.19 | 131.44 | 152.61 |
| MAE ($), raw heads | 108.23 | 132.13 | 155.30 |
| MAE ($), zero prediction | 107.19 | 131.49 | 152.61 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | 0.0003 | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0197 | -0.0138 | -0.0342 |
| EV, served | n/a (beta = 0: served delta is 0) | 0.0003 | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0184 | -0.0138 | -0.0310 |
| corr, Pearson, raw heads (the same for served while beta > 0) | 0.0127 | 0.0279 | 0.0323 |
| corr, Spearman, raw heads | 0.0445 | 0.0563 | 0.0446 |
| mean predicted ($), served | 0.00 | -0.07 | 0.00 |
| mean predicted ($), raw heads | -5.94 | -1.89 | -13.16 |
| mean realised ($) | -0.20 | -0.33 | -0.49 |
| share predicted up, raw heads | 0.3406 | 0.4626 | 0.4438 |
| share realised up | 0.4961 | 0.4963 | 0.4984 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0359 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 80.54 | 98.69 | 113.42 |
| CRPSS vs constant variance | 0.0078 | 0.0074 | 0.0103 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0318 | 0.0278 | 0.0267 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0274 | 0.0231 | 0.0220 |
| NLL | 6.4699 | 6.7041 | 6.8279 |
| PIT KS | 0.0855 | 0.0753 | 0.0719 |
| var / err^2 Spearman | 0.3014 | 0.2787 | 0.2738 |
| coverage of the 90% interval | 0.8975 | 0.8991 | 0.9020 |
| width of the 90% interval ($) | 464.09 | 576.19 | 670.60 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0404 | [0.0072, 0.0771] | WORKS |
| h1 | 0.0455 | [0.0102, 0.0845] | WORKS |
| h2 | 0.0603 | [0.0198, 0.1016] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.036 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5548 | n/a (beta = 0: served delta is 0) | 0.5946 |
| abs(d h1) <= abs(d h2) | 0.6993 | n/a (beta = 0: served delta is 0) | 0.5768 |
| full chain h0 <= h1 <= h2 | 0.3498 | n/a (beta = 0: served delta is 0) | 0.3117 |

beta = 0 for h0, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7251 | 0.7336 | 0.6454 | 0.5111 |
| expected if the two signs were independent | 0.5282 | 0.5051 | 0.5060 | 0.3242 |

- P(up) unanimity (all three horizons call the same side): 0.8828

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | 0.0520 vs 0.0366 (+0.0155): beats, noise (boot z +1.61) | 0.0780 vs 0.0515 (+0.0265): beats (boot z +2.28) | 0.0697 vs 0.0705 (-0.0008): does not beat, noise (boot z -0.07) |
| logreg_lags | direction/auc | 0.5412 vs 0.5362 (+0.0050): beats, noise (boot z +1.18) | 0.5549 vs 0.5473 (+0.0076): beats, noise (boot z +1.44) | 0.5542 vs 0.5464 (+0.0079): beats, noise (boot z +1.43) |
| logreg_lags | direction/brier | 0.2488 vs 0.2487 (-0.0001): does not beat, noise (DM z -0.37) | 0.2482 vs 0.2482 (+0.0000): beats, noise (DM z +0.10) | 0.2483 vs 0.2483 (+0.0000): beats, noise (DM z +0.01) |
| logreg_lags | direction/ece_pos | 0.0093 vs 0.0079 (-0.0014): does not beat, noise (boot z -0.14) | 0.0189 vs 0.0030 (-0.0159): does not beat, noise (boot z -1.42) | 0.0155 vs 0.0092 (-0.0063): does not beat, noise (boot z -1.03) |
| logreg_lags | direction/acc | 0.5264 vs 0.5189 (+0.0075): beats, noise (DM z +1.55) | 0.5391 vs 0.5259 (+0.0132): beats (DM z +2.26) | 0.5348 vs 0.5352 (-0.0004): does not beat, noise (DM z -0.08) |
| logreg_lags | direction/bal_acc | 0.5258 vs 0.5179 (+0.0079): beats, noise (boot z +1.66) | 0.5388 vs 0.5255 (+0.0133): beats (boot z +2.31) | 0.5348 vs 0.5352 (-0.0004): does not beat, noise (boot z -0.08) |
| contrarian | direction/mcc | 0.0520 vs 0.0290 (+0.0230): beats, noise (boot z +1.10) | 0.0780 vs 0.0274 (+0.0506): beats (boot z +2.49) | 0.0697 vs 0.0512 (+0.0185): beats, noise (boot z +1.01) |
| contrarian | direction/auc | 0.5412 vs 0.5276 (+0.0137): beats, noise (boot z +1.12) | 0.5549 vs 0.5296 (+0.0254): beats (boot z +2.18) | 0.5542 vs 0.5395 (+0.0147): beats, noise (boot z +1.44) |
| contrarian | direction/brier | 0.2488 vs 0.2492 (+0.0004): beats, noise (DM z +0.88) | 0.2482 vs 0.2490 (+0.0009): beats, noise (DM z +1.66) | 0.2483 vs 0.2486 (+0.0003): beats, noise (DM z +0.64) |
| contrarian | direction/ece_pos | 0.0093 vs 0.0040 (-0.0052): does not beat, noise (boot z -0.61) | 0.0189 vs 0.0101 (-0.0089): does not beat, noise (boot z -0.64) | 0.0155 vs 0.0046 (-0.0109): does not beat, noise (boot z -1.08) |
| contrarian | direction/acc | 0.5264 vs 0.5153 (+0.0111): beats, noise (DM z +1.14) | 0.5391 vs 0.5140 (+0.0251): beats (DM z +2.56) | 0.5348 vs 0.5255 (+0.0093): beats, noise (DM z +1.01) |
| contrarian | direction/bal_acc | 0.5258 vs 0.5139 (+0.0119): beats, noise (boot z +1.16) | 0.5388 vs 0.5135 (+0.0253): beats (boot z +2.50) | 0.5348 vs 0.5255 (+0.0093): beats, noise (boot z +1.01) |
| class_prior | direction/mcc | 0.0520 vs 0.0000 (+0.0520): beats (boot z +2.35) | 0.0780 vs 0.0000 (+0.0780): beats (boot z +2.96) | 0.0697 vs 0.0000 (+0.0697): beats (boot z +2.45) |
| class_prior | direction/auc | 0.5412 vs 0.5000 (+0.0412): beats (boot z +3.16) | 0.5549 vs 0.5000 (+0.0549): beats (boot z +3.52) | 0.5542 vs 0.5000 (+0.0542): beats (boot z +3.17) |
| class_prior | direction/brier | 0.2488 vs 0.2500 (+0.0012): beats (DM z +2.37) | 0.2482 vs 0.2500 (+0.0018): beats (DM z +2.90) | 0.2483 vs 0.2500 (+0.0017): beats (DM z +2.71) |
| class_prior | direction/ece_pos | 0.0093 vs 0.0004 (-0.0088): does not beat, noise (boot z -1.12) | 0.0189 vs 0.0013 (-0.0177): does not beat, noise (boot z -1.52) | 0.0155 vs 0.0017 (-0.0138): does not beat, noise (boot z -1.25) |
| class_prior | direction/acc | 0.5264 vs 0.5049 (+0.0215): beats, noise (DM z +1.41) | 0.5391 vs 0.5028 (+0.0363): beats (DM z +2.03) | 0.5348 vs 0.4999 (+0.0348): beats, noise (DM z +1.73) |
| class_prior | direction/bal_acc | 0.5258 vs 0.5000 (+0.0258): beats (boot z +2.35) | 0.5388 vs 0.5000 (+0.0388): beats (boot z +2.97) | 0.5348 vs 0.5000 (+0.0348): beats (boot z +2.45) |
| zero_delta | delta/rmse | 161.21 vs 161.21 (+0.00, +0.00%): does not beat | 196.81 vs 196.83 (+0.03, +0.01%): beats, noise (DM z +1.01) | 225.48 vs 225.48 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 107.19 vs 107.19 (+0.00, +0.00%): does not beat | 131.44 vs 131.49 (+0.05, +0.04%): beats (DM z +2.22) | 152.61 vs 152.61 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 161.21 vs 161.23 (+0.02, +0.02%): beats, noise (DM z +0.34) | 196.81 vs 196.88 (+0.07, +0.04%): beats, noise (DM z +0.53) | 225.48 vs 225.55 (+0.07, +0.03%): beats, noise (DM z +0.34) |
| mean_delta | delta/mae | 107.19 vs 107.20 (+0.01, +0.01%): beats, noise (DM z +0.16) | 131.44 vs 131.52 (+0.08, +0.06%): beats, noise (DM z +0.69) | 152.61 vs 152.67 (+0.06, +0.04%): beats, noise (DM z +0.38) |
| const_var | variance/crps | 80.54 vs 81.17 (+0.63, +0.78%): beats (DM z +2.54) | 98.69 vs 99.43 (+0.74, +0.74%): beats, noise (DM z +1.90) | 113.42 vs 114.59 (+1.18, +1.03%): beats (DM z +2.59) |
| const_var | variance/nll | 6.4699 vs 6.5025 (+0.0326): beats (DM z +2.53) | 6.7041 vs 6.7024 (-0.0017): does not beat, noise (DM z -0.06) | 6.8279 vs 6.8381 (+0.0102): beats, noise (DM z +0.38) |
| const_var | variance/pit_ks | 0.0855 vs 0.0728 (-0.0126): does not beat, noise (boot z -1.53) | 0.0753 vs 0.0729 (-0.0025): does not beat, noise (boot z -0.23) | 0.0719 vs 0.0670 (-0.0050): does not beat, noise (boot z -0.41) |
| const_var | variance/corr_var_err2_spearman | 0.3014 vs 0.0000 (+0.3014): beats (boot z +11.43) | 0.2787 vs 0.0000 (+0.2787): beats (boot z +9.64) | 0.2738 vs 0.0000 (+0.2738): beats (boot z +8.99) |
| rv_gauss | variance/crps | 80.54 vs 78.95 (-1.59, -2.02%): does not beat, significantly worse (DM z -6.31) | 98.69 vs 97.13 (-1.56, -1.61%): does not beat, significantly worse (DM z -4.76) | 113.42 vs 112.07 (-1.34, -1.20%): does not beat, significantly worse (DM z -3.20) |
| rv_gauss | variance/nll | 6.4699 vs 6.6325 (+0.1626): beats (DM z +2.00) | 6.7041 vs 6.8984 (+0.1943): beats, noise (DM z +1.94) | 6.8279 vs 7.0799 (+0.2521): beats, noise (DM z +1.80) |
| rv_gauss | variance/pit_ks | 0.0855 vs 0.0226 (-0.0629): does not beat, significantly worse (boot z -8.72) | 0.0753 vs 0.0235 (-0.0519): does not beat, significantly worse (boot z -6.22) | 0.0719 vs 0.0252 (-0.0467): does not beat, significantly worse (boot z -4.49) |
| rv_gauss | variance/corr_var_err2_spearman | 0.3014 vs 0.3097 (-0.0084): does not beat, noise (boot z -1.05) | 0.2787 vs 0.2883 (-0.0096): does not beat, noise (boot z -0.92) | 0.2738 vs 0.2982 (-0.0243): does not beat, noise (boot z -1.77) |
| har | variance/crps | 80.54 vs 78.59 (-1.95, -2.48%): does not beat, significantly worse (DM z -8.54) | 98.69 vs 96.66 (-2.03, -2.10%): does not beat, significantly worse (DM z -6.88) | 113.42 vs 111.54 (-1.88, -1.69%): does not beat, significantly worse (DM z -5.00) |
| har | variance/nll | 6.4699 vs 6.5944 (+0.1245): beats, noise (DM z +1.50) | 6.7041 vs 6.8604 (+0.1564): beats, noise (DM z +1.50) | 6.8279 vs 7.0353 (+0.2075): beats, noise (DM z +1.48) |
| har | variance/pit_ks | 0.0855 vs 0.0166 (-0.0689): does not beat, significantly worse (boot z -13.37) | 0.0753 vs 0.0160 (-0.0593): does not beat, significantly worse (boot z -10.61) | 0.0719 vs 0.0159 (-0.0560): does not beat, significantly worse (boot z -6.87) |
| har | variance/corr_var_err2_spearman | 0.3014 vs 0.3117 (-0.0103): does not beat, noise (boot z -1.19) | 0.2787 vs 0.2856 (-0.0069): does not beat, noise (boot z -0.65) | 0.2738 vs 0.2930 (-0.0192): does not beat, noise (boot z -1.37) |

## Backtest (costs included)

- n_trades: 364
- total_return: -0.0218
- sharpe_net: -2.0754
- sharpe_gross: -2.0754
- sortino: -2.7999
- max_drawdown: 0.0646
- hit_rate: 0.5357
- hit_rate_gross: 0.5357
- profit_factor: 0.9447
- avg_hold_bars: 12.9396
- exposure: 0.3172
- turnover: 726.2504
- fees_paid: 0.0000
- traded_notional: 7262265.1298
- breakeven_cost_bps: -0.5991
- gross_edge_per_trade_bps: -0.5640
- costs_paid: 0.0000
- gross_pnl: -217.5478
- net_pnl: -217.5478

## Training health

8 epoch(s). Pre-clip gradient norm maximum over the run: main 97.9729, indicator 489.8978 (clip 20).
Clipped steps over the run: main 7.0000, indicator 11.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 81.3160 / 26.9287 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3150.0000 / 3478.0000 / 3661.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 3.7849 / 2.4089 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3131.0000 / 3454.0000 / 3682.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 10.6504 / 10.9365 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3179.0000 / 3509.0000 / 3700.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 6.5625 / 6.0311 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 3782.0000 / 4197.0000 / 4455.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 27.4328 / 52.1773 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3126.0000 / 3468.0000 / 3695.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 97.9729 / 489.8978 | 1.0000 / 1.0000 | 2.3% / 2.3% | 0.0000 | 3157.0000 / 3401.0000 / 3619.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.3270 / 47.0403 | 1.0000 / 2.0000 | 2.3% / 4.7% | 0.0000 | 3276.0000 / 3621.0000 / 3798.0000 | 0.0000 / 0.0000 / 0.0000 |
| 7 | 38.9475 / 85.8431 | 3.0000 / 6.0000 | 7.0% / 14.0% | 0.0000 | 3180.0000 / 3463.0000 / 3696.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.890 (corr skip/tower=0.448), h1=0.920 (corr skip/tower=0.203), h2=0.854 (corr skip/tower=0.504).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -8 (TimeSeriesSplit fold 3, 10 usable folds); this report scores the fold's out-of-sample block: 14851 sequences, 2026-03-15T13:35:00 .. 2026-03-25T21:05:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 1.218, long_above 0.5308, short_below 0.4733, median 0.4979. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -2.18% | -2.08 | +6.46% | 364 |
| buy and hold | -0.69% | -0.23 | +11.27% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -9.21% .. +9.10%) | +0.17% | +0.22 | | |

The random null enters at the strategy's rate (0.0359 per flat bar), holds 13 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 30% of its seeds on net return, 33% on net Sharpe and 30% on gross return.
