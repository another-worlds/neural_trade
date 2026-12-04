# Evaluation report - dev split - run `20261204T072716Z-b8da0d32-f75eb594-default__f-2__s11-1cc8e6`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 4965 | 5381 | 5650 |
| n_eff of the scored moves (n scored // bars ahead) | 496 | 358 | 282 |
| true up-rate | 0.4634 | 0.4620 | 0.4664 |
| calls up (predicted up-rate) | 0.7257 | 0.7491 | 0.8404 |
| accuracy | 0.4767 | 0.4746 | 0.4788 |
| balanced accuracy | 0.4932 | 0.4935 | 0.5017 |
| precision (up) | 0.4588 | 0.4577 | 0.4674 |
| recall / sensitivity (up) | 0.7184 | 0.7422 | 0.8421 |
| specificity (down) | 0.2680 | 0.2449 | 0.1612 |
| F1 (up) | 0.5600 | 0.5662 | 0.6011 |
| MCC | -0.0152 | -0.0149 | 0.0045 |
| AUC | 0.5009 | 0.5009 | 0.5080 |
| AUC unmasked (every bar that moved, no deadband) | 0.5018 | 0.5015 | 0.5113 |
| Brier | 0.2505 | 0.2500 | 0.2500 |
| ECE (positive class) | 0.0413 | 0.0380 | 0.0337 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0366 | 0.0380 | 0.0336 |
| TP / FP / TN / FN | 1653 / 1950 / 714 / 648 | 1845 / 2186 / 709 / 641 | 2219 / 2529 / 486 / 416 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5223 | 0.7257 | 0.6761 |
| Gaussian readout of the raw heads: MCC | -0.0079 | 0.0083 | 0.0223 |
| Gaussian readout of the raw heads: AUC | 0.5043 | 0.5181 | 0.5271 |
| Gaussian readout of the raw heads: Brier | 0.2514 | 0.2538 | 0.2541 |
| Gaussian readout of the raw heads: ECE | 0.0439 | 0.0675 | 0.0732 |


**No usable direction signal on h1, h2**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 219.46 | 270.05 | 317.32 |
| RMSE ($), raw heads | 220.93 | 272.71 | 319.82 |
| RMSE ($), zero prediction | 219.46 | 270.05 | 317.32 |
| MAE ($), served | 149.54 | 182.77 | 213.96 |
| MAE ($), raw heads | 150.05 | 184.79 | 215.59 |
| MAE ($), zero prediction | 149.54 | 182.77 | 213.96 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0134 | -0.0198 | -0.0158 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0144 | -0.0148 | -0.0094 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0417 | -0.0502 | -0.0105 |
| corr, Spearman, raw heads | 0.0179 | -0.0030 | 0.0511 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -2.38 | 8.87 | 11.82 |
| mean realised ($) | -10.99 | -16.34 | -21.63 |
| share predicted up, raw heads | 0.5788 | 0.7138 | 0.7023 |
| share realised up | 0.4823 | 0.4779 | 0.4780 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 109.26 | 133.98 | 157.03 |
| CRPSS vs constant variance | 0.0457 | 0.0437 | 0.0432 |
| CRPSS of the HAR forecast (har) vs constant variance | 0.0424 | 0.0365 | 0.0308 |
| CRPSS of the trailing-volatility Gaussian (rv_gauss) vs constant variance | 0.0522 | 0.0494 | 0.0493 |
| NLL | 6.6339 | 6.8790 | 7.0301 |
| PIT KS | 0.0672 | 0.0438 | 0.0391 |
| var / err^2 Spearman | 0.4581 | 0.4438 | 0.4419 |
| coverage of the 90% interval | 0.9232 | 0.9279 | 0.9250 |
| width of the 90% interval ($) | 733.91 | 910.25 | 1047.26 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0109 | [-0.0505, 0.0599] | NOISE |
| h1 | 0.0091 | [-0.0437, 0.0584] | NOISE |
| h2 | -0.0063 | [-0.0628, 0.0551] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6475 | n/a (beta = 0: served delta is 0) | 0.6074 |
| abs(d h1) <= abs(d h2) | 0.6218 | n/a (beta = 0: served delta is 0) | 0.5966 |
| full chain h0 <= h1 <= h2 | 0.3293 | n/a (beta = 0: served delta is 0) | 0.3308 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.7235 | 0.6588 | 0.7922 | 0.4642 |
| expected if the two signs were independent | 0.5414 | 0.6194 | 0.6448 | 0.3422 |

- P(up) unanimity (all three horizons call the same side): 0.8599

## Against baselines (fit on the training block)

Each cell: model vs baseline, the margin (positive = the model is better) and the verdict. "noise": |z| < 1.96, so the ordering is not established; "significantly worse": the model loses with z <= -1.96. "DM z": Diebold-Mariano test of the per-sample loss difference (RMSE and skill, MAE, Brier, accuracy, CRPS, NLL) with a Bartlett (Newey-West) long-run variance, lag 2 x bars ahead. "boot z": the margin over its standard error in a paired moving-block bootstrap (blocks of max(80, 4 x the longest horizon) bars, 500 resamples; MCC, AUC, balanced accuracy, ECE, EV, corr, PIT KS, var / err^2 Spearman). Rows that only restate the RMSE verdict for a constant prediction (EV, corr and skill against zero_delta / mean_delta) are left out; the JSON keeps every verdict.

| baseline | metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|---|
| logreg_lags | direction/mcc | -0.0152 vs -0.0196 (+0.0044): beats, noise (boot z +0.15) | -0.0149 vs -0.0258 (+0.0109): beats, noise (boot z +0.31) | 0.0045 vs -0.0067 (+0.0112): beats, noise (boot z +0.29) |
| logreg_lags | direction/auc | 0.5009 vs 0.4973 (+0.0036): beats, noise (boot z +0.41) | 0.5009 vs 0.4916 (+0.0093): beats, noise (boot z +0.69) | 0.5080 vs 0.4990 (+0.0090): beats, noise (boot z +0.57) |
| logreg_lags | direction/brier | 0.2505 vs 0.2518 (+0.0013): beats, noise (DM z +1.13) | 0.2500 vs 0.2515 (+0.0015): beats, noise (DM z +1.25) | 0.2500 vs 0.2514 (+0.0014): beats, noise (DM z +1.46) |
| logreg_lags | direction/ece_pos | 0.0413 vs 0.0398 (-0.0015): does not beat, noise (boot z -0.13) | 0.0380 vs 0.0413 (+0.0033): beats, noise (boot z +0.28) | 0.0337 vs 0.0389 (+0.0053): beats, noise (boot z +0.66) |
| logreg_lags | direction/acc | 0.4767 vs 0.4959 (-0.0191): does not beat, noise (DM z -1.06) | 0.4746 vs 0.4912 (-0.0165): does not beat, noise (DM z -0.82) | 0.4788 vs 0.4966 (-0.0179): does not beat, noise (DM z -0.77) |
| logreg_lags | direction/bal_acc | 0.4932 vs 0.4903 (+0.0029): beats, noise (boot z +0.20) | 0.4935 vs 0.4871 (+0.0064): beats, noise (boot z +0.38) | 0.5017 vs 0.4966 (+0.0050): beats, noise (boot z +0.29) |
| contrarian | direction/mcc | -0.0152 vs -0.0235 (+0.0083): beats, noise (boot z +0.29) | -0.0149 vs 0.0009 (-0.0158): does not beat, noise (boot z -0.50) | 0.0045 vs 0.0245 (-0.0199): does not beat, noise (boot z -0.55) |
| contrarian | direction/auc | 0.5009 vs 0.4998 (+0.0011): beats, noise (boot z +0.13) | 0.5009 vs 0.4962 (+0.0046): beats, noise (boot z +0.40) | 0.5080 vs 0.5111 (-0.0031): does not beat, noise (boot z -0.18) |
| contrarian | direction/brier | 0.2505 vs 0.2513 (+0.0008): beats, noise (DM z +0.91) | 0.2500 vs 0.2511 (+0.0011): beats, noise (DM z +1.02) | 0.2500 vs 0.2505 (+0.0005): beats, noise (DM z +0.70) |
| contrarian | direction/ece_pos | 0.0413 vs 0.0407 (-0.0007): does not beat, noise (boot z -0.06) | 0.0380 vs 0.0412 (+0.0032): beats, noise (boot z +0.41) | 0.0337 vs 0.0370 (+0.0033): beats, noise (boot z +0.55) |
| contrarian | direction/acc | 0.4767 vs 0.4931 (-0.0163): does not beat, noise (DM z -0.97) | 0.4746 vs 0.5016 (-0.0269): does not beat, noise (DM z -1.42) | 0.4788 vs 0.5080 (-0.0292): does not beat, noise (DM z -1.39) |
| contrarian | direction/bal_acc | 0.4932 vs 0.4883 (+0.0049): beats, noise (boot z +0.36) | 0.4935 vs 0.5004 (-0.0069): does not beat, noise (boot z -0.46) | 0.5017 vs 0.5122 (-0.0105): does not beat, noise (boot z -0.62) |
| class_prior | direction/mcc | -0.0152 vs 0.0000 (-0.0152): does not beat, noise (boot z -0.52) | -0.0149 vs 0.0000 (-0.0149): does not beat, noise (boot z -0.48) | 0.0045 vs 0.0000 (+0.0045): beats, noise (boot z +0.14) |
| class_prior | direction/auc | 0.5009 vs 0.5000 (+0.0009): beats, noise (boot z +0.05) | 0.5009 vs 0.5000 (+0.0009): beats, noise (boot z +0.04) | 0.5080 vs 0.5000 (+0.0080): beats, noise (boot z +0.35) |
| class_prior | direction/brier | 0.2505 vs 0.2496 (-0.0009): does not beat, noise (DM z -1.58) | 0.2500 vs 0.2498 (-0.0002): does not beat, noise (DM z -1.70) | 0.2500 vs 0.2501 (+0.0001): beats, noise (DM z +1.42) |
| class_prior | direction/ece_pos | 0.0413 vs 0.0309 (-0.0104): does not beat, noise (boot z -1.82) | 0.0380 vs 0.0359 (-0.0021): does not beat, noise (boot z -0.41) | 0.0337 vs 0.0346 (+0.0009): beats, noise (boot z +0.21) |
| class_prior | direction/acc | 0.4767 vs 0.5366 (-0.0598): does not beat, noise (DM z -1.92) | 0.4746 vs 0.5380 (-0.0634): does not beat, noise (DM z -1.78) | 0.4788 vs 0.4664 (+0.0124): beats, noise (DM z +0.88) |
| class_prior | direction/bal_acc | 0.4932 vs 0.5000 (-0.0068): does not beat, noise (boot z -0.52) | 0.4935 vs 0.5000 (-0.0065): does not beat, noise (boot z -0.48) | 0.5017 vs 0.5000 (+0.0017): beats, noise (boot z +0.14) |
| zero_delta | delta/rmse | 219.46 vs 219.46 (+0.00, +0.00%): does not beat | 270.05 vs 270.05 (+0.00, +0.00%): does not beat | 317.32 vs 317.32 (+0.00, +0.00%): does not beat |
| zero_delta | delta/mae | 149.54 vs 149.54 (+0.00, +0.00%): does not beat | 182.77 vs 182.77 (+0.00, +0.00%): does not beat | 213.96 vs 213.96 (+0.00, +0.00%): does not beat |
| mean_delta | delta/rmse | 219.46 vs 219.53 (+0.07, +0.03%): beats, noise (DM z +1.51) | 270.05 vs 270.18 (+0.13, +0.05%): beats, noise (DM z +1.50) | 317.32 vs 317.51 (+0.19, +0.06%): beats, noise (DM z +1.50) |
| mean_delta | delta/mae | 149.54 vs 149.59 (+0.05, +0.03%): beats, noise (DM z +1.28) | 182.77 vs 182.86 (+0.10, +0.05%): beats, noise (DM z +1.35) | 213.96 vs 214.09 (+0.13, +0.06%): beats, noise (DM z +1.20) |
| const_var | variance/crps | 109.26 vs 114.49 (+5.23, +4.57%): beats (DM z +10.56) | 133.98 vs 140.10 (+6.12, +4.37%): beats (DM z +8.78) | 157.03 vs 164.11 (+7.09, +4.32%): beats (DM z +7.71) |
| const_var | variance/nll | 6.6339 vs 6.8110 (+0.1771): beats (DM z +8.18) | 6.8790 vs 7.0201 (+0.1411): beats (DM z +6.14) | 7.0301 vs 7.1849 (+0.1549): beats (DM z +5.82) |
| const_var | variance/pit_ks | 0.0672 vs 0.0957 (+0.0284): beats (boot z +4.34) | 0.0438 vs 0.1002 (+0.0564): beats (boot z +6.87) | 0.0391 vs 0.0955 (+0.0564): beats (boot z +5.23) |
| const_var | variance/corr_var_err2_spearman | 0.4581 vs 0.0000 (+0.4581): beats (boot z +14.49) | 0.4438 vs 0.0000 (+0.4438): beats (boot z +12.57) | 0.4419 vs 0.0000 (+0.4419): beats (boot z +11.30) |
| rv_gauss | variance/crps | 109.26 vs 108.51 (-0.75, -0.69%): does not beat, noise (DM z -1.88) | 133.98 vs 133.18 (-0.80, -0.60%): does not beat, noise (DM z -1.22) | 157.03 vs 156.02 (-1.01, -0.64%): does not beat, noise (DM z -1.08) |
| rv_gauss | variance/nll | 6.6339 vs 6.6733 (+0.0394): beats, noise (DM z +1.23) | 6.8790 vs 6.8798 (+0.0008): beats, noise (DM z +0.02) | 7.0301 vs 7.0188 (-0.0113): does not beat, noise (DM z -0.30) |
| rv_gauss | variance/pit_ks | 0.0672 vs 0.0291 (-0.0382): does not beat, significantly worse (boot z -3.69) | 0.0438 vs 0.0325 (-0.0113): does not beat, noise (boot z -1.00) | 0.0391 vs 0.0310 (-0.0080): does not beat, noise (boot z -0.97) |
| rv_gauss | variance/corr_var_err2_spearman | 0.4581 vs 0.4651 (-0.0070): does not beat, noise (boot z -0.88) | 0.4438 vs 0.4428 (+0.0009): beats, noise (boot z +0.11) | 0.4419 vs 0.4392 (+0.0027): beats, noise (boot z +0.25) |
| har | variance/crps | 109.26 vs 109.64 (+0.38, +0.34%): beats, noise (DM z +1.05) | 133.98 vs 134.99 (+1.01, +0.75%): beats (DM z +2.34) | 157.03 vs 159.06 (+2.03, +1.28%): beats (DM z +3.28) |
| har | variance/nll | 6.6339 vs 6.6778 (+0.0440): beats (DM z +2.20) | 6.8790 vs 6.9010 (+0.0220): beats, noise (DM z +1.16) | 7.0301 vs 7.0687 (+0.0387): beats (DM z +2.02) |
| har | variance/pit_ks | 0.0672 vs 0.0390 (-0.0282): does not beat, significantly worse (boot z -4.74) | 0.0438 vs 0.0423 (-0.0016): does not beat, noise (boot z -0.33) | 0.0391 vs 0.0513 (+0.0122): beats, noise (boot z +1.83) |
| har | variance/corr_var_err2_spearman | 0.4581 vs 0.4127 (+0.0454): beats (boot z +2.39) | 0.4438 vs 0.3879 (+0.0559): beats (boot z +2.43) | 0.4419 vs 0.3620 (+0.0799): beats (boot z +2.86) |

## Backtest (costs included)

- n_trades: 241
- total_return: -0.0371
- sharpe_net: -6.9706
- sharpe_gross: -6.9706
- sortino: -9.6276
- max_drawdown: 0.0629
- hit_rate: 0.5519
- hit_rate_gross: 0.5519
- profit_factor: 0.8632
- avg_hold_bars: 10.3527
- exposure: 0.3449
- turnover: 478.1899
- fees_paid: 0.0000
- traded_notional: 4781810.3543
- breakeven_cost_bps: -1.5520
- gross_edge_per_trade_bps: -1.5333
- costs_paid: 0.0000
- gross_pnl: -371.0667
- net_pnl: -371.0667

## Training health

7 epoch(s). Pre-clip gradient norm maximum over the run: main 120.4830, indicator 123.2041 (clip 20).
Clipped steps over the run: main 5.0000, indicator 10.0000.
Non-finite training steps over the run (the finite-gradient guard fired): 0.0000.

| epoch | grad norm max (main / indicator) | clipped steps (main / indicator) | clipped share (main / indicator) | non-finite steps | dir_n (h0/h1/h2) | var@floor (h0/h1/h2) |
|---|---|---|---|---|---|---|
| 0 | 20.3610 / 5.0417 | 1.0000 / 0.0000 | 1.1% / 0.0% | 0.0000 | 1648.0000 / 1774.0000 / 1835.0000 | 0.0000 / 0.0000 / 0.0000 |
| 1 | 5.4518 / 6.4677 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1645.0000 / 1723.0000 / 1848.0000 | 0.0000 / 0.0000 / 0.0000 |
| 2 | 11.1238 / 3.8269 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1641.0000 / 1770.0000 / 1791.0000 | 0.0000 / 0.0000 / 0.0000 |
| 3 | 7.4268 / 4.6265 | 0.0000 / 0.0000 | 0.0% / 0.0% | 0.0000 | 1637.0000 / 1760.0000 / 1827.0000 | 0.0000 / 0.0000 / 0.0000 |
| 4 | 11.5310 / 20.5295 | 0.0000 / 1.0000 | 0.0% / 1.1% | 0.0000 | 1647.0000 / 1768.0000 / 1833.0000 | 0.0000 / 0.0000 / 0.0000 |
| 5 | 120.4830 / 123.2041 | 3.0000 / 6.0000 | 3.3% / 6.7% | 0.0000 | 1605.0000 / 1715.0000 / 1816.0000 | 0.0000 / 0.0000 / 0.0000 |
| 6 | 20.3110 / 46.6971 | 1.0000 / 3.0000 | 1.1% / 3.3% | 0.0000 | 1647.0000 / 1752.0000 / 1807.0000 | 0.0000 / 0.0000 / 0.0000 |

No loss term ever masked a non-finite value.

### Training alarms (the monitor of NT-327; thresholds `configs/monitor_thresholds_v2.yaml`)

No detector fired; skipped (could not be evaluated): grad_share_low, grad_share_high.

DIRECTION_SKIP logit's covariance share of the direction-logit variance (validation block, skip_share + tower_share = 1, NT-110): h0=0.951 (corr skip/tower=0.026), h1=0.871 (corr skip/tower=0.086), h2=0.884 (corr skip/tower=0.157).

## Experiment engine: out-of-sample block and backtest

Role: **dev** (rows rank on it). Fold -2 (TimeSeriesSplit fold 4, 5 usable folds); this report scores the fold's out-of-sample block: 7236 sequences, 2025-10-31T05:58:00+00:00 .. 2025-11-05T06:33:00+00:00.

Strategy `calibrated_quantile`, knobs fitted on the calibration block only: var_scale 0.8369, long_above 0.5152, short_below 0.4915, median 0.5050. Costs per side: fee 0.0 bps + half-spread 0.0 bps + slippage 0.0 bps; fills at the next bar's open (next_open); stops on high_low; Sharpe annualised over 525600 periods per year at 1.0-minute bars (calendar '24/7').

| | net return | net Sharpe | max drawdown | trades |
|---|---|---|---|---|
| strategy | -3.71% | -6.97 | +6.29% | 241 |
| buy and hold | -7.22% | -10.83 | +11.06% | 1 |
| always flat | +0.00% | +0.00 | +0.00% | 0 |
| random null, mean of 100 seeds (p05 .. p95 of the net return: -4.00% .. +4.51%) | -0.03% | -0.05 | | |

The random null enters at the strategy's rate (0.0508 per flat bar), holds 10 bars and sizes each entry at the strategy's mean position size (1.000). The strategy beats 7% of its seeds on net return, 16% on net Sharpe and 7% on gross return.
