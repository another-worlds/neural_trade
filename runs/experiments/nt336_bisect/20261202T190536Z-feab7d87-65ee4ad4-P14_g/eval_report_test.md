# Evaluation report - test split - run `20261202T190536Z-feab7d87-65ee4ad4-P14_g`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3435 | 0.6437 | 0.1866 |
| accuracy | 0.5164 | 0.4750 | 0.5121 |
| balanced accuracy | 0.5207 | 0.4708 | 0.5240 |
| precision (up) | 0.5441 | 0.4920 | 0.5830 |
| recall / sensitivity (up) | 0.3637 | 0.6153 | 0.2096 |
| specificity (down) | 0.6778 | 0.3262 | 0.8383 |
| F1 (up) | 0.4360 | 0.5467 | 0.3084 |
| MCC | 0.0437 | -0.0610 | 0.0615 |
| AUC | 0.5443 | 0.4633 | 0.5278 |
| Brier | 0.2494 | 0.2585 | 0.2533 |
| ECE (positive class) | 0.0380 | 0.0784 | 0.0599 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 999 / 837 / 1761 / 1748 | 1804 / 1863 / 902 / 1128 | 639 / 457 / 2369 / 2409 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4105 | 0.4857 | 0.4089 |
| Gaussian readout of the raw heads: MCC | -0.1062 | -0.1216 | -0.0543 |
| Gaussian readout of the raw heads: AUC | 0.4310 | 0.4275 | 0.4543 |
| Gaussian readout of the raw heads: Brier | 0.2580 | 0.2601 | 0.2592 |
| Gaussian readout of the raw heads: ECE | 0.0927 | 0.1029 | 0.0772 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.06 | 243.14 | 277.25 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.82 | 181.10 | 206.06 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0396 | -0.0605 | -0.0614 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0371 | -0.0552 | -0.0550 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0978 | -0.1157 | -0.1131 |
| corr, Spearman, raw heads | -0.1172 | -0.1320 | -0.0909 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -5.44 | -10.40 | -12.71 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4183 | 0.4900 | 0.4258 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.92 | 127.51 | 145.46 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6576 | 6.8411 | 6.9716 |
| PIT KS | 0.0469 | 0.0500 | 0.0490 |
| var / err^2 Spearman | 0.2468 | 0.2477 | 0.2250 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0605 | [0.0180, 0.1002] | WORKS |
| h1 | -0.0253 | [-0.0711, 0.0281] | NOISE |
| h2 | 0.0161 | [-0.0252, 0.0531] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6581 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.5851 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3010 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3966 | 0.6710 | 0.4775 | 0.1417 |
| expected if the two signs were independent | 0.5279 | 0.4968 | 0.5471 | 0.1103 |

- P(up) unanimity (all three horizons call the same side): 0.1418
