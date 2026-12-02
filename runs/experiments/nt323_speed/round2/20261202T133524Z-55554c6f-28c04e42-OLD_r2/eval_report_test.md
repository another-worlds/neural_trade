# Evaluation report - test split - run `20261202T133524Z-55554c6f-28c04e42-OLD_r2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2391 | 0.9012 | 0.1532 |
| accuracy | 0.5104 | 0.5004 | 0.4954 |
| balanced accuracy | 0.5177 | 0.4887 | 0.5085 |
| precision (up) | 0.5509 | 0.5084 | 0.5467 |
| recall / sensitivity (up) | 0.2563 | 0.8902 | 0.1614 |
| specificity (down) | 0.7791 | 0.0872 | 0.8556 |
| F1 (up) | 0.3498 | 0.6472 | 0.2492 |
| MCC | 0.0414 | -0.0380 | 0.0236 |
| AUC | 0.5342 | 0.4920 | 0.5024 |
| Brier | 0.2499 | 0.2500 | 0.2513 |
| ECE (positive class) | 0.0149 | 0.0145 | 0.0377 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 704 / 574 / 2024 / 2043 | 2610 / 2524 / 241 / 322 | 492 / 408 / 2418 / 2556 |
| Gaussian readout: calls up | 0.3308 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | -0.0992 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4348 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2501 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0524 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3308 | 0.3549 | 0.5776 |
| Gaussian readout of the raw heads: MCC | -0.0992 | -0.0981 | -0.0770 |
| Gaussian readout of the raw heads: AUC | 0.4348 | 0.4360 | 0.4410 |
| Gaussian readout of the raw heads: Brier | 0.2536 | 0.2550 | 0.2555 |
| Gaussian readout of the raw heads: ECE | 0.0760 | 0.0778 | 0.0687 |


**No usable direction signal on h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.27 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.04 | 239.39 | 273.72 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.70 | 175.66 | 199.93 |
| MAE ($), raw heads | 147.22 | 178.19 | 203.18 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0006 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0188 | -0.0280 | -0.0346 |
| EV, served | -0.0005 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0175 | -0.0266 | -0.0352 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0955 | -0.1229 | -0.1453 |
| corr, Spearman, raw heads | -0.1177 | -0.1235 | -0.1118 |
| mean predicted ($), served | -0.12 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -3.05 | -3.62 | 1.58 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.3383 | 0.3437 | 0.5886 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0405 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.25 | 127.54 | 145.54 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6657 | 6.8431 | 6.9765 |
| PIT KS | 0.0493 | 0.0470 | 0.0483 |
| var / err^2 Spearman | 0.2256 | 0.2320 | 0.2184 |
| coverage of the 90% interval | 0.9034 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 645.03 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0324 | [-0.0096, 0.0801] | NOISE |
| h1 | 0.0068 | [-0.0374, 0.0538] | NOISE |
| h2 | 0.0007 | [-0.0500, 0.0477] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.040 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6329 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6126 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3029 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5014 | 0.3701 | 0.4583 | 0.0717 |
| expected if the two signs were independent | 0.5878 | 0.3716 | 0.4385 | 0.0663 |

- P(up) unanimity (all three horizons call the same side): 0.0529
