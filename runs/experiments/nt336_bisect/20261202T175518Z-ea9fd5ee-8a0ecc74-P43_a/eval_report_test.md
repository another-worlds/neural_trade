# Evaluation report - test split - run `20261202T175518Z-ea9fd5ee-8a0ecc74-P43_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3781 | 0.7418 | 0.1525 |
| accuracy | 0.5038 | 0.5166 | 0.4927 |
| balanced accuracy | 0.5072 | 0.5095 | 0.5058 |
| precision (up) | 0.5235 | 0.5211 | 0.5379 |
| recall / sensitivity (up) | 0.3851 | 0.7510 | 0.1581 |
| specificity (down) | 0.6293 | 0.2680 | 0.8535 |
| F1 (up) | 0.4438 | 0.6153 | 0.2444 |
| MCC | 0.0149 | 0.0217 | 0.0162 |
| AUC | 0.5170 | 0.5314 | 0.4850 |
| Brier | 0.2500 | 0.2500 | 0.2518 |
| ECE (positive class) | 0.0140 | 0.0165 | 0.0388 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1058 / 963 / 1635 / 1689 | 2202 / 2024 / 741 / 730 | 482 / 414 / 2412 / 2566 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.7607 | 0.7163 | 0.6605 |
| Gaussian readout of the raw heads: MCC | -0.0322 | -0.0735 | -0.0851 |
| Gaussian readout of the raw heads: AUC | 0.4709 | 0.4422 | 0.4483 |
| Gaussian readout of the raw heads: Brier | 0.2567 | 0.2567 | 0.2647 |
| Gaussian readout of the raw heads: ECE | 0.0658 | 0.0744 | 0.1140 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 198.75 | 239.09 | 278.36 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.50 | 178.57 | 208.78 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0260 | -0.0254 | -0.0700 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0237 | -0.0270 | -0.0716 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0201 | -0.0835 | -0.1073 |
| corr, Spearman, raw heads | -0.0371 | -0.1067 | -0.1093 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 17.66 | 11.00 | 19.13 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.7705 | 0.7291 | 0.6682 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 105.84 | 127.16 | 145.44 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6571 | 6.8375 | 6.9736 |
| PIT KS | 0.0415 | 0.0344 | 0.0455 |
| var / err^2 Spearman | 0.2490 | 0.2385 | 0.2165 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0327 | [-0.0131, 0.0750] | NOISE |
| h1 | 0.0486 | [0.0028, 0.0902] | WORKS |
| h2 | -0.0357 | [-0.0798, 0.0085] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.5431 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8719 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.5033 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4516 | 0.7217 | 0.3914 | 0.0908 |
| expected if the two signs were independent | 0.4341 | 0.6172 | 0.3821 | 0.0574 |

- P(up) unanimity (all three horizons call the same side): 0.1158
