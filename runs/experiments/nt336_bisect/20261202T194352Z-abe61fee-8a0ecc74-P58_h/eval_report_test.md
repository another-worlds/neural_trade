# Evaluation report - test split - run `20261202T194352Z-abe61fee-8a0ecc74-P58_h`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3446 | 0.7290 | 0.3410 |
| accuracy | 0.5179 | 0.4750 | 0.5160 |
| balanced accuracy | 0.5222 | 0.4682 | 0.5220 |
| precision (up) | 0.5461 | 0.4929 | 0.5512 |
| recall / sensitivity (up) | 0.3662 | 0.6982 | 0.3622 |
| specificity (down) | 0.6782 | 0.2383 | 0.6819 |
| F1 (up) | 0.4384 | 0.5778 | 0.4371 |
| MCC | 0.0467 | -0.0714 | 0.0465 |
| AUC | 0.5463 | 0.4584 | 0.5376 |
| Brier | 0.2500 | 0.2500 | 0.2495 |
| ECE (positive class) | 0.0177 | 0.0251 | 0.0269 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1006 / 836 / 1762 / 1741 | 2047 / 2106 / 659 / 885 | 1104 / 899 / 1927 / 1944 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.4930 | 0.3716 | 0.5352 |
| Gaussian readout of the raw heads: MCC | -0.1230 | -0.0731 | -0.1144 |
| Gaussian readout of the raw heads: AUC | 0.4272 | 0.4454 | 0.4316 |
| Gaussian readout of the raw heads: Brier | 0.2605 | 0.2549 | 0.2634 |
| Gaussian readout of the raw heads: ECE | 0.1120 | 0.0682 | 0.1186 |


**No usable direction signal on h0, h1**: the temperature fit ended at a search bound (no interior NLL minimum), so the calibrated P(up) there is a constant and the calibrated rows above carry no information; strategies reading P(up) stay flat on it (D-066).
beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 201.19 | 239.53 | 278.58 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 150.01 | 178.23 | 207.30 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0514 | -0.0293 | -0.0717 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0521 | -0.0267 | -0.0736 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.1106 | -0.1021 | -0.1519 |
| corr, Spearman, raw heads | -0.1235 | -0.1117 | -0.1404 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 2.68 | -5.98 | 7.85 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5066 | 0.3755 | 0.5477 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.36 | 127.53 | 145.58 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6670 | 6.8410 | 6.9772 |
| PIT KS | 0.0546 | 0.0467 | 0.0466 |
| var / err^2 Spearman | 0.2221 | 0.2276 | 0.2073 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0577 | [0.0143, 0.1003] | WORKS |
| h1 | -0.0068 | [-0.0486, 0.0336] | NOISE |
| h2 | 0.0493 | [0.0079, 0.0922] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.3614 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8449 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2569 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.2814 | 0.5410 | 0.4299 | 0.0575 |
| expected if the two signs were independent | 0.4977 | 0.4386 | 0.4844 | 0.0684 |

- P(up) unanimity (all three horizons call the same side): 0.1036
