# Evaluation report - test split - run `20261202T202922Z-d1f6fa93-34f53647-G_F3`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.2932 | 0.7973 | 0.2688 |
| accuracy | 0.5087 | 0.4931 | 0.4946 |
| balanced accuracy | 0.5145 | 0.4843 | 0.5033 |
| precision (up) | 0.5386 | 0.5048 | 0.5250 |
| recall / sensitivity (up) | 0.3072 | 0.7821 | 0.2720 |
| specificity (down) | 0.7217 | 0.1866 | 0.7346 |
| F1 (up) | 0.3913 | 0.6136 | 0.3583 |
| MCC | 0.0318 | -0.0389 | 0.0074 |
| AUC | 0.5351 | 0.4854 | 0.5053 |
| Brier | 0.2510 | 0.2548 | 0.2546 |
| ECE (positive class) | 0.0509 | 0.0641 | 0.0571 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 844 / 723 / 1875 / 1903 | 2293 / 2249 / 516 / 639 | 829 / 750 / 2076 / 2219 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.5463 | 0.8066 | 0.6336 |
| Gaussian readout of the raw heads: MCC | -0.1201 | -0.0603 | -0.0879 |
| Gaussian readout of the raw heads: AUC | 0.4349 | 0.4379 | 0.4408 |
| Gaussian readout of the raw heads: Brier | 0.2583 | 0.2576 | 0.2609 |
| Gaussian readout of the raw heads: ECE | 0.1037 | 0.0698 | 0.1001 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 200.15 | 239.91 | 276.30 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 149.07 | 179.02 | 205.96 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0406 | -0.0325 | -0.0542 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0416 | -0.0319 | -0.0564 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0977 | -0.0853 | -0.1217 |
| corr, Spearman, raw heads | -0.1137 | -0.0958 | -0.1179 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 6.46 | 20.55 | 11.61 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.5623 | 0.8134 | 0.6429 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.17 | 127.31 | 145.33 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6641 | 6.8376 | 6.9740 |
| PIT KS | 0.0493 | 0.0399 | 0.0433 |
| var / err^2 Spearman | 0.2256 | 0.2303 | 0.2153 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0572 | [0.0116, 0.0993] | WORKS |
| h1 | 0.0070 | [-0.0372, 0.0524] | NOISE |
| h2 | 0.0015 | [-0.0440, 0.0479] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6754 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.6761 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.3726 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3841 | 0.8310 | 0.4189 | 0.1310 |
| expected if the two signs were independent | 0.4735 | 0.6943 | 0.4338 | 0.1261 |

- P(up) unanimity (all three horizons call the same side): 0.0996
