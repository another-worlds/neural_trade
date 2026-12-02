# Evaluation report - test split - run `20261202T180531Z-d1f6fa93-34f53647-B_F2`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3319 | 0.8745 | 0.1902 |
| accuracy | 0.5066 | 0.5015 | 0.4959 |
| balanced accuracy | 0.5113 | 0.4905 | 0.5076 |
| precision (up) | 0.5310 | 0.5092 | 0.5389 |
| recall / sensitivity (up) | 0.3429 | 0.8653 | 0.1975 |
| specificity (down) | 0.6798 | 0.1157 | 0.8178 |
| F1 (up) | 0.4167 | 0.6411 | 0.2891 |
| MCC | 0.0241 | -0.0286 | 0.0194 |
| AUC | 0.5264 | 0.5054 | 0.4942 |
| Brier | 0.2519 | 0.2536 | 0.2579 |
| ECE (positive class) | 0.0507 | 0.0619 | 0.0654 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 942 / 832 / 1766 / 1805 | 2537 / 2445 / 320 / 395 | 602 / 515 / 2311 / 2446 |
| Gaussian readout: calls up | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.6653 | 0.7204 | 0.6311 |
| Gaussian readout of the raw heads: MCC | -0.1044 | -0.1058 | -0.0865 |
| Gaussian readout of the raw heads: AUC | 0.4405 | 0.4245 | 0.4505 |
| Gaussian readout of the raw heads: Brier | 0.2572 | 0.2564 | 0.2594 |
| Gaussian readout of the raw heads: ECE | 0.0909 | 0.0784 | 0.0945 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.21 | 236.10 | 269.11 |
| RMSE ($), raw heads | 199.39 | 239.66 | 275.87 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 148.47 | 178.65 | 205.36 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0326 | -0.0304 | -0.0509 |
| EV, served | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0334 | -0.0320 | -0.0525 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.1045 | -0.1149 | -0.1155 |
| corr, Spearman, raw heads | -0.1083 | -0.1265 | -0.1066 |
| mean predicted ($), served | 0.00 | 0.00 | 0.00 |
| mean predicted ($), raw heads | 9.67 | 9.78 | 5.94 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.6870 | 0.7293 | 0.6405 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0000 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h0, h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.11 | 127.41 | 145.48 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6632 | 6.8444 | 6.9772 |
| PIT KS | 0.0461 | 0.0369 | 0.0435 |
| var / err^2 Spearman | 0.2310 | 0.2161 | 0.2042 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.12 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0404 | [-0.0037, 0.0867] | NOISE |
| h1 | 0.0339 | [-0.0128, 0.0761] | NOISE |
| h2 | -0.0407 | [-0.0899, 0.0046] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.000 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.4827 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7512 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.2980 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h0, h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

No served delta varies, so there is no served ordering: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.3532 | 0.7640 | 0.4479 | 0.0963 |
| expected if the two signs were independent | 0.4339 | 0.6760 | 0.4141 | 0.0717 |

- P(up) unanimity (all three horizons call the same side): 0.0737
