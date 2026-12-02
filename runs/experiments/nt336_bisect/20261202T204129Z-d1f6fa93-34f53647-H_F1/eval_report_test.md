# Evaluation report - test split - run `20261202T204129Z-d1f6fa93-34f53647-H_F1`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.3908 | 0.7113 | 0.3761 |
| accuracy | 0.5035 | 0.5103 | 0.4922 |
| balanced accuracy | 0.5065 | 0.5041 | 0.4968 |
| precision (up) | 0.5223 | 0.5175 | 0.5147 |
| recall / sensitivity (up) | 0.3972 | 0.7152 | 0.3730 |
| specificity (down) | 0.6159 | 0.2929 | 0.6207 |
| F1 (up) | 0.4512 | 0.6005 | 0.4326 |
| MCC | 0.0133 | 0.0090 | -0.0065 |
| AUC | 0.5311 | 0.5089 | 0.5044 |
| Brier | 0.2500 | 0.2516 | 0.2540 |
| ECE (positive class) | 0.0492 | 0.0334 | 0.0498 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1091 / 998 / 1600 / 1656 | 2097 / 1955 / 810 / 835 | 1137 / 1072 / 1754 / 1911 |
| Gaussian readout: calls up | 0.3076 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: MCC | 0.0025 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: AUC | 0.4895 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: Brier | 0.2500 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout: ECE | 0.0140 | n/a (beta = 0: readout is the constant 0.5) | n/a (beta = 0: readout is the constant 0.5) |
| Gaussian readout of the raw heads: calls up | 0.3076 | 0.3997 | 0.4986 |
| Gaussian readout of the raw heads: MCC | 0.0025 | -0.1046 | -0.0244 |
| Gaussian readout of the raw heads: AUC | 0.4895 | 0.4389 | 0.4799 |
| Gaussian readout of the raw heads: Brier | 0.2518 | 0.2541 | 0.2529 |
| Gaussian readout of the raw heads: ECE | 0.0239 | 0.0774 | 0.0436 |

beta = 0 for h1, h2: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.22 | 236.10 | 269.11 |
| RMSE ($), raw heads | 197.12 | 238.79 | 272.08 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 145.66 | 175.66 | 199.93 |
| MAE ($), raw heads | 146.57 | 177.64 | 202.01 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| skill vs zero, raw heads | -0.0093 | -0.0229 | -0.0222 |
| EV, served | -0.0000 | n/a (beta = 0: served delta is 0) | n/a (beta = 0: served delta is 0) |
| EV, raw heads | -0.0075 | -0.0205 | -0.0206 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.0350 | -0.1113 | -0.0709 |
| corr, Spearman, raw heads | -0.0108 | -0.1147 | -0.0500 |
| mean predicted ($), served | -0.03 | 0.00 | 0.00 |
| mean predicted ($), raw heads | -4.19 | -5.56 | -4.15 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.2946 | 0.4106 | 0.5138 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.0062 | 0.0000 | 0.0000 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1, h2: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.12 | 127.57 | 145.66 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6640 | 6.8435 | 6.9748 |
| PIT KS | 0.0474 | 0.0464 | 0.0506 |
| var / err^2 Spearman | 0.2287 | 0.2261 | 0.2201 |
| coverage of the 90% interval | 0.9027 | 0.9059 | 0.9124 |
| width of the 90% interval ($) | 643.25 | 781.37 | 911.88 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0747 | [0.0298, 0.1252] | WORKS |
| h1 | 0.0107 | [-0.0274, 0.0440] | NOISE |
| h2 | 0.0424 | [0.0073, 0.0827] | WORKS |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.006 / h1 0.000 / h2 0.000) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6979 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.7033 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4279 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1, h2: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve them are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.5106 | 0.4522 | 0.5164 | 0.1075 |
| expected if the two signs were independent | 0.5467 | 0.4605 | 0.4965 | 0.1108 |

- P(up) unanimity (all three horizons call the same side): 0.1701
