# Evaluation report - test split - run `20261202T175021Z-b5127e35-b0096104-P29_a`

n = 7236 samples, one per 1-minute bar. Direction metrics count only moves beyond 5 bps (the neutral mask). Consecutive samples share most of their target window, so n_eff = n // bars ahead counts the non-overlapping outcomes.

## Direction heads: P(up) > 0.5 on moves beyond 5 bps

Up is the positive class. Temperature scaling does not move P(up) across 0.5, so the counts and rates are the same before and after calibration; Brier and ECE are not.

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| n scored (outside the deadband) | 5345 | 5697 | 5874 |
| n_eff of the scored moves (n scored // bars ahead) | 534 | 379 | 293 |
| true up-rate | 0.5139 | 0.5147 | 0.5189 |
| calls up (predicted up-rate) | 0.4185 | 0.5929 | 0.4013 |
| accuracy | 0.5061 | 0.4832 | 0.5112 |
| balanced accuracy | 0.5084 | 0.4805 | 0.5150 |
| precision (up) | 0.5239 | 0.4982 | 0.5375 |
| recall / sensitivity (up) | 0.4266 | 0.5740 | 0.4157 |
| specificity (down) | 0.5901 | 0.3870 | 0.6143 |
| F1 (up) | 0.4703 | 0.5334 | 0.4688 |
| MCC | 0.0169 | -0.0397 | 0.0306 |
| AUC | 0.5214 | 0.4791 | 0.5255 |
| Brier | 0.2510 | 0.2547 | 0.2507 |
| ECE (positive class) | 0.0457 | 0.0597 | 0.0287 |
| ECE of a constant 0.5 (= distance of the up-rate from 0.5) | 0.0139 | 0.0147 | 0.0189 |
| TP / FP / TN / FN | 1172 / 1065 / 1533 / 1575 | 1683 / 1695 / 1070 / 1249 | 1267 / 1090 / 1736 / 1781 |
| Gaussian readout: calls up | 0.3858 | n/a (beta = 0: readout is the constant 0.5) | 0.3447 |
| Gaussian readout: MCC | -0.1167 | n/a (beta = 0: readout is the constant 0.5) | -0.0758 |
| Gaussian readout: AUC | 0.4321 | n/a (beta = 0: readout is the constant 0.5) | 0.4411 |
| Gaussian readout: Brier | 0.2510 | n/a (beta = 0: readout is the constant 0.5) | 0.2529 |
| Gaussian readout: ECE | 0.0670 | n/a (beta = 0: readout is the constant 0.5) | 0.0624 |
| Gaussian readout of the raw heads: calls up | 0.3858 | 0.5254 | 0.3447 |
| Gaussian readout of the raw heads: MCC | -0.1167 | -0.1339 | -0.0758 |
| Gaussian readout of the raw heads: AUC | 0.4321 | 0.4245 | 0.4411 |
| Gaussian readout of the raw heads: Brier | 0.2554 | 0.2561 | 0.2582 |
| Gaussian readout of the raw heads: ECE | 0.0906 | 0.0964 | 0.0881 |

beta = 0 for h1: the served delta is 0 there, so its Gaussian readout P(up | the move leaves the deadband) is the constant 0.5: it calls up on no bar and has AUC 0.5 and Brier 0.25 by construction, so those cells are n/a. The rows "Gaussian readout of the raw heads" score the raw price heads' readout (with the served variance).

## Price heads (dollars)

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| RMSE ($), served | 196.69 | 236.10 | 271.33 |
| RMSE ($), raw heads | 198.77 | 239.79 | 275.20 |
| RMSE ($), zero prediction | 196.21 | 236.10 | 269.11 |
| MAE ($), served | 146.04 | 175.66 | 201.47 |
| MAE ($), raw heads | 147.81 | 178.56 | 204.52 |
| MAE ($), zero prediction | 145.66 | 175.66 | 199.93 |
| skill vs zero (1 - MSE / MSE of 0), served | -0.0048 | n/a (beta = 0: served delta is 0) | -0.0166 |
| skill vs zero, raw heads | -0.0263 | -0.0315 | -0.0458 |
| EV, served | -0.0044 | n/a (beta = 0: served delta is 0) | -0.0143 |
| EV, raw heads | -0.0240 | -0.0305 | -0.0393 |
| corr, Pearson, raw heads (the same for served while beta > 0) | -0.1142 | -0.1341 | -0.1204 |
| corr, Spearman, raw heads | -0.1249 | -0.1378 | -0.1092 |
| mean predicted ($), served | -1.13 | 0.00 | -5.62 |
| mean predicted ($), raw heads | -4.92 | -2.77 | -12.74 |
| mean realised ($) | 6.30 | 9.37 | 12.34 |
| share predicted up, raw heads | 0.4049 | 0.5448 | 0.3651 |
| share realised up | 0.5135 | 0.5146 | 0.5156 |
| shrink beta (served = beta x raw, fit on cal) | 0.2303 | 0.0000 | 0.4413 |

Correlations and the share predicted up are the raw heads': the served delta, beta x raw, has the same while beta > 0. beta = 0 for h1: the served delta is 0 there, the zero prediction (its errors are the zero prediction's, its skill vs zero and EV 0 by construction: n/a), so it has no correlation and no sign of its own.

## Variance heads

| metric | h0 (10 bars) | h1 (15 bars) | h2 (20 bars) |
|---|---|---|---|
| CRPS ($) | 106.41 | 127.75 | 146.66 |
| CRPSS vs constant variance | n/a | n/a | n/a |
| NLL | 6.6640 | 6.8460 | 6.9832 |
| PIT KS | 0.0530 | 0.0494 | 0.0502 |
| var / err^2 Spearman | 0.2411 | 0.2275 | 0.2099 |
| coverage of the 90% interval | 0.9041 | 0.9059 | 0.9122 |
| width of the 90% interval ($) | 646.38 | 781.37 | 913.98 |

## Confidence gap (accuracy of the more confident half minus the less confident half)

| horizon | gap | 95% CI | verdict |
|---|---|---|---|
| h0 | 0.0449 | [0.0002, 0.0831] | WORKS |
| h1 | 0.0073 | [-0.0326, 0.0415] | NOISE |
| h2 | 0.0305 | [-0.0065, 0.0675] | NOISE |

## Coherence across horizons

Magnitude ordering: the share of samples whose predicted move grows with the horizon, as the loss asks. Magnitudes in random order would give 0.5, 0.5 and 0.1667.

| check | raw price heads (the trained ordering) | served deltas (beta-shrunk: h0 0.230 / h1 0.000 / h2 0.441) | realised moves |
|---|---|---|---|
| abs(d h0) <= abs(d h1) | 0.6242 | n/a (beta = 0: served delta is 0) | 0.6039 |
| abs(d h1) <= abs(d h2) | 0.8252 | n/a (beta = 0: served delta is 0) | 0.5712 |
| full chain h0 <= h1 <= h2 | 0.4931 | n/a (beta = 0: served delta is 0) | 0.3159 |

beta = 0 for h1: the served delta is 0 there, so it has no magnitude ordering (|0| <= |0| holds on every bar by ties) and no sign; the served checks that involve it are n/a; the sign checks below use the raw heads.

The served ordering mostly reflects the per-horizon shrink beta, not the model: judge the trained constraint on the raw heads.

Sign agreement: sign(raw price head) against calibrated P(up) > 0.5 (the served delta, beta x raw, has the same sign while beta > 0).

| | h0 | h1 | h2 | all 3 |
|---|---|---|---|---|
| agree | 0.4433 | 0.6686 | 0.5366 | 0.1537 |
| expected if the two signs were independent | 0.5165 | 0.5097 | 0.5268 | 0.1096 |

- P(up) unanimity (all three horizons call the same side): 0.1736
